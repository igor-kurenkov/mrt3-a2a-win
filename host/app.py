"""Windows host CLI.

  python -m host.app list
  python -m host.app render --input audio/input.wav --output out/out_host.wav --mode quality
  python -m host.app live --out 20 --in 23 --seconds 60
  python -m host.app live --out 20 --input-wav audio/input.wav --seconds 60   (no mic)
  python -m host.app live --null --input-wav audio/input.wav --seconds 30     (no driver)
  python -m host.app latency --out 26 --in 27 --seconds 15   (cable loopback)
  python -m host.app latency --out 21 --in 23 --simulate-ms 100  (self-test)
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host.audio_io import (SAMPLE_RATE, CHANNELS, LiveStream, NullBackend, StreamConfig,
                           device_label, hostapi_name, list_devices, resolve_device)
from host.engine_rt import FRAME, RealtimeEngine
from host.metrics import SessionMetrics, describe, write_json
from host.rings import SampleRing

RING_SECONDS = 3.0


# --------------------------------------------------------------------------
def cmd_list(args) -> None:
    list_devices(show_all=args.all)


def cmd_render(args) -> None:
    import soundfile as sf

    wav, sr = sf.read(args.input, dtype="float32", always_2d=True)
    assert sr == SAMPLE_RATE, f"expected 48 kHz, got {sr}"
    n = args.frames or int(wav.shape[0] // FRAME)
    t0 = time.perf_counter()
    eng = RealtimeEngine(mode=args.mode)
    print(f"[render] engine ready in {time.perf_counter() - t0:.1f}s", flush=True)

    out = np.zeros((n * FRAME, CHANNELS), np.float32)
    lat = np.zeros(n, np.float64)
    for i in range(n):
        off = (i * FRAME) % (wav.shape[0] - FRAME)
        y, ms = eng.step_timed(wav[off:off + FRAME])
        out[i * FRAME:(i + 1) * FRAME] = y
        lat[i] = ms
        if (i + 1) % 50 == 0:
            print(f"\r[render] {i + 1}/{n}", end="", flush=True)
    print()
    sf.write(args.output, out, SAMPLE_RATE, subtype="FLOAT" if args.float else "PCM_16")
    print(f"[render] wrote {args.output} ({n * FRAME / SAMPLE_RATE:.1f}s)")
    print(f"[render] step {describe(lat[args.warm:])}")
    write_json(ROOT / "results" / f"results_host_render_{args.mode}.json",
               {"mode": args.mode, "frames": n, "step": describe(lat[args.warm:]),
                "vram": eng.vram})


# --------------------------------------------------------------------------
def _boost_thread() -> None:
    """Raise the worker above the audio callback (but below realtime)."""
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32")
        k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
    except Exception:
        pass


def _worker(engine, in_ring, out_ring, metrics, target_frames, stop_evt,
            src, src_pos):
    _boost_thread()
    frame = np.zeros((FRAME, CHANNELS), np.float32)
    while not stop_evt.is_set():
        if out_ring.available() >= target_frames * FRAME:
            time.sleep(0.0005)
            continue
        if in_ring.available() < FRAME and src is not None:
            end = src_pos + FRAME
            if end <= src.shape[0]:
                block = src[src_pos:end]
            else:
                block = np.concatenate([src[src_pos:], src[:end - src.shape[0]]])
            src_pos = end % src.shape[0]
            in_ring.write(block)
        if not in_ring.read_frame(frame):
            time.sleep(0.0005)
            continue
        in_before = in_ring.available() + 1
        out_before = out_ring.available()
        out, ms = engine.step_timed(frame)
        out_ring.write(out)
        metrics.add_step(ms, in_before, out_before)


def cmd_live(args) -> None:
    import soundfile as sf

    src = None
    if args.input_wav:
        src, sr = sf.read(args.input_wav, dtype="float32", always_2d=True)
        assert sr == SAMPLE_RATE
        if src.shape[1] == 1:
            src = np.repeat(src, 2, axis=1)
        src = src[:, :CHANNELS]

    out_dev = None if args.null else resolve_device(args.out, "output")
    in_dev = None
    if not args.null and args.inp is not None:
        in_dev = resolve_device(args.inp, "input")

    in_ring = SampleRing(int(RING_SECONDS * SAMPLE_RATE))
    out_ring = SampleRing(int(RING_SECONDS * SAMPLE_RATE))
    metrics = SessionMetrics()

    t0 = time.perf_counter()
    engine = RealtimeEngine(mode=args.mode)
    print(f"[live] engine ready in {time.perf_counter() - t0:.1f}s | {engine.vram}",
          flush=True)

    cfg = StreamConfig(out_device=out_dev, in_device=in_dev,
                       blocksize=args.blocksize, exclusive=not args.shared)
    if args.null:
        backend = NullBackend(in_ring, out_ring, metrics, blocksize=args.blocksize,
                              input_source=src if in_dev is None else None)
    else:
        backend = LiveStream(cfg, in_ring, out_ring, metrics)

    stop_evt = threading.Event()
    # With a real microphone the callback feeds the ring; otherwise the worker
    # tops it up from the file (or the null backend does it at real time).
    feed_src = src if (src is not None and in_dev is None and not args.null) else None
    src_pos = 0
    th = threading.Thread(target=_worker, name="mrt3-worker", daemon=True,
                          args=(engine, in_ring, out_ring, metrics,
                                args.buffer_frames, stop_evt, feed_src, src_pos))

    print(f"[live] mode={args.mode} block={args.blocksize} "
          f"buffer={args.buffer_frames} frames "
          f"| out={device_label(out_dev)} in={device_label(in_dev)}", flush=True)

    # Prime the output queue before playback starts: without this the queue
    # depth is set by (40 ms - step time) and jitter immediately eats it.
    prime = args.prime if args.prime >= 0 else args.buffer_frames
    if prime:
        t_prime = time.perf_counter()
        silence = np.zeros((FRAME, CHANNELS), np.float32)
        for _ in range(prime):
            y, _ms = engine.step_timed(silence)
            out_ring.write(y)
        print(f"[live] primed {prime} frames in "
              f"{time.perf_counter() - t_prime:.2f}s", flush=True)

    backend.start()
    th.start()
    lat = backend.latency_ms()
    print(f"[live] driver latency in/out {lat[0]:.1f}/{lat[1]:.1f} ms", flush=True)

    t_start = time.perf_counter()
    time.sleep(1.0)          # let the pipeline fill; ignore startup xruns
    metrics.mark()
    try:
        while time.perf_counter() - t_start < args.seconds:
            time.sleep(5.0)
            s = metrics.summary()
            el = time.perf_counter() - t_start
            print(f"[live] {el:5.1f}s  step p50 {s['steps'].get('p50', 0):5.1f} "
                  f"p95 {s['steps'].get('p95', 0):5.1f}  "
                  f"underrun {s['underrun_frames'] / SAMPLE_RATE * 1e3:6.1f} ms  "
                  f"overrun {s['overrun_frames']}  fill in/out "
                  f"{s['in_fill_frames'].get('p50', 0):.0f}/{s['out_fill_frames'].get('p50', 0):.0f}",
                  flush=True)
    except KeyboardInterrupt:
        print("\n[live] interrupted", flush=True)
    finally:
        stop_evt.set()
        th.join(timeout=3.0)
        backend.stop()

    res = metrics.summary()
    drv_in, drv_out = lat
    step = res["steps"].get("p50", 0)
    in_f = res["in_fill_frames"].get("p50", 0)
    out_f = res["out_fill_frames"].get("p50", 0)
    # conservative estimate: samples already waiting on input + processing +
    # output queue + one algorithmic frame (input lags output by 1 frame)
    res["estimate"] = {
        "step_p50_ms": step,
        "in_wait_ms": round(max(0.0, in_f - FRAME) / FRAME * 40.0, 1),
        "out_queue_ms": round(out_f / FRAME * 40.0, 1),
        "algorithmic_ms": 40.0,
        "driver_in_ms": drv_in,
        "driver_out_ms": drv_out,
        "end_to_end_ms": round(max(0.0, in_f - FRAME) / FRAME * 40.0 + step
                               + out_f / FRAME * 40.0 + 40.0 + drv_in + drv_out, 1),
    }
    res["devices"] = {"out": device_label(out_dev), "in": device_label(in_dev)}
    res["mode"] = args.mode
    res["blocksize"] = args.blocksize
    res["buffer_frames"] = args.buffer_frames
    res["cpu_load_pct"] = round(100 * backend.cpu_load(), 1)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "null" if args.null else "wasapi"
    path = ROOT / "results" / f"results_host_live_{args.mode}_{tag}_{stamp}.json"
    write_json(path, res)
    print(json.dumps({k: res[k] for k in
                      ("steps", "estimate", "underrun_frames", "overrun_frames",
                       "xrun_events", "callback_max_ms", "wall_seconds")},
                     indent=2))
    print(f"[live] saved {path.name}")


# --------------------------------------------------------------------------
def _wasapi_exclusive(dev, exclusive: bool):
    """Only WASAPI understands WasapiSettings; WDM-KS/MME must get None."""
    import sounddevice as sd

    if not exclusive or dev is None:
        return None
    if "WASAPI" not in hostapi_name(sd.query_devices(dev)["hostapi"]):
        return None
    return sd.WasapiSettings(exclusive=True)


def _match_click(seg: np.ndarray, tpl: np.ndarray) -> tuple[float, int, float]:
    """Normalized cross-correlation of a recording segment with the template.

    Returns (score, offset_of_template_in_segment, z) where z is how many
    standard deviations the peak stands above the rest of the correlation
    surface — noise alone rarely exceeds ~5, a real click is far above.
    """
    c = np.correlate(seg, tpl, "full")
    e = np.convolve(seg * seg, np.ones(tpl.size, np.float32), "full")
    den = np.sqrt(np.maximum(e, 1e-20) * float(np.dot(tpl, tpl)))
    score = c / den
    lo = tpl.size - 1
    hi = seg.size                       # first index where tpl leaves the segment
    if hi <= lo:
        return 0.0, 0, 0.0
    surf = score[lo:hi]
    k = int(np.argmax(surf))
    sd = float(surf.std())
    z = float((surf[k] - surf.mean()) / sd) if sd > 1e-9 else 0.0
    return float(surf[k]), k, z


def cmd_latency(args) -> None:
    """Cable/acoustic loopback: chirp train out, matched filter on the input.

    Two numbers are reported: the raw sample-index delay (biased by the skew
    between the two stream starts) and the same delay aligned with the driver
    callback clock (`currentTime` + output latency vs input ADC time).
    """
    import soundfile as sf
    import sounddevice as sd

    out_dev = resolve_device(args.out, "output")
    in_dev = resolve_device(args.inp, "input")
    if out_dev is None or in_dev is None:
        raise SystemExit("latency needs explicit --out and --in; see `app list`")

    in_ch = min(CHANNELS, int(sd.query_devices(in_dev)["max_input_channels"]))
    sr = int(args.rate or SAMPLE_RATE)
    bs = args.blocksize
    try:
        sd.check_output_settings(device=out_dev, samplerate=sr,
                                 channels=CHANNELS, dtype="float32")
        sd.check_input_settings(device=in_dev, samplerate=sr,
                                channels=in_ch, dtype="float32")
    except Exception:
        sr = int(round(sd.query_devices(out_dev)["default_samplerate"]))
        print(f"[latency] {SAMPLE_RATE} Hz unsupported, using device rate {sr} Hz",
              flush=True)

    seconds = args.seconds
    n = int(sr * (seconds + 0.5))

    # 8 ms linear chirp 2 -> 10 kHz. Unlike a noise burst it does not correlate
    # with room noise, so random peaks cannot be mistaken for clicks.
    clen = max(32, int(0.008 * sr))
    tt = np.arange(clen, dtype=np.float32) / sr
    f0, f1 = 2000.0, min(10000.0, 0.45 * sr)
    tpl = np.sin(2 * np.pi * (f0 * tt + (f1 - f0) / (2 * tt[-1]) * tt ** 2))
    tpl *= np.hanning(clen).astype(np.float32)
    tpl /= float(np.abs(tpl).max())
    tpl = (0.5 * tpl).astype(np.float32)

    sig = np.zeros((n, CHANNELS), np.float32)
    starts = list(range(sr // 2, n - sr // 2, sr))
    for s in starts:
        sig[s:s + clen, 0] = tpl

    rec = np.zeros((n, CHANNELS), np.float32)
    pos = 0
    rpos = 0
    t_in0 = None      # ADC time of input sample 0
    t_out0 = None     # callback clock at the first output buffer

    def out_cb(outdata, frames, t, status):
        nonlocal pos, t_out0
        if t_out0 is None:
            cur = float(getattr(t, "currentTime", 0.0) or 0.0)
            if cur > 0.0:
                t_out0 = cur
        take = min(frames, n - pos)
        outdata[:take] = sig[pos:pos + take]
        if take < frames:
            outdata[take:] = 0.0
        pos += take

    def in_cb(indata, frames, t, status):
        nonlocal rpos, t_in0
        take = min(frames, n - rpos)
        if take > 0:
            if rpos == 0:
                adc = float(getattr(t, "inputBufferAdcTime", 0.0) or 0.0)
                if adc > 0.0:
                    t_in0 = adc
            rec[rpos:rpos + take] = indata[:take, :CHANNELS]
            rpos += take

    ostream = sd.OutputStream(device=out_dev, channels=CHANNELS, samplerate=sr,
                              blocksize=bs, dtype="float32", latency="low",
                              callback=out_cb,
                              extra_settings=_wasapi_exclusive(out_dev, not args.shared))
    istream = sd.InputStream(device=in_dev, channels=in_ch, samplerate=sr,
                             blocksize=bs, dtype="float32", latency="low",
                             callback=in_cb,
                             extra_settings=_wasapi_exclusive(in_dev, not args.shared))
    print(f"[latency] out={device_label(out_dev)} -> in={device_label(in_dev)} "
          f"| {sr} Hz, block {bs}, in_ch {in_ch}", flush=True)
    with istream, ostream:
        sd.sleep(int((seconds + 0.3) * 1000))
    lin = 1000 * float(istream.latency)
    lout = 1000 * float(ostream.latency)
    print(f"[latency] driver latency: out {lout:.1f} + in {lin:.1f} "
          f"= {lin + lout:.1f} ms", flush=True)

    mono = rec[:, 0].astype(np.float32)
    if args.simulate_ms:
        # Self-test: no cable needed — inject a copy of the chirp with a known
        # delay and check that the tool reports it.
        off = int(args.simulate_ms * sr / 1000.0)
        for s in starts:
            if s + off + clen <= n:
                rec[s + off:s + off + clen, 0] += 0.3 * tpl
        mono = rec[:, 0].astype(np.float32)
        print(f"[latency] SELF-TEST: injected clicks at +{args.simulate_ms:.1f} ms",
              flush=True)
    peak_db = 20 * float(np.log10(max(1e-9, float(np.abs(mono).max()))))
    floor_db = 20 * float(np.log10(max(1e-9, float(np.median(np.abs(mono))) + 1e-9)))

    found = []
    for s in starts:
        lo = max(0, s - int(0.20 * sr))
        hi = min(n, s + int(0.80 * sr))
        if hi - lo < clen + 8:
            continue
        seg = mono[lo:hi]
        score, lag, z = _match_click(seg, tpl)
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        peak = float(np.abs(seg).max())
        crest = peak / rms if rms > 0 else 0.0
        found.append((s, lo + lag, score, crest, peak, z))

    good = [f for f in found
            if f[2] >= args.min_score and f[4] >= args.min_peak and f[5] >= args.min_z]
    print(f"[latency] input peak {peak_db:.1f} dBFS, noise floor {floor_db:.1f} dBFS, "
          f"clicks {len(good)}/{len(found)} detected "
          f"(best z {max((f[5] for f in found), default=0.0):.1f})", flush=True)

    if not good:
        best = max(found, key=lambda x: x[5], default=(0, 0, 0.0, 0.0, 0.0, 0.0))
        print(f"[latency] no click found (best z {best[5]:.1f}, "
              f"correlation {best[2]:.3f}, peak {best[4]:.4f}). Check the cable, "
              f"the input level, or that the output is not muted.", flush=True)
        sf.write(str(ROOT / "out" / "latency_rec.wav"), rec, sr, subtype="FLOAT")
        write_json(ROOT / "results" / "results_host_loopback.json", {
            "out": device_label(out_dev), "in": device_label(in_dev),
            "samplerate": sr, "blocksize": bs,
            "detected": False,
            "input_peak_dbfs": round(peak_db, 1),
            "noise_floor_dbfs": round(floor_db, 1),
            "best_score": round(best[2], 4),
            "driver_latency_ms": {"out": round(lout, 1), "in": round(lin, 1)},
        })
        return

    d_raw = np.array([(idx - s) * 1000.0 / sr for s, idx, *_ in good])
    # Input sample 0 was captured at t_in0; output sample 0 is played about one
    # output latency after the first output callback. The difference is the
    # constant offset between the two sample counters.
    skew = (t_in0 - (t_out0 + float(ostream.latency))) * 1000.0 \
        if (t_in0 is not None and t_out0 is not None) else None
    d_ms = d_raw + skew if skew is not None else d_raw

    # A cable is a fixed path: drop clicks whose delay jumps by more than
    # a few milliseconds, which is how room noise sneaks in.
    keep = np.abs(d_ms - np.median(d_ms)) <= args.max_jitter
    dropped = int((~keep).sum())
    if dropped:
        good = [g for g, k in zip(good, keep) if k]
        d_raw, d_ms = d_raw[keep], d_ms[keep]
        print(f"[latency] dropped {dropped} outlier click(s) "
              f"(> {args.max_jitter:.0f} ms from median)", flush=True)
    if len(good) < 2:
        print("[latency] fewer than two consistent clicks: measurement unreliable",
              flush=True)

    def stats(a):
        a = np.asarray(a, dtype=np.float64)
        return {"n": int(a.size), "mean": round(float(a.mean()), 2),
                "median": round(float(np.median(a)), 2),
                "std": round(float(a.std()), 2),
                "min": round(float(a.min()), 2),
                "max": round(float(a.max()), 2)}

    ref = stats(d_ms)
    label = "aligned to absolute time" if skew is not None else "sample index"
    print(f"[latency] round trip ({label}): n={ref['n']} "
          f"median {ref['median']:.1f} ms (mean {ref['mean']:.1f}, "
          f"std {ref['std']:.1f}, min {ref['min']:.1f}, max {ref['max']:.1f})",
          flush=True)
    if skew is not None:
        print(f"[latency] raw index median {stats(d_raw)['median']:.1f} ms, "
              f"start skew {skew:+.1f} ms", flush=True)
    print(f"[latency] measured vs driver sum: {ref['median']:.1f} vs "
          f"{lin + lout:.1f} ms ({ref['median'] - (lin + lout):+.1f})", flush=True)
    if ref["std"] > 15.0:
        print("[latency] warning: high jitter, the number is not trustworthy", flush=True)

    sf.write(str(ROOT / "out" / "latency_rec.wav"), rec, sr, subtype="FLOAT")
    write_json(ROOT / "results" / "results_host_loopback.json", {
        "out": device_label(out_dev), "in": device_label(in_dev),
        "samplerate": sr, "blocksize": bs,
        "detected": True,
        "clicks_detected": len(good),
        "clicks_dropped": dropped,
        "round_trip_ms": ref,
        "by_sample_index": stats(d_raw),
        "start_skew_ms": round(skew, 2) if skew is not None else None,
        "correlation": {"min": round(min(f[2] for f in good), 3),
                        "max": round(max(f[2] for f in good), 3)},
        "z_score": {"min": round(min(f[5] for f in good), 1),
                    "max": round(max(f[5] for f in good), 1)},
        "crest": {"min": round(min(f[3] for f in good), 2),
                  "max": round(max(f[3] for f in good), 2)},
        "driver_latency_ms": {"out": round(lout, 1), "in": round(lin, 1),
                              "sum": round(lin + lout, 1)},
        "levels_dbfs": {"peak": round(peak_db, 1), "floor": round(floor_db, 1)},
        "recorded_wav": "out/latency_rec.wav",
    })


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(prog="host.app")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list")
    p.add_argument("--all", action="store_true")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("render")
    p.add_argument("--input", default=str(ROOT / "audio" / "input.wav"))
    p.add_argument("--output", default=str(ROOT / "out" / "out_host.wav"))
    p.add_argument("--mode", default="quality", choices=["quality", "lowlatency"])
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--warm", type=int, default=20)
    p.add_argument("--float", action="store_true")
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("live")
    p.add_argument("--out", default=None, help="output device index or name")
    p.add_argument("--in", dest="inp", default=None, help="input device index or name")
    p.add_argument("--input-wav", default=None)
    p.add_argument("--mode", default="quality", choices=["quality", "lowlatency"])
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--blocksize", type=int, default=480)
    p.add_argument("--buffer-frames", type=int, default=2)
    p.add_argument("--prime", type=int, default=-1,
                   help="frames to pre-render before playback (-1 = buffer-frames)")
    p.add_argument("--shared", action="store_true")
    p.add_argument("--null", action="store_true")
    p.set_defaults(fn=cmd_live)

    p = sub.add_parser("latency")
    p.add_argument("--out", default=None)
    p.add_argument("--in", dest="inp", default=None)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--blocksize", type=int, default=480)
    p.add_argument("--rate", type=int, default=0, help="sample rate (0 = 48k or device default)")
    p.add_argument("--min-score", type=float, default=0.30,
                   help="minimum normalized correlation to accept a click")
    p.add_argument("--min-z", type=float, default=6.0,
                   help="minimum correlation-peak z-score (noise is ~4-5)")
    p.add_argument("--min-peak", type=float, default=0.005,
                   help="minimum absolute peak of an accepted click (0.005 = -46 dBFS)")
    p.add_argument("--max-jitter", type=float, default=10.0,
                   help="drop clicks this far (ms) from the median")
    p.add_argument("--shared", action="store_true")
    p.add_argument("--simulate-ms", type=float, default=0.0,
                   help="self-test: inject the chirp at this delay instead of a cable")
    p.set_defaults(fn=cmd_latency)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
