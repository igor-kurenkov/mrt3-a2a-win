"""Windows host CLI.

  python -m host.app list
  python -m host.app render --input audio/input.wav --output out/out_host.wav --mode quality
  python -m host.app live --out 20 --in 23 --seconds 60
  python -m host.app live --out 20 --input-wav audio/input.wav --seconds 60   (no mic)
  python -m host.app live --null --input-wav audio/input.wav --seconds 30     (no driver)
  python -m host.app latency --out 20 --in 23 --seconds 6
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
                           device_label, list_devices, resolve_device)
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
def cmd_latency(args) -> None:
    """Click-train loopback: measures the driver + acoustic round trip."""
    import soundfile as sf
    import sounddevice as sd

    out_dev = resolve_device(args.out, "output")
    in_dev = resolve_device(args.inp, "input")
    sr = SAMPLE_RATE
    seconds = args.seconds
    n = int(sr * (seconds + 0.5))
    sig = np.zeros((n, CHANNELS), np.float32)
    period = sr  # one click per second
    click = np.zeros(64, np.float32)
    click[:16] = np.linspace(0.9, -0.9, 16)
    starts = list(range(sr // 2, n - sr // 2, period))
    for s in starts:
        sig[s:s + click.size, 0] += click

    rec = np.zeros((n, CHANNELS), np.float32)
    pos = 0
    rpos = 0

    def out_cb(outdata, frames, t, status):
        nonlocal pos
        take = min(frames, n - pos)
        outdata[:take] = sig[pos:pos + take]
        if take < frames:
            outdata[take:] = 0.0
        pos += take

    in_ch = min(CHANNELS, sd.query_devices(in_dev)["max_input_channels"])

    def in_cb(indata, frames, t, status):
        nonlocal rpos
        take = min(frames, n - rpos)
        if take > 0:
            rec[rpos:rpos + take] = indata[:take]
            rpos += take

    cfg = StreamConfig(out_device=out_dev, in_device=in_dev, blocksize=args.blocksize,
                       exclusive=not args.shared)
    extra_out = extra_in = None
    if cfg.exclusive:
        extra_out = sd.WasapiSettings(exclusive=True)
        extra_in = sd.WasapiSettings(exclusive=True)
    ostream = sd.OutputStream(device=out_dev, channels=CHANNELS, samplerate=sr,
                              blocksize=args.blocksize, dtype="float32",
                              latency="low", callback=out_cb, extra_settings=extra_out)
    istream = sd.InputStream(device=in_dev, channels=in_ch, samplerate=sr,
                             blocksize=args.blocksize, dtype="float32",
                             latency="low", callback=in_cb, extra_settings=extra_in)
    print(f"[latency] out={device_label(out_dev)} in={device_label(in_dev)} "
          f"in_ch={in_ch}", flush=True)
    with istream, ostream:
        sd.sleep(int((seconds + 0.3) * 1000))
    lat = ostream.latency
    print(f"[latency] driver output latency "
          f"{1000 * float(lat):.1f} ms | callback cpu "
          f"{getattr(ostream, 'cpu_load', 0) * 100:.1f}%", flush=True)

    mono = rec[:, 0]
    delays = []
    for s in starts:
        lo = max(0, s - sr // 4)
        hi = min(n, s + sr // 2)
        seg = np.abs(mono[lo:hi])
        if seg.max() < 0.01:
            continue
        idx = int(np.argmax(seg > max(0.01, 0.3 * seg.max())))
        delays.append((lo + idx - s) * 1000.0 / sr)
    if not delays:
        print("[latency] no click detected on input; use a cable or place "
              "the mic near the speaker", flush=True)
        return
    d = np.array(delays)
    print(f"[latency] round trip: n={d.size} mean {d.mean():.1f} ms "
          f"median {np.median(d):.1f} std {d.std():.1f} "
          f"min {d.min():.1f} max {d.max():.1f}", flush=True)
    sf.write(str(ROOT / "out" / "latency_rec.wav"), rec, sr, subtype="FLOAT")
    write_json(ROOT / "results" / "results_host_loopback.json", {
        "out": device_label(out_dev), "in": device_label(in_dev),
        "round_trip_ms": {"n": int(d.size), "mean": round(float(d.mean()), 2),
                          "median": round(float(np.median(d)), 2),
                          "std": round(float(d.std()), 2),
                          "min": round(float(d.min()), 2),
                          "max": round(float(d.max()), 2)},
        "driver_latency_ms": {"out": round(1000 * float(lat), 1),
                              "in": round(1000 * float(istream.latency), 1)},
        "blocksize": args.blocksize,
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
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--blocksize", type=int, default=480)
    p.add_argument("--shared", action="store_true")
    p.set_defaults(fn=cmd_latency)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
