"""Minimal MRT3 A2A probe: load the PyTorch port, run real weights on CUDA,
measure per-frame latency breakdown on this machine.

Not a product. Just answers: does a 4060 Ti fit in the 40 ms frame budget?
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def log(*args):
    print(*args, flush=True)


def stats(v):
    if not v:
        return {}
    a = np.asarray(v, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 2),
        "p50": round(float(np.percentile(a, 50)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "max": round(float(a.max()), 2),
    }


def synth_loop(seconds=8.0, sr=48000, bpm=120.0, seed=0):
    """Simple drum + bass loop, stereo float32 [S, 2]."""
    n = int(seconds * sr)
    rng = np.random.default_rng(seed)
    x = np.zeros(n, np.float32)
    beat = 60.0 / bpm

    def add(i0, sig, gain=1.0):
        i0 = int(i0)
        m = min(len(sig), max(0, n - i0))
        if m > 0:
            x[i0:i0 + m] += gain * sig[:m]

    # Kick on every beat.
    for b in range(int(seconds / beat) + 1):
        tt = np.arange(int(0.16 * sr)) / sr
        f = 110.0 * np.exp(-tt * 18.0) + 45.0
        sig = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tt * 22.0)
        add(b * beat * sr, sig.astype(np.float32), 0.6)

    # Hats on eighths.
    for b in range(int(seconds / (beat / 2)) + 1):
        tt = np.arange(int(0.03 * sr)) / sr
        sig = rng.standard_normal(tt.size).astype(np.float32) * np.exp(-tt / 0.006)
        add(b * (beat / 2) * sr, sig, 0.15)

    # Snare on 2 and 4.
    for b in range(int(seconds / beat) + 1):
        if b % 4 in (1, 3):
            tt = np.arange(int(0.12 * sr)) / sr
            sig = (0.6 * rng.standard_normal(tt.size)
                   + 0.4 * np.sin(2 * np.pi * 190.0 * tt)) * np.exp(-tt * 30.0)
            add(b * beat * sr, sig.astype(np.float32), 0.35)

    # Bass: A1 A1 C2 G1 per bar.
    notes = [55.0, 55.0, 65.41, 49.0]
    for b in range(int(seconds / beat) + 1):
        f = notes[(b // 4) % len(notes)]
        tt = np.arange(int(beat * sr)) / sr
        env = np.minimum(1.0, tt / 0.01) * np.exp(-tt * 2.0)
        saw = sum((1.0 / k) * np.sin(2 * np.pi * f * k * tt) for k in range(1, 8))
        add(b * beat * sr, (0.25 * saw * env).astype(np.float32))

    y = np.stack([x, np.roll(x, 13) * 0.98], axis=-1).astype(np.float32)
    y /= max(1e-9, float(np.abs(y).max()))
    return y * 0.4


def main():
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "code"))
    from mrt3_torch.engine import (A2AEngine, ENCODER_WINDOW, FRAME, OUTPUT_GAIN,
                                   load_models, rvq_encode)
    from mrt3_torch.spectrostream import codes_to_embeddings

    dev = "cuda"
    assert torch.cuda.is_available(), "CUDA is not available"
    torch.cuda.init()
    torch.backends.cudnn.benchmark = False

    log("GPU:", torch.cuda.get_device_name(0))
    log("torch:", torch.__version__, "| cuda:", torch.version.cuda)
    props = torch.cuda.get_device_properties(0)
    log(f"VRAM total: {props.total_memory / 1e9:.1f} GB")

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vram_total_gb": round(props.total_memory / 1e9, 2),
    }

    # Input audio.
    wav = synth_loop(8.0)
    sf.write(str(ROOT / "audio" / "input.wav"), wav, 48000)
    log(f"input: {wav.shape[0] / 48000:.1f} s, peak {np.abs(wav).max():.3f}")

    # ---- load ----
    t0 = time.perf_counter()
    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    log(f"load: {load_s:.1f} s | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB"
        f" | reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB")
    results["load_s"] = round(load_s, 1)
    results["vram_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)

    eng = A2AEngine(model, enc, dec, quant, use_graph=True)
    eng.set_controls(style=[646, 985, 132, 124] + [-1] * 8, role=3)

    t0 = time.perf_counter()
    eng.capture()
    torch.cuda.synchronize()
    cap_s = time.perf_counter() - t0
    log(f"capture/warmup: {cap_s:.1f} s | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB"
        f" | reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB")
    results["capture_s"] = round(cap_s, 1)
    results["vram_after_capture_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    results["vram_peak_reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 2)

    def run_process(n_frames, tag):
        eng.reset()
        lat = []
        chunks = []
        for i in range(n_frames):
            fr = wav[(i * FRAME) % (wav.shape[0] - FRAME):][:FRAME]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = eng.process(fr)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
            chunks.append(out)
        out = np.concatenate(chunks)
        sf.write(str(ROOT / "out" / f"out_{tag}.wav"), out, 48000)
        rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
        peak = float(np.abs(out).max())
        log(f"[{tag}] per-frame ms: {stats(lat)} | out rms {rms:.4f} peak {peak:.3f}")
        return lat, out

    # ---- A: end-to-end eng.process(), graph on, batch 2 (as shipped) ----
    lat_a, out_a = run_process(120, "graph_b2")
    results["process_graph_b2"] = stats(lat_a[20:])  # skip prefill
    results["out_rms_graph_b2"] = round(float(np.sqrt(np.mean(out_a.astype(np.float64) ** 2))), 5)

    # ---- B: instrumented breakdown ----
    def run_breakdown(n_frames):
        eng.reset()
        enc_ms, lm_ms, dec_ms, tot_ms = [], [], [], []
        for i in range(n_frames):
            fr = wav[(i * FRAME) % (wav.shape[0] - FRAME):][:FRAME]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = torch.as_tensor(fr, dtype=torch.float32).to(dev)
            eng.window = torch.cat([eng.window, x])[-ENCODER_WINDOW * FRAME:]
            eng.frames_in += 1
            if eng.frames_in >= 2:
                t1 = time.perf_counter()
                codes = rvq_encode(eng.enc.forward_features(eng.window[None]), eng.quant, 8)[0, -2]
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                tokens = eng._lm_step(codes)
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                raw = (tokens - eng.cfg.num_reserved_tokens) % eng.cfg.codebook_size
                audio = eng.dec.decode_streaming(codes_to_embeddings(raw, eng.quant), eng.dec_state)
                out = (audio[0].float() * OUTPUT_GAIN).cpu().numpy()
                eng.out_fifo = np.concatenate([eng.out_fifo, out])
                torch.cuda.synchronize()
                t4 = time.perf_counter()
                enc_ms.append((t2 - t1) * 1e3)
                lm_ms.append((t3 - t2) * 1e3)
                dec_ms.append((t4 - t3) * 1e3)
            tot_ms.append((time.perf_counter() - t0) * 1e3)
        return enc_ms, lm_ms, dec_ms, tot_ms

    enc_ms, lm_ms, dec_ms, tot_ms = run_breakdown(120)
    steady = slice(12, None)  # fixed 12-frame encoder window from here on
    log(f"[breakdown] enc   ms: {stats(enc_ms[steady])}")
    log(f"[breakdown] lm    ms: {stats(lm_ms[steady])}")
    log(f"[breakdown] dec   ms: {stats(dec_ms[steady])}")
    log(f"[breakdown] total ms: {stats(tot_ms[steady])}")
    results["breakdown_encoder_ms"] = stats(enc_ms[steady])
    results["breakdown_lm_ms"] = stats(lm_ms[steady])
    results["breakdown_decoder_ms"] = stats(dec_ms[steady])
    results["breakdown_total_ms"] = stats(tot_ms[steady])

    # ---- C: eager LM (graph off), batch 2 ----
    eng.graph = None
    lat_c, _ = run_process(40, "eager_b2")
    results["process_eager_b2"] = stats(lat_c[20:])

    # Restore graph for later use? Not needed.

    # ---- D: encoder cost vs window length ----
    enc_curve = {}
    for n in (1, 2, 4, 6, 8, 10, 12):
        w = torch.randn(1, n * FRAME, 2, device=dev) * 0.1
        for _ in range(2):
            rvq_encode(enc.forward_features(w), quant, 8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        reps = 3
        for _ in range(reps):
            rvq_encode(enc.forward_features(w), quant, 8)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / reps
        enc_curve[n] = round(ms, 2)
        log(f"[encoder] window {n:2d} frames ({n * 40:3d} ms): {ms:6.2f} ms")
    results["encoder_ms_by_window"] = enc_curve

    # ---- E: LM step microbench, eager, batch 1 vs 2 ----
    cfg = model.cfg
    dtype = model.embedding.dtype

    def lm_bench(batch, reps=20):
        st = model.init_state(batch, dev, dtype)
        cond = torch.zeros(batch, 1, cfg.cond_channels, dtype=torch.long, device=dev)
        temp = torch.ones(batch, device=dev)
        topk = torch.full((batch,), 30, dtype=torch.long, device=dev)
        alpha = torch.ones(batch, device=dev)
        forced = torch.full((batch, cfg.num_codebooks), -1, dtype=torch.long, device=dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(0)
        for _ in range(3):
            frame, st = model.step(cond, st, temp, topk, alpha, forced=forced, generator=gen)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            frame, st = model.step(cond, st, temp, topk, alpha, forced=forced, generator=gen)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / reps

    lm1 = lm_bench(1)
    lm2 = lm_bench(2)
    log(f"[lm eager] batch1: {lm1:.2f} ms | batch2: {lm2:.2f} ms")
    results["lm_eager_b1_ms"] = round(lm1, 2)
    results["lm_eager_b2_ms"] = round(lm2, 2)

    results["vram_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    results["vram_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    log(f"peak VRAM: allocated {results['vram_peak_allocated_gb']} GB"
        f" | reserved {results['vram_peak_reserved_gb']} GB")

    with open(ROOT / "results" / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log("saved results.json")


if __name__ == "__main__":
    main()
