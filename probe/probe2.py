"""Follow-up probe: where is the 42 ms LM step going?

Measures:
  * practical DRAM copy bandwidth of this GPU,
  * cuBLAS GEMV/GEMM effective bandwidth for model-shaped matrices (batch 1/2),
  * LM step in a CUDA graph at batch 1 (plain) vs batch 2 (mirror),
  * encoder step inside a CUDA graph (fixed 12-frame window).

All timings are steady-state, synced. Purely diagnostic.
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


def bench(fn, reps=50, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / reps


def main():
    sys.path.insert(0, str(ROOT / "code"))
    from mrt3_torch.engine import A2AEngine, ENCODER_WINDOW, FRAME, load_models, rvq_encode

    dev = "cuda"
    torch.cuda.init()
    log("GPU:", torch.cuda.get_device_name(0))
    r = {}

    # ---- DRAM copy bandwidth ----
    n = 512 * 1024 * 1024  # elements, 1 GB per tensor in fp16
    a = torch.empty(n, dtype=torch.float16, device=dev)
    b = torch.empty(n, dtype=torch.float16, device=dev)
    ms = bench(lambda: b.copy_(a), reps=20, warm=3)
    gbs = 2 * n * 2 / (ms * 1e-3) / 1e9
    log(f"[copy] {ms:.2f} ms for 2x1 GB -> {gbs:.0f} GB/s effective")
    r["copy_gbs"] = round(gbs, 1)
    del a, b
    torch.cuda.empty_cache()

    # ---- GEMV / GEMM bandwidth (bf16) ----
    def mat_bench(m, k, n, reps=50):
        w = torch.randn(k, n, dtype=torch.bfloat16, device=dev) * 0.01
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.1
        ms = bench(lambda: x @ w, reps=reps, warm=10)
        # weight bytes dominate; count weight read + output write
        gbs = (k * n * 2 + m * k * 2 + m * n * 2) / (ms * 1e-3) / 1e9
        return ms, gbs

    for m, k, n in [(1, 3072, 8192), (2, 3072, 8192), (2, 3072, 3072), (1, 3072, 3072),
                    (12, 1024, 4096), (24, 1024, 4096)]:
        ms, gbs = mat_bench(m, k, n)
        log(f"[gemm] m={m:2d} k={k:4d} n={n:4d}: {ms:6.3f} ms -> {gbs:6.0f} GB/s")
        r[f"gemm_{m}_{k}_{n}_ms"] = round(ms, 3)
        r[f"gemm_{m}_{k}_{n}_gbs"] = round(gbs, 0)
    torch.cuda.empty_cache()

    # ---- load model ----
    t0 = time.perf_counter()
    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    log(f"load: {time.perf_counter() - t0:.1f} s")
    cfg = model.cfg
    dtype = model.embedding.dtype

    # ---- CUDA-graph LM step, batch 1 (plain) ----
    def make_lm_graph(batch, guidance=None):
        st = model.init_state(batch, dev, dtype)
        cond = torch.zeros(batch, 1, cfg.cond_channels, dtype=torch.long, device=dev)
        temp = torch.ones(batch, device=dev)
        topk = torch.full((batch,), 30, dtype=torch.long, device=dev)
        alpha = torch.ones(batch, device=dev)
        forced = torch.full((batch, cfg.num_codebooks), -1, dtype=torch.long, device=dev)
        out = torch.zeros(batch, 1, cfg.num_codebooks, dtype=torch.long, device=dev)

        def body():
            frame, new = model.step(cond, st, temp, topk, alpha, forced=forced, guidance=guidance)
            for k in ("enc_kv", "self_kv", "cross_kv", "prev", "step"):
                st[k].copy_(new[k])
            out.copy_(frame)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        return g, st, out

    g1, st1, out1 = make_lm_graph(1, guidance=None)
    ms1 = bench(lambda: g1.replay(), reps=50, warm=5)
    log(f"[lm graph] batch 1 plain: {ms1:.2f} ms")
    r["lm_graph_b1_ms"] = round(ms1, 2)
    del g1, st1, out1
    torch.cuda.empty_cache()

    guid = torch.tensor([-0.7, -0.7, 3.0], device=dev)
    g2, st2, out2 = make_lm_graph(2, guidance=guid)
    ms2 = bench(lambda: g2.replay(), reps=50, warm=5)
    log(f"[lm graph] batch 2 mirror: {ms2:.2f} ms")
    r["lm_graph_b2_ms"] = round(ms2, 2)
    del g2, st2, out2
    torch.cuda.empty_cache()

    # ---- CUDA-graph encoder (12-frame window) ----
    w = torch.randn(1, ENCODER_WINDOW * FRAME, 2, device=dev) * 0.1
    codes = torch.zeros(1, 1, 8, dtype=torch.long, device=dev)

    def ebody():
        codes.copy_(rvq_encode(enc.forward_features(w), quant, 8)[0, -2].reshape(1, 1, 8))

    for _ in range(3):
        ebody()
    torch.cuda.synchronize()
    ge = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ge):
        ebody()
    mse = bench(lambda: ge.replay(), reps=30, warm=5)
    log(f"[encoder graph] 12-frame window: {mse:.2f} ms")
    r["encoder_graph_12f_ms"] = round(mse, 2)

    # Eager encoder for reference.
    mse_eager = bench(lambda: rvq_encode(enc.forward_features(w), quant, 8), reps=10, warm=3)
    log(f"[encoder eager] 12-frame window: {mse_eager:.2f} ms")
    r["encoder_eager_12f_ms"] = round(mse_eager, 2)

    with open(ROOT / "results" / "results2.json", "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2, ensure_ascii=False)
    log("saved results2.json")


if __name__ == "__main__":
    main()
