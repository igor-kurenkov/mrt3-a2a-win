"""Decoder dtype: fp32 (shipped) vs bf16, eager. Timing and output comparison."""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def log(*args):
    print(*args, flush=True)


def bench(fn, reps=30, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / reps


def main():
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "code"))
    from mrt3_torch.engine import FRAME, codes_to_embeddings, load_models, rvq_encode

    dev = "cuda"
    torch.cuda.init()
    wav, sr = sf.read(str(ROOT / "audio" / "input.wav"), dtype="float32")
    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    log(f"loaded | dec {next(dec.parameters()).dtype} | quant {quant.dtype}")

    # A batch of 20 real code frames from the encoder.
    win = torch.from_numpy(wav[: 12 * FRAME]).to(dev)
    codes = rvq_encode(enc.forward_features(win[None]), quant, 8)[0]  # [T,8]
    codes = codes[-20:]
    log(f"codes {tuple(codes.shape)}")

    def run_dec(d, q, dtype, n=20):
        n = min(n, codes.shape[0])
        st = {}
        dummy = torch.zeros(1, 1, 256, device=dev, dtype=dtype)
        for _ in range(5):
            d.decode_streaming(dummy, st)
        outs = []
        lat = []
        for i in range(n):
            raw = codes[i].reshape(1, 1, -1)
            emb = codes_to_embeddings(raw, q).to(dtype)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            a = d.decode_streaming(emb, st)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
            outs.append(a.float().cpu())
        return torch.cat(outs, dim=1), lat

    audio32, lat32 = run_dec(dec, quant, torch.float32)
    log(f"fp32: {np.mean(lat32[4:]):.2f} ms/frame (steady)")

    dec16 = dec.to(dtype=torch.bfloat16)
    quant16 = quant.to(dtype=torch.bfloat16)
    torch.cuda.synchronize()
    audio16, lat16 = run_dec(dec16, quant16, torch.bfloat16)
    log(f"bf16: {np.mean(lat16[4:]):.2f} ms/frame (steady)")

    a32 = audio32.float()
    a16 = audio16.float()
    d = (a16 - a32).abs()
    log(f"audio rms fp32 {a32.pow(2).mean().sqrt().item():.5f}"
        f" | bf16 {a16.pow(2).mean().sqrt().item():.5f}"
        f" | maxdiff {d.max().item():.4f}"
        f" | rel {d.norm().item() / a32.norm().item():.4f}")
    log(f"vram {torch.cuda.memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
