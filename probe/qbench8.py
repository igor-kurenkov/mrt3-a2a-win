"""int4 weight-only across all MRT3 linear shapes, m=1/2."""
import time

import torch
import torch.nn as nn


def bench(fn, reps=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / reps


def main():
    dev = "cuda"
    from torchao.quantization.utils import groupwise_affine_quantize_tensor
    print("torch", torch.__version__)

    shapes = [
        (2, 3072, 8192, "FFN up"),
        (2, 8192, 3072, "FFN down"),
        (2, 3072, 3072, "attn proj"),
        (1, 3072, 8192, "FFN up m=1"),
        (2, 1024, 4096, "depth FFN"),
        (2, 1024, 12294, "depth logits"),
        (1, 1024, 12294, "logits m=1"),
    ]

    for m, k, n, label in shapes:
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.5
        base = nn.Linear(k, n, bias=False, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            base.weight.normal_(0, 0.02)
        ms_bf = bench(lambda: base(x))
        ref = base(x).float()
        for gs in (32, 64, 128):
            try:
                wq, sz = groupwise_affine_quantize_tensor(base.weight.data, 4, gs, torch.bfloat16)
                packed = torch.ops.aten._convert_weight_to_int4pack(wq, 8)
                y = torch.ops.aten._weight_int4pack_mm(x, packed, gs, sz)
                err = (y.float() - ref).norm() / ref.norm()
                ms = bench(lambda: torch.ops.aten._weight_int4pack_mm(x, packed, gs, sz))
                print(f"[{label:14s}] m={m} k={k} n={n} gs={gs}: {ms:7.3f} ms ({ms_bf / ms:4.2f}x) err {err:.4f}")
            except Exception as e:
                print(f"[{label:14s}] gs={gs} ERR {type(e).__name__}: {str(e)[:180]}")
        print()


if __name__ == "__main__":
    main()
