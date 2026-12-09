"""Test core-PyTorch weight-only int8/int4 kernels on Ada/Windows."""
import time

import torch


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
    print("torch", torch.__version__)

    shapes = [
        (2, 3072, 8192, "FFN up"),
        (2, 8192, 3072, "FFN down"),
        (2, 3072, 3072, "attn proj"),
        (1, 3072, 8192, "FFN up m=1"),
        (2, 1024, 4096, "depth FFN"),
    ]

    for m, k, n, label in shapes:
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(n, k, dtype=torch.bfloat16, device=dev) * 0.02  # [n,k] for weight-only
        ms_bf = bench(lambda: x @ w.t())
        ref = (x @ w.t()).float()

        # int8 weight-only, per-output-channel scales
        scale = (w.abs().amax(dim=1) / 127.0).clamp_min(1e-6)
        wq = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
        try:
            y = torch._weight_int8pack_mm(x, wq, scale)
            err = (y.float() - ref).norm() / ref.norm()
            ms = bench(lambda: torch._weight_int8pack_mm(x, wq, scale))
            print(f"[{label:14s}] m={m} k={k} n={n}: bf16 {ms_bf:7.3f} ms"
                  f" | int8 {ms:7.3f} ms ({ms_bf / ms:4.2f}x) relerr {err:.4f}")
        except Exception as e:
            print(f"[{label:14s}] int8 ERR {type(e).__name__}: {str(e)[:220]}")

    # int4: inspect expected packing by trying small cases
    print("\nint4 experiments")
    try:
        # torchao packs [n,k] int8? Try a [n,k] int32 tensor with nibbles.
        n, k = 8192, 3072
        wq = torch.randint(-8, 8, (n, k), dtype=torch.int8, device=dev)
        packed = torch._convert_weight_to_int4pack(wq)
        print("pack(int8) OK", packed.shape, packed.dtype)
        scales = torch.ones(n, device=dev, dtype=torch.bfloat16)
        x = torch.randn(2, k, dtype=torch.bfloat16, device=dev) * 0.5
        y = torch._weight_int4pack_mm(x, packed, 128, scales)
        print("int4 mm OK", y.shape)
    except Exception as e:
        print("int4 ERR", type(e).__name__, str(e)[:400])


if __name__ == "__main__":
    main()
