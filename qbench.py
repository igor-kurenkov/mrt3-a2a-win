"""What quantized GEMM kernels actually work on this Windows/Ada box?

Checks int8 (_int_mm) and FP8 (_scaled_mm) for the exact skinny-GEMV shapes
that dominate the MRT3 LM step, and compares effective bandwidth with bf16.
"""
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
    print("torch", torch.__version__, "| gpu", torch.cuda.get_device_name(0))
    m, k, n = 2, 3072, 8192

    # bf16 reference
    xb = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
    wb = torch.randn(k, n, dtype=torch.bfloat16, device=dev)
    ms_bf16 = bench(lambda: xb @ wb)
    gbs_bf16 = (k * n * 2) / (ms_bf16 * 1e-3) / 1e9
    print(f"bf16 m={m} k={k} n={n}: {ms_bf16:.3f} ms -> {gbs_bf16:.0f} GB/s (weight bytes)")

    # int8
    xi = torch.randint(-127, 127, (m, k), dtype=torch.int8, device=dev)
    wi = torch.randint(-127, 127, (k, n), dtype=torch.int8, device=dev)
    print("int8 available:", hasattr(torch, "_int_mm"))
    if hasattr(torch, "_int_mm"):
        variants = {
            "w[k,n]": wi,
            "w.t().contiguous().t()": wi.t().contiguous().t(),
            "w.t().contiguous() as B?": wi.t().contiguous(),
        }
        for name, w in variants.items():
            try:
                y = torch._int_mm(xi, w)
                torch.cuda.synchronize()
                print(f"  _int_mm {name}: OK shape {tuple(y.shape)} dtype {y.dtype}")
                ms = bench(lambda: torch._int_mm(xi, w))
                gbs = (k * n * 1) / (ms * 1e-3) / 1e9
                print(f"    {ms:.3f} ms -> {gbs:.0f} GB/s (int8 weight bytes)")
            except Exception as e:
                print(f"  _int_mm {name}: ERR {type(e).__name__}: {str(e)[:160]}")

    # fp8
    print("fp8 _scaled_mm available:", hasattr(torch, "_scaled_mm"))
    if hasattr(torch, "_scaled_mm"):
        try:
            af = torch.randn(m, k, dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
            wf = torch.randn(k, n, dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
            sa = torch.tensor(1.0, device=dev)
            sb = torch.tensor(1.0, device=dev)
            # Try a few layouts/signatures.
            try:
                y = torch._scaled_mm(af, wf, sa, sb, out_dtype=torch.bfloat16)
                print("  _scaled_mm A[m,k] B[k,n]: OK", tuple(y.shape), y.dtype)
                ms = bench(lambda: torch._scaled_mm(af, wf, sa, sb, out_dtype=torch.bfloat16))
                gbs = (k * n * 1) / (ms * 1e-3) / 1e9
                print(f"    {ms:.3f} ms -> {gbs:.0f} GB/s (fp8 weight bytes)")
            except Exception as e:
                print(f"  _scaled_mm A[m,k] B[k,n]: ERR {type(e).__name__}: {str(e)[:200]}")
            try:
                wft = wf.t().contiguous().t()
                y = torch._scaled_mm(af, wft, sa, sb, out_dtype=torch.bfloat16)
                print("  _scaled_mm B column-major: OK", tuple(y.shape))
            except Exception as e:
                print(f"  _scaled_mm B column-major: ERR {type(e).__name__}: {str(e)[:200]}")
        except Exception as e:
            print("  fp8 setup ERR", e)

    # fp8 matmul via torch.matmul (may fall back / be slow, but tells support)
    try:
        y = torch.matmul(
            torch.randn(m, k, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn).to(torch.bfloat16),
            torch.randn(k, n, device=dev, dtype=torch.bfloat16))
        print("bf16 matmul sanity OK", tuple(y.shape))
    except Exception as e:
        print("bf16 matmul sanity ERR", e)


if __name__ == "__main__":
    main()
