"""FP8 vs BF16 on MRT3 shapes: TensorWise and BlockWise 1x128."""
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


def block_q(x, block=128):
    """Quantize [m,k] to fp8 with 1x128 block scales; returns xf, scales [m,k/block]."""
    m, k = x.shape
    xb = x.reshape(m, k // block, block)
    s = (xb.abs().amax(-1) / 448.0).clamp_min(1e-6).float()  # [m, k/block]
    xf = (xb / s[..., None]).to(torch.float8_e4m3fn).reshape(m, k)
    return xf, s.contiguous()


def block_q_w(w, block=128):
    """Quantize [k,n] to fp8 with 1x128 block scales along k; returns wf_col, scales [k/block,n]."""
    k, n = w.shape
    wb = w.reshape(k // block, block, n)
    s = (wb.abs().amax(1) / 448.0).clamp_min(1e-6).float()  # [k/block, n]
    wf = (wb / s[:, None, :]).to(torch.float8_e4m3fn).reshape(k, n)
    return wf.t().contiguous().t(), s.contiguous()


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
        w = torch.randn(k, n, dtype=torch.bfloat16, device=dev) * 0.02
        ms_bf = bench(lambda: x @ w)
        ref = (x @ w).float()

        # TensorWise, float32 scales.
        sx = (x.abs().amax() / 448.0).clamp_min(1e-6).float()
        sw = (w.abs().amax() / 448.0).clamp_min(1e-6).float()
        xf = (x / sx).to(torch.float8_e4m3fn)
        wf = (w / sw).to(torch.float8_e4m3fn)
        wf_col = wf.t().contiguous().t()
        try:
            y = torch._scaled_mm(xf, wf_col, sx, sw, out_dtype=torch.bfloat16)
            err = (y.float() - ref).norm() / ref.norm()
            ms = bench(lambda: torch._scaled_mm(xf, wf_col, sx, sw, out_dtype=torch.bfloat16))
            print(f"[{label:14s}] m={m} k={k} n={n}: bf16 {ms_bf:7.3f} ms"
                  f" | fp8-tensor {ms:7.3f} ms ({ms_bf / ms:4.2f}x) relerr {err:.4f}")
        except Exception as e:
            print(f"[{label:14s}] tensorwise ERR {str(e)[:160]}")

        # BlockWise 1x128.
        try:
            xfb, sab = block_q(x)
            wfb_col, swb = block_q_w(w)
            yb = torch._scaled_mm(xfb, wfb_col, sab, swb, out_dtype=torch.bfloat16)
            errb = (yb.float() - ref).norm() / ref.norm()
            msb = bench(lambda: torch._scaled_mm(xfb, wfb_col, sab, swb, out_dtype=torch.bfloat16))
            print(f"    fp8-block1x128: {msb:7.3f} ms ({ms_bf / msb:4.2f}x) relerr {errb:.4f}")
        except Exception as e:
            print(f"    block1x128 ERR {str(e)[:180]}")


if __name__ == "__main__":
    main()
