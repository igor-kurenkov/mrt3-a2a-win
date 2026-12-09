"""Figure out the exact blockwise FP8 scaling config in torch 2.14."""
import torch


def main():
    dev = "cuda"
    m, k, n = 2, 3072, 8192
    print("torch", torch.__version__, "| cap", torch.cuda.get_device_capability())
    x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn(k, n, dtype=torch.bfloat16, device=dev) * 0.02

    # 1x128 blockwise
    xb = x.reshape(m, k // 128, 128)
    sa = (xb.abs().amax(-1) / 448.0).clamp_min(1e-6).float().contiguous()  # [m,24]
    xf = (xb / sa[..., None]).to(torch.float8_e4m3fn).reshape(m, k)
    wb = w.reshape(k // 128, 128, n)
    sb = (wb.abs().amax(1) / 448.0).clamp_min(1e-6).float().contiguous()   # [24,n]
    wf = (wb / sb[:, None, :]).to(torch.float8_e4m3fn).reshape(k, n)
    wfc = wf.t().contiguous().t()

    for name, s_a, s_b in [
        ("float32", sa, sb),
        ("e8m0", sa.to(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else None,
                sb.to(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else None),
    ]:
        if s_a is None:
            print(name, "not available")
            continue
        try:
            y = torch._scaled_mm(xf, wfc, s_a, s_b, out_dtype=torch.bfloat16)
            print(f"1x128 {name}: OK", tuple(y.shape))
        except Exception as e:
            print(f"1x128 {name}: ERR {type(e).__name__}: {e}")

    # 128x128 blockwise
    try:
        xf2 = x.reshape(1, m, k).contiguous()
        # quantize per 128x128 tile
        sa2 = (x.reshape(1, m, k).abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-6).float()  # dummy [1,m,1]?
        print("128x128 not attempted without proper tile quant")
    except Exception as e:
        print("128x128 prep ERR", e)


if __name__ == "__main__":
    main()
