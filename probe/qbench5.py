"""Find which blockwise-1x128 layout/shape actually runs in torch 2.14 on Ada."""
import torch


def main():
    dev = "cuda"
    k, n = 3072, 8192
    w = torch.randn(k, n, dtype=torch.bfloat16, device=dev) * 0.02
    wb = w.reshape(k // 128, 128, n)
    sb = (wb.abs().amax(1) / 448.0).clamp_min(1e-6).float().contiguous()  # [24,n]
    wf = (wb / sb[:, None, :]).to(torch.float8_e4m3fn).reshape(k, n)
    wfc = wf.t().contiguous().t()

    for m in (2, 4, 8, 16, 32):
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.5
        xb = x.reshape(m, k // 128, 128)
        sa = (xb.abs().amax(-1) / 448.0).clamp_min(1e-6).float().contiguous()  # [m,24]
        xf = (xb / sa[..., None]).to(torch.float8_e4m3fn).reshape(m, k)

        variants = {
            "sa_contig,sb_contig": (sa, sb),
            "sa_contig,sb_col": (sa, sb.t().contiguous().t()),
            "sa_col,sb_contig": (sa.t().contiguous().t(), sb),
            "sa_col,sb_col": (sa.t().contiguous().t(), sb.t().contiguous().t()),
        }
        for name, (a_s, b_s) in variants.items():
            try:
                y = torch._scaled_mm(xf, wfc, a_s, b_s, out_dtype=torch.bfloat16)
                torch.cuda.synchronize()
                print(f"m={m:2d} {name}: OK {tuple(y.shape)}")
            except Exception as e:
                msg = str(e).splitlines()[0]
                print(f"m={m:2d} {name}: ERR {msg}")


if __name__ == "__main__":
    main()
