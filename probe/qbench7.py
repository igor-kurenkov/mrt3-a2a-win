"""Core int4 weight-only op (_weight_int4pack_mm) and bnb nf4 on m=1/2."""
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
    print("torch", torch.__version__)
    from torchao.quantization.utils import groupwise_affine_quantize_tensor

    k, n = 3072, 8192
    x = torch.randn(2, k, dtype=torch.bfloat16, device=dev) * 0.5
    base = nn.Linear(k, n, bias=False, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        base.weight.normal_(0, 0.02)
    ms_bf = bench(lambda: base(x))
    ref = base(x).float()
    print(f"bf16 m=2: {ms_bf:.3f} ms")

    for gs in (32, 64, 128):
        for tiles in (8,):
            try:
                wq, sz = groupwise_affine_quantize_tensor(base.weight.data, 4, gs, torch.bfloat16)
                packed = torch.ops.aten._convert_weight_to_int4pack(wq, tiles)
                y = torch.ops.aten._weight_int4pack_mm(x, packed, gs, sz)
                err = (y.float() - ref).norm() / ref.norm()
                ms = bench(lambda: torch.ops.aten._weight_int4pack_mm(x, packed, gs, sz))
                print(f"int4 gs={gs} tiles={tiles}: {ms:.3f} ms ({ms_bf / ms:.2f}x) err {err:.4f}")
            except Exception as e:
                print(f"int4 gs={gs} tiles={tiles} ERR {type(e).__name__}: {str(e)[:250]}")

    # bitsandbytes nf4
    try:
        import bitsandbytes as bnb
        b4 = bnb.nn.Linear4bit(k, n, bias=False, quant_type="nf4", compute_dtype=torch.bfloat16)
        b4.weight = bnb.nn.Params4bit(base.weight.data, requires_grad=False, quant_type="nf4")
        b4 = b4.to(dev)
        y = b4(x)
        err = (y.float() - ref).norm() / ref.norm()
        ms = bench(lambda: b4(x))
        print(f"bnb nf4: {ms:.3f} ms ({ms_bf / ms:.2f}x) err {err:.4f}")
    except Exception as e:
        print("bnb nf4 ERR", type(e).__name__, str(e)[:350])


if __name__ == "__main__":
    main()
