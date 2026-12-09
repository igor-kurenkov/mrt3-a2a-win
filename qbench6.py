"""torchao int4/int8 weight-only and bitsandbytes 4bit on m=1/2 GEMV."""
import inspect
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
    from torchao.quantization import quantize_, Int4WeightOnlyConfig, Int8WeightOnlyConfig
    print("Int4 cfg:", inspect.signature(Int4WeightOnlyConfig))
    print("Int8 cfg:", inspect.signature(Int8WeightOnlyConfig))

    k, n = 3072, 8192
    x2 = torch.randn(2, k, dtype=torch.bfloat16, device=dev) * 0.5
    x1 = x2[:1]
    ref2 = None

    base = nn.Linear(k, n, bias=False, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        base.weight.normal_(0, 0.02)
    ms_bf2 = bench(lambda: base(x2))
    ms_bf1 = bench(lambda: base(x1))
    ref2 = base(x2).float()
    print(f"bf16 nn.Linear m=2: {ms_bf2:.3f} ms | m=1: {ms_bf1:.3f} ms")

    # torchao int8
    try:
        lin8 = nn.Linear(k, n, bias=False, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            lin8.weight.copy_(base.weight)
        quantize_(lin8, Int8WeightOnlyConfig())
        y = lin8(x2)
        err = (y.float() - ref2).norm() / ref2.norm()
        ms = bench(lambda: lin8(x2))
        print(f"torchao int8 m=2: {ms:.3f} ms ({ms_bf2 / ms:.2f}x) err {err:.4f}")
    except Exception as e:
        print("torchao int8 ERR", type(e).__name__, str(e)[:300])

    # torchao int4
    for gs in (32, 64):
        try:
            lin4 = nn.Linear(k, n, bias=False, device=dev, dtype=torch.bfloat16)
            with torch.no_grad():
                lin4.weight.copy_(base.weight)
            quantize_(lin4, Int4WeightOnlyConfig(group_size=gs))
            y = lin4(x2)
            err = (y.float() - ref2).norm() / ref2.norm()
            ms = bench(lambda: lin4(x2))
            print(f"torchao int4 gs={gs} m=2: {ms:.3f} ms ({ms_bf2 / ms:.2f}x) err {err:.4f}")
        except Exception as e:
            print(f"torchao int4 gs={gs} ERR {type(e).__name__}: {str(e)[:300]}")

    # bitsandbytes 4bit
    try:
        import bitsandbytes as bnb
        b4 = bnb.nn.Linear4bit(k, n, bias=False, quant_type="nf4", compute_dtype=torch.bfloat16)
        b4 = b4.to(dev)
        with torch.no_grad():
            b4.weight.copy_(base.weight)
        y = b4(x2)
        err = (y.float() - ref2).norm() / ref2.norm()
        ms = bench(lambda: b4(x2))
        print(f"bnb nf4 m=2: {ms:.3f} ms ({ms_bf2 / ms:.2f}x) err {err:.4f}")
    except Exception as e:
        print("bnb nf4 ERR", type(e).__name__, str(e)[:300])


if __name__ == "__main__":
    main()
