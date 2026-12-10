"""Codec graphs without FFT capture.

Hypothesis: torch.fft inside a CUDA graph produces garbage on this stack.
Keep STFT/iSTFT eager, capture only the conv stacks, verify the encoder
features against eager, and time the split.
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def log(*args):
    print(*args, flush=True)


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
    sys.path.insert(0, str(ROOT / "code"))
    import mrt3_torch.spectrostream_encoder as se
    from mrt3_torch.engine import ENCODER_WINDOW, FRAME, load_models, rvq_encode
    from mrt3_torch.spectrostream import CHANNEL_SPLITS, RATIOS, elu

    dev = "cuda"
    torch.cuda.init()
    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    log(f"loaded | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    win = torch.from_numpy(se._hann_window(se.FRAME_LENGTH)).to(dev, torch.float32)
    fl, fs = se.FRAME_LENGTH, se.FRAME_STEP

    def stft_fixed(w):
        b, S, C = w.shape
        wp = F.pad(w, (0, 0, 0, fl - 1))
        nf = (wp.shape[1] - fl) // fs + 1
        idx = (torch.arange(fl, device=w.device)[None, :]
               + torch.arange(nf, device=w.device)[:, None] * fs)
        frames = wp[:, idx, :] * win[None, None, :, None]
        spec = torch.fft.rfft(frames.float(), n=se.FFT_LENGTH, dim=2)
        sfr = torch.view_as_real(spec).reshape(b, nf, se.FFT_LENGTH // 2 + 1, C * 2)
        return sfr[:, :, :-1, :].permute(0, 3, 1, 2).contiguous()

    def enc_from_spec(x):
        groups = torch.chunk(x, CHANNEL_SPLITS, dim=1)
        x = torch.cat([enc._group_stack(g) for g in groups], dim=1)
        s = RATIOS[6]
        kt = (max(3, 2 * s[0]), max(3, 2 * s[1]))
        x = enc._block(x, "encoder_6", s, kt)
        x = enc._bottleneck(x, "bottleneck")
        b, c, t, fbin = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(b, t, fbin * c)
        h = flat.permute(0, 2, 1).unsqueeze(-1)
        main = enc._conv1x1(h, "output_convs/conv1x1_last")
        sc = enc._conv1x1(elu(h), "output_convs/shortcut_layer/conv1x1_b1")
        sc = enc._conv1x1(elu(sc), "output_convs/shortcut_layer/conv1x1_b2")
        return (main + sc).squeeze(-1).permute(0, 2, 1)

    # Fixed 12-frame input.
    win_buf = torch.zeros(1, ENCODER_WINDOW * FRAME, 2, device=dev)
    win_buf.normal_(0, 0.1)
    spec_buf = stft_fixed(win_buf)
    feat_e = enc_from_spec(spec_buf)
    codes_e = rvq_encode(feat_e, quant, 8)
    torch.cuda.synchronize()
    log(f"spec {tuple(spec_buf.shape)} feat {tuple(feat_e.shape)}"
        f" | feat absmax {feat_e.abs().max().item():.3f}")

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            rvq_encode(enc_from_spec(spec_buf), quant, 8)
    torch.cuda.current_stream().wait_stream(s)

    g_enc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_enc):
        feat_g = enc_from_spec(spec_buf)
        codes_g = rvq_encode(feat_g, quant, 8)
    torch.cuda.synchronize()
    diff = (feat_g - feat_e).abs()
    log(f"conv graph: maxdiff {diff.max().item():.2e}"
        f" | rel {diff.norm().item() / feat_e.norm().item():.2e}"
        f" | codes mismatch {int((codes_g != codes_e).sum())}/{codes_g.numel()}")
    log(f"graph feat absmax {feat_g.abs().max().item():.3f}")

    ms_stft = bench(lambda: stft_fixed(win_buf), reps=30)
    ms_conv_e = bench(lambda: enc_from_spec(spec_buf), reps=30)
    ms_conv_g = bench(lambda: g_enc.replay(), reps=100)
    log(f"stft eager {ms_stft:.2f} ms | convs eager {ms_conv_e:.2f} | convs graph {ms_conv_g:.2f}"
        f" | encoder total {ms_stft + ms_conv_g:.2f} ms")

    # ---- decoder: conv stack graph, iSTFT eager ----
    emb_buf = torch.zeros(1, 1, 256, device=dev, dtype=quant.dtype)
    st = {}
    for _ in range(3):
        dec.decode_streaming(emb_buf, st)
    torch.cuda.synchronize()

    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            dec._s_decode_emb(emb_buf, st)
    torch.cuda.current_stream().wait_stream(s)

    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        x_g = dec._s_decode_emb(emb_buf, st)
    torch.cuda.synchronize()
    log(f"decoder conv graph: {tuple(x_g.shape)} | absmax {x_g.abs().max().item():.3f}")

    ms_dconv_e = bench(lambda: dec._s_decode_emb(emb_buf, st), reps=30)
    ms_dconv_g = bench(lambda: g_dec.replay(), reps=100)
    ms_istft = bench(lambda: dec._s_istft(x_g, st), reps=30)
    log(f"decoder convs eager {ms_dconv_e:.2f} | graph {ms_dconv_g:.2f} | istft eager {ms_istft:.2f}"
        f" | decoder total {ms_dconv_g + ms_istft:.2f} ms")
    log(f"Vram {torch.cuda.memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
