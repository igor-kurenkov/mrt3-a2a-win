"""Verify codec graphs AFTER a replay, and check decoder state alignment.

Capture does not execute the body in a way that fills outputs; the first
replay does. Compare features/codes and decoded audio after explicit replays.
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


def main():
    sys.path.insert(0, str(ROOT / "code"))
    import mrt3_torch.spectrostream_encoder as se
    from mrt3_torch.engine import ENCODER_WINDOW, FRAME, codes_to_embeddings, load_models, rvq_encode
    from mrt3_torch.spectrostream import CHANNEL_SPLITS, RATIOS, elu

    dev = "cuda"
    torch.cuda.init()
    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()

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

    # Real 12-frame window.
    win_buf = torch.zeros(1, ENCODER_WINDOW * FRAME, 2, device=dev)
    win_buf.normal_(0, 0.1)
    spec_buf = stft_fixed(win_buf)
    feat_e = enc_from_spec(spec_buf)
    codes_e = rvq_encode(feat_e, quant, 8)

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
    log(f"before replay: absmax {feat_g.abs().max().item():.3f}")

    g_enc.replay()
    torch.cuda.synchronize()
    diff = (feat_g - feat_e).abs()
    log(f"after replay: absmax {feat_g.abs().max().item():.3f}"
        f" | maxdiff {diff.max().item():.2e}"
        f" | rel {diff.norm().item() / feat_e.norm().item():.2e}"
        f" | codes mismatch {int((codes_g != codes_e).sum())}/{codes_g.numel()}")

    # ---- decoder: compare replayed graph to eager from equivalent zero state ----
    raw = ((codes_e[0, -2] - model.cfg.num_reserved_tokens)
           % model.cfg.codebook_size).reshape(1, 1, -1)
    emb = codes_to_embeddings(raw, quant)
    log(f"emb {tuple(emb.shape)} dtype {emb.dtype}")

    st_e = {}
    dummy = torch.zeros(1, 1, 256, device=dev, dtype=quant.dtype)
    for _ in range(3):
        dec.decode_streaming(dummy, st_e)
    audio_e = dec.decode_streaming(emb, st_e)
    torch.cuda.synchronize()
    log(f"eager audio {tuple(audio_e.shape)} | rms {audio_e.float().pow(2).mean().sqrt().item():.4f}"
        f" | absmax {audio_e.abs().max().item():.3f}")

    st_g = {}
    for _ in range(3):
        dec.decode_streaming(dummy, st_g)
    torch.cuda.synchronize()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            dec.decode_streaming(dummy, st_g)
    torch.cuda.current_stream().wait_stream(s)

    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        audio_g = dec.decode_streaming(emb, st_g)
    torch.cuda.synchronize()
    for k, v in st_g.items():
        if torch.is_tensor(v):
            v.zero_()
    st_g["_warm"] = 0
    g_dec.replay()
    torch.cuda.synchronize()
    d = (audio_g.float() - audio_e.float()).abs()
    log(f"graph audio {tuple(audio_g.shape)} | rms {audio_g.float().pow(2).mean().sqrt().item():.4f}"
        f" | absmax {audio_g.abs().max().item():.3f}"
        f" | maxdiff {d.max().item():.2e} | rel {d.norm().item() / audio_e.float().norm().item():.2e}")

    # Timings.
    def bench(fn, reps=50, warm=10):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / reps

    log(f"enc stft {bench(lambda: stft_fixed(win_buf), 30):.2f} ms"
        f" | conv graph {bench(lambda: g_enc.replay(), 100):.2f} ms"
        f" | dec conv graph {bench(lambda: g_dec.replay(), 100):.2f} ms")


if __name__ == "__main__":
    main()
