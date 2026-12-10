"""Is torch.fft capture-safe here? Full encoder graph vs split decoder graph."""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import torch
import torch.nn.functional as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def log(*args):
    print(*args, flush=True)


def main():
    sys.path.insert(0, str(ROOT / "code"))
    import mrt3_torch.spectrostream_encoder as se
    from mrt3_torch.engine import ENCODER_WINDOW, FRAME, codes_to_embeddings, load_models, rvq_encode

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

    se.stft_forward = stft_fixed

    win_buf = torch.zeros(1, ENCODER_WINDOW * FRAME, 2, device=dev)
    win_buf.normal_(0, 0.1)
    feat_e = enc.forward_features(win_buf)
    codes_e = rvq_encode(feat_e, quant, 8)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            rvq_encode(enc.forward_features(win_buf), quant, 8)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        feat_g = enc.forward_features(win_buf)
        codes_g = rvq_encode(feat_g, quant, 8)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    d = (feat_g - feat_e).abs()
    log(f"[encoder full graph] maxdiff {d.max().item():.2e}"
        f" | rel {d.norm().item() / feat_e.norm().item():.2e}"
        f" | codes mismatch {int((codes_g != codes_e).sum())}/{codes_g.numel()}")

    # ---- decoder split: convs in graph, iSTFT eager ----
    raw = ((codes_e[0, -2] - model.cfg.num_reserved_tokens)
           % model.cfg.codebook_size).reshape(1, 1, -1)
    emb = codes_to_embeddings(raw, quant)
    dummy = torch.zeros(1, 1, 256, device=dev, dtype=quant.dtype)

    st_e = {}
    for _ in range(5):
        dec.decode_streaming(dummy, st_e)
    for k, v in st_e.items():
        if torch.is_tensor(v):
            v.zero_()
    st_e["_warm"] = 0
    x_e = dec._s_decode_emb(emb, st_e)
    audio_e = dec._s_istft(x_e, st_e)
    torch.cuda.synchronize()

    st_g = {}
    for _ in range(5):
        dec.decode_streaming(dummy, st_g)
    torch.cuda.synchronize()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            dec._s_decode_emb(dummy, st_g)
    torch.cuda.current_stream().wait_stream(s)

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        x_g = dec._s_decode_emb(emb, st_g)
    torch.cuda.synchronize()
    for k, v in st_g.items():
        if torch.is_tensor(v):
            v.zero_()
    st_g["_warm"] = 0
    g2.replay()
    torch.cuda.synchronize()
    audio_g = dec._s_istft(x_g, st_g)

    dx = (x_g - x_e).abs()
    da = (audio_g.float() - audio_e.float()).abs()
    log(f"[decoder split] conv maxdiff {dx.max().item():.2e}"
        f" | conv rel {dx.norm().item() / x_e.norm().item():.2e}")
    log(f"[decoder split] audio maxdiff {da.max().item():.2e}"
        f" | audio rel {da.norm().item() / audio_e.float().norm().item():.2e}"
        f" | rms eager {audio_e.float().pow(2).mean().sqrt().item():.4f}"
        f" graph {audio_g.float().pow(2).mean().sqrt().item():.4f}")


if __name__ == "__main__":
    main()
