"""int4 LM + graphed encoder + eager decoder, verified against the normal path.

Both paths get the same 12-frame zero-padded window at the first frame and
the same fresh decoder state, so if the encoder graph is exact the generated
codes, tokens and audio must match the normal int4 path sample for sample.
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
STYLE = [646, 985, 132, 124] + [-1] * 8
ROLE = 3
PREFILL = 11


def log(*args):
    print(*args, flush=True)


def stats(v):
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "mean": round(float(a.mean()), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2)}


def main():
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "code"))
    import mrt3_torch.spectrostream_encoder as se
    from mrt3_torch.engine import (A2AEngine, ENCODER_WINDOW, FRAME, OUTPUT_GAIN,
                                   codes_to_embeddings, load_models, rvq_encode)
    from mrt3_torch.mrt3 import Attention, Dense
    from torchao.quantization.utils import groupwise_affine_quantize_tensor

    aten = torch.ops.aten
    dev = "cuda"
    dtype = torch.bfloat16
    torch.cuda.init()

    wav, sr = sf.read(str(ROOT / "audio" / "input.wav"), dtype="float32")
    assert sr == 48000

    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=dtype)
    torch.cuda.synchronize()

    # ---- int4 big transformer ----
    GS = 32
    def pack(w_io):
        wq, sz = groupwise_affine_quantize_tensor(w_io.t().contiguous(), 4, GS, dtype)
        return aten._convert_weight_to_int4pack(wq, 8), sz

    def quant_dense(m):
        m._w4, m._s4 = pack(m.kernel.data)

    def quant_attn(a):
        d = a.q.shape[0]
        for name in ("q", "k", "v"):
            packed, sz = pack(getattr(a, name).reshape(d, -1))
            setattr(a, f"_{name}4", packed)
            setattr(a, f"_{name}s4", sz)
        packed, sz = pack(a.o.reshape(d, -1).t())
        a._o4, a._os4 = packed, sz

    for blk in list(model.encoder_layers) + list(model.temporal_layers):
        quant_dense(blk.ffn.ffn_layer1)
        quant_dense(blk.ffn.ffn_layer2)
        quant_attn(blk.self_attention)
        if blk.cross_attention is not None:
            quant_attn(blk.cross_attention)

    orig_dense = Dense.forward
    def dense_fwd(self, x):
        w4 = getattr(self, "_w4", None)
        if w4 is None:
            return orig_dense(self, x)
        y = aten._weight_int4pack_mm(x.reshape(-1, x.shape[-1]).contiguous(), w4, GS, self._s4)
        y = y.reshape(*x.shape[:-1], self.kernel.shape[1]).to(x.dtype)
        return y + self.bias if self.bias is not None else y

    orig_proj = Attention.proj
    def proj_fwd(self, h, w):
        for name in ("q", "k", "v"):
            if w is getattr(self, name, None):
                p4 = getattr(self, f"_{name}4", None)
                if p4 is None:
                    return orig_proj(self, h, w)
                b, t, d = h.shape
                y = aten._weight_int4pack_mm(h.reshape(b * t, d).contiguous(), p4, GS,
                                             getattr(self, f"_{name}s4"))
                return y.reshape(b, t, self.heads, self.head_dim)
        return orig_proj(self, h, w)

    orig_out = Attention.out
    def out_fwd(self, ctx):
        o4 = getattr(self, "_o4", None)
        if o4 is None:
            return orig_out(self, ctx)
        b, t = ctx.shape[:2]
        d = self.o.shape[0]
        y = aten._weight_int4pack_mm(ctx.reshape(b * t, -1).contiguous(), o4, GS, self._os4)
        return y.reshape(b, t, d)

    Dense.forward = dense_fwd
    Attention.proj = proj_fwd
    Attention.out = out_fwd

    eng = A2AEngine(model, enc, dec, quant, use_graph=True)
    eng.set_controls(style=STYLE, role=ROLE, top_k=1, seed=0)
    eng.capture()
    torch.cuda.synchronize()
    log(f"int4 LM graph captured | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ---- encoder graph ----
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
    win_buf[0, -3 * FRAME:] = torch.from_numpy(wav[: 3 * FRAME]).to(dev)
    feat_e = enc.forward_features(win_buf)
    codes_e = rvq_encode(feat_e, quant, 8)
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            rvq_encode(enc.forward_features(win_buf), quant, 8)
    torch.cuda.current_stream().wait_stream(s)

    g_enc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_enc):
        feat_g = enc.forward_features(win_buf)
        codes_g = rvq_encode(feat_g, quant, 8)
    torch.cuda.synchronize()
    g_enc.replay()
    torch.cuda.synchronize()
    d = (feat_g - feat_e).abs()
    enc_mismatch = int((codes_g != codes_e).sum())
    log(f"encoder graph verified: maxdiff {d.max().item():.2e}"
        f" | codes mismatch {enc_mismatch}/{codes_g.numel()}")

    # ---- normal path (eager encoder, int4 LM, eager decoder) ----
    eng._refresh()

    def setup(prefill):
        torch.manual_seed(0)
        for v in eng.state.values():
            v.zero_()
        eng.frames_generated = 0
        eng.frames_in = prefill
        eng.window = torch.zeros(prefill * FRAME, 2, device=dev)
        eng.out_fifo = np.zeros((0, 2), np.float32)
        eng.dec_state = {}

    def run(fn, frames, tag, prefill=0, reset_roll=False):
        nonlocal roll
        setup(prefill)
        if reset_roll:
            roll = np.zeros((prefill * FRAME, 2), np.float32)
        lat, chunks, toks = [], [], []
        for i in range(frames):
            fr = wav[(i * FRAME) % (wav.shape[0] - FRAME):][:FRAME]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(fr)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
            chunks.append(out)
            toks.append(eng.s_frame[0].cpu().numpy().copy())
        out = np.concatenate(chunks)
        sf.write(str(ROOT / "out" / f"out_{tag}.wav"), out, 48000)
        log(f"[{tag}] {stats(lat[16:])} | rms {np.sqrt(np.mean(out.astype(np.float64) ** 2)):.5f}")
        return lat, out, np.stack(toks)

    lat_n, out_n, tok_n = run(eng.process, 60, "int4_enc_norm", prefill=PREFILL)

    # ---- fast path: encoder graph + eager decoder ----
    roll = np.zeros((0, 2), np.float32)

    def process_enc_graph(frame):
        nonlocal roll
        roll = np.concatenate([roll, frame])[-ENCODER_WINDOW * FRAME:]
        win_buf.zero_()
        win_buf[0, -roll.shape[0]:] = torch.from_numpy(roll).to(dev)
        g_enc.replay()
        eng.s_cond.copy_(eng.s_base)
        eng.s_cond[:, 0, eng.audio_slice] = codes_g[0, -2] + eng.audio_offset
        eng.s_forced.fill_(-1)
        eng.graph.replay()
        raw = (eng.s_frame[:1] - model.cfg.num_reserved_tokens) % model.cfg.codebook_size
        audio = eng.dec.decode_streaming(codes_to_embeddings(raw, eng.quant), eng.dec_state)
        out = (audio[0].float() * OUTPUT_GAIN).cpu().numpy()
        eng.out_fifo = np.concatenate([eng.out_fifo, out])
        if eng.out_fifo.shape[0] >= FRAME:
            y, eng.out_fifo = eng.out_fifo[:FRAME], eng.out_fifo[FRAME:]
            return y
        return np.zeros((FRAME, 2), np.float32)

    lat_f, out_f, tok_f = run(process_enc_graph, 80, "int4_enc_graph", prefill=PREFILL, reset_roll=True)

    n = min(len(out_n), len(out_f))
    diff = np.abs(out_n[:n] - out_f[:n])
    m = min(len(tok_n), len(tok_f))
    eq = (tok_n[:m] == tok_f[:m])
    frame_eq = eq.all(axis=1)
    first_bad = int(np.argmin(frame_eq)) if not frame_eq.all() else -1
    log(f"tokens: {m} frames | all-12 equal {frame_eq.mean() * 100:.1f}% | first mismatch {first_bad}"
        f" | per-token {eq.mean() * 100:.2f}%")
    log(f"audio match: maxdiff {diff.max():.6f} | rel {np.linalg.norm(diff) / max(1e-9, np.linalg.norm(out_n[:n])):.2e}")

    res = {
        "normal": stats(lat_n[16:]),
        "encoder_graph": stats(lat_f[16:]),
        "audio_maxdiff": round(float(diff.max()), 6),
        "token_frames_equal_pct": round(float(frame_eq.mean() * 100), 1),
        "first_token_mismatch_frame": first_bad,
        "encoder_code_mismatch": enc_mismatch,
        "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "vram_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
    }
    log(json.dumps(res, indent=2))
    with open(ROOT / "results" / "results_int4_enc.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
