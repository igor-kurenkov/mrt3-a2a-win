"""Full int4 pipeline: graphed encoder + int4 LM graph + graphed decoder.

Measures real end-to-end per-frame latency with all three stages captured,
and saves the generated audio for listening.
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

    t0 = time.perf_counter()
    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=dtype)
    torch.cuda.synchronize()
    log(f"load: {time.perf_counter() - t0:.1f} s | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ---- int4 big transformer (fixed o-projection orientation) ----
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
        packed, sz = pack(a.o.reshape(d, -1).t())  # o is [out, in]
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
    torch.cuda.synchronize()
    log(f"quantized | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    eng = A2AEngine(model, enc, dec, quant, use_graph=True)
    eng.set_controls(style=STYLE, role=ROLE, top_k=1, seed=0)
    eng.capture()
    log(f"LM graph captured | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ---- patch STFT window: cache on GPU instead of CPU->GPU every call ----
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

    # ---- encoder graph ----
    win_buf = torch.zeros(1, ENCODER_WINDOW * FRAME, 2, device=dev)
    win_buf[0, -5 * FRAME:] = torch.from_numpy(
        np.concatenate([wav[i * FRAME:(i + 1) * FRAME] for i in range(5)])).to(dev)
    feat_eager = enc.forward_features(win_buf)
    codes_eager = rvq_encode(feat_eager, quant, 8)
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
    feat_diff = (feat_g - feat_eager).abs()
    code_diff = int((codes_g != codes_eager).sum())
    log(f"encoder graph: feat maxdiff {feat_diff.max().item():.2e}"
        f" | rel {feat_diff.norm().item() / feat_eager.norm().item():.2e}"
        f" | code mismatch {code_diff}/{codes_g.numel()}")

    # ---- run order: eager-codec A/B first, then capture the decoder ----
    eng._refresh()
    roll = np.zeros((0, 2), np.float32)

    def run(fn, frames, tag, reset_roll=False):
        nonlocal roll
        for v in eng.state.values():
            v.zero_()
        eng.frames_generated = 0
        eng.frames_in = 0
        eng.window = torch.zeros(0, 2, device=dev)
        eng.out_fifo = np.zeros((0, 2), np.float32)
        if reset_roll:
            roll = np.zeros((0, 2), np.float32)
        lat, chunks = [], []
        for i in range(frames):
            fr = wav[(i * FRAME) % (wav.shape[0] - FRAME):][:FRAME]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(fr)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
            chunks.append(out)
        out = np.concatenate(chunks)
        sf.write(str(ROOT / "out" / f"out_{tag}.wav"), out, 48000)
        log(f"[{tag}] {stats(lat[16:])} | rms {np.sqrt(np.mean(out.astype(np.float64) ** 2)):.4f}")
        return lat, out

    lat_ref, out_ref = run(eng.process, 60, "int4_norm")

    # ---- decoder graph (reads eng.s_frame directly) ----
    eng.reset()
    dummy = torch.zeros(1, 1, 256, device=dev, dtype=quant.dtype)
    for _ in range(3):
        dec.decode_streaming(dummy, eng.dec_state)
    torch.cuda.synchronize()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            dec.decode_streaming(dummy, eng.dec_state)
    torch.cuda.current_stream().wait_stream(s)

    def dec_body():
        raw = (eng.s_frame[:1] - model.cfg.num_reserved_tokens) % model.cfg.codebook_size
        emb = codes_to_embeddings(raw, quant)
        return dec.decode_streaming(emb, eng.dec_state)

    torch.cuda.synchronize()
    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        audio_g = dec_body()
    torch.cuda.synchronize()
    log(f"decoder graph: out {tuple(audio_g.shape)} | warm={eng.dec_state.get('_warm')}")

    # Back to the zero state the eager path starts from.
    for k, v in eng.dec_state.items():
        if torch.is_tensor(v):
            v.zero_()
    eng.dec_state["_warm"] = 0

    def process_fast(frame):
        nonlocal roll
        roll = np.concatenate([roll, frame])[-ENCODER_WINDOW * FRAME:]
        win_buf.zero_()
        win_buf[0, -roll.shape[0]:] = torch.from_numpy(roll).to(dev)
        g_enc.replay()
        eng.s_cond.copy_(eng.s_base)
        eng.s_cond[0, 0, eng.audio_slice] = codes_g[0, -2] + eng.audio_offset
        eng.s_forced.fill_(-1)
        eng.graph.replay()
        g_dec.replay()
        out = (audio_g[0].float() * OUTPUT_GAIN).cpu().numpy()
        eng.out_fifo = np.concatenate([eng.out_fifo, out])
        if eng.out_fifo.shape[0] >= FRAME:
            y, eng.out_fifo = eng.out_fifo[:FRAME], eng.out_fifo[FRAME:]
            return y
        return np.zeros((FRAME, 2), np.float32)

    lat_fast, out_fast = run(process_fast, 80, "int4_fast", reset_roll=True)

    res = {
        "int4_normal": stats(lat_ref[16:]),
        "int4_fast": stats(lat_fast[16:]),
        "encoder_code_mismatch": code_diff,
        "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "vram_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
    }
    log(json.dumps(res, indent=2))
    with open(ROOT / "results" / "results_int4_full.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
