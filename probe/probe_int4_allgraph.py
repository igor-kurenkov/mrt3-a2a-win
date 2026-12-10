"""Full pipeline: int4 big LM graph + encoder graph + graph-safe decoder graph.

Everything is captured; the per-frame Python does only the rolling input
window, three graph replays and one D2H copy. Verified bit-exact against the
normal path (eager codecs, same int4 LM graph).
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
DEPTH_INT4 = os.environ.get("DEPTH_INT4", "0") == "1"
FRAMES = int(os.environ.get("FRAMES", "150"))
WARM = int(os.environ.get("WARM", "50"))
PROFILE = os.environ.get("PROFILE", "0") == "1"


def log(*args):
    print(*args, flush=True)


def stats(v):
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "mean": round(float(a.mean()), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2),
            "over45": int((a > 45).sum()),
            "max": round(float(a.max()), 2)}


def main():
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "code"))
    import mrt3_torch.spectrostream_encoder as se
    from mrt3_torch.spectrostream import (
        DECODER_LOOKAHEAD, TOTAL_TIME_STRIDE, FRAME_LENGTH, FRAME_STEP, FFT_LENGTH,
        SpectroStreamDecoder,
        _dilate2d, _semicausal_pad, _sym_freq_pad, _transpose_pad,
        codes_to_embeddings, load_spectrostream_decoder)
    from mrt3_torch.spectrostream_encoder import load_spectrostream_encoder
    from mrt3_torch.engine import (A2AEngine, ENCODER_WINDOW, FRAME, OUTPUT_GAIN,
                                   load_models, rvq_encode)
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

    # ---------------- graph-safe decoder patch ----------------
    def _s_conv2d(self, x, prefix, kh, kw, st, key, strides=(1, 1), dil=(1, 1)):
        pt = _semicausal_pad(kh, strides[0], dil[0])
        pf = _sym_freq_pad(kw, strides[1], dil[1])
        ctx = pt[0]
        t = x.shape[2]
        buf = st.get(key)
        if buf is None:
            buf = x.new_zeros(x.shape[0], x.shape[1], ctx, x.shape[3])
            st[key] = buf
        xc = torch.cat([buf, x], dim=2) if ctx else x
        xp = F.pad(xc, (pf[0], pf[1], 0, pt[1]))
        w = self._g(prefix + "/conv/kernel")
        b = self._g(prefix + "/conv/bias")
        out = F.conv2d(xp, w.permute(3, 2, 0, 1).to(x.dtype), bias=b.to(x.dtype),
                       stride=strides, dilation=dil)
        if ctx:
            if t >= ctx:
                buf.copy_(xc[:, :, xc.shape[2] - ctx:, :])
            else:
                tmp = st.get(key + "/shift")
                if tmp is None:
                    tmp = torch.empty_like(buf)
                    st[key + "/shift"] = tmp
                tmp.copy_(buf)
                buf[:, :, :ctx - t].copy_(tmp[:, :, t:])
                buf[:, :, ctx - t:].copy_(xc[:, :, -t:])
        return out

    def _s_conv_transpose(self, x, prefix, kh, kw, strides, st, key):
        sh, sw = strides
        pt = _transpose_pad(kh, sh, "causal")
        pf = _transpose_pad(kw, sw, "same")
        ctx = (pt[0] + sh - 1) // sh + 1
        t = x.shape[2]
        buf = st.get(key)
        if buf is None:
            buf = x.new_zeros(x.shape[0], x.shape[1], ctx, x.shape[3])
            st[key] = buf
        xc = torch.cat([buf, x], dim=2) if ctx else x
        C = x.shape[2]
        xp = F.pad(_dilate2d(xc, strides), (pf[0], pf[1], pt[0], pt[1]))
        w = self._g(prefix + "/conv/kernel")
        b = self._g(prefix + "/conv/bias")
        out = F.conv2d(xp, w.permute(3, 2, 0, 1).to(x.dtype), bias=b.to(x.dtype), stride=1)
        out = out[:, :, out.shape[2] - C * sh:, :]
        if ctx:
            if t >= ctx:
                buf.copy_(xc[:, :, xc.shape[2] - ctx:, :])
            else:
                tmp = st.get(key + "/shift")
                if tmp is None:
                    tmp = torch.empty_like(buf)
                    st[key + "/shift"] = tmp
                tmp.copy_(buf)
                buf[:, :, :ctx - t].copy_(tmp[:, :, t:])
                buf[:, :, ctx - t:].copy_(xc[:, :, -t:])
        return out

    def _s_istft(self, xnew, st):
        v = xnew.permute(0, 2, 3, 1).contiguous()
        b, T, nb, nc = v.shape
        if T == 0:
            return xnew.new_zeros(b, 0, 2)
        v = F.pad(v, (0, 0, 0, 1)).float()
        comp = torch.view_as_complex(v.view(b, T, 481, nc // 2, 2).contiguous())
        frames = torch.fft.irfft(comp, n=FFT_LENGTH, dim=2) * self.inv_window.view(1, 1, FRAME_LENGTH, 1)
        fr = frames.permute(0, 3, 1, 2)
        tail = st.get("_tail")
        if tail is None:
            tail = fr.new_zeros(b, 2, FRAME_STEP)
            st["_tail"] = tail
        emits = []
        for i in range(T):
            f = fr[:, :, i, :]
            emits.append(tail + f[:, :, :FRAME_STEP])
            tail.copy_(f[:, :, FRAME_STEP:])
        return torch.cat(emits, dim=2).permute(0, 2, 1)

    def decode_streaming(self, emb_new, state):
        x = self._s_decode_emb(emb_new, state)
        wm = state.get("_warm", DECODER_LOOKAHEAD * TOTAL_TIME_STRIDE)
        if wm > 0:
            d = min(wm, x.shape[2])
            x = x[:, :, d:, :]
            state["_warm"] = wm - d
        return self._s_istft(x, state)

    SpectroStreamDecoder._s_conv2d = _s_conv2d
    SpectroStreamDecoder._s_conv_transpose = _s_conv_transpose
    SpectroStreamDecoder._s_istft = _s_istft
    SpectroStreamDecoder.decode_streaming = decode_streaming

    # ---------------- int4 big transformer ----------------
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
    if DEPTH_INT4:
        for blk in model.depth_layers:
            quant_dense(blk.ffn.ffn_layer1)
            quant_dense(blk.ffn.ffn_layer2)
            quant_attn(blk.self_attention)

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

    # ---------------- encoder graph ----------------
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
    win_buf[0, -5 * FRAME:] = torch.from_numpy(
        np.concatenate([wav[i * FRAME:(i + 1) * FRAME] for i in range(5)])).to(dev)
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
    log(f"encoder graph: maxdiff {d.max().item():.2e} | codes {enc_mismatch}/{codes_g.numel()}")

    # ---------------- decoder graph ----------------
    dummy = torch.zeros(1, 1, 256, device=dev, dtype=quant.dtype)
    st_dec = {}
    for _ in range(5):
        dec.decode_streaming(dummy, st_dec)

    def zero_dec():
        for v in st_dec.values():
            if torch.is_tensor(v):
                v.zero_()
        st_dec["_warm"] = 0

    zero_dec()

    def dec_body():
        raw = (eng.s_frame[:1] - model.cfg.num_reserved_tokens) % model.cfg.codebook_size
        emb = codes_to_embeddings(raw, quant)
        return dec.decode_streaming(emb, st_dec)

    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            dec_body()
    torch.cuda.current_stream().wait_stream(s)
    zero_dec()

    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        audio_g = dec_body().float() * OUTPUT_GAIN
    torch.cuda.synchronize()
    zero_dec()
    log(f"decoder graph captured | state keys {len(st_dec)}"
        f" | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ---------------- run harness ----------------
    roll = np.zeros((0, 2), np.float32)
    dec_warm = 1

    def reset(prefill):
        nonlocal roll, dec_warm
        torch.manual_seed(0)
        for v in eng.state.values():
            v.zero_()
        eng.frames_generated = 0
        eng.frames_in = prefill
        eng.window = torch.zeros(prefill * FRAME, 2, device=dev)
        eng.out_fifo = np.zeros((0, 2), np.float32)
        eng.dirty = True
        zero_dec()
        dec_warm = 1
        roll = np.zeros((prefill * FRAME, 2), np.float32)

    def process_graph(frame):
        nonlocal roll, dec_warm
        roll = np.concatenate([roll, frame])[-ENCODER_WINDOW * FRAME:]
        win_buf.zero_()
        win_buf[0, -roll.shape[0]:] = torch.from_numpy(roll).to(dev)
        g_enc.replay()
        eng.s_cond.copy_(eng.s_base)
        eng.s_cond[:, 0, eng.audio_slice] = codes_g[0, -2] + eng.audio_offset
        eng.s_forced.fill_(-1)
        eng.graph.replay()
        g_dec.replay()
        if dec_warm:
            dec_warm = 0
            # The eager path skips iSTFT entirely on its first (trimmed) frame,
            # leaving _tail at zero; the graph ran it, so undo the tail advance.
            st_dec["_tail"].zero_()
            out = np.zeros((0, 2), np.float32)
        else:
            out = audio_g[0].cpu().numpy()
        eng.out_fifo = np.concatenate([eng.out_fifo, out])
        if eng.out_fifo.shape[0] >= FRAME:
            y, eng.out_fifo = eng.out_fifo[:FRAME], eng.out_fifo[FRAME:]
            return y
        return np.zeros((FRAME, 2), np.float32)

    def run(fn, frames, tag, prefill):
        reset(prefill)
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
        log(f"[{tag}] {stats(lat[WARM:])} | rms {np.sqrt(np.mean(out.astype(np.float64) ** 2)):.5f}")
        return lat, out, np.stack(toks)

    # Normal path: eager codecs, int4 LM graph.
    tag = "int4_allgraph" if not DEPTH_INT4 else "int4_allgraph_depthq"
    if PROFILE:
        tag += "_prof"
    reset(PREFILL)
    eng.dec_state = {}
    lat_n, out_n, tok_n = run(eng.process, FRAMES, f"{tag}_norm", PREFILL)

    lat_g, out_g, tok_g = run(process_graph, FRAMES, tag, PREFILL)

    n = min(len(out_n), len(out_g))
    diff = np.abs(out_n[:n] - out_g[:n])
    m = min(len(tok_n), len(tok_g))
    eq = (tok_n[:m] == tok_g[:m])
    eqf = eq.all(axis=(1, 2))
    log(f"tokens: {m} frames | frames equal {eqf.mean() * 100:.1f}%"
        f" | per-token {eq.mean() * 100:.2f}%")
    log(f"audio: maxdiff {diff.max():.6f}"
        f" | rel {np.linalg.norm(diff) / max(1e-9, np.linalg.norm(out_n[:n])):.2e}")

    res = {
        "normal": stats(lat_n[WARM:]),
        "all_graph": stats(lat_g[WARM:]),
        "warm_frames": WARM,
        "frames": FRAMES,
        "tokens_equal_pct": round(float(eq.mean() * 100), 1),
        "audio_maxdiff": round(float(diff.max()), 6),
        "encoder_code_mismatch": enc_mismatch,
        "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "vram_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
    }
    log(json.dumps(res, indent=2))
    with open(ROOT / "results" / f"results_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    if os.environ.get("LAT_DUMP", "0") == "1":
        with open(ROOT / "results" / f"lat_{tag}.json", "w", encoding="utf-8") as f:
            json.dump({"normal": [round(x, 3) for x in lat_n],
                       "all_graph": [round(x, 3) for x in lat_g]}, f)

    # ---------------- stage breakdown (CUDA events) ----------------
    if PROFILE:
        reset(PREFILL)
        proll = np.zeros((PREFILL * FRAME, 2), np.float32)

        def stage_step(i, ev=None):
            nonlocal proll
            fr = wav[(i * FRAME) % (wav.shape[0] - FRAME):][:FRAME]
            proll = np.concatenate([proll, fr])[-ENCODER_WINDOW * FRAME:]
            if ev:
                ev[0].record()
            win_buf.zero_()
            win_buf[0, -proll.shape[0]:] = torch.from_numpy(proll).to(dev)
            g_enc.replay()
            if ev:
                ev[1].record()
            eng.s_cond.copy_(eng.s_base)
            eng.s_cond[:, 0, eng.audio_slice] = codes_g[0, -2] + eng.audio_offset
            eng.s_forced.fill_(-1)
            eng.graph.replay()
            if ev:
                ev[2].record()
            g_dec.replay()
            if ev:
                ev[3].record()
            audio = audio_g[0].cpu().numpy()
            if ev:
                ev[4].record()
            return audio

        for i in range(20):
            stage_step(i)
        torch.cuda.synchronize()
        rows = []
        for i in range(60):
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            stage_step(i, ev)
            rows.append(ev)
        torch.cuda.synchronize()
        enc = [ev[0].elapsed_time(ev[1]) for ev in rows]
        lm = [ev[1].elapsed_time(ev[2]) for ev in rows]
        dec = [ev[2].elapsed_time(ev[3]) for ev in rows]
        out_ms = [ev[3].elapsed_time(ev[4]) for ev in rows]
        tot = [ev[0].elapsed_time(ev[4]) for ev in rows]
        parts = {"enc": stats(enc), "lm": stats(lm), "dec": stats(dec),
                 "d2h": stats(out_ms), "gpu_total": stats(tot)}
        log("stage breakdown: " + json.dumps(parts))
        with open(ROOT / "results" / f"results_stages_{tag}.json", "w", encoding="utf-8") as f:
            json.dump(parts, f, indent=2)


if __name__ == "__main__":
    main()
