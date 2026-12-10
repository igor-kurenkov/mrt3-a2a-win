"""Graph-safe streaming decoder.

The shipped streaming decoder rebinds state to views of freshly-catted
tensors (`st[key] = xc[..., -ctx:]`), which a CUDA graph cannot replay: the
cat input is frozen at capture time. Replace it with persistent per-layer
buffers updated in place, then capture the whole decode (embedding lookup,
conv stack, iSTFT) into one graph.

Checks audio equality against the eager path from an identical state.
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


def log(*args):
    print(*args, flush=True)


def bench(fn, reps=60, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / reps


def main():
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "code"))
    from mrt3_torch.spectrostream import (
        DECODER_LOOKAHEAD, FRAME_LENGTH, FRAME_STEP, FFT_LENGTH, TOTAL_TIME_STRIDE,
        SpectroStreamDecoder, _dilate2d, _semicausal_pad, _sym_freq_pad,
        _transpose_pad, codes_to_embeddings, elu, load_spectrostream_decoder)
    from mrt3_torch.spectrostream_encoder import (
        load_spectrostream_encoder, rvq_encode)

    dev = "cuda"
    torch.cuda.init()
    wpath = str(ROOT / "weights" / "spectrostream.safetensors")
    enc = load_spectrostream_encoder(wpath, prefix="params/soundstream/encoder/").eval().to(dev)
    dec, quant = load_spectrostream_decoder(wpath)
    dec = dec.eval().to(dev)
    quant = quant.to(dev)
    torch.cuda.synchronize()
    log(f"codec loaded | quant {tuple(quant.shape)} {quant.dtype}"
        f" | vram {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ---------------- graph-safe replacements ----------------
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

    # ---------------- real code frames ----------------
    wav, sr = sf.read(str(ROOT / "audio" / "input.wav"), dtype="float32")
    assert sr == 48000
    with torch.no_grad():
        feat = enc.forward_features(torch.from_numpy(wav[: 12 * 1920]).to(dev)[None])
        codes = rvq_encode(feat, quant, 8)[0][-8:]
    torch.cuda.synchronize()
    log(f"codes {tuple(codes.shape)}")

    dummy = torch.zeros(1, 1, 256, device=dev, dtype=quant.dtype)
    RESERVED, CB = 0, 1024  # only used for the raw->emb path below

    def fresh_state():
        st = {}
        for _ in range(5):
            dec.decode_streaming(dummy, st)
        for v in st.values():
            if torch.is_tensor(v):
                v.zero_()
        st["_warm"] = 0
        return st

    def run_eager(st):
        outs = []
        for i in range(codes.shape[0]):
            emb = codes_to_embeddings(codes[i].reshape(1, 1, -1), quant)
            outs.append(dec.decode_streaming(emb, st))
        return torch.cat(outs, dim=1)

    # Note: codes here are quantizer indices, not offset token ids; for this
    # isolated test the exact values do not matter, only that both paths see
    # the same sequence.
    with torch.no_grad():
        st_e = fresh_state()
        audio_e = run_eager(st_e)
        torch.cuda.synchronize()

        # ---- graph path ----
        st_g = fresh_state()
        raw_buf = torch.zeros(1, 1, 8, dtype=torch.long, device=dev)

        def dec_body():
            emb = codes_to_embeddings(raw_buf, quant)
            return dec.decode_streaming(emb, st_g)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in range(3):
                raw_buf.copy_(codes[i].reshape(1, 1, -1))
                dec_body()
        torch.cuda.current_stream().wait_stream(s)
        for v in st_g.values():
            if torch.is_tensor(v):
                v.zero_()
        st_g["_warm"] = 0

        g_dec = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dec):
            audio_g = dec_body()
        torch.cuda.synchronize()
        for v in st_g.values():
            if torch.is_tensor(v):
                v.zero_()
        st_g["_warm"] = 0

        outs = []
        for i in range(codes.shape[0]):
            raw_buf.copy_(codes[i].reshape(1, 1, -1))
            g_dec.replay()
            outs.append(audio_g.clone())
        audio_g_all = torch.cat(outs, dim=1)
        torch.cuda.synchronize()

    d = (audio_g_all.float() - audio_e.float()).abs()
    log(f"graph vs eager: maxdiff {d.max().item():.2e}"
        f" | rel {d.norm().item() / audio_e.float().norm().item():.2e}"
        f" | rms {audio_e.float().pow(2).mean().sqrt().item():.4f}"
        f" / {audio_g_all.float().pow(2).mean().sqrt().item():.4f}")

    # ---------------- timing (steady state, no per-frame D2H) ----------------
    st_t = fresh_state()
    frame_embs = [codes_to_embeddings(codes[i].reshape(1, 1, -1), quant)
                  for i in range(codes.shape[0])]

    def eager_step(i):
        dec.decode_streaming(frame_embs[i % len(frame_embs)], st_t)

    ms_e = bench(lambda: eager_step(0), reps=40)
    st_t2 = fresh_state()
    idx = [0]

    def eager_cycle():
        dec.decode_streaming(frame_embs[idx[0] % len(frame_embs)], st_t2)
        idx[0] += 1

    ms_e = bench(eager_cycle, reps=80)
    ms_g = bench(lambda: g_dec.replay(), reps=80)

    log(f"decoder eager {ms_e:.2f} ms/frame | graph {ms_g:.2f} ms/frame"
        f" | save {ms_e - ms_g:.2f} ms")

    res = {
        "eager_ms": round(ms_e, 2),
        "graph_ms": round(ms_g, 2),
        "graph_vs_eager_maxdiff": float(d.max()),
        "graph_vs_eager_rel": float(d.norm() / audio_e.float().norm()),
        "state_keys": len(st_g),
    }
    with open(ROOT / "results" / "results_dec_graph.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    log(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
