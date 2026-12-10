"""MRT3 int4 weight-only PoC.

Quantizes the big encoder+temporal transformer (FFN + attention projections)
with core-PyTorch _weight_int4pack_mm (group size 32), keeps depth/logits/norms
in bf16. Compares greedy tokens and per-frame latency against bf16.
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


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
    from mrt3_torch.engine import (A2AEngine, ENCODER_WINDOW, FRAME, OUTPUT_GAIN,
                                   codes_to_embeddings, load_models, rvq_encode)
    from torchao.quantization.utils import groupwise_affine_quantize_tensor

    aten = torch.ops.aten
    dev = "cuda"
    torch.cuda.init()

    wav, sr = sf.read(str(ROOT / "audio" / "input.wav"), dtype="float32")
    assert sr == 48000

    t0 = time.perf_counter()
    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    log(f"load: {time.perf_counter() - t0:.1f} s | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    eng = A2AEngine(model, enc, dec, quant, use_graph=True)
    eng.set_controls(style=[646, 985, 132, 124] + [-1] * 8, role=3, top_k=1, seed=0)
    eng.capture()

    def run(frames, tag):
        eng.reset()
        eng.set_controls(seed=0)
        lat, toks, outs = [], [], []
        for i in range(frames):
            fr = wav[(i * FRAME) % (wav.shape[0] - FRAME):][:FRAME]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = eng.process(fr)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
            if i >= 2:
                toks.append(eng.s_frame[0].cpu().numpy().copy())
            outs.append(out)
        out = np.concatenate(outs)
        sf.write(str(ROOT / "out" / f"out_{tag}.wav"), out, 48000)
        log(f"[{tag}] per-frame: {stats(lat[12:])} | rms {np.sqrt(np.mean(out.astype(np.float64) ** 2)):.4f}")
        return lat, np.asarray(toks), out

    # ---- bf16 reference ----
    lat_bf, tok_bf, out_bf = run(80, "bf16")

    # ---- quantize big transformer ----
    GS = 32

    def pack(w_nk):
        wq, sz = groupwise_affine_quantize_tensor(w_nk.t().contiguous(), 4, GS, torch.bfloat16)
        return aten._convert_weight_to_int4pack(wq, 8), sz

    def quant_dense(m):
        m._w4, m._s4 = pack(m.kernel.data)

    def quant_attn(attn):
        d = attn.q.shape[0]
        for name in ("q", "k", "v"):
            w = getattr(attn, name)
            packed, sz = pack(w.reshape(d, -1))
            setattr(attn, f"_{name}4", packed)
            setattr(attn, f"_{name}s4", sz)
        o = attn.o.reshape(d, -1)  # [out, in] (forward applies o.t())
        packed, sz = pack(o.t())   # pack expects [in, out]
        attn._o4, attn._os4 = packed, sz
        attn._gs = GS

    n_quant = 0
    for blk in list(model.encoder_layers) + list(model.temporal_layers):
        quant_dense(blk.ffn.ffn_layer1)
        quant_dense(blk.ffn.ffn_layer2)
        quant_attn(blk.self_attention)
        if blk.cross_attention is not None:
            quant_attn(blk.cross_attention)
        n_quant += 1
    torch.cuda.synchronize()
    log(f"quantized {n_quant} blocks | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ---- patch forwards ----
    from mrt3_torch.mrt3 import Attention, Dense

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
                y = aten._weight_int4pack_mm(h.reshape(b * t, d).contiguous(), p4, GS, getattr(self, f"_{name}s4"))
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

    # Rebuild CUDA graph: old one captured bf16 ops.
    eng.graph = None
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    try:
        eng.capture()
    except Exception as e:
        log(f"int4 graph capture FAILED: {type(e).__name__}: {e}")
        eng.graph = None
    log(f"recapture: {time.perf_counter() - t0:.1f} s | graph={eng.graph is not None}"
        f" | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    lat_q, tok_q, out_q = run(80, "int4")

    # ---- breakdown with int4 graph ----
    def run_breakdown_int4(n_frames=60):
        eng.reset()
        enc_ms, lm_ms, dec_ms, tot_ms = [], [], [], []
        for i in range(n_frames):
            fr = wav[(i * FRAME) % (wav.shape[0] - FRAME):][:FRAME]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = torch.as_tensor(fr, dtype=torch.float32).to(dev)
            eng.window = torch.cat([eng.window, x])[-ENCODER_WINDOW * FRAME:]
            eng.frames_in += 1
            if eng.frames_in >= 2:
                t1 = time.perf_counter()
                codes = rvq_encode(eng.enc.forward_features(eng.window[None]), eng.quant, 8)[0, -2]
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                tokens = eng._lm_step(codes)
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                raw = (tokens - eng.cfg.num_reserved_tokens) % eng.cfg.codebook_size
                audio = eng.dec.decode_streaming(codes_to_embeddings(raw, eng.quant), eng.dec_state)
                out = (audio[0].float() * OUTPUT_GAIN).cpu().numpy()
                eng.out_fifo = np.concatenate([eng.out_fifo, out])
                torch.cuda.synchronize()
                t4 = time.perf_counter()
                enc_ms.append((t2 - t1) * 1e3)
                lm_ms.append((t3 - t2) * 1e3)
                dec_ms.append((t4 - t3) * 1e3)
            tot_ms.append((time.perf_counter() - t0) * 1e3)
        return enc_ms, lm_ms, dec_ms, tot_ms

    bd = run_breakdown_int4()
    bd_stats = {name: stats(v[12:]) for name, v in zip(("enc", "lm", "dec", "total"), bd)}
    log(f"[int4 breakdown] {json.dumps(bd_stats)}")

    # ---- compare greedy tokens ----
    n = min(len(tok_bf), len(tok_q))
    eq = (tok_bf[:n] == tok_q[:n])
    all_eq = eq.all(axis=1)
    log(f"token frames compared: {n}")
    log(f"frames with all 12 tokens equal: {all_eq.mean() * 100:.1f}%")
    log(f"per-token match rate: {eq.mean() * 100:.1f}%")
    log(f"latency ratio int4/bf16: {stats(lat_q[12:])['p50'] / stats(lat_bf[12:])['p50']:.2f}x")

    res = {
        "bf16": stats(lat_bf[12:]),
        "int4": stats(lat_q[12:]),
        "int4_breakdown": bd_stats,
        "frames_all_tokens_equal_pct": round(float(all_eq.mean() * 100), 1),
        "per_token_match_pct": round(float(eq.mean() * 100), 1),
        "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "vram_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
    }
    with open(ROOT / "results" / "results_int4.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    log(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
