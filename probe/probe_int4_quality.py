"""Teacher-forced quality comparison: bf16 vs int4 weight-only.

Free-runs bf16 (batch 1, greedy) to get a token trajectory, then replays that
same trajectory through bf16 and int4, forcing every token. This keeps both
models on the same input sequence, so logit differences measure the damage
from quantization instead of chaotic trajectory divergence.

Also ablates: big transformer int4 only vs big + depth int4.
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
N_FRAMES = 40
STYLE = [646, 985, 132, 124] + [-1] * 8
ROLE = 3


def log(*args):
    print(*args, flush=True)


def main():
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "code"))
    from mrt3_torch.engine import FRAME, load_models, ENCODER_WINDOW
    from mrt3_torch.mrt3 import Attention, Dense, build_conditioning
    from mrt3_torch.spectrostream_encoder import rvq_encode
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

    cfg = model.cfg

    # Conditioning row (no CFG: batch 1).
    row = build_conditioning(cfg, STYLE, None, ROLE, 1.4, 0.6, 3.6)
    cond_base = torch.tensor(row, dtype=torch.long, device=dev).reshape(1, 1, -1)

    # Audio token slice inside the conditioning vector.
    start = cfg.musiccoca_levels
    for spec in cfg.regular:
        if spec.key == "input_soundstream_tokens":
            audio_slice = slice(start, start + spec.channels)
            audio_offset = spec.offset
            break
        start += spec.channels

    # Encoder codes: deterministic and identical for every variant.
    codes = []
    window = torch.zeros(0, 2, device=dev)
    for i in range(N_FRAMES + 1):
        x = torch.as_tensor(wav[i * FRAME:(i + 1) * FRAME], dtype=torch.float32, device=dev)
        window = torch.cat([window, x])[-ENCODER_WINDOW * FRAME:]
        if i >= 1:
            codes.append(rvq_encode(enc.forward_features(window[None]), quant, 8)[0, -2])
    codes = torch.stack(codes)  # [N, 8]
    log(f"encoder codes: {tuple(codes.shape)}")

    temp = torch.ones(1, device=dev)
    topk = torch.ones(1, dtype=torch.long, device=dev)  # greedy
    alpha = torch.ones(1, device=dev)

    def cond_for(i):
        c = cond_base.clone()
        c[0, 0, audio_slice] = codes[i].to(torch.long) + audio_offset
        return c

    def run_forced(forced=None):
        state = model.init_state(1, dev, dtype)
        toks, logits, ys = [], [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(N_FRAMES):
                f = None if forced is None else forced[i].reshape(1, -1)
                frame, state, y, lg = model.step(cond_for(i), state, temp, topk, alpha,
                                                 forced=f, return_debug=True)
                toks.append(frame[0].cpu().numpy().copy())
                logits.append(lg[0].float().cpu())  # [12, vocab]
                ys.append(y[0, 0].float().cpu())
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / N_FRAMES
        return np.stack(toks), torch.stack(logits), torch.stack(ys), ms

    # ---- bf16 free run (reference trajectory) ----
    tok_bf, logits_bf, y_bf, ms_bf = run_forced(None)
    log(f"[bf16] eager b1: {ms_bf:.1f} ms/frame | tokens {tok_bf.shape}")

    # ---- quantize big transformer ----
    GS = 32
    def pack(w_io):
        wq, sz = groupwise_affine_quantize_tensor(w_io.t().contiguous(), 4, GS, dtype)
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

    for blk in list(model.encoder_layers) + list(model.temporal_layers):
        quant_dense(blk.ffn.ffn_layer1)
        quant_dense(blk.ffn.ffn_layer2)
        quant_attn(blk.self_attention)
        if blk.cross_attention is not None:
            quant_attn(blk.cross_attention)
    torch.cuda.synchronize()
    log(f"big transformer int4 | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ---- variant A: big int4, depth bf16, teacher forced ----
    forced_ref = torch.from_numpy(tok_bf).reshape(N_FRAMES, -1).to(dev)
    tok_a, logits_a, y_a, ms_a = run_forced(forced_ref)
    log(f"[big-int4] eager b1: {ms_a:.1f} ms/frame")

    # ---- variant B: big + depth int4 ----
    for blk in model.depth_layers:
        quant_dense(blk.ffn.ffn_layer1)
        quant_dense(blk.ffn.ffn_layer2)
        quant_attn(blk.self_attention)
    torch.cuda.synchronize()
    log(f"depth int4 | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    tok_b, logits_b, y_b, ms_b = run_forced(forced_ref)
    log(f"[big+depth-int4] eager b1: {ms_b:.1f} ms/frame")

    # ---- metrics ----
    def metrics(ref, test):
        """ref/test: [N, 12, vocab] float32."""
        n, nq, _ = ref.shape
        top1, top5, kls = [], [], []
        for qi in range(nq):
            lo = cfg.num_reserved_tokens + qi * cfg.codebook_size
            r = ref[:, qi, lo:lo + cfg.codebook_size]
            t = test[:, qi, lo:lo + cfg.codebook_size]
            top1.append((r.argmax(-1) == t.argmax(-1)).float().mean().item())
            r5 = r.topk(5, dim=-1).indices
            t5 = t.topk(5, dim=-1).indices
            inter = (r5.unsqueeze(-1) == t5.unsqueeze(-2)).any(-1).sum(-1).float()
            top5.append((inter / 5).mean().item())
            lp = torch.log_softmax(r, -1)
            lq = torch.log_softmax(t, -1)
            kls.append((lp.exp() * (lp - lq)).sum(-1).mean().item())
        return {
            "top1_pct": round(float(np.mean(top1)) * 100, 1),
            "top1_per_codebook_pct": [round(x * 100, 1) for x in top1],
            "top5_overlap": round(float(np.mean(top5)), 3),
            "kl": round(float(np.mean(kls)), 4),
            "kl_per_codebook": [round(k, 4) for k in kls],
        }

    cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()
    res = {
        "frames": N_FRAMES,
        "eager_b1_ms": {"bf16": round(ms_bf, 1), "big_int4": round(ms_a, 1),
                        "big_depth_int4": round(ms_b, 1)},
        "big_int4": metrics(logits_bf, logits_a),
        "big_depth_int4": metrics(logits_bf, logits_b),
        "y_cosine": {"big_int4": round(cos(y_bf, y_a), 4),
                     "big_depth_int4": round(cos(y_bf, y_b), 4)},
        "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
    }
    log(json.dumps(res, indent=2))
    with open(ROOT / "results" / "results_int4_quality.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
