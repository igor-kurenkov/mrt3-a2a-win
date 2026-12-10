"""Realtime engine: encoder + LM + decoder in ONE CUDA graph.

Compared to `probe_int4_allgraph.py` the hot path is allocation free:

  * the 12-frame encoder window is a persistent GPU buffer, advanced by a
    shift inside the graph (no numpy concatenation, no full-window H2D);
  * the conditioning update, the LM step and the decoder token path are
    captured, so there are no per-frame Python tensor ops;
  * only one 15 KB pinned H2D and one 15 KB pinned D2H remain, and one
    event wait per frame.

The numeric result is identical to the probe (same kernels, same order).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

FRAME = 1920
ENCODER_WINDOW = 12
OUTPUT_GAIN = 0.5
GS = 32
STYLE = [646, 985, 132, 124] + [-1] * 8
ROLE = 3

_PATCHED = False
_QUANTIZED = False


# --------------------------------------------------------------------------
# monkey patches (must be applied before the first decode / stft call)
# --------------------------------------------------------------------------
def patch_decoder() -> None:
    global _PATCHED
    if _PATCHED:
        return
    from mrt3_torch.spectrostream import (
        DECODER_LOOKAHEAD, FFT_LENGTH, FRAME_LENGTH, FRAME_STEP, TOTAL_TIME_STRIDE,
        SpectroStreamDecoder, _dilate2d, _semicausal_pad, _sym_freq_pad,
        _transpose_pad,
    )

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
    _PATCHED = True


def patch_stft() -> None:
    """Fixed-shape STFT with a cached Hann window (graph friendly)."""
    import mrt3_torch.spectrostream_encoder as se

    if getattr(se, "_mrt3_fixed_stft", False):
        return
    fl, fs = se.FRAME_LENGTH, se.FRAME_STEP
    win = torch.from_numpy(se._hann_window(fl)).to("cuda", torch.float32)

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
    se._mrt3_fixed_stft = True


def quantize_model(model, dtype, depth_int4: bool) -> None:
    """Weight-only int4 on big + (optionally) depth: W4A16, group size 32."""
    global _QUANTIZED
    if _QUANTIZED:
        return
    from torchao.quantization.utils import groupwise_affine_quantize_tensor

    from mrt3_torch.mrt3 import Attention, Dense

    aten = torch.ops.aten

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
        # Attention.o is [out, in] and forward does ctx @ o.t() -> pack o.t()
        packed, sz = pack(a.o.reshape(d, -1).t())
        a._o4, a._os4 = packed, sz

    for blk in list(model.encoder_layers) + list(model.temporal_layers):
        quant_dense(blk.ffn.ffn_layer1)
        quant_dense(blk.ffn.ffn_layer2)
        quant_attn(blk.self_attention)
        if blk.cross_attention is not None:
            quant_attn(blk.cross_attention)
    if depth_int4:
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
    _QUANTIZED = True


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------
class RealtimeEngine:
    """One frame in, one frame out, everything else captured in a CUDA graph."""

    def __init__(self, weights_dir=None, mode: str = "quality", device: str = "cuda",
                 prefill: int = 11, use_graphs: bool = True, verbose: bool = True):
        if mode not in ("quality", "lowlatency"):
            raise ValueError("mode must be 'quality' or 'lowlatency'")
        self.mode = mode
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.prefill = int(prefill)
        self.use_graphs = use_graphs and self.device.type == "cuda"
        self.g = None
        self.dec_warm = 1
        self.zeros = np.zeros((FRAME, 2), np.float32)

        weights = Path(weights_dir) if weights_dir else ROOT / "weights"

        t0 = time.perf_counter()
        patch_stft()
        patch_decoder()
        from mrt3_torch.engine import A2AEngine, load_models
        from mrt3_torch.spectrostream import codes_to_embeddings

        self._codes_to_embeddings = codes_to_embeddings
        model, enc, dec, quant = load_models(str(weights), device=str(self.device), dtype=self.dtype)
        torch.cuda.synchronize()
        if verbose:
            print(f"[engine] load {time.perf_counter() - t0:.1f}s "
                  f"| alloc {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

        quantize_model(model, self.dtype, depth_int4=(mode == "lowlatency"))
        torch.cuda.synchronize()
        if verbose:
            print(f"[engine] int4 | alloc {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

        # use_graph=True keeps the probe's "normal" path available: LM graph +
        # eager codecs.  It is the numeric reference and the latency baseline.
        self.eng = A2AEngine(model, enc, dec, quant, use_graph=True)
        self.eng.set_controls(style=STYLE, role=ROLE, top_k=1, seed=0)
        # _lm_step would refresh lazily; our captured body bypasses it
        self.eng._refresh()
        self.eng.capture()
        self.cfg = self.eng.cfg

        dev = self.device
        self.win_buf = torch.zeros(1, ENCODER_WINDOW * FRAME, 2, device=dev)
        self.tmp = torch.empty(ENCODER_WINDOW * FRAME - FRAME, 2, device=dev)
        self.new_frame = torch.zeros(FRAME, 2, device=dev)
        self.pinned_in = torch.zeros(FRAME, 2, pin_memory=True)
        self.pinned_out = torch.zeros(FRAME, 2, pin_memory=True)
        self._host_in = self.pinned_in.numpy()
        self._host_out = self.pinned_out.numpy()
        self.audio_g = torch.zeros(1, FRAME, 2, device=dev, dtype=torch.float32)
        self.ev = torch.cuda.Event()
        self.dec_state: dict = {}

        dummy = torch.zeros(1, 1, 256, device=dev, dtype=quant.dtype)
        for _ in range(5):
            dec.decode_streaming(dummy, self.dec_state)
        self._zero_decoder()
        torch.cuda.synchronize()

        self.reset()
        if self.use_graphs:
            self._capture()
        if verbose:
            print(f"[engine] graph={'yes' if self.g else 'no'} "
                  f"| alloc {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    # ---- graph body ---------------------------------------------------
    def _graph_body(self):
        wb = self.win_buf
        # advance the 12-frame window by one frame (captured, no allocation)
        self.tmp.copy_(wb[0, FRAME:])
        wb[0, :-FRAME].copy_(self.tmp)
        wb[0, -FRAME:].copy_(self.new_frame)

        feat = self.eng.enc.forward_features(wb)
        from mrt3_torch.engine import rvq_encode
        codes = rvq_encode(feat, self.eng.quant, 8)

        e = self.eng
        e.s_cond.copy_(e.s_base)
        e.s_cond[:, 0, e.audio_slice] = codes[0, -2] + e.audio_offset
        e.s_forced.fill_(-1)
        e._body()

        raw = (e.s_frame[:1] - self.cfg.num_reserved_tokens) % self.cfg.codebook_size
        audio = self.eng.dec.decode_streaming(
            self._codes_to_embeddings(raw, self.eng.quant), self.dec_state)
        self.audio_g.copy_(audio.float() * OUTPUT_GAIN)
        # debug handles: these tensors live in the graph pool and are rewritten
        # by every replay, so they stay valid after capture.
        self.last_codes = codes
        self.last_audio = audio

    def _capture(self):
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._graph_body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.reset()

        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self._graph_body()
        torch.cuda.synchronize()
        self.reset()

    # ---- state --------------------------------------------------------
    def _zero_decoder(self) -> None:
        for v in self.dec_state.values():
            if torch.is_tensor(v):
                v.zero_()
        self.dec_state["_warm"] = 0

    def reset(self) -> None:
        e = self.eng
        torch.manual_seed(0)
        for v in e.state.values():
            v.zero_()
        e.frames_generated = 0
        e.frames_in = self.prefill
        e.dirty = False
        self.win_buf.zero_()
        self.new_frame.zero_()
        self._zero_decoder()
        self.dec_warm = 1
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    # ---- hot path -----------------------------------------------------
    def step(self, frame: np.ndarray | None = None) -> np.ndarray:
        """Consume one 1920-sample frame, return one frame (zeros on the first)."""
        if frame is not None:
            np.copyto(self._host_in, frame)
        self.new_frame.copy_(self.pinned_in, non_blocking=True)
        if self.g is not None:
            self.g.replay()
        else:
            self._graph_body()
        self.pinned_out.copy_(self.audio_g[0], non_blocking=True)
        self.ev.record()
        self.ev.synchronize()
        if self.dec_warm:
            self.dec_warm = 0
            # the eager path skips iSTFT on its first (trimmed) frame
            self.dec_state["_tail"].zero_()
            return self.zeros
        return self._host_out

    def step_timed(self, frame: np.ndarray | None = None):
        t0 = time.perf_counter()
        out = self.step(frame)
        return out, (time.perf_counter() - t0) * 1e3

    # ---- introspection ------------------------------------------------
    @property
    def tokens(self) -> np.ndarray:
        return self.eng.s_frame[0].cpu().numpy()

    @property
    def vram(self) -> dict:
        return {
            "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        }
