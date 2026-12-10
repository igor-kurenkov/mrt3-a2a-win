"""Prove host/engine_rt.py is bit-exact with the eager path and as fast.

Runs the same 300 frames twice in one process:
  A) eager codecs + eager LM (A2AEngine.process, the reference)
  B) RealtimeEngine.step (single captured graph)

Compares audio (max abs diff) and tokens (exact match), writes float WAVs and
a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))

from host.engine_rt import FRAME, RealtimeEngine  # noqa: E402
from host.metrics import describe  # noqa: E402


def reset_eager(rt: RealtimeEngine, prefill: int) -> None:
    e = rt.eng
    torch.manual_seed(0)
    for v in e.state.values():
        v.zero_()
    e.frames_generated = 0
    e.frames_in = prefill
    e.window = torch.zeros(prefill * FRAME, 2, device=rt.device)
    e.out_fifo = np.zeros((0, 2), np.float32)
    e.dirty = False
    e.dec_state = {}
    torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quality", choices=["quality", "lowlatency"])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--prefill", type=int, default=11)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()

    import soundfile as sf

    wav, sr = sf.read(str(ROOT / "audio" / "input.wav"), dtype="float32")
    assert sr == 48000 and wav.ndim == 2

    rt = RealtimeEngine(weights_dir=args.weights, mode=args.mode, prefill=args.prefill)
    print(f"[exact] vram {rt.vram}", flush=True)

    def feed(i):
        off = (i * FRAME) % (wav.shape[0] - FRAME)
        return wav[off:off + FRAME]

    # ---------------- A: eager ----------------
    reset_eager(rt, args.prefill)
    lat_e, out_e, tok_e = [], [], []
    for i in range(args.frames):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = rt.eng.process(feed(i))
        torch.cuda.synchronize()
        lat_e.append((time.perf_counter() - t0) * 1e3)
        out_e.append(y.copy())
        tok_e.append(rt.eng.s_frame[0].cpu().numpy().copy())
    out_e = np.concatenate(out_e)
    tok_e = np.stack(tok_e)
    print(f"[exact] eager {describe(np.array(lat_e[args.warm:]))}", flush=True)

    # ---------------- B: graph ----------------
    rt.reset()
    lat_g, out_g, tok_g = [], [], []
    for i in range(args.frames):
        y, ms = rt.step_timed(feed(i))
        lat_g.append(ms)
        out_g.append(y.copy())
        tok_g.append(rt.tokens.copy())
    out_g = np.concatenate(out_g)
    tok_g = np.stack(tok_g)
    print(f"[exact] graph {describe(np.array(lat_g[args.warm:]))}", flush=True)

    # ---------------- compare ----------------
    n = min(out_e.shape[0], out_g.shape[0])
    diff = np.abs(out_e[:n] - out_g[:n])
    m = min(len(tok_e), len(tok_g))
    eq = (tok_e[:m] == tok_g[:m])
    same_frames = int(eq.all(axis=(1, 2)).sum())

    sf.write(str(ROOT / "out" / f"out_host_eager_{args.mode}.wav"), out_e, 48000, subtype="FLOAT")
    sf.write(str(ROOT / "out" / f"out_host_graph_{args.mode}.wav"), out_g, 48000, subtype="FLOAT")

    ref_path = ROOT / "audio" / ("out_int4_allgraph_depthq.wav" if args.mode == "lowlatency"
                       else "out_int4_allgraph.wav")
    ref_note = None
    if ref_path.exists():
        ref, _ = sf.read(str(ref_path), dtype="float32")
        mr = min(ref.shape[0], out_g.shape[0])
        # reference was written as PCM16, so exactness is limited to 1 LSB
        ref_note = {
            "file": ref_path.name,
            "maxdiff": round(float(np.abs(ref[:mr] - out_g[:mr]).max()), 8),
            "lsb": round(1.0 / 32768, 8),
        }

    res = {
        "mode": args.mode,
        "frames": args.frames,
        "prefill": args.prefill,
        "warm_excluded": args.warm,
        "eager": describe(np.array(lat_e[args.warm:])),
        "eager_first100": describe(np.array(lat_e[:100])),
        "graph": describe(np.array(lat_g[args.warm:])),
        "graph_first100": describe(np.array(lat_g[:100])),
        "audio_maxdiff": float(diff.max()),
        "audio_rel": float(np.linalg.norm(diff) / max(1e-9, np.linalg.norm(out_e[:n]))),
        "tokens_frames_equal_pct": round(100.0 * same_frames / m, 2),
        "tokens_per_value_pct": round(100.0 * float(eq.mean()), 3),
        "reference_wav": ref_note,
        "vram": rt.vram,
    }
    print(json.dumps(res, indent=2), flush=True)
    (ROOT / "results" / f"results_host_exact_{args.mode}.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
