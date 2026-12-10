"""Session metrics: step latency, ring occupancy, underruns, xruns."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def pct(a: np.ndarray, p: float) -> float:
    return float(np.percentile(a, p)) if a.size else 0.0


def describe(a: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 2),
        "p50": round(pct(a, 50), 2),
        "p95": round(pct(a, 95), 2),
        "p99": round(pct(a, 99), 2),
        "max": round(float(a.max()), 2),
        "over45": int((a > 45.0).sum()),
    }


class SessionMetrics:
    def __init__(self, cap: int = 300_000):
        self.steps = np.zeros(cap, np.float64)
        self.in_fill = np.zeros(cap, np.float64)
        self.out_fill = np.zeros(cap, np.float64)
        self.n = 0
        self.started = time.perf_counter()
        # counters written from the audio callback
        self.underrun_frames = 0
        self.overrun_frames = 0
        self.xrun_events = 0
        self.callback_blocks = 0
        self.callback_max_ms = 0.0
        self._cb_t0 = 0.0
        self._marked = None

    # ---- measurement window ------------------------------------------
    def mark(self) -> None:
        """Ignore startup underruns: counters are reported as deltas."""
        self._marked = (self.underrun_frames, self.overrun_frames,
                        self.xrun_events, self.callback_blocks)

    # ---- callback side (must stay allocation-free) -------------------
    def note_cb(self, ms: float) -> None:
        if ms > self.callback_max_ms:
            self.callback_max_ms = ms
        self.callback_blocks += 1

    def cb_begin(self) -> None:
        self._cb_t0 = time.perf_counter()

    def cb_end(self) -> None:
        dt = (time.perf_counter() - self._cb_t0) * 1e3
        if dt > self.callback_max_ms:
            self.callback_max_ms = dt
        self.callback_blocks += 1

    # ---- worker side --------------------------------------------------
    def add_step(self, ms: float, in_frames: int, out_frames: int) -> None:
        if self.n < self.steps.size:
            self.steps[self.n] = ms
            self.in_fill[self.n] = in_frames
            self.out_fill[self.n] = out_frames
            self.n += 1

    def summary(self, samplerate: int = 48000) -> dict:
        s = self.steps[:self.n]
        u, o, x, b = self.underrun_frames, self.overrun_frames, self.xrun_events, self.callback_blocks
        if self._marked is not None:
            u -= self._marked[0]
            o -= self._marked[1]
            x -= self._marked[2]
            b -= self._marked[3]
        return {
            "steps": describe(s),
            "in_fill_frames": describe(self.in_fill[:self.n]),
            "out_fill_frames": describe(self.out_fill[:self.n]),
            "underrun_frames": u,
            "overrun_frames": o,
            "xrun_events": x,
            "callback_blocks": b,
            "callback_max_ms": round(self.callback_max_ms, 2),
            "wall_seconds": round(time.perf_counter() - self.started, 2),
            "realtime_ratio": round(
                float(s.sum()) / 1e3 / max(1e-9, time.perf_counter() - self.started), 4
            ) if s.size else None,
            "samplerate": samplerate,
        }


def write_json(path: str | Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
