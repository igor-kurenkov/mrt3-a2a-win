"""Find the first frame where eager and graph diverge."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host.engine_rt import FRAME, RealtimeEngine  # noqa: E402
from host.verify_exact import reset_eager  # noqa: E402

import soundfile as sf  # noqa: E402

wav, sr = sf.read(str(ROOT / "audio" / "input.wav"), dtype="float32")
rt = RealtimeEngine(mode=sys.argv[1] if len(sys.argv) > 1 else "quality")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 60


def feed(i):
    off = (i * FRAME) % (wav.shape[0] - FRAME)
    return wav[off:off + FRAME]


reset_eager(rt, 11)
E, ET, EC = [], [], []
for i in range(N):
    y = rt.eng.process(feed(i))
    E.append(y.copy())
    ET.append(rt.eng.s_frame[0].cpu().numpy().copy())
    EC.append(rt.eng.last_tokens.cpu().numpy().copy())

rt.reset()
G, GT, GC = [], [], []
for i in range(N):
    y, ms = rt.step_timed(feed(i))
    G.append(y.copy())
    GT.append(rt.tokens.copy())
    GC.append(rt.last_codes[0, -2].cpu().numpy().copy())

for i in range(N):
    da = float(np.abs(E[i] - G[i]).max())
    dt = int((ET[i] != GT[i]).sum())
    dc = int((EC[i] != GC[i]).sum())
    if da > 1e-7 or dt or dc:
        print(f"first divergence: frame {i} audio {da:.6g} tokens {dt}/12 codes {dc}/8")
        break
else:
    print(f"identical for {N} frames")

print("last frame audio maxdiff", float(np.abs(E[-1] - G[-1]).max()))
