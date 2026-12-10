# MRT3 A2A on Windows / RTX 4060 Ti 16 GB

PyTorch/CUDA port of Magenta RealTime 3 (audio-to-audio live accompaniment) that
runs in real time on consumer Ada hardware: W4A16 weight quantization
(`_weight_int4pack_mm`, group size 32) plus CUDA graphs on all three stages
(encoder / LM / decoder). Measured 34 ms p50 (quality mode) and 28 ms p50
(low-latency mode) per 40 ms frame. The Windows audio host is implemented as
well: WASAPI exclusive, 0 underruns in 30-second sessions, 175–193 ms
end-to-end estimate with driver buffers.

The model is the PyTorch port
[`magenta-community/magenta-realtime-3`](https://huggingface.co/magenta-community/magenta-realtime-3),
verified token-for-token against the JAX original. Nothing was ported from MLX:
`.mlxfn` only works on macOS.

## Status

| Part | State |
|---|---|
| Model on CUDA, streaming, real time | ✅ done |
| int4 quantization + CUDA graphs | ✅ done, bit-exact with eager |
| Windows host (WASAPI exclusive, ring buffer, MMCSS) | ✅ works, 0 underruns in 30 s |

## Measurements (40 ms budget per frame, 25 fps)

| Mode | p50 | p95 | p99 | max | VRAM |
|---|---:|---:|---:|---:|---:|
| bf16, LM graph | 53.3 | 54.8 | — | 55.5 | 4.9 / 6.2 GB |
| **int4 big + depth bf16, all graphs** | **33.95** | **37.48** | 38.27 | 40.08 | 6.28 / 6.63 GB |
| int4 big + depth, all graphs | 28.19 | 29.46 | 29.97 | 31.11 | 6.33 / 6.68 GB |

Quality against bf16 (teacher-forced, 40 frames): big-int4 — top-1 83.7%,
KL 0.0272, y-cos 0.9962; big+depth-int4 — top-1 71.5%, KL 0.1087.

300 frames, bit-exact: tokens 100%, audio `maxdiff 0.0`.

Host (SADES Dazzle, WASAPI exclusive, block 480):

| Configuration | p50 | p95 | underruns in 30 s |
|---|---:|---:|---:|
| lowlatency, file→output, queue 3 | 30.2 | 33.7 | 0 |
| lowlatency, mic→output, queue 4 | 30.2 | 34.6 | 0 |
| quality, file→output, queue 2 | 35.7 | 41.8 | 20 ms |

End-to-end latency estimate — 175 ms (microphone) / 193 ms (file), including
the output queue, one algorithmic frame and the driver buffers.

## Running

Weights from HF are required (4.5 GB):

```bash
huggingface-cli download magenta-community/magenta-realtime-3 \
  --local-dir weights
```

```powershell
$py = "..\mrt3-probe-cu130\.venv\Scripts\python.exe"

# quality: big int4, depth bf16, all graphs
$env:DEPTH_INT4="0"; $env:FRAMES="300"; $env:WARM="100"
& $py probe\probe_int4_allgraph.py

# low-latency: big + depth int4
$env:DEPTH_INT4="1"
& $py probe\probe_int4_allgraph.py

# live driver: devices and a 30-second session
& $py -m host.app list
& $py -m host.app live --out 22 --input-wav audio\input.wav --seconds 30 `
      --mode lowlatency --blocksize 480 --buffer-frames 3
```

Environment: Python 3.10, torch 2.14.1+cu130, torchao 0.18.0, sounddevice 0.5.6.

## Layout

```
audio/                   input.wav + 3 reference WAVs (listening)
code/mrt3_torch/         PyTorch port of the model
host/                    Windows host: engine_rt, audio_io, app, rings, metrics
host/PLAN.md             host architecture and numbers
host/LOOPBACK.md         cable loopback: wiring, settings, reading the numbers
host/loopback.ps1        wrapper: .\host\loopback.ps1 -Out 26 -In 27
logs/                    run logs
out/                     generated files (not in git)
probe/                   probe_*.py, qbench*.py, download.py
results/                 raw JSON measurements and per-frame latencies
REPORT.md                full report
HANDOFF.md               context handoff: decisions, pitfalls, host results
```

`probe/probe_int4_allgraph.py` — the final pipeline (int4 + all CUDA graphs);
`probe/probe_int4_quality.py` — teacher-forced int4 vs bf16 quality;
`probe/qbench*.py` — int8/FP8/int4 kernel microbenchmarks.
Scripts write results to `results/` and audio to `out/` (both resolved from the
repository root, so they can be run from any directory).

## Documents

- [`REPORT.md`](REPORT.md) — report with methodology, per-stage breakdown,
  quantization comparison and the verdict.
- [`HANDOFF.md`](HANDOFF.md) — context handoff: decisions, pitfalls and host
  results.
- [`host/PLAN.md`](host/PLAN.md) — host architecture, live measurements and
  conclusions.
- [`host/LOOPBACK.md`](host/LOOPBACK.md) — cable loopback: how to wire output
  to input and measure the real path latency.

## Licenses and attribution

- The code of this repository and the derived `code/mrt3_torch/` are
  **Apache-2.0** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Model weights are **CC-BY-4.0** and are not included in the repository.
- The project is not affiliated with Google or Magenta; the name "Magenta" is
  used only to indicate the origin of the model.
