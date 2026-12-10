# MRT3 A2A on Windows and RTX 4060 Ti 16 GB: verification and quantization results

## Verdict

**Yes, MRT3 A2A runs on Windows on an RTX 4060 Ti 16 GB in real time — but only
as an optimized PyTorch/CUDA variant, not "as is".**

| Mode | p50 | p95 | p99 | max | VRAM alloc/reserved | Quality (teacher-forced) |
|---|---:|---:|---:|---:|---:|---|
| bf16, LM graph | 53.26 | 54.84 | — | 55.51 | 4.9 / 6.2 GB | reference |
| **int4 big, depth bf16, all graphs** | **33.95** | **37.48** | **38.27** | **40.08** | 6.28 / 6.63 GB | top-1 83.7%, KL 0.027 |
| int4 big+depth, all graphs | 28.19 | 29.46 | 29.97 | 31.11 | 6.33 / 6.68 GB | top-1 71.5%, KL 0.109 |

A frame is 40 ms (25 fps). Quality mode fits with ~6 ms of headroom at p50 and
~2.5 ms at p95; depth mode has ~12 ms of headroom and a noticeably tighter tail.
bf16 does not keep up (18.8 fps; an earlier run on torch 2.11 gave 56.6/58.1 ms,
17.7 fps).

A minimal Windows host was also verified on a live driver (WASAPI exclusive,
SADES Dazzle): lowlatency mode — 30.2 ms p50 / 33.7 ms p95, **0 underruns in
30 s**; end-to-end estimate 175–193 ms including the queue and the drivers.
Details in §6.

Key conclusions:

1. The MLX core does not need to be ported: it is macOS-only, `.mlxfn` does not
   run on CUDA. The base is the PyTorch port
   `magenta-community/magenta-realtime-3` (code Apache-2.0, weights CC-BY-4.0).
2. The optimal quantization is **weight-only int4, group size 32**
   (`_weight_int4pack_mm`), not int8/FP8. At batch 1–2 the model is bound by
   weight traffic; int8/FP8 kernels on skinny GEMV are either slower than bf16 or
   unsupported on Ada in the required mode.
3. The main accelerator after int4 is **CUDA graphs on all three stages**. They
   take 41.5 → 34.0 ms. The decoder had to be rewritten into a graph-safe state
   for this.
4. After int4 we are bound not by bits but by the serialization of hundreds of
   small kernels: the LM still takes 26 ms per frame. The next lever is
   fusion/compile, not more aggressive quantization.

## 1. What was tested and on what

- Hardware: RTX 4060 Ti 16 GB (Ada, sm_89), Windows.
- Stack: Python 3.10, PyTorch 2.14.1+cu130, torchao 0.18.0, CUDA 13.0. Early
  measurements used torch 2.11+cu128; all comparisons were made within one run.
- Model: PyTorch port of MRT3 (big + depth) 4.30 GB bf16 + SpectroStream decoder
  0.23 GB.
- A2A contract: 48 kHz stereo, 40 ms frame (1920 samples), 12-frame encoder
  window, RVQ input of 8 levels, 12 codebooks on the output, 12 sequential steps
  of the depth transformer, decoder with 1-frame lookahead.
- We did not test "paper" arithmetic: we loaded the weights, built the streaming
  loop, generated audio and measured p50/p95 over 200–300 frames.

## 2. Budget and latency

- 25 fps → 40 ms per frame. Anything longer first eats the headroom (the
  12-frame window = 480 ms of context) and then causes an underrun.
- Algorithmic latency: the LM takes the code of the previous frame (`[-2]`), the
  decoder starts with a dropped lookahead frame — on the order of 1–2 frames
  (40–80 ms) plus ~34 ms of processing. That is ~100–120 ms from input to the
  corresponding output, without the audio buffer. It is not "40 ms": acceptable
  for accompaniment, not for playing in unison.
- That is why the tail latency matters as much as the average: a 55 ms frame
  takes 15 ms out of the headroom.

## 3. Results

### 3.1. Contribution of the optimizations (A/B within one run)

| Step | p50 before | p50 after | Δ |
|---|---:|---:|---:|
| bf16 → int4 big (LM in a graph) | 53.26 | 41.20 | −12.1 ms (−23%) |
| + encoder graph (eager decoder) | 42.58 | 38.13 | −4.5 ms |
| + decoder graph (both codecs in graphs) | 41.52 | 33.95 | −7.6 ms |
| depth bf16 → int4 (both codecs in graphs) | 33.95 | 28.19 | −5.8 ms |

Absolute values vary 5–10% between runs because of GPU clocks (525 → 2745 MHz);
the Δ within a run is stable. Rows 2–3 are different runs with the same protocol;
row 4 is two clean runs of 300 frames (200 measured after warm-up).

### 3.2. Per-stage breakdown (quality mode, full clocks)

| Stage | p50, ms | Share |
|---|---:|---:|
| Encoder: STFT + convolutions (graph) | 2.78 | 8% |
| LM: big int4 + depth bf16 (graph) | 26.12 | 76% |
| Decoder: convolutions + iSTFT (graph) | 4.69 | 14% |
| D2H audio | 0.19 | 1% |
| Total GPU (including event overhead) | 34.43 | 100% |

In depth mode: encoder 2.76, **LM 20.29**, decoder 4.70, D2H 0.16, total 28.16.
All of the savings are in the LM.

### 3.3. VRAM and stability

- 6.28 GB allocated / 6.63 GB reserved (quality); 6.33 / 6.68 GB (depth). Out of
  16 GB — with plenty of headroom.
- Clean run of 300 frames (200 measured): p50 33.95, p95 37.48, p99 38.27, max
  40.08; not a single frame above 45 ms.
- Spread between runs: p50 34–39 ms if the GPU has not reached its clocks or
  background load interferes. Production needs warm-up and thread priority.
- The loop is sensitive to CPU background load: a parallel process (file reads +
  Python) raised p95 to 54 ms. The host needs a dedicated audio thread
  (MMCSS/ASIO) and minimal background load.

## 4. Quantization: why int4, not int8/FP8

First, why weight-only. At batch 1–2 and a context length of ~12 the model does
GEMV: little arithmetic, lots of weights. Activations are tiny, quantizing them
gains nothing and adds dequant overhead. So W4A16 (int4 weights, bf16
activations) is the right class.

Format choice on Ada:

| Format | What we measured | Conclusion |
|---|---|---|
| int8 | `_int_mm` requires m>16 — unavailable at b=1/2; `_weight_int8pack_mm`/torchao int8: relerr ~0.9%, but 0.15–0.5× of bf16 on skinny GEMV | Slower than bf16 — not suitable |
| FP8 | per-tensor `_scaled_mm`: relerr ~3.8%, 1.2–4.7× only on large matmuls; rowwise/blockwise is unsupported on Ada (`Invalid scaling configuration`, `CUBLAS_STATUS_NOT_SUPPORTED`; blockwise needs CUDA ≥12.9 and still fails) | No gain on GEMV, scaling is limited |
| int4 | `_weight_int4pack_mm`, gs=32: 2–8× in microbenchmarks, weight relerr ~7.9% | 4× less traffic + a fast kernel → the best option |
| FP4/NVFP4 | Blackwell only (sm_100+), no FP4 tensor cores on Ada | Unavailable on the 4060 Ti |

Details:

- **Group size 32** — the best quality; 64/128 are slightly worse and not faster.
- End-to-end: int4/bf16 = 0.77 per frame; LM 42.2 → 27.6 ms in the first run.
- **Why not go further**: after int4 the LM (26 ms) is no longer bandwidth-bound —
  traffic is about 1.7 GB per frame (≈9 ms at 186 GB/s), the rest is hundreds of
  small kernels and 12 sequential depth steps. That is why depth-int4 saves 5.8 ms
  in the LM but is already the limit for quantization; the next step is
  fusion/compile.
- **What could be improved**: GPTQ/AWQ (calibration, better quality at the same
  4 bits); quantize only the depth FFN (a medium mode); NF4/double-quant were not
  tested — there is no ready fast kernel for our GEMV.
- int8/FP8 are not "bad" formats, they simply do not fit this regime (batch 1–2,
  Ada, skinny GEMV). At large batch FP8 would be interesting.

## 5. Quality

Teacher-forced on 40 frames of real audio, compared with bf16:

| Configuration | top-1 | top-5 overlap | KL | y-cos |
|---|---:|---:|---:|---:|
| big int4, depth bf16 | 83.7% | 0.85 | 0.0272 | 0.9962 |
| big+depth int4 | 71.5% | 0.734 | 0.1087 | 0.9962 |

- This is agreement with bf16, not absolute "correctness" of the notes.
- A free run diverges (6.6% agreement) — normal for chaotic autoregression; that
  is why the metric is teacher-forced.
- y-cos 0.9962 in both cases: depth does not affect the big model's output but
  noticeably affects the token distribution.
- Listen: `audio/out_bf16.wav` (reference), `audio/out_int4_allgraph.wav`
  (quality), `audio/out_int4_allgraph_depthq.wav` (depth-int4).

## 6. Windows host: implemented and verified

- The host is written: `host/` — WASAPI exclusive through PortAudio, separate
  input/output streams, MMCSS "Pro Audio" in the callbacks, lock-free SPSC rings,
  the engine in a dedicated thread with `THREAD_PRIORITY_HIGHEST`.
- One CUDA graph for all three stages (encoder + conditioning + LM + decoder);
  the encoder window lives on the GPU and shifts inside the graph; per frame —
  one replay, one pinned H2D of 15 KB, one pinned D2H of 15 KB and one event
  wait.
- Bit-exact with eager: 300 frames, audio maxdiff 0.0, tokens 100%.

Measurements (SADES Dazzle, exclusive, 48 kHz stereo, block 480):

| Configuration | p50 | p95 | underruns in 30 s |
|---|---:|---:|---:|
| lowlatency, wav→output, queue 3 | 30.2 | 33.7 | 0 |
| lowlatency, mic→output, queue 4 | 30.2 | 34.6 | 0 (0 overrun) |
| quality, wav→output, queue 2 | 35.7 | 41.8 | 20 ms |
| quality, wav→output, queue 3 | 37.4 | 42.2 | 150 ms |

- Driver: input 12.0 ms, output 12.7 ms (separate streams; a duplex
  `sd.Stream` on this endpoint pair gave 24/34 ms).
- End-to-end: **193 ms** (file) / **175 ms** (microphone) — queue 80–110 ms, one
  algorithmic frame 40 ms, processing 30 ms, drivers 25 ms.
- Quality mode is marginal on this machine: the GIL on 10-ms PortAudio callbacks
  under background load raises p50 to 36–39 ms. **Lowlatency is the working
  configuration**, with ~6–9 ms of headroom to the deadline.
- The physical loopback has not been measured yet: it needs an output→input
  cable. The harness is ready and verified with a self-test:
  `python -m host.app latency --out 26 --in 27` (or `.\host\loopback.ps1`), see
  `host/LOOPBACK.md`.
- Not verified: a 30-minute session (30 s so far) and thermal throttling during
  it.
- **Latency** ~100–120 ms algorithmically + buffers and drivers = 175–193 ms;
  this is accompaniment, not playing in unison.
- **Licenses**: code Apache-2.0, weights CC-BY-4.0 (attribution), the Magenta
  brand may not be used.
- **Risks**: clock variation/background processes (mitigated by warm-up and
  priorities), thermal throttling in long sessions (not tested), int4 quality
  (listen).

## 7. Plan

1. ~~Minimal Windows host + real audio driver~~ — done: 30-second sessions,
   0 underruns in lowlatency. Remaining: cable loopback and a 30-minute session.
2. Move the audio path out of Python (C++/Rust host) — bring quality mode back
   into budget and remove the GIL jitter.
3. GPTQ/AWQ for big/depth; repeat teacher-forced and blind listening.
4. Medium mode: int4 only in the depth FFN, attention bf16.
5. Optional: fusion/compile for the LM, a Pinokio launcher for packaging.

## 8. Files

- `host/` — Windows host: `engine_rt.py` (one CUDA graph), `audio_io.py`
  (WASAPI/MMCSS), `app.py` (CLI `list/render/live/latency`), `rings.py`,
  `metrics.py`, `verify_exact.py`; plan and numbers in `host/PLAN.md`.
- `probe/probe_int4_allgraph.py` — the final pipeline (env: `DEPTH_INT4`,
  `FRAMES`, `WARM`, `PROFILE`).
- `results/results_int4_allgraph.json`, `results/results_int4_allgraph_depthq.json`,
  `results/results_stages_int4_allgraph_prof.json`,
  `results/results_stages_int4_allgraph_depthq_prof.json`.
- `results/results_host_exact_quality.json`, `results/results_host_live_*.json` —
  exactness and the host's live sessions.
- `audio/out_bf16.wav`, `audio/out_int4_allgraph.wav`,
  `audio/out_int4_allgraph_depthq.wav`, `audio/input.wav`.
- Logs: `logs/probe_int4*.log`, `logs/host_verify_exact.log`.
