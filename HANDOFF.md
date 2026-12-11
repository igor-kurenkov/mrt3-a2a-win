# HANDOFF: MRT3 A2A on Windows / RTX 4060 Ti 16 GB

A file for a new session. Read it in full plus `REPORT.md`. That is enough to
continue without the chat history.

Date: 2026-12-10. Previous session: agent + user (igork).

---

## 0. TL;DR

**The model and the minimal Windows host both work.**

MRT3 A2A (big + depth) on PyTorch/CUDA fits into real time on a 4060 Ti:

| Mode | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| bf16, LM graph | 53.3 | 54.8 | — | 55.5 |
| **int4 big, depth bf16, all graphs** | **33.95** | **37.48** | **38.27** | **40.08** |
| int4 big+depth, all graphs | 28.19 | 29.46 | 29.97 | 31.11 |

The host (WASAPI exclusive, 48 kHz stereo, block 480, MMCSS, SPSC rings) was
verified with 30-second sessions:

- lowlatency, file→output, queue of 3 frames: 30.2 / 33.7 ms, **0 underruns**;
- lowlatency, microphone→output, queue 4: 30.2 / 34.6 ms, **0 underrun/overrun**;
- end-to-end estimate: **175 ms** (mic) / **193 ms** (file), drivers included.

Quality mode is marginal on this machine (35–39 ms p50 under background load).
Next: cable loopback (`host/LOOPBACK.md`: `.\host\loopback.ps1`), a 30-minute
session, moving the audio path out of Python.
Implementation and numbers — §6.6, `host/PLAN.md`.

---

## 1. What is where

Working directory: `C:\Users\igork\Documents\Default Project\mrt3-probe`

```
mrt3-probe/
  REPORT.md                     final report (with numbers)
  HANDOFF.md                    this file
  audio/                        input.wav + 3 reference WAVs (listening)
  code/mrt3_torch/              PyTorch port (DO NOT change without a reason)
    engine.py                   A2AEngine: state, process, capture, _lm_step
    mrt3.py                     Dense, Attention, depth_logits_step
    spectrostream.py            streaming decoder + _s_istft + state dict
    spectrostream_encoder.py    stft_forward, forward_features, rvq_encode
    convert.py                  weight conversion
  host/                         Windows host: engine_rt, audio_io, app, rings, metrics
  host/PLAN.md                  host plan, architecture and results
  logs/                         run logs
  out/                          generated files (not in git)
  probe/                        probe_*.py, qbench*.py, download.py
  results/                      raw JSON and per-frame latencies
  weights/                      NOT IN THE REPO (see section 2)
  .venv/                        NOT IN THE REPO
```

Environments:
- `C:\Users\igork\Documents\Default Project\mrt3-probe-cu130\.venv` — **the
  working one**: torch 2.14.1+cu130, torchao 0.18.0, CUDA 13.0. All final numbers
  come from here.
- `C:\Users\igork\Documents\Default Project\mrt3-probe\.venv` — old
  (torch 2.11+cu128), kept for history only.

Weights (4.5 GB, not committed):
- `weights/mrt3_base.safetensors` (4.30 GB) — big + depth
- `weights/spectrostream.safetensors` (0.23 GB) — codec
- Source: `magenta-community/magenta-realtime-3` on Hugging Face.
  Code Apache-2.0, weights CC-BY-4.0 (attribution required; the Magenta brand may
  not be used). Exact pinned revisions and the log of upstream checks: see
  `UPSTREAM.md`.

---

## 2. How to run (sanity check that everything is alive)

```powershell
Set-Location "C:\Users\igork\Documents\Default Project\mrt3-probe"
$py = "C:\Users\igork\Documents\Default Project\mrt3-probe-cu130\.venv\Scripts\python.exe"

# quality mode (big int4, depth bf16), 200 measured frames out of 300
$env:DEPTH_INT4="0"; $env:FRAMES="300"; $env:WARM="100"; $env:LAT_DUMP="1"
& $py probe\probe_int4_allgraph.py

# low-latency (big+depth int4)
$env:DEPTH_INT4="1"
& $py probe\probe_int4_allgraph.py

# per-stage breakdown (CUDA events)
$env:DEPTH_INT4="0"; $env:FRAMES="120"; $env:WARM="100"; $env:PROFILE="1"
& $py probe\probe_int4_allgraph.py
```

Expected (~3 s to load, ~40 s per run): `all_graph p50 ≈ 34` (quality) / `≈ 28`
(depth), `tokens_equal_pct 100`, `audio_maxdiff 0.0`, `vram_allocated ≈ 6.3 GB`.

**Important:** do not run anything in parallel before measuring. A background CPU
process raised p95 from 37 to 54 ms. The GPU must reach its clocks (525 → 2745
MHz): that is why `WARM=100`.

---

## 3. Raw results

| File | Contents |
|---|---|
| `results/results_int4_allgraph.json` | quality: normal vs all_graph, VRAM, bit-exactness |
| `results/results_int4_allgraph_depthq.json` | same for big+depth int4 |
| `results/results_stages_int4_allgraph_prof.json` | enc/lm/dec/d2h/gpu_total (p50/p95/p99/max) |
| `results/results_stages_int4_allgraph_depthq_prof.json` | same, depth-int4: LM 26.12 → 20.29 |
| `results/results_int4_quality.json` | teacher-forced top-1/top-5/KL/y-cos |
| `results/results_int4_enc.json` | encoder graph integration |
| `results/results_int4.json`, `results/results.json` | early int4 / bf16 baselines |
| `results/lat_int4_allgraph.json`, `results/lat_int4_allgraph_depthq.json` | per-frame latencies |

Key numbers:
- bf16 baseline: process 56.6/58.1 ms; LM 42.5, enc 7.1, dec 8.4; VRAM 4.93/6.19.
- Practical GPU bandwidth: 186–189 GB/s (not the 288 on the spec sheet).
- Quality breakdown (full clocks): enc 2.78, LM 26.12, dec 4.69, D2H 0.19,
  gpu_total 34.43.
- depth-int4 breakdown: enc 2.76, LM 20.29, dec 4.70, D2H 0.16, total 28.16.
- Quality of big-int4 vs bf16: top-1 83.7%, top-5 0.85, KL 0.0272, y-cos 0.9962.
- big+depth-int4: top-1 71.5%, top-5 0.734, KL 0.1087, y-cos 0.9962.
- VRAM: 6.28–6.33 GB allocated, 6.63–6.68 GB reserved out of 16.

---

## 4. Decisions taken (do not revisit without a reason)

1. **Do not port MLX.** `.mlxfn` does not run on CUDA and the upstream host is
   macOS-only. The base is the PyTorch port
   `magenta-community/magenta-realtime-3` (token-exact with JAX).
2. **Weight-only int4 (W4A16), group size 32**, `_weight_int4pack_mm` +
   `torchao.groupwise_affine_quantize_tensor`. int8 and FP8 were measured and are
   worse — see §5.
3. **CUDA graphs on all three stages.** This is the main accelerator
   (41.5 → 34.0 ms). The decoder was rewritten into a graph-safe state for it.
4. **Two product modes:** quality (big int4 + depth bf16) and low-latency
   (big + depth int4). Start with quality.
5. **A Rust/C++ host will not speed the model up** (it is GPU-bound). It is only
   needed for audio/packaging — and not at this stage.

---

## 5. Quantization: why int4/gs=32 (the ready answer to "why not int8/FP8")

The model is **weight-traffic-bound**, not FLOPs-bound: batch 1–2, context ~12,
GEMV shape. Activations are tiny — quantizing them is pointless.

| Format | Measurement | Conclusion |
|---|---|---|
| int8 | `_int_mm` requires m>16; `_weight_int8pack_mm`/torchao: relerr ~0.9%, but 0.15–0.5× of bf16 | slower than bf16 |
| FP8 | per-tensor `_scaled_mm`: relerr ~3.8%, 1.2–4.7× only on large matmuls; rowwise/blockwise is unsupported on Ada (`Invalid scaling configuration`, `CUBLAS_STATUS_NOT_SUPPORTED`; blockwise needs CUDA ≥12.9 and still fails) | does not pay off on GEMV |
| int4 | 2–8× in microbenchmarks, weight relerr ~7.9% at gs=32 | the best option |
| FP4/NVFP4 | Blackwell only (sm_100+) | not available on Ada |

gs=32 is the best for quality; 64/128 are slightly worse and not faster.
Quantization will not help further: after int4 the traffic is ~1.7 GB/frame
(≈9 ms at 186 GB/s), the rest is hundreds of small kernels. The next lever is
fusion/compile, and GPTQ/AWQ for quality.

---

## 6. TASK: the minimal Windows host

### 6.1. What already exists

`probe/probe_int4_allgraph.py` contains a working single-frame flow: input
emulation → `g_enc.replay()` → setting `eng.s_cond`/`s_forced` →
`eng.graph.replay()` → `g_dec.replay()` → copying audio to the CPU. That is the
reference. The host is a wrapper around it, but **without per-frame numpy and
without avoidable synchronizations**.

Known places to redo in the host:
- `np.concatenate` per frame → a GPU ring tensor of fixed size
  `ENCODER_WINDOW * FRAME`, written by slice.
- `.cpu().numpy()` per frame → `copy_` into a preallocated pinned buffer + one
  synchronization per frame (or double buffering).
- Warm-up: the first frame is dropped, `_tail` is zeroed, `_warm = 4`
  (`DECODER_LOOKAHEAD * TOTAL_TIME_STRIDE`). This is already fixed — do not break
  it.

### 6.2. Architecture (the minimum to write)

```
[WASAPI exclusive / ASIO, 48 kHz, stereo, float32]
   audio callback thread (MMCSS "Pro Audio", high priority)
        ├── push input samples into the input ring (lock-free, SPSC)
        └── pop output samples from the output ring; on shortfall — silence + underrun counter
                    ▲
                    │  (atomic indices, no mutexes in the callback)
                    ▼
   worker thread (the GIL is free during CUDA calls)
        loop: wait until the input ring has ≥ FRAME samples
              → GPU step (as in the probe)
              → result into the output ring
```

Requirements:
- No allocation, no locks, no logging in the audio callback.
- No `torch.*` calls from the audio callback at all.
- A ring buffer on fixed-size numpy arrays, indices via `threading`-free
  primitives (`ctypes` + `Interlocked` semantics, or plain ints in CPython —
  sufficient because of the GIL, but the callback must still not take a `Lock`).
- Metrics: underrun/overrun counters, a step-time histogram, p50/p95 per session.

### 6.3. What to use

- `sounddevice` (PortAudio): `sd.RawStream` + `WasapiSettings(exclusive=True)`,
  `blocksize` = 256/480/960, `latency='low'`. Verify the device supports 48 kHz
  stereo in exclusive mode.
- ASIO — through the same `sounddevice` if an ASIO driver is present
  (`sd.AsioSettings`). Not required for the MVP.
- MMCSS: `ctypes.windll.avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ...)`.
- Process: `SetPriorityClass(HIGH_PRIORITY_CLASS)`, worker thread
  `THREAD_PRIORITY_HIGHEST` (not REALTIME, or the system can hang).

### 6.4. Acceptance criteria (MVP)

1. 30 minutes of continuous session, **0 underruns**, 0 overruns.
2. End-to-end latency measured with a loopback (click on output → record on
   input): expect ~100–130 ms, of which ~34 ms is processing.
3. Step `p95` ≤ 38 ms over the session (quality mode), with no frame above 45 ms.
4. No VRAM growth over the session (check at 30 min — thermal throttling/leaks).
5. Launch with one command: `python -m host.app --device "...\n"`.

### 6.5. Order of work

1. **Headless loop without audio** — move the step from
   `probe/probe_int4_allgraph.py` into `host/engine_rt.py` with a GPU ring buffer
   (no per-frame numpy). Verify: the same 34 ms and bit-exact vs the probe.
2. **Loopback harness** (files → ring → files), measure that the ring adds no
   latency and loses no samples.
3. **WASAPI exclusive** through `sounddevice`, first a "monitor" (input →
   output without the model), then with the model.
4. **Metrics and protection**: underrun policy (silence vs repeating the last
   frame), session log.
5. **MVP UI**: the console is enough (`--device`, `--mode quality|lowlatency`,
   counters). GUI later.

Estimate: 3–5 days for steps 1–4, if you do not fight the drivers.

### 6.6. Status: implemented and measured (2026-12-10)

Code in `host/`; details and fresh numbers in `host/PLAN.md`.

| File | Role |
|---|---|
| `host/engine_rt.py` | `RealtimeEngine`: one CUDA graph enc+cond+LM+dec, GPU encoder window with the shift inside the graph, pinned 15 KB H2D/D2H, one event wait per frame; `reset/step/step_timed` |
| `host/rings.py` | numpy SPSC ring; `write_drop_oldest`, `read_into`, `read_frame`, `write_mono_drop_oldest` |
| `host/audio_io.py` | WASAPI exclusive/shared, MMCSS, separate InputStream/OutputStream, null backend |
| `host/metrics.py` | session metrics + `mark()` (ignores startup xruns) |
| `host/app.py` | CLI `list/render/live/latency`; primes the queue before start |
| `host/verify_exact.py` | bit-exactness proof against eager |
| `host/LOOPBACK.md` | cable loopback: wiring, settings, reading the numbers |
| `host/loopback.ps1` | wrapper: `.\host\loopback.ps1 -Out 26 -In 27` |
| `host/PLAN.md` | architecture, numbers, conclusions |

Key results (30-second sessions, SADES Dazzle, exclusive):

| Configuration | p50 | p95 | underrun |
|---|---:|---:|---:|
| lowlatency, wav→output, queue 3 | 30.22 | 33.74 | 0 |
| lowlatency, mic→output, queue 4 | 30.19 | 34.55 | 0 (0 overrun) |
| quality, wav→output, queue 2 | 35.66 | 41.75 | 20 ms |
| quality, wav→output, queue 3 | 37.38 | 42.16 | 150 ms |

- Driver (exclusive, block 480): input 12.0 ms, output 12.7 ms.
- End-to-end estimate: **175 ms** (mic) / **193 ms** (wav), including the queue,
  one algorithmic frame and the drivers.
- Bit-exactness after moving into `engine_rt`: 300 frames, audio maxdiff 0.0,
  tokens 100% (`results/results_host_exact_quality.json`).
- VRAM 6.48 GB allocated / 6.95 peak reserved, stable for 30 s.

Commands:

```powershell
$py = "C:\Users\igork\Documents\Default Project\mrt3-probe-cu130\.venv\Scripts\python.exe"
$env:PYTHONPATH = "C:\Users\igork\Documents\Default Project\mrt3-probe"

& $py -m host.app list --all
& $py -m host.app live --out 22 --input-wav audio\input.wav --seconds 30 `
      --mode lowlatency --blocksize 480 --buffer-frames 3
& $py -m host.app live --out 22 --in 23 --seconds 30 `
      --mode lowlatency --blocksize 480 --buffer-frames 4
& $py -m host.verify_exact --frames 300 --warm 100
& $py -m host.app latency --out 26 --in 27 --seconds 15   # cable
```

What remains from the §6.4 criteria:

1. 30 minutes: only 30 s so far; 0 underruns achieved in lowlatency.
2. Loopback: the harness is ready and verified (`--simulate-ms 100` → raw
   100.0 ms); plug in the cable and follow `host/LOOPBACK.md`.
3. p95 ≤ 38 ms: lowlatency yes (33.7–34.6), quality no (42–46 with background).
4. VRAM: stable for 30 s, 30 minutes not verified.
5. One command: yes, `live`.

Practical conclusion: **the product mode on this machine is lowlatency**; quality
requires moving the audio path out of Python (the GIL on 10-ms callbacks).

---

## 7. Pitfalls (verified, do not step on them again)

- `Attention.o` is semantically `[out, in]`, and forward does `ctx @ o.t()`.
  Therefore you must pack `pack(o.t())`, not `pack(o)` (q/k/v are the other way
  round).
- Decoder: the original does `st[key] = view_of_cat`, i.e. the state points to a
  tensor created *outside* the graph — the graph freezes it at the capture state.
  It only works with persistent buffers updated in place.
- `_s_conv2d` / `_s_conv_transpose` must read the state **before** updating it
  (cat, then copy). The `t >= ctx` vs `t < ctx` branch is fixed at capture.
- The eager decoder trims 4 output frames on its first call and does not run
  iSTFT; the graph does. So `_tail` must be zeroed after the dropped first replay,
  and `_warm` defaults to 4, not 0.
- Encoder: compare outputs only after `replay()` — otherwise you get a false
  mismatch. The full graph with STFT/FFT is bit-exact (maxdiff 0, codes 96/96).
- Free-running token match (~6.6%) is **not** a quality metric. Only
  teacher-forced top-1/KL/y-cos.
- Run-to-run spread is 5–10% because of clocks. Quote ranges, not a single
  number.
- Measurements over 40 frames are meaningless: the GPU does not reach its clocks.
- `latency_ms()` after `stop()` returns 0: the stream is already closed. Read the
  latency right after `start()` (that is what `app.py` does).
- A duplex `sd.Stream` across different WASAPI endpoints gives 24/34 ms and a
  shared callback; separate `InputStream`/`OutputStream` give 12.0/12.7 and two
  threads.
- The SADES microphone is mono: open the input with `channels=1` and duplicate to
  stereo (`write_mono_drop_oldest`), otherwise `PaErrorCode -9998`.
- With a live microphone `--buffer-frames` is only an upper bound: the worker is
  paced by the input (1920 samples strictly every 40 ms), and the queue settles
  at prime minus what the driver takes at start. With file input the queue
  reaches the target.
- `SampleRing.available()` is in frames; divide by `FRAME` (1920) for 40-ms
  blocks, not by 48000.
- The first run after idle: the GPU sits at 210 MHz, p50 is off by +5–7 ms; warm
  up with 100 frames (`WARM`) and do not measure under background load.
- `verify_exact.py`: do not reuse the name `m` for the minimum of lengths — in
  the old code it overwrote the frame count in `tokens_frames_equal_pct` (0.05%
  while the match was 100%). Fixed.

---

## 8. Latency and licenses (for the product)

- Algorithmic latency: the input lags by 1 frame, lead of 8 frames (320 ms),
  3 structural frames, `virtual_capacity=6144`. Total ~100–120 ms from input to
  the corresponding output + processing. This is accompaniment, not "unison".
- Code Apache-2.0, weights CC-BY-4.0 → attribution in the UI/docs.
- The Magenta brand/name may not be used.
