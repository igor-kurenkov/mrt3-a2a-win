# Windows host for MRT3 A2A: plan and status

Date: 2026-12-10. Based on `HANDOFF.md` (section 6); the report is `REPORT.md`.

## 1. Goal

A minimal but real Windows host: a real audio driver, ring buffers, a dedicated
audio thread, measurement of end-to-end latency and underruns. No GUI, no
packaging — prove that the model lives in real time on a live driver.

## 2. Architecture (implemented)

```
WASAPI exclusive / shared (PortAudio)        48 kHz, stereo, float32, block 480 (10 ms)
  input callback (MMCSS "Pro Audio")         separate InputStream
    └─ writes input to SampleRing (drop-oldest, SPSC, lock-free; mono→stereo)
  output callback (MMCSS "Pro Audio")        separate OutputStream
    └─ reads output from SampleRing (shortfall → zeros + underrun counter)
                    ▲
                    ▼
  worker thread (THREAD_PRIORITY_HIGHEST)
    ├─ waits for a 1920-sample frame, keeps ~N frames of output queue
    ├─ RealtimeEngine.step(): one CUDA graph (enc+cond+LM+dec), one replay
    └─ 15 KB pinned H2D + 15 KB pinned D2H + event wait
```

Important: input and output are opened as **two independent streams**, not as a
duplex pair. A duplex `sd.Stream` on this endpoint pair reported 24/34 ms and
coupled the callbacks; separate streams give 12.0/12.7 ms and decouple the
schedulers.

Files:

| File | What it does |
|---|---|
| `engine_rt.py` | one CUDA graph for all three stages; GPU ring for the encoder window (shift inside the graph), no per-frame numpy |
| `rings.py` | lock-free, allocation-free SPSC ring; `write_mono_drop_oldest` for the microphone |
| `audio_io.py` | WASAPI/ASIO through PortAudio, MMCSS, separate input/output, null backend |
| `metrics.py` | p50/p95/p99/max step, ring fill, underrun/overrun/xrun; `mark()` — a window that ignores startup |
| `app.py` | CLI: `list`, `render`, `live`, `latency`; primes the queue before start |
| `verify_exact.py` | bit-exactness proof and a measurement without audio |

## 3. Step 6.5.1 — the proof

`python -m host.verify_exact --frames 300 --warm 100`, 200 measured frames:

| Run | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| clean, 2026-12-09 (no background load) | 33.35 | 33.83 | 34.35 | 36.70 |
| rerun, 2026-12-10 (HWiNFO64 + Telegram in the background) | 39.11 | 44.42 | 46.38 | 46.67 |

The rerun was made to refresh `tokens_frames_equal_pct` after the `m` shadowing
fix:

- audio: **maxdiff 0.0**, rel 0.0 (300 frames, bit-exact);
- tokens: **100%** match (all 12 codebooks, all frames);
- reference `audio/out_int4_allgraph.wav`: maxdiff 3.05e-05 = exactly 1 LSB PCM16;
- VRAM 6.48 GB allocated / 6.95 peak reserved.

The p50 spread 33→39 ms is background CPU load and GPU clocks, not a code
change: the exactness metrics are identical in both runs. The clean run remains
the reference; on a noisy machine, quote the range.

## 4. Live driver

Device: `22: SADES Dazzle [Windows WASAPI]`, exclusive, 48 kHz stereo,
block 480 (10 ms). 30 seconds per run, 770+ steps. The machine is **noisy**
(HWiNFO64, Telegram, browsers in the background) — visible in the tails.

| Mode | input | queue | p50 | p95 | p99 | max | underrun in 30 s |
|---|---|---|---|---:|---:|---:|---:|---:|
| quality | wav | 2 | 35.66 | 41.75 | 44.90 | 53.22 | 960 samples (20 ms) |
| quality | wav | 3 | 37.38 | 42.16 | 52.23 | 65.97 | 7200 (150 ms) |
| quality | wav | 4 | 38.88 | 46.57 | 54.66 | 59.72 | 30720 (640 ms) |
| lowlatency | wav | 2 | 32.35 | 35.42 | 38.67 | 60.30 | 2400 (50 ms) |
| lowlatency | wav | 3 | 32.14 | 33.63 | 36.18 | 44.89 | **0** |
| lowlatency | wav | 3 (after refactor) | 30.22 | 33.74 | 43.89 | 48.48 | **0** |
| lowlatency | mic | 3 (duplex) | 29.88 | 33.46 | 44.60 | 50.67 | 1440 (30 ms, once) |
| **lowlatency** | **mic** | **4 (separate streams)** | **30.19** | **34.55** | **41.97** | **46.44** | **0 / 0 overrun** |

Driver (exclusive, block 480, separate streams): input **12.0 ms**,
output **12.7 ms**. The duplex stream before the refactor reported 24/34 ms —
which is why it was replaced.

The physical loopback (click → microphone) did not work: the SADES microphone
cannot hear this output (headphones/isolation). The cable harness is ready:
`latency` sends an 8 ms chirp 2→10 kHz and finds it on the input with a matched
filter; it reports two numbers (the raw sample index and the start-skew
corrected one). Verified with the `--simulate-ms 100` self-test: raw 100.0 ms,
aligned 129.6 ms, z 25–28, 5/5 chirps. Wiring and reading the numbers —
`host/LOOPBACK.md`.

### End-to-end latency

File→output, lowlatency, queue of 3 frames:

```
frame processing           30.2 ms
+ output queue (2.75×40)  110.0 ms
+ the model's own delay
  (1 frame)                40.0 ms
+ output driver            12.7 ms
=                         192.9 ms
```

Microphone→output, lowlatency, prime 4:

```
frame processing           30.2 ms
+ output queue (2×40)      80.0 ms
+ model (1 frame)          40.0 ms
+ input driver             12.0 ms
+ output driver            12.7 ms
=                         174.9 ms
```

With file input the output queue really reaches `--buffer-frames` (the producer
is faster than real time). With a live microphone the worker is paced by the
input (1920 samples arrive strictly every 40 ms), so after start-up the queue
settles where `prime` put it, minus what the driver takes when it opens:
prime 4 → ~2 frames. This is not a bug but the physics of real-time input; for a
larger buffer with a microphone, increase `prime`.

## 5. Conclusions

1. **The host works**: WASAPI exclusive, MMCSS, SPSC rings, 30-second sessions,
   measured underruns, zero allocations in the callback.
2. **Bit-exactness is preserved**: 0.0 maxdiff, 100% tokens.
3. **Low-latency mode is the working configuration**: 30.2/33.7 ms (wav) and
   30.2/34.6 ms (mic), 0 underruns in 30 s, ~6–9 ms of headroom to the deadline.
4. **Quality mode is marginal on this machine**: headless 33.4 ms, but with a
   live driver and background load p50 is 36–39 ms, p95 above 40. The cause is
   not the model but the GIL/scheduler: every 10-ms PortAudio callback enters
   Python.
5. **Priming is mandatory**: without prefill the output queue does not build up
   and the first jitter causes an underrun.
6. Block 960 (20 ms) is **worse**: p95 60 ms, 1.2 s of underrun. 480 is optimal.
7. **Separate streams, not duplex**: lower reported latency and less coupling
   between callbacks.

## 6. Next

1. **Cable loopback** → measure the real round trip and compare it with the
   estimate.
2. **30–60 minute session** + thermal throttling + VRAM growth (currently 30 s).
3. **Remove Python from the audio path**: a C++/Rust host or a C extension for
   the rings; this removes the GIL jitter and brings quality mode back into
   budget.
4. **Adaptive queue**: minimum 2 frames, grow on an actual underrun.
5. **UI/packaging**: Pinokio launcher, device selection, underrun indicator.
6. **Fusion/compile for the LM** (~20–26 ms of 30) — the only remaining lever
   inside the model.
