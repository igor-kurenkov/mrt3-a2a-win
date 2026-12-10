# Cable loopback: an honest measurement of the audio path latency

Guide to `python -m host.app latency`. It verifies the path physically rather
than on paper: a chirp goes to the DAC, comes back through a cable into the ADC,
and we measure how long that took.

## What it measures and what it does not

The end-to-end estimate in `live` is the sum of five parts:

```
end_to_end = in_wait + step + out_queue + 40 ms (algorithmic frame)
             + driver_in + driver_out
```

The cable test measures **the last pair**: `driver_out + driver_in` plus the
analog tail (DAC → cable → ADC). The model is not involved — its time (`step`)
and the queues (`in_wait`, `out_queue`) are measured live by the host and stored
in `results_host_live_*.json`.

So the cable replaces the estimated 22–25 ms of driver latency with a measured
number; everything else comes from the live session.

## Hardware

1. **A 3.5 mm stereo jack-to-jack cable** (a regular AUX cable). Mono works too,
   but stereo is safer: the chirp goes to the left channel.
2. **Output and input on the same codec.** On this machine that is the onboard
   Realtek:
   - output: `Line Out` (green jack) or `Headphones`;
   - input: `Line In` (blue jack). The microphone input (pink) also works, but
     it has gain and bias power, so the level has to be tuned.
3. **The SADES USB headset cannot be used for the cable test**: it has no analog
   jacks, the driver and the microphone are inside. If the dongle does expose
   jacks, use them — then the measurement applies to the exact driver the host
   runs on.

## Wiring

```
Realtek Line Out (green) ──── AUX 3.5 mm ────> Realtek Line In (blue)
```

The other option is `Headphones` → `Line In`. The only requirement is that the
output and the input are **different** jacks of the same codec. An HDMI or
DisplayPort output will not work: there is no input counterpart.

## Windows settings (one time)

Control Panel → Sound:

**Recording → Line In → Properties**
- Levels: 40–60 %, `Microphone Boost` = 0 dB;
- Enhancements: turn everything off (noise suppression, AGC, echo cancellation)
  or the chirp will be eaten;
- the "Listen" tab: off (otherwise you get a loop through the headphones).

**Playback → Speakers → Levels**: 20–30 %. Loud is not needed: the host checks
the level and tells you if the signal is too quiet.

No need to enable exclusive mode manually — the host does it itself where it is
supported.

## Devices on this machine

Realtek is visible **only through WDM-KS** (it has no WASAPI endpoints — that is
normal):

| idx | device |
|---|---|
| 26 | Speakers (Realtek HD Audio output) — output |
| 27 | Line input (Realtek HD Audio Line input) — input |
| 28 | Mic input (Realtek HD Audio Mic input) |
| 29 | Headphones (Realtek HD Audio 2nd output) |

Indices can change after a reboot or a driver update, so always list them first:

```powershell
$py = "C:\Users\igork\Documents\Default Project\mrt3-probe-cu130\.venv\Scripts\python.exe"
$env:PYTHONPATH = "C:\Users\igork\Documents\Default Project\mrt3-probe"

& $py -m host.app list --all
```

`list` without `--all` shows WASAPI only, and Realtek is not there.

## Running

```powershell
& $py -m host.app latency --out 26 --in 27 --seconds 15
```

Or with the wrapper from the repository root:

```powershell
.\host\loopback.ps1 -Out 26 -In 27 -Seconds 15
```

Names work instead of indices (substring, case-insensitive):

```powershell
& $py -m host.app latency --out "Realtek HD Audio output" --in "Realtek HD Audio Line input"
```

Useful flags:

| flag | meaning |
|---|---|
| `--seconds` | duration, 10 s by default (one chirp per second) |
| `--blocksize` | 480 (10 ms), the same as the host |
| `--rate` | 0 = 48 kHz, or the device rate if the driver cannot do 48 kHz |
| `--simulate-ms` | self-test without a cable (see below) |
| `--min-z` | detector threshold, 6.0 by default |

Run it 2–3 times. With a cable the medians should agree within ~0.5 ms.

## Self-test without a cable

Before looking for a cable, make sure the tool itself works:

```powershell
& $py -m host.app latency --out 21 --in 23 --seconds 5 --simulate-ms 100
```

This adds a copy of the chirp with a delay of exactly 100 ms to the recorded
signal. Verified on this machine:

```
[latency] clicks 5/5 detected (best z 28.0)
[latency] round trip (aligned to absolute time): n=5 median 129.6 ms (std 0.0)
[latency] raw index median 100.0 ms, start skew +29.6 ms
```

`raw` must be **100.0 ms** (this is pure detector math). If it is not, the
problem is in the code or the environment, not in the cable. `aligned` is larger
by the stream start skew, which is expected.

## Reading the output

With a cable the output looks roughly like this (numbers are an example, not
from this machine):

```
[latency] out=26:... -> in=27:... | 48000 Hz, block 480, in_ch 2
[latency] driver latency: out 10.7 + in 11.3 = 22.0 ms
[latency] input peak -8.2 dBFS, noise floor -71.0 dBFS, clicks 15/15 detected (best z 41.2)
[latency] round trip (aligned to absolute time): n=15 median 24.9 ms (mean 24.9, std 0.2, min 24.6, max 25.2)
[latency] raw index median -5.1 ms, start skew +30.0 ms
[latency] measured vs driver sum: 24.9 vs 22.0 ms (+2.9)
```

- **median round trip** — the answer. On the onboard Realtek expect 20–30 ms.
- **raw index** — the same without start-skew correction. It is always low by
  20–40 ms because the input stream starts before the output stream. This is not
  a measurement error, so do not rely on it.
- **measured vs driver sum** — should be 0 to +10 ms (the analog tail). A
  negative value means the cable is plugged into the wrong place.
- **z** — how far the correlation peak stands above the noise. A real chirp
  gives 15–60, noise gives 3–5.
- **std** — below 1 ms with a cable. Above 5 ms means music or speech is playing
  in the room.

The result is written to `results/results_host_loopback.json` (overwritten on
each run); the recording goes to `out/latency_rec.wav` (listen to it or open it
in Audacity).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `clicks 0/N`, `peak < -40 dBFS` | wrong input, mute, or zero level | raise Line In to 60 %, unmute |
| `peak` is fine, `z ≈ 5` | the wrong output is playing (HDMI/monitor) | check `--out`, plug the cable into that jack |
| `peak` is fine, delay is negative | input and output are swapped | swap `--out`/`--in` |
| Realtek does not open | the device is busy (FxSound, browser, DAW) | close the holders and retry |
| large `std` | background music, speech, a fan near the mic | silence the background and retry |
| `overrun`/`xrun` in the log | the block is too small for WDM-KS | `--blocksize 960` |

The error `Blocking API not supported yet` means the stream was opened without a
callback (only WASAPI supports that). All streams in `host.app` are
callback-based, so this error does not occur here.

## What to do with the numbers

1. Commit `results/results_host_loopback.json` — it is the evidence.
2. Recompute the end-to-end latency for a live session:

```
e2e = in_wait + step + out_queue + 40 + loopback_round_trip
```

`in_wait`, `step`, `out_queue` come from `results_host_live_*.json`; `40` is the
model frame size; `loopback_round_trip` is the median from this test. The
`estimate` field in the live JSON uses the driver-reported
`driver_in + driver_out` — the cable number replaces exactly that pair.

3. Be honest about the caveat: the cable measures **Realtek**, while the live
   session ran on **SADES**. They agree in magnitude (both ~22–25 ms), but they
   are different drivers. If the SADES dongle has 3.5 mm jacks, wire the cable
   there and get the number for the actual working device.

## Limitations

- The model is not involved: this tests the driver and the analog path.
- WDM-KS bypasses the Windows mixer: the Windows volume sliders may have no
  effect, adjust in the Realtek panel.
- 48 kHz is supported by the driver (verified), but if it is not, the command
  falls back to the device rate and says so.
- Do not enable "Listen to this device" on Line In: it creates an acoustic loop
  and the chirps will stack up.
