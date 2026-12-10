"""Audio I/O: WASAPI (exclusive/shared) via PortAudio, plus a null clock.

The callback never allocates, never logs and never calls into torch: it only
moves samples between PortAudio and the SPSC rings.
"""
from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from .rings import SampleRing

SAMPLE_RATE = 48000
CHANNELS = 2


# --------------------------------------------------------------------------
# devices
# --------------------------------------------------------------------------
def hostapi_name(i: int) -> str:
    return sd.query_hostapis(i)["name"]


def list_devices(show_all: bool = False) -> None:
    print(f"{'idx':>4}  {'hostapi':<20} {'in':>3} {'out':>4} {'sr':>6}  name")
    for i, d in enumerate(sd.query_devices()):
        api = hostapi_name(d["hostapi"])
        if not show_all and "WASAPI" not in api:
            continue
        print(f"{i:>4}  {api:<20} {d['max_input_channels']:>3} "
              f"{d['max_output_channels']:>4} {int(d['default_samplerate']):>6}  {d['name']}")
    print("\ndefaults:",
          f"in={sd.default.device[0]} out={sd.default.device[1]}")


def resolve_device(spec, kind: str):
    """Accept an index, a name substring, or None (system default)."""
    if spec is None:
        return None
    if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
        idx = int(spec)
        d = sd.query_devices(idx)
        need = "max_input_channels" if kind == "input" else "max_output_channels"
        if d[need] < 1:
            raise SystemExit(f"device {idx} ({d['name']}) has no {kind} channels")
        return idx
    matches = [(i, d) for i, d in enumerate(sd.query_devices())
               if spec.lower() in d["name"].lower()
               and d["max_input_channels" if kind == "input" else "max_output_channels"] > 0]
    if not matches:
        raise SystemExit(f"no {kind} device matching {spec!r}; use --list")
    return matches[0][0]


def device_label(idx) -> str:
    if idx is None:
        return "default"
    d = sd.query_devices(idx)
    return f"{idx}:{d['name']} [{hostapi_name(d['hostapi'])}]"


# --------------------------------------------------------------------------
# MMCSS
# --------------------------------------------------------------------------
def claim_mmcss(name: str = "Pro Audio"):
    """Must be called from the audio thread itself. Returns a handle or None."""
    try:
        avrt = ctypes.WinDLL("avrt")
        fn = avrt.AvSetMmThreadCharacteristicsW
        fn.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
        fn.restype = ctypes.c_void_p
        task = ctypes.c_ulong(0)
        h = fn(name, ctypes.byref(task))
        return h or None
    except Exception:
        return None


def release_mmcss(h) -> None:
    try:
        ctypes.WinDLL("avrt").AvRevertMmThreadCharacteristics(ctypes.c_void_p(h))
    except Exception:
        pass


# --------------------------------------------------------------------------
# live stream
# --------------------------------------------------------------------------
@dataclass
class StreamConfig:
    out_device: int | None = None
    in_device: int | None = None
    samplerate: int = SAMPLE_RATE
    blocksize: int = 480
    exclusive: bool = True
    latency: str = "low"


class LiveStream:
    def __init__(self, cfg: StreamConfig, in_ring: SampleRing | None,
                 out_ring: SampleRing | None, metrics, input_monitor: bool = False):
        self.cfg = cfg
        self.in_ring = in_ring
        self.out_ring = out_ring
        self.m = metrics
        self.input_monitor = input_monitor  # pass input straight to output
        self.istream = None
        self.ostream = None
        self._mmcss_in = None
        self._mmcss_out = None
        self.in_ch = CHANNELS

    # ---- callbacks ---------------------------------------------------
    def _write_input(self, indata) -> None:
        if indata.ndim == 1:
            indata = indata.reshape(-1, 1)
        if indata.shape[1] == 1:
            n = self.in_ring.write_mono_drop_oldest(indata[:, 0])
        else:
            n = self.in_ring.write_drop_oldest(indata[:, :CHANNELS])
        if n < indata.shape[0]:
            self.m.overrun_frames += indata.shape[0] - n

    def _in_cb(self, indata, frames, time_info, status):
        t0 = time.perf_counter()
        if status:
            self.m.xrun_events += 1
        if self._mmcss_in is None:
            self._mmcss_in = claim_mmcss()
        if self.in_ring is not None:
            self._write_input(indata)
        self.m.note_cb((time.perf_counter() - t0) * 1e3)

    def _out_cb(self, outdata, frames, time_info, status):
        t0 = time.perf_counter()
        if status:
            self.m.xrun_events += 1
        if self._mmcss_out is None:
            self._mmcss_out = claim_mmcss()
        if self.out_ring is not None:
            take = self.out_ring.read_into(outdata)
            if take < outdata.shape[0]:
                self.m.underrun_frames += outdata.shape[0] - take
        else:
            outdata[:] = 0.0
        self.m.note_cb((time.perf_counter() - t0) * 1e3)

    # ---- lifecycle ---------------------------------------------------
    def start(self) -> None:
        cfg = self.cfg
        extra_in = extra_out = None
        if cfg.exclusive and cfg.out_device is not None and "WASAPI" in hostapi_name(
                sd.query_devices(cfg.out_device)["hostapi"]):
            extra_out = sd.WasapiSettings(exclusive=True)
        if cfg.exclusive and cfg.in_device is not None and "WASAPI" in hostapi_name(
                sd.query_devices(cfg.in_device)["hostapi"]):
            extra_in = sd.WasapiSettings(exclusive=True)
        common = dict(samplerate=cfg.samplerate, blocksize=cfg.blocksize,
                      dtype="float32", latency=cfg.latency)
        if cfg.in_device is not None:
            self.in_ch = min(CHANNELS, int(
                sd.query_devices(cfg.in_device)["max_input_channels"]))
            self.istream = sd.InputStream(device=cfg.in_device, channels=self.in_ch,
                                          callback=self._in_cb,
                                          extra_settings=extra_in, **common)
        if cfg.out_device is not None:
            self.ostream = sd.OutputStream(device=cfg.out_device, channels=CHANNELS,
                                           callback=self._out_cb,
                                           extra_settings=extra_out, **common)
        if self.istream is None and self.ostream is None:
            raise SystemExit("no audio device selected")
        if self.istream is not None:
            self.istream.start()
        if self.ostream is not None:
            self.ostream.start()

    def stop(self) -> None:
        for s in (self.istream, self.ostream):
            if s is not None:
                s.stop()
                s.close()
        self.istream = self.ostream = None
        if self._mmcss_in:
            release_mmcss(self._mmcss_in)
            self._mmcss_in = None
        if self._mmcss_out:
            release_mmcss(self._mmcss_out)
            self._mmcss_out = None

    def latency_ms(self) -> tuple[float, float]:
        lin = 1000 * float(self.istream.latency) if self.istream else 0.0
        lout = 1000 * float(self.ostream.latency) if self.ostream else 0.0
        return (round(lin, 1), round(lout, 1))

    def cpu_load(self) -> float:
        loads = [float(getattr(s, "cpu_load", 0.0))
                 for s in (self.istream, self.ostream) if s is not None]
        return max(loads) if loads else 0.0


# --------------------------------------------------------------------------
# null backend: paces a worker at exactly 48 kHz without any driver
# --------------------------------------------------------------------------
class NullBackend:
    """Consumes the output ring in `blocksize` chunks on wall-clock time.

    If `input_source` is given (samples x 2), it is looped into the input ring
    at the same rate, emulating a microphone.
    """

    def __init__(self, in_ring, out_ring, metrics, blocksize=480,
                 samplerate=48000, input_source=None):
        self.in_ring = in_ring
        self.out_ring = out_ring
        self.m = metrics
        self.blocksize = blocksize
        self.samplerate = samplerate
        self.src = input_source
        self.src_pos = 0
        self._stop = False
        self._thread = None
        self._chunk = np.zeros((blocksize, CHANNELS), np.float32)

    def start(self) -> None:
        import threading
        self._thread = threading.Thread(target=self._run, name="null-audio", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = self.blocksize / self.samplerate
        next_t = time.perf_counter()
        while not self._stop:
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(0.002, next_t - now))
                continue
            next_t += period
            if next_t < now:          # fell behind: do not accumulate debt
                next_t = now + period
            self.m.cb_begin()
            take = self.out_ring.read_into(self._chunk)
            if take < self.blocksize:
                self.m.underrun_frames += self.blocksize - take
            if self.src is not None and self.in_ring is not None:
                end = self.src_pos + self.blocksize
                block = self.src[self.src_pos:end]
                if block.shape[0] < self.blocksize:
                    block = np.concatenate([block, self.src[:self.blocksize - block.shape[0]]])
                self.src_pos = end % self.src.shape[0]
                if self.in_ring.write_drop_oldest(block) < self.blocksize:
                    self.m.overrun_frames += 1
            self.m.cb_end()

    def stop(self) -> None:
        self._stop = True
        if self._thread:
            self._thread.join(timeout=1.0)

    def latency_ms(self):
        return (0.0, 0.0)

    def cpu_load(self):
        return 0.0
