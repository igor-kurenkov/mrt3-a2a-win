"""Lock-free single-producer/single-consumer float32 audio rings.

Only one thread writes and only one reads.  CPython's GIL makes the integer
index updates atomic, so no mutex is needed (and none may be taken in the
audio callback).  Buffers are preallocated: the callback never allocates.
"""
from __future__ import annotations

import numpy as np


class SampleRing:
    """Stereo float32 ring, indices counted in frames (samples per channel)."""

    def __init__(self, capacity_frames: int, channels: int = 2):
        self.cap = int(capacity_frames)
        self.buf = np.zeros((self.cap, channels), np.float32)
        self.channels = channels
        self.w = 0  # absolute write position
        self.r = 0  # absolute read position

    # ---- state -------------------------------------------------------
    def available(self) -> int:
        return self.w - self.r

    def free(self) -> int:
        return self.cap - (self.w - self.r)

    def reset(self) -> None:
        self.w = self.r = 0

    # ---- writer ------------------------------------------------------
    def write(self, x: np.ndarray) -> int:
        """Append frames.  Returns how many were accepted (drops the rest)."""
        n = int(x.shape[0])
        if n <= 0:
            return 0
        room = self.free()
        if n > room:
            x = x[:room]
            n = room
        pos = self.w % self.cap
        first = min(n, self.cap - pos)
        self.buf[pos:pos + first] = x[:first]
        if n > first:
            self.buf[:n - first] = x[first:n]
        self.w += n
        return n

    def write_drop_oldest(self, x: np.ndarray) -> int:
        """Append frames, discarding the oldest unread data on overflow."""
        n = int(x.shape[0])
        if n > self.cap:
            x = x[-self.cap:]
            n = self.cap
        overflow = n - self.free()
        if overflow > 0:
            self.r += overflow
        return self.write(x)

    def write_mono_drop_oldest(self, x: np.ndarray) -> int:
        """Append mono frames, duplicating each into both channels."""
        n = int(x.shape[0])
        if n > self.cap:
            x = x[-self.cap:]
            n = self.cap
        overflow = n - self.free()
        if overflow > 0:
            self.r += overflow
        room = self.free()
        if n > room:
            x = x[:room]
            n = room
        pos = self.w % self.cap
        first = min(n, self.cap - pos)
        self.buf[pos:pos + first, 0] = x[:first]
        self.buf[pos:pos + first, 1] = x[:first]
        if n > first:
            self.buf[:n - first, 0] = x[first:n]
            self.buf[:n - first, 1] = x[first:n]
        self.w += n
        return n

    # ---- reader ------------------------------------------------------
    def read_into(self, out: np.ndarray) -> int:
        """Fill `out` with as much as is available; zero-fill the rest."""
        n = int(out.shape[0])
        take = min(n, self.available())
        if take:
            pos = self.r % self.cap
            first = min(take, self.cap - pos)
            out[:first] = self.buf[pos:pos + first]
            if take > first:
                out[first:take] = self.buf[:take - first]
            self.r += take
        if take < n:
            out[take:] = 0.0
        return take

    def read_frame(self, out: np.ndarray) -> bool:
        """Read exactly one frame worth of samples (len(out)) if available."""
        n = int(out.shape[0])
        if self.available() < n:
            return False
        pos = self.r % self.cap
        first = min(n, self.cap - pos)
        out[:first] = self.buf[pos:pos + first]
        if n > first:
            out[first:] = self.buf[:n - first]
        self.r += n
        return True
