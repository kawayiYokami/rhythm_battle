"""Reads the beat from 480x270 grayscale frames (pure logic, no ctx, so it can be replayed offline).

Pipeline: take the column brightness of the band above the discs and subtract an EMA background
-> the centroid of the brightest contiguous run is the beam x position
-> map it to the nearest disc (only discs 1..6, because disc 7 "Rhythm" is where the hit effect shows up)
-> a rising edge of the disc index records one "lit up" timestamp.
Once discs 1..6 of a round have all lit up, extrapolate the 7th hit linearly:
steps[0] + 6 * average step.
"""

from __future__ import annotations

import numpy as np

SCALE = 4  # the 480x270 thumbnail is one quarter of 1080p

# Thresholds below are calibrated on recorded frames (480x270 grayscale)
BEAM_THRESHOLD = 25.0  # column brightness rise over background that counts as the beam
BG_ALPHA = 0.02        # update rate of the background column brightness EMA
DISK_TOLERANCE = 120   # how close (in 1080p pixels) the centroid must be to a disc centre


class BeatDetector:
    """Beam sweeping disc by disc -> collect the light-up times of discs 1..6 -> predict hit 7."""

    def __init__(self, centers_x_1080: list[int], band_y_1080: tuple[int, int]) -> None:
        # disc centre x and the y range of the band above the discs come in 1080p
        # coordinates and are converted to thumbnail coordinates internally
        self._centers: list[int] = list(centers_x_1080)
        self._y1: int = band_y_1080[0] // SCALE
        self._y2: int = band_y_1080[1] // SCALE
        self._bg: np.ndarray | None = None
        self._cur: int = 0       # disc index under the beam, 1..6; 0 = not on any disc
        self._steps: list[float] = []
        self._round_done: bool = False
        self.last_step: float = 0.0  # average step of the last round, in seconds; for logging

    def reset(self) -> None:
        """Drop all continuous state (called after pause and resume)."""
        self._bg = None
        self._cur = 0
        self._steps = []
        self._round_done = False

    def submit(self, t: float, gray: np.ndarray) -> float | None:
        """Feed one 480x270 grayscale frame.

        Args:
            t: timestamp of this frame, in perf_counter seconds.
            gray: 480x270 grayscale frame.

        Returns:
            Predicted press time for this round (absolute time), or None when this frame
            did not complete a round.
        """
        prof = gray[self._y1:self._y2].mean(axis=0).astype(np.float32)
        if self._bg is None:
            self._bg = prof.copy()
            return None

        diff = prof - self._bg
        self._bg += BG_ALPHA * diff

        peak = float(diff[8:472].max())
        cur = 0
        if peak >= BEAM_THRESHOLD:
            mask = diff > peak * 0.5
            mask[:8] = False
            mask[472:] = False
            padded = np.concatenate(([0], mask.astype(np.int8), [0]))
            starts = np.flatnonzero(np.diff(padded) == 1)
            ends = np.flatnonzero(np.diff(padded) == -1)
            if len(starts) > 0:
                best = int(np.argmax(ends - starts))
                a, b = int(starts[best]), int(ends[best])
                w = diff[a:b]
                c = float((w * np.arange(a, b)).sum() / w.sum()) * SCALE  # centroid x in 1080p
                idx = int(np.argmin([abs(c - x) for x in self._centers]))
                if idx < 6 and abs(c - self._centers[idx]) <= DISK_TOLERANCE:
                    cur = idx + 1

        if cur != self._cur:
            self._cur = cur
            if cur == 1:
                self._steps = [t]
                self._round_done = False
            elif cur >= 2 and not self._round_done and cur == len(self._steps) + 1:
                self._steps.append(t)
                if len(self._steps) == 6:
                    step = (self._steps[5] - self._steps[0]) / 5.0
                    self._round_done = True
                    self.last_step = step
                    return self._steps[0] + 6.0 * step
        return None
