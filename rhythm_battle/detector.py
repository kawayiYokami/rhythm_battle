"""Reads the beat from 480x270 grayscale frames (pure logic, no ctx, so it can be replayed offline).

Pipeline: take the column brightness of the band above the discs and subtract an EMA background
-> the centroid of the brightest contiguous run is the beam x position
-> map it to the nearest disc (only discs 1..6, because disc 7 "Rhythm" is where the hit effect shows up)
-> a rising edge of the disc index records the moment the beam lands on that disc.
Some charts are sparse: a round may show an "X" slot which the beam skips entirely, so the
visited discs are not consecutive (e.g. 1, 3, 5). Only the visited discs are collected; the
step is the elapsed time divided by the distance in disc index, and the hit on disc 7
("Rhythm") is extrapolated along that same rate.
"""

from __future__ import annotations

import numpy as np

SCALE = 4  # the 480x270 thumbnail is one quarter of 1080p

# Thresholds below are calibrated on recorded frames (480x270 grayscale)
BEAM_THRESHOLD = 25.0  # column brightness rise over background that counts as the beam
BG_ALPHA = 0.02        # update rate of the background column brightness EMA
DISK_TOLERANCE = 120   # how close (in 1080p pixels) the centroid must be to a disc centre
FILLED_LUMA = 80.0     # disc centre patch brightness of a coloured disc (an X slot stays ~44)


class BeatDetector:
    """Beam landing on a disc -> collect (disc index, time) of the visited discs -> predict hit 7."""

    def __init__(
        self,
        centers_x_1080: list[int],
        disc_cy_1080: int,
        band_y_1080: tuple[int, int],
    ) -> None:
        # disc centre x, disc row y and the y range of the band above the discs come in 1080p
        # coordinates and are converted to thumbnail coordinates internally
        self._centers: list[int] = list(centers_x_1080)
        self._cy: int = disc_cy_1080 // SCALE
        self._y1: int = band_y_1080[0] // SCALE
        self._y2: int = band_y_1080[1] // SCALE
        self._bg: np.ndarray | None = None
        self._cur: int = 0       # disc index under the beam, 1..6; 0 = not on any disc
        self._visits: list[tuple[int, float]] = []  # (disc index, time) of this round
        self._seq: list[int] = []  # filled disc indices of this round (e.g. [1, 3, 5])
        self.last_step: float = 0.0  # step per disc index of the last round, in seconds; for logging

    def reset(self) -> None:
        """Drop all continuous state (called after pause and resume)."""
        self._bg = None
        self._cur = 0
        self._visits = []
        self._seq = []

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

        flags = self._filled_flags(gray)
        seq = [i + 1 for i, filled in enumerate(flags) if filled]
        if seq != self._seq:
            # the chart changed (new round): start collecting again
            self._seq = seq
            self._visits = []

        if cur != self._cur:
            self._cur = cur
            if cur > 0 and seq:
                if len(self._visits) == len(seq) and cur == seq[0]:
                    # the beam is back on the first filled disc: a new round has started
                    self._visits = []
                if len(self._visits) < len(seq) and cur == seq[len(self._visits)]:
                    self._visits.append((cur, t))
                    if len(self._visits) == len(seq) >= 2:
                        first_idx, first_t = self._visits[0]
                        step = (t - first_t) / (cur - first_idx)
                        if step > 0:
                            self.last_step = step
                            return first_t + (7 - first_idx) * step
        return None

    def _filled_flags(self, gray: np.ndarray) -> list[bool]:
        """Which of discs 1..6 show a coloured disc rather than an X slot."""
        flags: list[bool] = []
        for i in range(6):
            cx = self._centers[i] // SCALE
            patch = gray[self._cy - 4:self._cy + 5, cx - 4:cx + 5]
            flags.append(float(patch.max()) >= FILLED_LUMA)
        return flags
