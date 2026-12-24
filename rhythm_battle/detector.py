"""Reads the beat from 480x270 grayscale frames (pure logic, no ctx, so it can be replayed offline).

Pipeline: take the column brightness of the band above the discs and subtract an EMA background
-> the centroid of the brightest contiguous run is the beam x position
-> map it to the nearest disc (only discs 1..6, because disc 7 "Rhythm" is where the hit effect shows up)
-> a rising edge of the disc index records the moment the beam lands on that disc.

Rounds may overlap: the first disc of the next round can light up before the previous round has
finished its last disc. So each round is kept as its own axis:

- landing on the first filled disc opens a new axis;
- landing on any later disc is appended to the nearest axis that still expects that disc;
- once an axis holds MIN_POINTS points the hit on disc 7 is extrapolated from its first and last
  point, and the prediction is refined every time another point joins that axis.

Charts may also skip slots: a round can show an "X" slot which the beam never lands on, so the
lit discs are not consecutive (e.g. 1, 3, 5). Only the lit discs are read into the axis sequence.

Some queues are long-press queues: every lit disc of that queue shows a blue ring around its rim
while the beam is on it. When the ring shows up on any disc of a queue, that queue's hit on disc 7
is a hold (the caller keeps Space down for a second) instead of a tap. The ring is read from the
RGB thumbnail passed along with the grey frame; without one (offline grey replay) nothing is long.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SCALE = 4  # the 480x270 thumbnail is one quarter of 1080p

# Thresholds below are calibrated on recorded frames (480x270 grayscale)
BEAM_THRESHOLD = 25.0  # column brightness rise over background that counts as the beam
BG_ALPHA = 0.02        # update rate of the background column brightness EMA
DISK_TOLERANCE = 120   # how close (in 1080p pixels) the centroid must be to a disc centre
FILLED_LUMA = 80.0     # disc centre patch brightness of a coloured disc (an X slot stays ~33)

MIN_POINTS = 3         # points needed on one axis before disc 7 can be extrapolated
MAX_AXES = 8           # how many recent axes are kept (overlapping rounds)

# Long-press ring: blue ring around the disc rim while the beam is on that disc
RING_R_IN = 15           # annulus inner radius, thumbnail pixels (60 at 1080p)
RING_R_OUT = 24          # annulus outer radius, thumbnail pixels (96 at 1080p)
RING_BLUE_MIN = 180      # minimum blue channel value of a ring pixel (RGB)
RING_BLUE_OVER_RED = 90  # blue channel minus red channel of a ring pixel
RING_BLUE_OVER_GREEN = 40  # blue channel minus green channel (rules out cyan stage light)
RING_MIN_PIXELS = 100    # blue pixels needed in the annulus to call it a ring


@dataclass
class Axis:
    """One round: its lit disc sequence and the points collected on it so far."""

    axis_id: int
    seq: list[int]
    points: list[tuple[int, float]] = field(default_factory=list)
    long_press: bool = False
    """True once any disc visited on this axis showed the blue long-press ring."""

    @property
    def expected(self) -> int | None:
        """The next disc this axis is waiting for, or None when it has taken all its discs."""
        n = len(self.points)
        return self.seq[n] if n < len(self.seq) else None


class BeatDetector:
    """Beam landing on a disc -> append the point to its round axis -> predict hit 7."""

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
        self._cur: int = 0        # disc index under the beam, 1..6; 0 = not on any disc
        self._seq: list[int] = []  # filled disc indices of the current chart (e.g. [1, 3, 5])
        self._axes: list[Axis] = []
        self._next_axis_id: int = 0
        self.last_step: float = 0.0  # step per disc index of the last prediction, in seconds

        # annulus mask around a disc centre used to look for the long-press ring
        size = RING_R_OUT * 2 + 1
        yy, xx = np.mgrid[0:size, 0:size]
        d2 = (yy - RING_R_OUT) ** 2 + (xx - RING_R_OUT) ** 2
        self._ring_mask: np.ndarray = (d2 >= RING_R_IN ** 2) & (d2 < RING_R_OUT ** 2)

    def reset(self) -> None:
        """Drop all continuous state (called after pause and resume)."""
        self._bg = None
        self._cur = 0
        self._seq = []
        self._axes = []
        self._next_axis_id = 0

    def submit(
        self,
        t: float,
        gray: np.ndarray,
        color: np.ndarray | None = None,
    ) -> tuple[int, float, bool] | None:
        """Feed one 480x270 frame.

        Args:
            t: timestamp of this frame, in perf_counter seconds.
            gray: 480x270 grayscale frame.
            color: optional 480x270 RGB frame at the same scale, used to read the
                long-press ring; when omitted no ring is ever detected.

        Returns:
            (axis id, predicted press time, long press flag) whenever an axis got a new point
            and can be extrapolated, or None when this frame changed nothing. The same axis id
            is returned again on later points so the caller can replace the earlier prediction.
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

        seq = self._read_seq(gray)
        if seq:
            self._seq = seq

        if cur != self._cur:
            self._cur = cur
            if cur > 0 and self._seq:
                ring = color is not None and self._has_ring(color, cur)
                return self._on_disc(cur, t, ring)
        return None

    def _on_disc(self, idx: int, t: float, ring: bool) -> tuple[int, float, bool] | None:
        """Take one beam landing: open an axis on the first disc, append on the later ones."""
        if idx == self._seq[0]:
            self._next_axis_id += 1
            axis = Axis(self._next_axis_id, list(self._seq), long_press=ring)
            axis.points.append((idx, t))
            self._axes.append(axis)
            if len(self._axes) > MAX_AXES:
                self._axes.pop(0)
            return None

        for axis in reversed(self._axes):
            if axis.expected == idx:
                axis.points.append((idx, t))
                axis.long_press = axis.long_press or ring
                pred = self._predict(axis)
                if pred is None:
                    return None
                return axis.axis_id, pred, axis.long_press
        return None

    def _predict(self, axis: Axis) -> float | None:
        """Extrapolate the disc 7 hit from the first and the last point of the axis."""
        if len(axis.points) < MIN_POINTS:
            return None
        (first_idx, first_t), (last_idx, last_t) = axis.points[0], axis.points[-1]
        if last_idx <= first_idx:
            return None
        step = (last_t - first_t) / (last_idx - first_idx)
        if step <= 0:
            return None
        self.last_step = step
        return first_t + (7 - first_idx) * step

    def _read_seq(self, gray: np.ndarray) -> list[int]:
        """Lit disc indices (discs with a coloured face rather than an X slot), 1-based."""
        seq: list[int] = []
        for i in range(6):
            cx = self._centers[i] // SCALE
            patch = gray[self._cy - 4:self._cy + 5, cx - 4:cx + 5]
            if float(patch.max()) >= FILLED_LUMA:
                seq.append(i + 1)
        return seq

    def _has_ring(self, color: np.ndarray, disc_idx: int) -> bool:
        """Whether the disc shows the blue long-press ring around its rim."""
        cx = self._centers[disc_idx - 1] // SCALE
        cy = self._cy
        lo = RING_R_OUT
        patch = color[cy - lo:cy + lo + 1, cx - lo:cx + lo + 1].astype(np.int16)
        if patch.shape[:2] != self._ring_mask.shape:
            return False
        blue = (
            (patch[..., 2] > RING_BLUE_MIN)
            & (patch[..., 2] - patch[..., 0] > RING_BLUE_OVER_RED)
            & (patch[..., 2] - patch[..., 1] > RING_BLUE_OVER_GREEN)
        )
        return int((blue & self._ring_mask).sum()) >= RING_MIN_PIXELS
