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

Some queues are long-press queues (长按队列). The queue is flagged when a blue charging ring is seen
on any of its lit discs; its hit is still judged on the disc 7 ("Rhythm") beat like a tap, but the
key must then be held: the moment the beam reaches disc 7 a glow flashes around it and then a thin
cyan arc (the hold gauge, "进度条") fills clockwise from 12 o'clock. The caller presses on the
beat, keeps the key down and releases it once the arc has gone all the way round. Rings are read
from the RGB thumbnail passed along with the grey frame; without one (offline grey replay)
nothing is long.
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
RING_ANGLE_BINS = 36     # angular bins used to measure how much of the ring circumference is filled
# The target (Rhythm) disc's hold gauge: after a bright landing glow (near white, R close to G)
# a thin cyan arc fills clockwise from 12 o'clock. Only the saturated cyan arc is counted here,
# so the glow itself never reads as progress.
RING_GLOW_IN = 18        # glow annulus inner radius, thumbnail pixels (72 at 1080p)
RING_ARC_IN = 17         # gauge annulus inner radius, thumbnail pixels
RING_ARC_OUT = 25        # gauge annulus outer radius, thumbnail pixels
ARC_RED_MAX = 135        # gauge pixel: red channel upper bound
ARC_GREEN_MIN = 200      # gauge pixel: green channel lower bound
ARC_BLUE_MIN = 190       # gauge pixel: blue channel lower bound
ARC_GREEN_OVER_RED = 90  # gauge pixel: green minus red (rules out the near-white glow)
ARC_BLUE_OVER_RED = 80   # gauge pixel: blue minus red
ARC_MIN_PIXELS = 8       # cyan pixels needed before the gauge counts as showing
ARC_BINS = 72            # 5-degree angular bins of the gauge arc
TARGET_DISC = 7          # 1-based index of the Rhythm target disc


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
        self.last_ring_time: float = 0.0  # timestamp of the last frame that showed a blue ring

        # annulus mask around a disc centre used to look for the long-press ring
        size = RING_R_OUT * 2 + 1
        yy, xx = np.mgrid[0:size, 0:size]
        d2 = (yy - RING_R_OUT) ** 2 + (xx - RING_R_OUT) ** 2
        self._ring_mask: np.ndarray = (d2 >= RING_R_IN ** 2) & (d2 < RING_R_OUT ** 2)
        self._glow_mask: np.ndarray = (d2 >= RING_GLOW_IN ** 2) & (d2 < RING_R_OUT ** 2)
        # polar grid of the hold gauge around a disc: radius band + clockwise bins from 12 o'clock
        size = RING_ARC_OUT * 2 + 1
        yy, xx = np.mgrid[0:size, 0:size]
        dx = xx - RING_ARC_OUT
        dy = yy - RING_ARC_OUT
        d2 = dx * dx + dy * dy
        self._arc_zone: np.ndarray = (d2 >= RING_ARC_IN ** 2) & (d2 < RING_ARC_OUT ** 2)
        ang = np.degrees(np.arctan2(dx, -dy)) % 360.0
        self._arc_bin: np.ndarray = np.minimum((ang / (360.0 / ARC_BINS)).astype(int), ARC_BINS - 1)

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
    ) -> tuple[int, float, int] | None:
        """Feed one 480x270 frame.

        Args:
            t: timestamp of this frame, in perf_counter seconds.
            gray: 480x270 grayscale frame.
            color: optional 480x270 RGB frame at the same scale, used to read the
                long-press ring; when omitted no ring is ever detected.

        Returns:
            (axis id, press time, hold) whenever this frame produced an action, or None.
            Both taps and long presses go down on the extrapolated disc 7 beat; ``hold`` 1 means
            the long-press queue's beat, so the key then stays down until the caller sees the
            hold ring around the target disc fill and fade; 0 is a plain tap. The same axis id is
            returned again on later points so the caller can replace the earlier prediction.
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
                if ring:
                    self.last_ring_time = t
                return self._on_disc(cur, t, ring)
        elif cur > 0 and color is not None:
            # The beam lingers on a disc while the blue ring fills. Keep watching so a
            # long-press queue is flagged even if its landing frame showed no ring yet.
            if self._has_ring(color, cur):
                self.last_ring_time = t
                return self._mark_lingering_long(cur, t)
        return None

    def _mark_lingering_long(self, idx: int, t: float) -> tuple[int, float, int] | None:
        """Flag the axis lingering on this disc as long-press the first time the ring shows."""
        for axis in reversed(self._axes):
            if axis.points and axis.points[-1][0] == idx:
                if axis.long_press:
                    return None
                axis.long_press = True
                return self._long_or_tap(axis, idx, t)
        return None

    def _on_disc(self, idx: int, t: float, ring: bool) -> tuple[int, float, int] | None:
        """Take one beam landing: open an axis on the first disc, append on the later ones."""
        if idx == self._seq[0]:
            self._next_axis_id += 1
            axis = Axis(self._next_axis_id, list(self._seq), long_press=ring)
            axis.points.append((idx, t))
            self._axes.append(axis)
            if len(self._axes) > MAX_AXES:
                self._axes.pop(0)
            return self._long_or_tap(axis, idx, t)

        for axis in reversed(self._axes):
            if axis.expected == idx:
                axis.points.append((idx, t))
                axis.long_press = axis.long_press or ring
                return self._long_or_tap(axis, idx, t)
        return None

    def _long_or_tap(self, axis: Axis, idx: int, t: float) -> tuple[int, float, int] | None:
        """Emit the predicted disc 7 beat together with a hold flag.

        Returns (axis id, press time, hold): the key always goes down at the extrapolated disc 7
        beat, exactly like a tap. ``hold`` 1 means it then stays down while a long-press queue
        plays (the caller releases it when the target disc's hold ring is done); 0 is a tap.
        """
        pred = self._predict(axis)
        if pred is None:
            return None
        return axis.axis_id, pred, (1 if axis.long_press else 0)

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
        return first_t + (TARGET_DISC - first_idx) * step

    def _read_seq(self, gray: np.ndarray) -> list[int]:
        """Lit disc indices (discs with a coloured face rather than an X slot), 1-based."""
        seq: list[int] = []
        for i in range(6):
            cx = self._centers[i] // SCALE
            patch = gray[self._cy - 4:self._cy + 5, cx - 4:cx + 5]
            if float(patch.max()) >= FILLED_LUMA:
                seq.append(i + 1)
        return seq

    def _ring_blue(self, color: np.ndarray, disc_idx: int) -> np.ndarray | None:
        """Boolean annulus mask of the blue ring pixels around a disc (1-based), or None if the
        patch falls outside the frame."""
        if not 1 <= disc_idx <= len(self._centers):
            return None
        cx = self._centers[disc_idx - 1] // SCALE
        cy = self._cy
        lo = RING_R_OUT
        patch = color[cy - lo:cy + lo + 1, cx - lo:cx + lo + 1].astype(np.int16)
        if patch.shape[:2] != self._ring_mask.shape:
            return None
        blue = (
            (patch[..., 2] > RING_BLUE_MIN)
            & (patch[..., 2] - patch[..., 0] > RING_BLUE_OVER_RED)
            & (patch[..., 2] - patch[..., 1] > RING_BLUE_OVER_GREEN)
        )
        return blue & self._ring_mask

    def _has_ring(self, color: np.ndarray, disc_idx: int) -> bool:
        """Whether the disc shows the blue long-press ring around its rim."""
        mask = self._ring_blue(color, disc_idx)
        if mask is None:
            return False
        return int(mask.sum()) >= RING_MIN_PIXELS

    @property
    def cur_disc(self) -> int:
        """Disc index currently under the beam (1..6), or 0."""
        return self._cur

    def blue_progress(self, color: np.ndarray, disc_idx: int) -> float:
        """Debug helper: angular coverage [0,1] of the blue ring around a disc."""
        mask = self._ring_blue(color, disc_idx)
        if mask is None:
            return 0.0
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return 0.0
        ang = np.arctan2(ys - RING_R_OUT, xs - RING_R_OUT)
        bins = ((ang + np.pi) / (2 * np.pi) * RING_ANGLE_BINS).astype(int) % RING_ANGLE_BINS
        return float(np.unique(bins).size) / RING_ANGLE_BINS

    def glow_level(self, color: np.ndarray, disc_idx: int) -> float:
        """Mean luminance of the hold-ring annulus around a disc (0..255 scale).

        The dark rim reads ~35, the hold ring peaks around 130 and falls back to the rim level
        once it fades. Callers compare levels over time to tell when the ring has filled.
        """
        if not 1 <= disc_idx <= len(self._centers):
            return 0.0
        cx = self._centers[disc_idx - 1] // SCALE
        cy = self._cy
        lo = RING_R_OUT
        patch = color[cy - lo:cy + lo + 1, cx - lo:cx + lo + 1].astype(np.float32)
        if patch.shape[:2] != self._ring_mask.shape:
            return 0.0
        luma = patch[..., 0] * 0.299 + patch[..., 1] * 0.587 + patch[..., 2] * 0.114
        return float(luma[self._glow_mask].mean())

    def ring_fill(self, color: np.ndarray, disc_idx: int) -> float:
        """Fraction [0,1] of the cyan hold gauge arc filled clockwise from 12 o'clock.

        0 means no gauge is visible yet (the near-white landing glow is ignored on purpose).
        The caller holds the key until this reads close to 1.
        """
        if not 1 <= disc_idx <= len(self._centers):
            return 0.0
        cx = self._centers[disc_idx - 1] // SCALE
        cy = self._cy
        lo = RING_ARC_OUT
        patch = color[cy - lo:cy + lo + 1, cx - lo:cx + lo + 1].astype(np.int16)
        if patch.shape[:2] != self._arc_zone.shape:
            return 0.0
        red = patch[..., 0]
        green = patch[..., 1]
        blue = patch[..., 2]
        cyan = (
            (red < ARC_RED_MAX)
            & (green > ARC_GREEN_MIN)
            & (blue > ARC_BLUE_MIN)
            & (green - red > ARC_GREEN_OVER_RED)
            & (blue - red > ARC_BLUE_OVER_RED)
            & self._arc_zone
        )
        if int(cyan.sum()) < ARC_MIN_PIXELS:
            return 0.0
        bins = np.zeros(ARC_BINS, dtype=bool)
        bins[self._arc_bin[cyan]] = True
        if not (bins[0] or bins[ARC_BINS - 1]):
            return 0.0
        # contiguous run going clockwise from 12 o'clock (one empty bin tolerated as glare gap)
        head = 0
        gap = 0
        for k in range(ARC_BINS):
            if bins[k]:
                head = k + 1
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
        # plus the tiny tail just counter-clockwise of 12 o'clock where the arc starts
        tail = 0
        for k in range(1, ARC_BINS):
            if bins[ARC_BINS - k]:
                tail = k
            else:
                break
        return float(min(ARC_BINS, head + tail)) / ARC_BINS
