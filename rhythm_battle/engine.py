from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import cv2
from cv2.typing import MatLike

from one_dragon.utils.log_utils import log

from . import const
from .config import RhythmBattleConfig
from .detector import TARGET_DISC, BeatDetector

if TYPE_CHECKING:
    from zzz_od.context.zzz_context import ZContext

THUMB_W = 480
THUMB_H = 270

DISC_AREA_NAMES: tuple[str, ...] = tuple(f'disc_{idx}' for idx in range(1, 8))
BEAM_BAND_AREA_NAME = 'beam_band'

# Hold gauge on the target disc: after the landing glow a thin cyan arc fills clockwise from
# 12 o'clock. The key is released once the arc has gone all the way round (ring_full_ratio),
# with fallbacks: the gauge vanished after clearly showing (edge missed), nothing showed up at
# all after the beat, or the safety cap long_press_max_ms elapsed.
ARC_FADE_RATIO = 0.2  # gauge counts as "clearly shown" above this fill
ARC_GONE_SEC = 0.12   # gauge gone this long after showing -> release
ARC_WAIT_SEC = 0.35   # no gauge at all this long after the beat -> release


class RhythmBattleEngine:
    """Hands every captured frame to BeatDetector; a predicted time is pressed by the timer thread."""

    def __init__(self, ctx: ZContext, config: RhythmBattleConfig) -> None:
        self.ctx: ZContext = ctx
        self.config: RhythmBattleConfig = config
        self._cond = threading.Condition()
        self._running: bool = False
        self._paused: bool = False
        self._press_at: dict[int, tuple[float, int]] = {}  # axis id -> (press time, hold disc)
        self._detector: BeatDetector | None = None
        self._thread: threading.Thread | None = None
        self._t0: float = 0.0
        # Long-press hold state: the key is down while the target hold gauge fills.
        self._holding: bool = False
        self._hold_start: float = 0.0
        self._hold_peak: float = 0.0     # highest gauge fill seen during this hold
        self._hold_gone_since: float = 0.0  # timestamp the gauge was first seen gone, 0 = showing

    def _build_detector(self) -> BeatDetector:
        """Read the seven disc centres and the beam band above them from screen_info."""
        centers: list[int] = []
        disc_cy: int = 0
        for name in DISC_AREA_NAMES:
            area = self.ctx.screen_loader.get_area(const.APP_NAME, name)
            if area is None:
                raise ValueError(f'missing screen area: {const.APP_NAME}.{name}')
            centers.append(int(area.center.x))
            disc_cy = int(area.center.y)
        band = self.ctx.screen_loader.get_area(const.APP_NAME, BEAM_BAND_AREA_NAME)
        if band is None:
            raise ValueError(f'missing screen area: {const.APP_NAME}.{BEAM_BAND_AREA_NAME}')
        return BeatDetector(centers, disc_cy, (band.rect.y1, band.rect.y2))

    def start(self) -> None:
        with self._cond:
            if self._running:
                return
            self._detector = self._build_detector()
            self._press_at = {}
            self._paused = False
            self._holding = False
            self._hold_peak = 0.0
            self._hold_gone_since = 0.0
            self._t0 = time.perf_counter()
            self._running = True
            self._thread = threading.Thread(
                target=self._timer_loop, name='rhythm_battle_timer', daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        with self._cond:
            if not self._running:
                return
            self._running = False
            self._press_at = {}
            was_holding = self._holding
            self._holding = False
            self._cond.notify_all()
            thread = self._thread
            self._thread = None
        if was_holding:
            self._safe_release()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def pause(self) -> None:
        with self._cond:
            self._paused = True
            self._press_at = {}
            was_holding = self._holding
            self._holding = False
        if was_holding:
            self._safe_release()

    def resume(self) -> None:
        with self._cond:
            if not self._running:
                return
            self._paused = False
            if self._detector is not None:
                self._detector.reset()

    def submit_frame(self, screen: MatLike | None) -> None:
        """Feed one 1080p RGB screenshot."""
        if screen is None:
            return
        now = time.perf_counter()
        with self._cond:
            if not self._running or self._paused:
                return
            detector = self._detector
            holding = self._holding
        if detector is None:
            return

        gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        small_color = cv2.resize(screen, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        fill = detector.ring_fill(small_color, TARGET_DISC)
        if holding:
            self._update_hold(now, fill)
        target = detector.submit(now, small, small_color)
        if target is None:
            return
        axis_id, press_at, hold = target

        press_at += self.config.press_offset_ms / 1000.0
        with self._cond:
            if not self._running or self._paused:
                return
            # one axis keeps refining its own prediction; different axes are queued side by side
            self._press_at[axis_id] = (press_at, hold)
            self._cond.notify()
        log.info(
            'Rhythm Battle: axis %d pressing in %.2f s (round step %.2f s, hold %d, %.1f s since start)',
            axis_id, press_at - now, detector.last_step, hold, now - self._t0,
        )

    def _timer_loop(self) -> None:
        while True:
            with self._cond:
                if not self._running:
                    return
                # A hold owns the key; don't fire anything else until it is released.
                if self._holding:
                    self._cond.wait(0.05)
                    continue
                if not self._press_at:
                    self._cond.wait(0.5)
                    continue
                axis_id = min(self._press_at, key=lambda k: self._press_at[k][0])
                press_at, hold = self._press_at[axis_id]
                wait = press_at - time.perf_counter()
                if wait > 0:
                    self._cond.wait(wait)
                    continue
                del self._press_at[axis_id]
            if hold:
                self._begin_hold()
            else:
                self._press()

    def _begin_hold(self) -> None:
        """Press the key down on the beat and keep it down; _update_hold releases it."""
        key = self.config.press_key
        try:
            self.ctx.controller.btn_controller.press(key, press_time=None)
        except Exception:
            log.error('Rhythm Battle: failed to press %s', key, exc_info=True)
            return
        with self._cond:
            self._holding = True
            self._hold_start = time.perf_counter()
            self._hold_peak = 0.0
            self._hold_gone_since = 0.0
        log.info('Rhythm Battle: long press down on disc %d, beat aligned', TARGET_DISC)

    def _update_hold(self, now: float, fill: float) -> None:
        """Watch the hold gauge around the target disc; release once the arc is full."""
        with self._cond:
            if not self._holding:
                return
            if fill > self._hold_peak:
                self._hold_peak = fill
            elapsed = now - self._hold_start
            if fill > 0.0:
                self._hold_gone_since = 0.0
            elif self._hold_peak >= ARC_FADE_RATIO and self._hold_gone_since <= 0.0:
                self._hold_gone_since = now
            gone_for = now - self._hold_gone_since if self._hold_gone_since > 0.0 else 0.0
            if self._hold_peak >= self.config.ring_full_ratio:
                reason = 'arc full'
            elif gone_for >= ARC_GONE_SEC:
                reason = 'arc gone'
            elif self._hold_peak < ARC_FADE_RATIO and elapsed >= ARC_WAIT_SEC:
                reason = 'no arc'
            elif elapsed >= self.config.long_press_max_ms / 1000.0:
                reason = 'timeout'
            else:
                return
            peak = self._hold_peak
            self._holding = False
            self._hold_peak = 0.0
            self._hold_gone_since = 0.0
            self._cond.notify_all()
        self._safe_release()
        log.info(
            'Rhythm Battle: long press released (%s, arc %.2f peak %.2f, held %.2f s)',
            reason, fill, peak, elapsed,
        )

    def _safe_release(self) -> None:
        try:
            self.ctx.controller.btn_controller.release(self.config.press_key)
        except Exception:
            log.error('Rhythm Battle: failed to release %s', self.config.press_key, exc_info=True)

    def _press(self) -> None:
        """Tap the key for a normal (non-long-press) hit. Long presses go through _begin_hold."""
        key = self.config.press_key
        hold = max(0.01, self.config.press_hold_ms / 1000.0)
        try:
            self.ctx.controller.btn_controller.press(key, press_time=hold)
        except Exception:
            log.error('Rhythm Battle: failed to press %s', key, exc_info=True)
