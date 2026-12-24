"""Rhythm Battle engine: feed frames -> detect the beat -> press the key right on time."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import cv2
from cv2.typing import MatLike

from one_dragon.utils.log_utils import log

from . import const
from .config import RhythmBattleConfig
from .detector import BeatDetector

if TYPE_CHECKING:
    from zzz_od.context.zzz_context import ZContext

THUMB_W = 480
THUMB_H = 270

DISC_AREA_NAMES: tuple[str, ...] = tuple(f'disc_{idx}' for idx in range(1, 8))
BEAM_BAND_AREA_NAME = 'beam_band'


class RhythmBattleEngine:
    """Hands every captured frame to BeatDetector; a predicted time is pressed by the timer thread."""

    def __init__(self, ctx: ZContext, config: RhythmBattleConfig) -> None:
        self.ctx: ZContext = ctx
        self.config: RhythmBattleConfig = config
        self._cond = threading.Condition()
        self._running: bool = False
        self._paused: bool = False
        self._press_at: dict[int, tuple[float, bool]] = {}  # axis id -> (press time, long press)
        self._detector: BeatDetector | None = None
        self._thread: threading.Thread | None = None
        self._t0: float = 0.0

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
            self._cond.notify_all()
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def pause(self) -> None:
        with self._cond:
            self._paused = True
            self._press_at = {}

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
        if detector is None:
            return

        gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        small_color = cv2.resize(screen, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        target = detector.submit(now, small, small_color)
        if target is None:
            return
        axis_id, press_at, long_press = target

        press_at += self.config.press_offset_ms / 1000.0
        with self._cond:
            if not self._running or self._paused:
                return
            # one axis keeps refining its own prediction; different axes are queued side by side
            self._press_at[axis_id] = (press_at, long_press)
            self._cond.notify()
        log.info(
            'Rhythm Battle: axis %d pressing in %.2f s (round step %.2f s, long press %s, %.1f s since start)',
            axis_id, press_at - now, detector.last_step, long_press, now - self._t0,
        )

    def _timer_loop(self) -> None:
        while True:
            with self._cond:
                if not self._running:
                    return
                if not self._press_at:
                    self._cond.wait(0.5)
                    continue
                axis_id = min(self._press_at, key=lambda k: self._press_at[k][0])
                press_at, long_press = self._press_at[axis_id]
                wait = press_at - time.perf_counter()
                if wait > 0:
                    self._cond.wait(wait)
                    continue
                del self._press_at[axis_id]
            self._press(long_press)

    def _press(self, long_press: bool = False) -> None:
        key = self.config.press_key
        hold_ms = self.config.long_press_ms if long_press else self.config.press_hold_ms
        hold = max(0.01, hold_ms / 1000.0)
        try:
            self.ctx.controller.btn_controller.press(key, press_time=hold)
        except Exception:
            log.error('Rhythm Battle: failed to press %s', key, exc_info=True)
