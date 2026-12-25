"""Configuration for the Rhythm Battle auto-play plugin."""

from __future__ import annotations

from one_dragon.base.operation.application.application_config import ApplicationConfig

from .const import APP_ID


class RhythmBattleConfig(ApplicationConfig):
    """Stored per account / app group: key, hold time, polling interval and press offset."""

    def __init__(self, instance_idx: int, group_id: str) -> None:
        ApplicationConfig.__init__(self, APP_ID, instance_idx, group_id)

    @property
    def press_key(self) -> str:
        """Key to press, Space by default."""
        return str(self.get('press_key', 'space'))

    @press_key.setter
    def press_key(self, value: str) -> None:
        self.update('press_key', str(value))

    @property
    def press_hold_ms(self) -> int:
        """How long the key stays down before being released, in milliseconds."""
        return int(self.get('press_hold_ms', 50))

    @press_hold_ms.setter
    def press_hold_ms(self, value: int) -> None:
        self.update('press_hold_ms', int(value))

    @property
    def long_press_ms(self) -> int:
        """How long the key stays down for a long-press hit, in milliseconds."""
        return int(self.get('long_press_ms', 500))

    @long_press_ms.setter
    def long_press_ms(self, value: int) -> None:
        self.update('long_press_ms', int(value))

    @property
    def ring_full_ratio(self) -> float:
        """Hold gauge fill ratio [0..1] at which the key is released (1 = full clockwise circle)."""
        return float(self.get('ring_full_ratio', 0.9))

    @ring_full_ratio.setter
    def ring_full_ratio(self, value: float) -> None:
        self.update('ring_full_ratio', float(value))

    @property
    def long_press_max_ms(self) -> int:
        """Safety cap: max time the key stays down for a long press, even if the gauge never fills."""
        return int(self.get('long_press_max_ms', 1200))

    @long_press_max_ms.setter
    def long_press_max_ms(self, value: int) -> None:
        self.update('long_press_max_ms', int(value))

    @property
    def frame_interval_sec(self) -> float:
        """Idle time between two recognition rounds, in seconds."""
        return float(self.get('frame_interval_sec', 0.01))

    @frame_interval_sec.setter
    def frame_interval_sec(self, value: float) -> None:
        self.update('frame_interval_sec', float(value))

    @property
    def press_offset_ms(self) -> int:
        """Offset applied to the predicted press time, in milliseconds: positive presses later."""
        return int(self.get('press_offset_ms', 0))

    @press_offset_ms.setter
    def press_offset_ms(self, value: int) -> None:
        self.update('press_offset_ms', int(value))

    @property
    def debug_capture(self) -> bool:
        """Temporary diagnostic: save frames of the first long-press rounds for offline analysis."""
        return bool(self.get('debug_capture', True))

    @debug_capture.setter
    def debug_capture(self, value: bool) -> None:
        self.update('debug_capture', bool(value))

    @property
    def debug_capture_dir(self) -> str:
        """Directory where diagnostic frames are written."""
        return str(self.get('debug_capture_dir', 'C:/Users/wr/WorkBuddy/2026-12-25-08-51-55/rhythm_debug'))
