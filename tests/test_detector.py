import numpy as np
import pytest
from rhythm_battle.detector import BeatDetector


@pytest.mark.parametrize('flash', [True, False], ids=['ambient_flash', 'early_beam'])
def test_wait_for_real_beam(flash: bool) -> None:
    """全屏闪光和过早的局部亮带都不能消耗下一张唱片。"""
    centers = [64, 122, 181, 240, 298, 356, 415]
    detector = BeatDetector([x * 4 for x in centers], 540, (80, 440))
    base = np.zeros((270, 480), dtype=np.uint8)
    base[135, centers[:6:2]] = 150
    detector.submit(0.0, base)

    def beam(x: int) -> np.ndarray:
        """在灰度背景上生成带竖向光柱的灰度帧。"""
        frame = base.copy()
        frame[20:110, x - 10:x + 10] = 100
        return frame

    detector.submit(0.1, beam(centers[0]))
    detector.submit(0.567, beam(centers[2]))
    candidate = beam(centers[4])
    if flash:
        candidate[20:110, 245:351] = 40
    # 闪光位于正常节奏窗口内，只有局部对比度能排除它。
    assert detector.submit(0.95 if flash else 0.834, candidate) is None
    detector.submit(0.98, base)
    assert detector.submit(1.034, beam(centers[4])) == pytest.approx((1, 1.501, 0))
