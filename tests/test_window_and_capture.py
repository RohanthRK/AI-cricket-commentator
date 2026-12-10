from __future__ import annotations

from app.capture.window import rect_overlap_ratio
from app.utils.config import load_settings, save_capture_calibration


def test_rect_overlap_ratio():
    roi = (100, 900, 1000, 100)
    # No overlap
    assert rect_overlap_ratio(roi, (100, 0, 1000, 400)) == 0.0
    # Full coverage
    assert rect_overlap_ratio(roi, (0, 0, 1920, 1080)) == 1.0
    # Half coverage
    assert rect_overlap_ratio(roi, (100, 900, 500, 100)) == 0.5


def test_save_capture_calibration_with_window(tmp_path):
    cfg_path = tmp_path / "settings.yaml"
    cfg_path.write_text("match:\n  format: T20\n", encoding="utf-8")

    save_capture_calibration(
        scoreboard_region={"left": 50, "top": 700, "width": 1100, "height": 90},
        target_window_title="JioHotstar - Google Chrome",
        path=cfg_path,
    )
    s = load_settings(cfg_path)
    assert s.capture.target_window_title == "JioHotstar - Google Chrome"
    assert s.capture.scoreboard_region is not None
    assert s.capture.scoreboard_region.left == 50
    assert s.capture.pause_when_covered is True
