from __future__ import annotations

import asyncio
import cv2
import numpy as np

from app.capture.screen import FrameRingBuffer
from app.cricket.models import MatchState
from app.perception.change_detector import ScoreboardChangeDetector
from app.perception.local_ocr import (
    LocalScoreboardOCR,
    parse_ocr_scoreboard,
    read_scoreboard_local_ml,
    read_scoreboard_winocr,
)
from app.perception.scoreboard_reader import ScoreboardReader, parse_json_payload


def _make_textured_frame(seed: int, value_shift: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 180, size=(80, 320, 3), dtype=np.uint8)
    if value_shift:
        base = np.clip(base.astype(np.int16) + value_shift, 0, 255).astype(np.uint8)
    return base


def test_change_detector_debounces_and_filters_static():
    det = ScoreboardChangeDetector(
        diff_threshold=0.02,
        settle_ms=300,
        min_extract_interval_sec=1.0,
    )

    # Uniform/blank frame rejected
    blank = np.zeros((80, 320, 3), dtype=np.uint8)
    assert det.push(blank, now=0.0) is None

    # First valid frame emits immediately
    f1 = _make_textured_frame(1)
    assert det.push(f1, now=1.0) is not None

    # Identical frame suppressed
    assert det.push(f1.copy(), now=1.5) is None

    # Animation starts (frame changes) -> held during settle window
    f2 = _make_textured_frame(2)
    assert det.push(f2, now=2.1) is None

    # Animation stops (same f2), before settle_ms elapsed -> still waiting
    assert det.push(f2, now=2.2) is None

    # After settle_ms (0.3s) and min_extract_interval (1.0s) -> emits
    emitted = det.push(f2, now=2.45)
    assert emitted is not None


def test_frame_ring_buffer_sampling():
    buf = FrameRingBuffer(max_seconds=5.0, sample_fps=2.0, max_width=160)
    f = _make_textured_frame(10)

    assert buf.push_if_due(f, ts=10.0) is True
    # Too soon for 2 FPS (0.5s interval)
    assert buf.push_if_due(f, ts=10.2) is False
    assert buf.push_if_due(f, ts=10.6) is True
    assert buf.push_if_due(f, ts=11.2) is True

    samples = buf.sample_recent(count=2, lookback_sec=5.0, now=11.5)
    assert len(samples) == 2
    assert all(isinstance(b, bytes) and len(b) > 0 for b in samples)

    # With end_offset_sec=0.5, the frame at ts=11.2 (0.3s ago) is excluded, keeping delivery frames
    delivery_samples = buf.sample_recent(count=2, lookback_sec=5.0, now=11.5, end_offset_sec=0.5)
    assert len(delivery_samples) == 2
    assert delivery_samples != samples or len(samples) == 2


def test_parse_json_payload_handles_fences():
    raw = '```json\n{"scoreboard_visible": true, "runs": 120, "wickets": 3, "overs": 14.2}\n```'
    parsed = parse_json_payload(raw)
    assert parsed["runs"] == 120
    assert parsed["overs"] == 14.2


def test_parse_ocr_scoreboard_handles_formats_and_bowler_figures():
    prev = MatchState(batting_team="SRH", runs=82, wickets=7, legal_balls=78, target=244)
    snap = parse_ocr_scoreboard(
        "SRH 90/7 14.Ø TARGET 244 KLAASEN 24 HARSHIT 2.2-0-18-2",
        prev_state=prev,
    )
    assert snap is not None
    assert snap.runs == 90
    assert snap.wickets == 7
    assert snap.overs == 14.0
    assert snap.target == 244
    assert snap.batting_team == "SRH"


def test_parse_ocr_scoreboard_detects_striker_flip_and_p1_overs():
    # Previously Roy was striker at 11/0 (3.3); Bairstow faced 3.4 and went 2(7) -> 4(8)
    prev = MatchState(
        batting_team="ENG",
        runs=11,
        wickets=0,
        legal_balls=21,
        total_overs=50,
        striker="Roy",
        striker_runs=8,
        striker_balls=14,
        non_striker="Bairstow",
        non_striker_runs=2,
        non_striker_balls=7,
    )
    snap = parse_ocr_scoreboard(
        "ENG 13-0 P13.4/50 Roy8(14) Bairstow4（8) IND Bumr显（1.4)",
        prev_state=prev,
    )
    assert snap is not None
    assert snap.runs == 13
    assert snap.wickets == 0
    assert snap.overs == 3.4
    assert snap.striker == "Bairstow"
    assert snap.striker_runs == 4
    assert snap.striker_balls == 8
    assert snap.non_striker == "Roy"

    # Bogus backward OCR misread (e.g. WinOCR reading '0/5' from '/50') must be rejected
    assert parse_ocr_scoreboard("ENG 0/5 3.4", prev_state=prev) is None


def test_change_detector_focus_boxes_ignore_outside_noise():
    det = ScoreboardChangeDetector(diff_threshold=0.02, settle_ms=0, min_extract_interval_sec=0.0)
    base = _make_textured_frame(5)
    focus = [(20, 10, 140, 60)]
    assert det.push(base, now=0.0, focus_boxes=focus) is not None

    # Mutate pixels ONLY outside focus_boxes (e.g. YouTube red progress bar at bottom)
    noisy = base.copy()
    noisy[65:80, :] = 255
    assert det.push(noisy, now=1.0, focus_boxes=focus) is None


def test_winocr_reads_synthetic_scoreboard_fast():
    img = np.full((180, 1600, 3), (20, 28, 65), dtype=np.uint8)
    cv2.putText(img, "KKR 11/0   1.1   TARGET 114", (80, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
    prev = MatchState(batting_team="KKR", runs=5, wickets=0, legal_balls=6, target=114)
    snap, raw = asyncio.run(read_scoreboard_winocr(img, prev_state=prev))
    assert snap is not None, f"OCR text was: {raw!r}"
    assert snap.runs == 11
    assert snap.wickets == 0
    assert snap.overs == 1.1


def test_local_ml_ocr_reads_colored_pill():
    img = np.full((200, 1200, 3), (30, 40, 90), dtype=np.uint8)
    cv2.rectangle(img, (250, 30), (950, 170), (220, 90, 20), -1)
    cv2.putText(img, "SRH 113/9  18.2", (300, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    prev = MatchState(batting_team="SRH", runs=101, wickets=8, legal_balls=100, target=244)
    snap, raw, engine = asyncio.run(read_scoreboard_local_ml(img, prev_state=prev))
    assert snap is not None, f"Local ML OCR missed: {raw!r}"
    assert snap.runs == 113
    assert snap.wickets == 9
    assert snap.overs == 18.2
    assert engine in ("winocr", "winocr-hc", "rapidocr")


def test_local_ocr_preserves_learned_boxes_on_transient_replay_misses():
    ocr = LocalScoreboardOCR(use_rapid_ocr=True, max_misses_before_redetect=4)
    ocr.learned_boxes = [(10, 10, 200, 70)]
    blank = np.zeros((100, 300, 3), dtype=np.uint8)
    prev = MatchState(batting_team="ENG", runs=13, wickets=0, legal_balls=22, total_overs=50)

    # Brief misses (1-3) keep learned_boxes intact without forcing 900ms full re-scan
    for _ in range(3):
        snap, _raw, src = asyncio.run(ocr.read(blank, prev_state=prev))
        assert snap is None
        assert src == "rapidocr-fast-miss"
        assert ocr.learned_boxes == [(10, 10, 200, 70)]


def test_scoreboard_reader_skips_cloud_fallback_on_transient_local_misses():
    class _SpyLLM:
        def __init__(self) -> None:
            self.vision_calls = 0

        def candidate_models(self, primary: str, extras=None) -> list[str]:
            return [primary]

        async def generate_json(self, **kwargs) -> str:
            self.vision_calls += 1
            return '{"scoreboard_visible": false}'

    spy = _SpyLLM()
    reader = ScoreboardReader(
        spy,  # type: ignore[arg-type]
        model="gemini-3.1-flash-lite",
        use_local_ocr=True,
        cloud_fallback_after_misses=3,
    )
    reader.local_ocr.learned_boxes = [(10, 10, 200, 70)]
    blank = np.zeros((100, 300, 3), dtype=np.uint8)
    prev = MatchState(batting_team="ENG", runs=13, wickets=0, legal_balls=22, total_overs=50)

    # First 2 local misses return cleanly without invoking Cloud Vision
    for _ in range(2):
        snap = asyncio.run(reader.read(blank, prev_state=prev))
        assert snap.scoreboard_visible is False
        assert reader.last_source == "local-miss"
    assert spy.vision_calls == 0

    # On miss #3, Cloud Vision fallback kicks in
    snap3 = asyncio.run(reader.read(blank, prev_state=prev))
    assert snap3.scoreboard_visible is False
    assert spy.vision_calls == 1


def test_ring_buffer_is_due_and_recent_motion():
    buf = FrameRingBuffer(max_seconds=4.0, sample_fps=4.0, max_width=160)
    f1 = _make_textured_frame(11)
    f2 = _make_textured_frame(22)
    assert buf.is_due(ts=1.0) is True
    assert buf.push_if_due(f1, ts=1.0) is True
    assert buf.is_due(ts=1.1) is False
    assert buf.push_if_due(f1.copy(), ts=1.3) is True
    assert buf.recent_motion() == 0.0
    assert buf.push_if_due(f2, ts=1.6) is True
    assert buf.recent_motion() > 0.05
