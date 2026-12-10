from __future__ import annotations

import asyncio
import re
import threading
from typing import Optional

import cv2
import numpy as np
from PIL import Image
import winocr

from app.cricket.models import MatchState, ScoreboardSnapshot
from app.cricket.state_machine import overs_to_legal_balls

_SCORE_SLASH_RE = re.compile(r"(?<![.\d])(\d{1,3})\s*/\s*(\d{1,2})\b")
_SCORE_DASH_RE = re.compile(r"(?<![.\d-])(\d{1,3})\s*-\s*(\d{1,2})(?![.\d-])")
# Handles 'P13.4/50' (Powerplay P1 touching 3.4) and normal '3.4' while ignoring bowler figures '1.4-0-7-0'
_OVERS_RE = re.compile(r"\b(?:P[1-3])?(\d{1,3}\.[0-6])\b(?!\s*-\s*\d)", re.IGNORECASE)
_TARGET_RE = re.compile(r"\bTARGET\s*[:\-]?\s*(\d{1,3})\b", re.IGNORECASE)
_NEED_RE = re.compile(r"\bNEED\s+(\d{1,3})\s+(?:OFF|FROM|IN)\b", re.IGNORECASE)

# Matches batter stats like 'Roy 8(14)', 'Bairstow 4 (8)', 'Klaasen 42*(21)'
_BATTER_STAT_RE = re.compile(
    r"([A-Za-z][A-Za-z.'\-]{1,18})\s*(\d{1,3})\s*(\*?)\s*[\(\[]\s*(\d{1,3})\s*[\)\]]"
)
# Matches bowler figures like 'Bumrah 0-7 (1.4)' or 'Starc 3.2-0-28-1'
_BOWLER_FIG_RE = re.compile(
    r"([A-Za-z][A-Za-z.'\-]{1,18})\s+(\d{1,2}-\d{1,3}(?:\s*\(\d{1,2}\.[0-6]\)|-\d{1,3}-\d{1,2})?)"
)

_rapid_ocr_lock = threading.Lock()
_rapid_ocr_instance = None


def _get_rapid_ocr():
    global _rapid_ocr_instance
    with _rapid_ocr_lock:
        if _rapid_ocr_instance is None:
            from rapidocr_onnxruntime import RapidOCR

            _rapid_ocr_instance = RapidOCR(use_angle_cls=False, use_text_det=True)
        return _rapid_ocr_instance


def _fix_numeric_ocr_token(token: str) -> str:
    """Fix common OCR glyph confusions inside numeric/score/over tokens only."""
    if not re.search(r"[\d/]", token):
        return token
    cleaned = token.replace("Ø", "0").replace("ø", "0")
    cleaned = re.sub(r"(?<=[0-9/.])[Oo]", "0", cleaned)
    cleaned = re.sub(r"[Oo](?=[0-9/.])", "0", cleaned)
    cleaned = re.sub(r"(?<=[0-9/.])[Il|]", "1", cleaned)
    cleaned = re.sub(r"[Il|](?=[0-9/.])", "1", cleaned)
    return cleaned


def normalize_ocr_text(raw_text: str) -> str:
    # Normalize fullwidth brackets/punctuation produced by RapidOCR (e.g. '（8)')
    text = (
        raw_text.replace("（", "(")
        .replace("）", ")")
        .replace("／", "/")
        .replace("：", ":")
    )
    tokens = text.split()
    return " ".join(_fix_numeric_ocr_token(t) for t in tokens)


def preprocess_for_winocr(bgr: np.ndarray) -> Image.Image:
    h, w = bgr.shape[:2]
    img = bgr
    if h < 300:
        scale = 1.5 if h >= 140 else 2.0
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def preprocess_high_contrast(bgr: np.ndarray) -> Image.Image:
    h, w = bgr.shape[:2]
    img = bgr
    if h < 300:
        scale = 1.5 if h >= 140 else 2.0
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    sharp = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)
    return Image.fromarray(sharp)


def _extract_batters(text: str) -> list[tuple[str, int, int, bool]]:
    """Return list of (name, runs, balls, has_star_marker)."""
    found: list[tuple[str, int, int, bool]] = []
    seen_names: set[str] = set()
    for m in _BATTER_STAT_RE.finditer(text):
        name = m.group(1).strip()
        if name.upper() in {"TARGET", "NEED", "TOSS", "OV", "OVERS", "RUNS", "BALLS"}:
            continue
        runs = int(m.group(2))
        starred = bool(m.group(3))
        balls = int(m.group(4))
        key = name.lower()
        if key not in seen_names and runs <= 400 and balls <= 400:
            seen_names.add(key)
            found.append((name, runs, balls, starred))
    return found[:2]


def _resolve_striker_and_non_striker(
    batters: list[tuple[str, int, int, bool]],
    prev_state: Optional[MatchState],
) -> tuple[Optional[str], Optional[int], Optional[int], Optional[str], Optional[int], Optional[int]]:
    """
    Determine which batter is currently on strike without blindly repeating prev_state.striker.
    """
    if not batters:
        if prev_state is not None:
            return (
                prev_state.striker,
                prev_state.striker_runs,
                prev_state.striker_balls,
                prev_state.non_striker,
                prev_state.non_striker_runs,
                prev_state.non_striker_balls,
            )
        return None, None, None, None, None, None

    # 1. Explicit star marker
    for idx, (name, runs, balls, starred) in enumerate(batters):
        if starred:
            other = batters[1 - idx] if len(batters) == 2 else None
            return (
                name,
                runs,
                balls,
                (other[0] if other else None),
                (other[1] if other else None),
                (other[2] if other else None),
            )

    # 2. Compare runs/balls delta against prev_state
    if prev_state is not None and len(batters) == 2:
        prev_stats: dict[str, tuple[int, Optional[int]]] = {}
        if prev_state.striker and prev_state.striker_runs is not None:
            prev_stats[prev_state.striker.lower()] = (prev_state.striker_runs, prev_state.striker_balls)
        if prev_state.non_striker and prev_state.non_striker_runs is not None:
            prev_stats[prev_state.non_striker.lower()] = (prev_state.non_striker_runs, prev_state.non_striker_balls)

        changed_indices: list[int] = []
        new_indices: list[int] = []
        for idx, (name, runs, balls, _) in enumerate(batters):
            p = prev_stats.get(name.lower())
            if p is None:
                new_indices.append(idx)
            else:
                p_runs, p_balls = p
                if runs > p_runs or (p_balls is not None and balls > p_balls):
                    changed_indices.append(idx)

        if len(changed_indices) == 1:
            s_idx = changed_indices[0]
            s = batters[s_idx]
            ns = batters[1 - s_idx]
            return s[0], s[1], s[2], ns[0], ns[1], ns[2]

        if len(new_indices) == 1:
            s_idx = new_indices[0]
            s = batters[s_idx]
            ns = batters[1 - s_idx]
            return s[0], s[1], s[2], ns[0], ns[1], ns[2]

    # 3. Single batter parsed
    if len(batters) == 1:
        b = batters[0]
        return b[0], b[1], b[2], None, None, None

    # 4. Neither explicitly starred or changed yet -> keep prev_state striker if present
    if prev_state is not None and prev_state.striker:
        names_lower = {b[0].lower(): b for b in batters}
        if prev_state.striker.lower() in names_lower:
            s = names_lower[prev_state.striker.lower()]
            others = [b for b in batters if b[0].lower() != prev_state.striker.lower()]
            ns = others[0] if others else None
            return (
                s[0],
                s[1],
                s[2],
                (ns[0] if ns else None),
                (ns[1] if ns else None),
                (ns[2] if ns else None),
            )

    return batters[0][0], batters[0][1], batters[0][2], batters[1][0], batters[1][1], batters[1][2]


def parse_ocr_scoreboard(
    raw_text: str,
    prev_state: Optional[MatchState] = None,
) -> Optional[ScoreboardSnapshot]:
    """
    Parse score, overs, batters (resolving striker dynamically), bowler, and target
    from local OCR text.
    """
    text = normalize_ocr_text(raw_text)
    if not text.strip():
        return None

    runs: Optional[int] = None
    wickets: Optional[int] = None

    for m_slash in _SCORE_SLASH_RE.finditer(text):
        r_val, w_val = int(m_slash.group(1)), int(m_slash.group(2))
        if 0 <= w_val <= 10 and 0 <= r_val <= 999:
            runs, wickets = r_val, w_val
            break

    if runs is None or wickets is None:
        for m_dash in _SCORE_DASH_RE.finditer(text):
            a, b = int(m_dash.group(1)), int(m_dash.group(2))
            if 0 <= b <= 10 and 0 <= a <= 999:
                if a <= 10 and b > 10 and (prev_state is None or b >= prev_state.runs):
                    wickets, runs = a, b
                else:
                    runs, wickets = a, b
                break

    if runs is None or wickets is None:
        return None

    # Ignore '/50' or '/20' in '3.4/50' — _OVERS_RE extracts '3.4' cleanly even from 'P13.4/50'
    overs_candidates: list[float] = []
    for m in _OVERS_RE.finditer(text):
        # Skip overs inside parentheses like bowler figures '0-7 (1.4)'
        start = m.start()
        if start > 0 and text[start - 1] == "(":
            continue
        overs_candidates.append(float(m.group(1)))

    if not overs_candidates:
        return None

    chosen_overs: Optional[float] = None
    if prev_state is not None:
        valid = []
        for ov in overs_candidates:
            lb = overs_to_legal_balls(ov)
            if lb is not None and lb <= prev_state.total_overs * 6:
                valid.append((ov, lb))
        forward = [(ov, lb) for ov, lb in valid if 0 <= (lb - prev_state.legal_balls) <= 18]
        if forward:
            forward.sort(key=lambda x: x[1])
            chosen_overs = forward[0][0]
        elif prev_state.legal_balls >= 18:
            early = [(ov, lb) for ov, lb in valid if lb <= 12]
            if early:
                chosen_overs = early[0][0]
    else:
        for ov in overs_candidates:
            if overs_to_legal_balls(ov) is not None:
                chosen_overs = ov
                break

    if chosen_overs is None:
        return None

    # Reject obvious backward OCR misreads (e.g. WinOCR reading '0/5' from '/50' when runs=11)
    if prev_state is not None:
        chosen_balls = overs_to_legal_balls(chosen_overs) or 0
        is_innings_reset = prev_state.legal_balls >= 18 and chosen_balls <= 12 and runs < prev_state.runs
        if not is_innings_reset and (runs < prev_state.runs or wickets < prev_state.wickets):
            return None

    target: Optional[int] = prev_state.target if prev_state is not None else None
    m_tgt = _TARGET_RE.search(text)
    if m_tgt:
        t_val = int(m_tgt.group(1))
        if t_val > 0:
            target = t_val
    else:
        m_need = _NEED_RE.search(text)
        if m_need:
            needed = int(m_need.group(1))
            if needed >= 0:
                target = runs + needed

    batters = _extract_batters(text)
    striker, s_runs, s_balls, non_striker, ns_runs, ns_balls = _resolve_striker_and_non_striker(
        batters, prev_state
    )

    bowler = prev_state.bowler if prev_state else None
    bowler_fig = prev_state.bowler_figures if prev_state else None
    m_bowl = _BOWLER_FIG_RE.search(text)
    if m_bowl:
        cand_bowl = m_bowl.group(1).strip()
        if cand_bowl.lower() not in {b[0].lower() for b in batters}:
            bowler = cand_bowl
            bowler_fig = m_bowl.group(2).strip()

    upper = text.upper()
    badge: Optional[str] = None
    if re.search(r"\bSIX\b", upper):
        badge = "6"
    elif re.search(r"\bFOUR\b", upper):
        badge = "4"
    elif re.search(r"\bWICKET\b|\bOUT\b", upper):
        badge = "W"

    return ScoreboardSnapshot(
        scoreboard_visible=True,
        runs=runs,
        wickets=wickets,
        overs=chosen_overs,
        batting_team=prev_state.batting_team if prev_state else None,
        bowling_team=prev_state.bowling_team if prev_state else None,
        striker=striker,
        striker_runs=s_runs,
        striker_balls=s_balls,
        non_striker=non_striker,
        non_striker_runs=ns_runs,
        non_striker_balls=ns_balls,
        bowler=bowler,
        bowler_figures=bowler_fig,
        target=target,
        last_ball_badge=badge,
        confidence=0.92,
    )


def _is_relevant_box(norm_text: str) -> bool:
    if _SCORE_SLASH_RE.search(norm_text) or _SCORE_DASH_RE.search(norm_text):
        return True
    if _OVERS_RE.search(norm_text):
        return True
    if _BATTER_STAT_RE.search(norm_text) or _BOWLER_FIG_RE.search(norm_text):
        return True
    if _TARGET_RE.search(norm_text) or _NEED_RE.search(norm_text):
        return True
    return False


def _detect_and_learn_boxes(bgr: np.ndarray) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Run full RapidOCR detector once to learn tight score/overs/batter/bowler boxes."""
    h, w = bgr.shape[:2]
    scale = 1.0
    img = bgr
    if w > 1280:
        scale = 1280.0 / float(w)
        img = cv2.resize(bgr, (1280, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    ocr = _get_rapid_ocr()
    res, _ = ocr(img)
    if not res:
        return "", []

    texts: list[str] = []
    boxes: list[tuple[int, int, int, int]] = []
    for item in res:
        box, txt, _conf = item
        texts.append(txt)
        norm = normalize_ocr_text(txt)
        if _is_relevant_box(norm):
            xs = [int(pt[0] / scale) for pt in box]
            ys = [int(pt[1] / scale) for pt in box]
            x1 = max(0, min(xs) - 10)
            y1 = max(0, min(ys) - 5)
            x2 = min(w, max(xs) + 10)
            y2 = min(h, max(ys) + 5)
            if (x2 - x1) >= 20 and (y2 - y1) >= 12:
                boxes.append((x1, y1, x2, y2))

    return " ".join(texts), boxes


def _run_batched_rec(bgr: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> str:
    """Run fast batched RapidOCR text_rec (~40-75ms) on pre-learned score/batter boxes."""
    h, w = bgr.shape[:2]
    crops = []
    for x1, y1, x2, y2 in boxes:
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w, x2), min(h, y2)
        if cx2 > cx1 and cy2 > cy1:
            crops.append(bgr[cy1:cy2, cx1:cx2])
    if not crops:
        return ""
    ocr = _get_rapid_ocr()
    rec_res, _ = ocr.text_rec(crops)
    return " ".join(r[0] for r in (rec_res or []) if r and r[0])


class LocalScoreboardOCR:
    """
    Stateful ultra-fast local ML OCR (~25-65ms warm):
      - Learns tight bounding boxes (score, overs, batters, bowler) on first detection.
      - Runs single batched RapidOCR `text_rec` on those 4-5 boxes on every ball (~25-65ms).
      - Preserves learned boxes across brief replays/overlays to avoid 900ms re-scans.
    """

    def __init__(
        self,
        use_rapid_ocr: bool = True,
        max_misses_before_redetect: int = 8,
    ) -> None:
        self.use_rapid_ocr = use_rapid_ocr
        self.max_misses_before_redetect = max(1, max_misses_before_redetect)
        self.learned_boxes: list[tuple[int, int, int, int]] = []
        self._miss_streak: int = 0

    def reset_boxes(self) -> None:
        self.learned_boxes = []
        self._miss_streak = 0

    async def read(
        self,
        bgr: np.ndarray,
        prev_state: Optional[MatchState] = None,
    ) -> tuple[Optional[ScoreboardSnapshot], str, str]:
        # 1. Fastest path (~20-55ms): batched text_rec on already-learned scoreboard boxes
        if self.use_rapid_ocr and self.learned_boxes:
            raw_batch = await asyncio.to_thread(_run_batched_rec, bgr, self.learned_boxes)
            snap_b = parse_ocr_scoreboard(raw_batch, prev_state=prev_state)
            if snap_b is not None:
                self._miss_streak = 0
                return snap_b, raw_batch, "rapidocr-fast"

            self._miss_streak += 1
            # If the learned score strip doesn't even contain digits (replay/ad/UI), return
            # immediately in ~25ms without burning ~800ms on full box re-detection.
            digit_count = sum(c.isdigit() for c in raw_batch)
            if digit_count < 2 or (self._miss_streak % self.max_misses_before_redetect != 0):
                if digit_count >= 2 and self._miss_streak % 2 == 1:
                    pil = preprocess_for_winocr(bgr)
                    res = await winocr.recognize_pil(pil, "en")
                    raw_win = getattr(res, "text", "") or ""
                    snap_win = parse_ocr_scoreboard(raw_win, prev_state=prev_state)
                    if snap_win is not None:
                        self._miss_streak = 0
                        return snap_win, raw_win, "winocr"
                    return None, raw_batch or raw_win, "rapidocr-fast-miss"
                return None, raw_batch, "rapidocr-fast-miss"

        # 2. WinOCR fast path (~25-40ms) on crisp high-contrast scoreboards
        pil = preprocess_for_winocr(bgr)
        res = await winocr.recognize_pil(pil, "en")
        raw1 = getattr(res, "text", "") or ""
        snap1 = parse_ocr_scoreboard(raw1, prev_state=prev_state)
        if snap1 is not None:
            self._miss_streak = 0
            return snap1, raw1, "winocr"

        # 3. Full RapidOCR detector to read + learn tight boxes for all future balls
        if self.use_rapid_ocr:
            raw_det, boxes = await asyncio.to_thread(_detect_and_learn_boxes, bgr)
            snap_det = parse_ocr_scoreboard(raw_det, prev_state=prev_state)
            if snap_det is not None:
                if boxes:
                    self.learned_boxes = boxes
                self._miss_streak = 0
                return snap_det, raw_det, "rapidocr"

        return None, raw1, "none"


async def read_scoreboard_winocr(
    bgr: np.ndarray,
    prev_state: Optional[MatchState] = None,
) -> tuple[Optional[ScoreboardSnapshot], str]:
    pil = preprocess_for_winocr(bgr)
    res = await winocr.recognize_pil(pil, "en")
    raw_text = getattr(res, "text", "") or ""
    return parse_ocr_scoreboard(raw_text, prev_state=prev_state), raw_text


async def read_scoreboard_local_ml(
    bgr: np.ndarray,
    prev_state: Optional[MatchState] = None,
    use_rapid_ocr: bool = True,
) -> tuple[Optional[ScoreboardSnapshot], str, str]:
    return await LocalScoreboardOCR(use_rapid_ocr=use_rapid_ocr).read(bgr, prev_state=prev_state)
