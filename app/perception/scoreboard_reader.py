from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Optional

import httpx
import numpy as np

from app.capture.screen import encode_jpeg
from app.commentary.llm_client import LLMClient
from app.cricket.models import MatchState, ScoreboardSnapshot
from app.perception.local_ocr import LocalScoreboardOCR


SCOREBOARD_SYSTEM_PROMPT = (
    "Extract live cricket scoreboard data from the cropped image as compact single-line JSON. "
    "Look for a bat icon, star '*', or arrow next to the batter ON STRIKE to set `striker` accurately. "
    "Formats: '142/3' or '142-3' -> runs=142, wickets=3; Australian '3-142' -> wickets=3, runs=142. "
    "IMPORTANT: In '8.5/50' or 'P1 8.5/50' or '14.2/20', '50' or '20' is total overs, NEVER target! "
    "Set target ONLY if explicit text says 'TARGET N', 'NEED X FROM Y', or 'TO WIN'. "
    "Use null if unreadable. If no scoreboard is visible, set scoreboard_visible=false, confidence=0.0."
)

SCOREBOARD_USER_PROMPT = (
    'Return compact JSON keys: '
    '{"scoreboard_visible":bool,"runs":int|null,"wickets":int|null,"overs":float|null,'
    '"batting_team":str|null,"bowling_team":str|null,"striker":str|null,'
    '"striker_runs":int|null,"striker_balls":int|null,"non_striker":str|null,'
    '"non_striker_runs":int|null,"non_striker_balls":int|null,"bowler":str|null,"bowler_figures":str|null,'
    '"target":int|null,"last_ball_badge":str|null,"confidence":float}'
)


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    return json.loads(text)


class ScoreboardReader:
    """
    Hybrid Tier 1 reader:
    - Fast path (~45-70ms, $0): persistent LocalScoreboardOCR with learned tight boxes.
    - Fallback path: Cloud Vision mini-model for MATCH_INIT (team/batters/bowler) or unreadable frames.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        model: str,
        use_local_ocr: bool = True,
        cloud_fallback_after_misses: int = 20,
    ) -> None:
        self.llm = llm_client
        self.model = model
        self.use_local_ocr = use_local_ocr
        self.cloud_fallback_after_misses = max(1, cloud_fallback_after_misses)
        self.local_ocr = LocalScoreboardOCR(use_rapid_ocr=use_local_ocr)
        self._local_miss_streak: int = 0
        self.last_raw_response: str = ""
        self.last_error: str = ""
        self.last_source: str = "cloud"

    async def read(
        self,
        scoreboard_bgr: np.ndarray,
        prev_state: Optional[MatchState] = None,
    ) -> ScoreboardSnapshot:
        # Fast local ML/OCR path once match team/player metadata is initialized
        if self.use_local_ocr and prev_state is not None:
            try:
                local_snap, ocr_text, engine_name = await self.local_ocr.read(
                    scoreboard_bgr, prev_state=prev_state
                )
                if local_snap is not None:
                    self._local_miss_streak = 0
                    self.last_source = engine_name
                    self.last_raw_response = ocr_text
                    self.last_error = ""
                    return local_snap
                self._local_miss_streak += 1
                # Avoid stalling ~3s on Cloud Vision for transient replay/hidden frames.
                if self._local_miss_streak < self.cloud_fallback_after_misses:
                    self.last_source = "local-miss"
                    self.last_raw_response = ocr_text
                    self.last_error = ""
                    return ScoreboardSnapshot(scoreboard_visible=False, confidence=0.0)
            except Exception:
                pass

        # On MATCH_INIT, learn tight RapidOCR boxes in parallel with Cloud Vision
        # so the very next ball uses ~50ms batched text_rec immediately!
        local_learn_task = None
        if self.use_local_ocr and not self.local_ocr.learned_boxes:
            local_learn_task = asyncio.create_task(
                self.local_ocr.read(scoreboard_bgr, prev_state=prev_state)
            )

        self.last_source = "cloud"
        crop_jpeg = encode_jpeg(scoreboard_bgr, max_width=900, quality=72)
        candidates = self.llm.candidate_models(self.model)
        raw = ""
        for idx, active_model in enumerate(candidates):
            is_last = idx == len(candidates) - 1
            try:
                raw = await self.llm.generate_json(
                    model=active_model,
                    system_prompt=SCOREBOARD_SYSTEM_PROMPT,
                    user_prompt=SCOREBOARD_USER_PROMPT,
                    images_jpeg=[crop_jpeg],
                    purpose="vision",
                    max_output_tokens=200,
                    retry_on_status=is_last,
                )
                break
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if code in (429, 404, 500, 502, 503, 504):
                    self.llm.mark_cooldown(active_model, 3600.0 if code == 404 else 180.0)
                    if not is_last:
                        continue
                if local_learn_task is not None:
                    try:
                        local_snap, ocr_text, engine_name = await local_learn_task
                        if local_snap is not None:
                            self.last_source = engine_name
                            self.last_raw_response = ocr_text
                            self.last_error = f"cloud {code} fallback -> local"
                            return local_snap
                    except Exception:
                        pass
                raise

        if local_learn_task is not None:
            try:
                await local_learn_task
            except Exception:
                pass

        self.last_raw_response = raw
        try:
            data = parse_json_payload(raw)
            snap = ScoreboardSnapshot.model_validate(data)
            self.last_error = ""
            if snap.scoreboard_visible:
                self._local_miss_streak = 0
                if prev_state is not None and local_learn_task is None:
                    self.local_ocr.reset_boxes()
            return snap
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return ScoreboardSnapshot(scoreboard_visible=False, confidence=0.0)
