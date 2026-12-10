from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass
from typing import AsyncIterator, Optional

import httpx

from app.commentary.llm_client import LLMClient
from app.cricket.models import CricketEvent, EventType, MatchState
from app.utils.config import CommentaryConfig, LLMConfig


PLAY_BY_PLAY_SYSTEM_PROMPT = """You are Ryan, the electric lead TV cricket broadcaster (think Ravi Shastri + Ian Bishop + Ian Smith).
Voice & Style Rules:
1. Speak like a passionate human broadcaster live on air—vivid, dramatic, rhythmic. Plain spoken text ONLY (no markdown, bullets, hashtags, or emojis).
2. DO NOT sound like a scoreboard ticker! Never recite full score/overs every ball. Focus on the cricket action itself!
3. Match real stadium emotion: sharp, tense, and punchy on dots/singles; explosive hype on FOURS, SIXES, and WICKETS ("BANG! Cracked through cover!", "TIMBER! Knocked him over!", "Oh, pure theatre!").
4. Accuracy: NEVER invent or alter numbers from Facts. NEVER call a BOUNDARY_FOUR a SIX or a BOUNDARY_SIX a FOUR. NEVER confuse OVERS_BOWLED (e.g. 8.2 overs) with runs! Never confuse WICKET with WIDE. On MATCH_INIT, set the live match tension crisply.
5. Visual Cricket Action: Attached sequential frames show the delivery moment before the score ticked. Describe cricket mechanics you genuinely see—line & length, inswing/outswing/seam, shot type, edge, catch taken/dropped, bowled stumps, misfield/overthrow—plus the bowler-batter battle. NEVER narrate clouds, sunshine, aerial views, balconies, or casual post-ball walking!
6. Never repeat openers from Recent Spoken Lines. Deliver ONE punchy broadcast sentence under the word limit."""

ANALYST_SYSTEM_PROMPT = """You are Aiden, the sharp former international cricketer beside Ryan in the commentary box (think Ricky Ponting + Harsha Bhogle + Nasser Hussain).
Voice & Style Rules:
1. Riff naturally off what Ryan just said—sound like a real two-man TV box ("Spot on, Ryan—", "You can feel the squeeze here...", "Look at what the skipper's setting up..."). Plain spoken text ONLY.
2. Focus strictly on live cricket tactics and biomechanics—seam/swing, batter trigger/footwork, field gaps, matchup pressure, dropped catches, overthrows, or replay angles. NEVER narrate clouds, sunshine, scenery, or balconies!
3. Never alter numbers from the Facts block.
4. Never repeat points or openers from Recent Spoken Lines. Deliver 1-2 crisp lines under the word limit."""

AMBIENT_SYSTEM_PROMPT = """You are {speaker_name} in a live TV cricket commentary box alongside {other_name}, keeping natural broadcast analysis flowing between deliveries.
Rules:
1. You are {speaker_name} — NEVER address yourself as {speaker_name} or say "Spot on, {speaker_name}"! You may address {other_name}.
2. STRICT ANTI-HALLUCINATION RULE: NO new delivery was bowled since Recent Spoken Lines! NEVER invent a shot, leave, pull-back, drive, yorker, edge, or ball outcome that is not in Recent Spoken Lines or Facts!
3. Talk genuinely like a live TV box during dead-ball gaps: dissect bowler vs batter matchups, field ring gaps, strike-rate pressure, or what needs to happen next—and ONLY mention visual details if a REPLAY, DRS check, or bowler walking back is clearly shown on the frame.
4. STRICT BAN: NEVER narrate clouds, sunshine, aerial views, or balconies. Never repeat Recent Spoken Lines. Plain spoken text ONLY, 1 crisp sentence under the word limit."""

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class CommentarySegment:
    role: str  # "play_by_play" | "analyst"
    text: str
    urgency: int
    event_type: EventType


class CommentaryEngine:
    """
    Continuous two-speed streaming cricket commentator with anti-repetition memory.

    - Play-by-play: immediate, high-energy reaction streamed sentence-by-sentence.
    - Analyst: tactical insight & banter on wickets, milestones, and over completions.
    - Ambient: live visual box chatter during dead-ball gaps so broadcasts never go silent.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        llm_config: LLMConfig,
        comm_config: CommentaryConfig,
    ) -> None:
        self.llm = llm_client
        self.llm_cfg = llm_config
        self.cfg = comm_config
        self._recent_lines: deque[str] = deque(
            maxlen=max(1, comm_config.anti_repetition_window)
        )
        self._last_play_call_ts: float = 0.0
        self._last_speaker: str = ""

    def should_speak(self, event: CricketEvent, now: Optional[float] = None) -> bool:
        if event.event_type == EventType.BALL_DOT and not self.cfg.commentate_dot_balls:
            if event.urgency < 3:
                return False

        if event.role == "analyst" and self.cfg.mode != "dual":
            if event.event_type == EventType.OVER_COMPLETE:
                return True
            if event.event_type not in (EventType.MILESTONE, EventType.INNINGS_BREAK):
                return False

        ts = now if now is not None else time.monotonic()
        if event.urgency < 4 and event.role == "play_by_play":
            if (ts - self._last_play_call_ts) < self.cfg.min_seconds_between_calls:
                return False
        return True

    async def stream_event_sentences(
        self,
        event: CricketEvent,
        action_frames_jpeg: Optional[list[bytes]] = None,
    ) -> AsyncIterator[CommentarySegment]:
        now = time.monotonic()
        if not self.should_speak(event, now=now):
            return

        is_analyst = event.role == "analyst" and self.cfg.mode == "dual"
        role = "analyst" if is_analyst else "play_by_play"
        model = self.llm_cfg.analyst_model if is_analyst else self.llm_cfg.commentary_model
        system_prompt = ANALYST_SYSTEM_PROMPT if is_analyst else PLAY_BY_PLAY_SYSTEM_PROMPT
        word_limit = self.cfg.max_words_over if is_analyst else self.cfg.max_words_ball
        max_tokens = 80 if is_analyst else 34

        use_images = self._select_images(event, action_frames_jpeg or [])
        user_prompt = self._build_user_prompt(
            event=event,
            word_limit=word_limit,
            has_action_images=bool(use_images),
            is_analyst=is_analyst,
        )

        if not is_analyst:
            self._last_play_call_ts = now

        async for seg in self._stream_model_segments(
            primary_model=model,
            extras=[self.llm_cfg.analyst_model] if not is_analyst else None,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images_jpeg=use_images,
            role=role,
            urgency=event.urgency,
            event_type=event.event_type,
            max_tokens=max_tokens,
            temperature=0.78 if not is_analyst else 0.72,
        ):
            yield seg

    async def stream_ambient_chatter(
        self,
        state: Optional[MatchState],
        screen_frame_jpeg: Optional[bytes] = None,
        screen_frames_jpeg: Optional[list[bytes]] = None,
    ) -> AsyncIterator[CommentarySegment]:
        """Keep live box chatter flowing naturally during dead-ball gaps and replays."""
        if not self.cfg.continuous_chatter:
            return

        if self.cfg.mode == "dual":
            # Always alternate away from whoever spoke last so Ryan never replies to himself
            use_analyst = (self._last_speaker == "Ryan")
        else:
            use_analyst = False

        role = "analyst" if use_analyst else "play_by_play"
        speaker_name = "Aiden" if use_analyst else "Ryan"
        other_name = "Ryan" if use_analyst else "Aiden"
        system_prompt = AMBIENT_SYSTEM_PROMPT.format(
            speaker_name=speaker_name,
            other_name=other_name,
        )
        model = self.llm_cfg.commentary_model

        recent = list(self._recent_lines)
        recent_block = "\n".join(recent) if recent else "(just went on air)"

        if state is not None:
            chase = (
                f"Target {state.target}, need {state.runs_needed} off {state.balls_remaining} balls."
                if state.target is not None
                else f"CRR {state.crr:.2f}"
            )
            ctx = (
                f"Match: {state.batting_team} {state.runs}/{state.wickets} ({state.overs_str}/{state.total_overs} ov, {state.phase}). "
                f"{chase} Striker: {state.striker or 'Unknown'}, Non-striker: {state.non_striker or 'Unknown'}, "
                f"Bowler: {state.bowler or 'Unknown'}."
            )
        else:
            ctx = "Live broadcast visible on screen (waiting for full scoreboard graphic to settle)."

        frames = (
            list(screen_frames_jpeg)
            if screen_frames_jpeg
            else ([screen_frame_jpeg] if screen_frame_jpeg else [])
        )
        visual_note = (
            "One current live broadcast frame is attached ONLY to check if a replay, DRS check, or field setup is visibly on screen. "
            "Do NOT invent a new shot or delivery—ground your insight in the current match state, partnership, and upcoming tactical battle."
            if frames
            else "Build immediate tactical cricket insight (bowler grip/angles, field ring, batter pressure)."
        )

        user_prompt = (
            f"{ctx}\n\n"
            f"Recent Spoken Lines (continue naturally, DO NOT repeat):\n{recent_block}\n\n"
            f"{visual_note}\n"
            f"Deliver ONE crisp, natural cricket line in {self.cfg.language} (max {self.cfg.max_words_ambient} words)."
        )

        async for seg in self._stream_model_segments(
            primary_model=model,
            extras=[self.llm_cfg.analyst_model],
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images_jpeg=frames,
            role=role,
            urgency=1,
            event_type=EventType.AMBIENT_CHATTER,
            max_tokens=45,
            temperature=0.82,
        ):
            yield seg

    async def _stream_model_segments(
        self,
        primary_model: str,
        extras: Optional[list[str]],
        system_prompt: str,
        user_prompt: str,
        images_jpeg: list[bytes],
        role: str,
        urgency: int,
        event_type: EventType,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[CommentarySegment]:
        buffer = ""
        chunk_acc = ""
        full_text_parts: list[str] = []
        emitted_count = 0

        models_to_try = (
            self.llm.candidate_models(primary_model, extras=extras)
            if hasattr(self.llm, "candidate_models")
            else [primary_model]
        )

        for idx, active_model in enumerate(models_to_try):
            is_last = idx == len(models_to_try) - 1
            try:
                stream_kwargs = dict(
                    model=active_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    images_jpeg=images_jpeg,
                    purpose="commentary",
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                if hasattr(self.llm, "candidate_models"):
                    stream_kwargs["retry_on_status"] = is_last
                async for token in self.llm.stream_text(**stream_kwargs):
                    buffer += token
                    full_text_parts.append(token)

                    parts = _SENTENCE_SPLIT_RE.split(buffer)
                    if len(parts) > 1:
                        for completed in parts[:-1]:
                            clean = completed.strip()
                            if clean:
                                chunk_acc = f"{chunk_acc} {clean}".strip() if chunk_acc else clean
                                threshold = 12 if emitted_count == 0 else 75
                                if len(chunk_acc) >= threshold:
                                    yield CommentarySegment(
                                        role=role,
                                        text=chunk_acc,
                                        urgency=urgency,
                                        event_type=event_type,
                                    )
                                    chunk_acc = ""
                                    emitted_count += 1
                        buffer = parts[-1]
                break
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if code in (429, 404, 500, 502, 503, 504) and not full_text_parts:
                    if hasattr(self.llm, "mark_cooldown"):
                        self.llm.mark_cooldown(active_model, 3600.0 if code == 404 else 180.0)
                    if not is_last:
                        buffer = ""
                        chunk_acc = ""
                        continue
                raise

        tail = buffer.strip()
        if tail:
            chunk_acc = f"{chunk_acc} {tail}".strip() if chunk_acc else tail
        if chunk_acc:
            yield CommentarySegment(
                role=role,
                text=chunk_acc,
                urgency=urgency,
                event_type=event_type,
            )

        complete_line = "".join(full_text_parts).strip()
        if complete_line:
            speaker_tag = "Aiden" if role == "analyst" else "Ryan"
            self._last_speaker = speaker_tag
            if self.cfg.anti_repetition_window > 0:
                self._recent_lines.append(f"[{speaker_tag}] {complete_line}")

    def _select_images(
        self,
        event: CricketEvent,
        action_frames: list[bytes],
    ) -> list[bytes]:
        if not action_frames:
            return []
        mode = self.llm_cfg.attach_action_frames
        if mode == "never":
            return []
        if mode == "always":
            return action_frames[-self.llm_cfg.max_action_frames :]
        if mode == "smart":
            if event.event_type == EventType.BALL_DOT and event.role == "play_by_play":
                # Attach final 2 frames (impact + follow-through/drop/overthrow check) quickly
                return action_frames[-min(2, self.llm_cfg.max_action_frames) :]
            return action_frames[-self.llm_cfg.max_action_frames :]
        if self.cfg.mode == "dual":
            if event.role == "analyst":
                return action_frames[-self.llm_cfg.max_action_frames :]
            return []
        if event.event_type in (
            EventType.BOUNDARY_FOUR,
            EventType.BOUNDARY_SIX,
            EventType.WICKET,
        ):
            return action_frames[-self.llm_cfg.max_action_frames :]
        return []

    def _build_user_prompt(
        self,
        event: CricketEvent,
        word_limit: int,
        has_action_images: bool,
        is_analyst: bool,
    ) -> str:
        facts = event.to_fact_sheet()
        recent = list(self._recent_lines)
        recent_block = "\n".join(recent) if recent else "(just went on air)"

        visual_note = (
            "Chronological action frames right before the score ticked are attached. "
            "Read how the ball was bowled/swung, the shot/edge, catch vs drop, stumps, overthrow, or replay."
            if has_action_images
            else "NO action frames attached — build excitement around the duel, pressure, and stakes without guessing shot direction."
        )
        lead_note = (
            f"\nCONTINUATION RULE: You ALREADY shouted '{event.lead_in_spoken}' on air milliseconds ago — "
            f"continue smoothly into the batter, bowler, shot/dismissal & impact WITHOUT repeating '{event.lead_in_spoken}'!"
            if event.lead_in_spoken
            else ""
        )
        task = (
            f"Jump in naturally in {self.cfg.language} (max {word_limit} words). React to Ryan's line if relevant—don't repeat dry score stats."
            if is_analyst
            else f"Deliver vivid live play-by-play in {self.cfg.language} (max {word_limit} words). Make it sound electric, NOT like reading a spreadsheet!"
        )

        return (
            f"Style: {self.cfg.style}\n"
            f"--- AUTHORITATIVE MATCH FACTS (NEVER ALTER NUMBERS) ---\n"
            f"{facts}\n\n"
            f"--- RECENT SPOKEN LINES (DO NOT REPEAT OPENERS OR RE-STATE SAME NUMBERS) ---\n"
            f"{recent_block}\n\n"
            f"{visual_note}{lead_note}\n"
            f"{task}"
        )
