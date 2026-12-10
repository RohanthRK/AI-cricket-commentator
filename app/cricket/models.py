from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ScoreboardSnapshot(BaseModel):
    """Structured state parsed from a single scoreboard frame."""

    scoreboard_visible: bool = True
    runs: Optional[int] = Field(default=None, ge=0)
    wickets: Optional[int] = Field(default=None, ge=0, le=10)
    overs: Optional[float] = Field(default=None, ge=0.0)
    batting_team: Optional[str] = None
    bowling_team: Optional[str] = None
    striker: Optional[str] = None
    striker_runs: Optional[int] = Field(default=None, ge=0)
    striker_balls: Optional[int] = Field(default=None, ge=0)
    non_striker: Optional[str] = None
    non_striker_runs: Optional[int] = Field(default=None, ge=0)
    non_striker_balls: Optional[int] = Field(default=None, ge=0)
    bowler: Optional[str] = None
    bowler_figures: Optional[str] = None
    target: Optional[int] = Field(default=None, ge=1)
    last_ball_badge: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class EventType(str, Enum):
    MATCH_INIT = "MATCH_INIT"
    BALL_DOT = "BALL_DOT"
    RUNS_SCORED = "RUNS_SCORED"
    BOUNDARY_FOUR = "BOUNDARY_FOUR"
    BOUNDARY_SIX = "BOUNDARY_SIX"
    WICKET = "WICKET"
    EXTRAS_OR_NO_BALL = "EXTRAS_OR_NO_BALL"
    OVER_COMPLETE = "OVER_COMPLETE"
    MILESTONE = "MILESTONE"
    INNINGS_BREAK = "INNINGS_BREAK"
    AMBIENT_CHATTER = "AMBIENT_CHATTER"


class MatchState(BaseModel):
    """Authoritative deterministic cricket state maintained across balls."""

    innings: int = 1
    batting_team: str = "Batting"
    bowling_team: str = "Bowling"
    runs: int = 0
    wickets: int = 0
    legal_balls: int = 0
    total_overs: int = 20
    target: Optional[int] = None

    striker: Optional[str] = None
    striker_runs: Optional[int] = None
    striker_balls: Optional[int] = None
    non_striker: Optional[str] = None
    non_striker_runs: Optional[int] = None
    non_striker_balls: Optional[int] = None
    bowler: Optional[str] = None
    bowler_figures: Optional[str] = None

    partnership_runs: int = 0
    partnership_balls: int = 0
    recent_balls: list[str] = Field(default_factory=list)
    announced_team_milestones: set[int] = Field(default_factory=set)
    announced_batter_milestones: set[str] = Field(default_factory=set)

    @property
    def overs_str(self) -> str:
        return f"{self.legal_balls // 6}.{self.legal_balls % 6}"

    @property
    def crr(self) -> float:
        if self.legal_balls <= 0:
            return 0.0
        return round((self.runs * 6.0) / self.legal_balls, 2)

    @property
    def runs_needed(self) -> Optional[int]:
        if self.target is None:
            return None
        return max(0, self.target - self.runs)

    @property
    def balls_remaining(self) -> int:
        return max(0, self.total_overs * 6 - self.legal_balls)

    @property
    def rrr(self) -> Optional[float]:
        if self.target is None:
            return None
        needed = self.runs_needed or 0
        if needed == 0:
            return 0.0
        if self.balls_remaining <= 0:
            return 99.99
        return round((needed * 6.0) / self.balls_remaining, 2)

    @property
    def phase(self) -> str:
        completed_overs = self.legal_balls // 6
        if self.total_overs <= 20:
            if completed_overs < 6:
                return "POWERPLAY"
            if completed_overs < 15:
                return "MIDDLE_OVERS"
            if completed_overs == self.total_overs - 1:
                return "FINAL_OVER"
            return "DEATH_OVERS"
        if self.total_overs <= 50:
            if completed_overs < 10:
                return "POWERPLAY"
            if completed_overs < 40:
                return "MIDDLE_OVERS"
            return "DEATH_OVERS"
        return "TEST_SESSION"


class CricketEvent(BaseModel):
    """A validated ball/over/milestone event produced by the state machine."""

    event_type: EventType
    runs_delta: int = 0
    wickets_delta: int = 0
    balls_delta: int = 0
    urgency: int = Field(default=2, ge=1, le=5)
    role: str = "play_by_play"  # "play_by_play" | "analyst"
    detail: str = ""
    snapshot_badge: Optional[str] = None
    web_ball_note: Optional[str] = None
    lead_in_spoken: Optional[str] = None
    state: MatchState

    def to_fact_sheet(self) -> str:
        """Render an unambiguous, pre-computed plain-text fact sheet for the LLM."""
        s = self.state
        overs_whole = s.legal_balls // 6
        overs_balls = s.legal_balls % 6
        lines = [
            f"EVENT_TYPE: {self.event_type.value}",
            f"EVENT_SUMMARY: {self.detail}",
            f"CURRENT_SCORE: {s.batting_team} {s.runs}/{s.wickets} ({s.runs} runs for {s.wickets} wickets)",
            f"OVERS_BOWLED: {s.overs_str} ({overs_whole} overs and {overs_balls} balls of {s.total_overs} overs) | CRR {s.crr:.2f}",
            f"SCORE_RULE: Team runs is EXACTLY {s.runs} (never confuse overs '{s.overs_str}' with runs!).",
            f"MATCH_PHASE: {s.phase}",
        ]
        if self.web_ball_note:
            lines.append(f"LIVE_WEB_DELIVERY_NOTE: {self.web_ball_note}")
        if s.target is not None:
            lines.append(
                f"CHASE_EQUATION_EXACT: Target {s.target} | Need {s.runs_needed} runs from {s.balls_remaining} balls remaining | RRR {s.rrr:.2f}"
            )
        striker_stat = s.striker or "Unknown"
        if s.striker_runs is not None and s.striker_balls is not None:
            striker_stat += f" ({s.striker_runs} runs off {s.striker_balls} balls)"
        elif s.striker_runs is not None:
            striker_stat += f" ({s.striker_runs} runs)"
        lines.append(f"STRIKER: {striker_stat}")

        if s.non_striker:
            ns = s.non_striker + (f" ({s.non_striker_runs})" if s.non_striker_runs is not None else "")
            lines.append(f"NON_STRIKER: {ns}")

        bowler_stat = s.bowler or "Unknown"
        if s.bowler_figures:
            bowler_stat += f" ({s.bowler_figures})"
        lines.append(f"BOWLER: {bowler_stat}")

        if s.partnership_balls > 0 or s.partnership_runs > 0:
            lines.append(f"PARTNERSHIP: {s.partnership_runs} runs ({s.partnership_balls} balls)")
        if s.recent_balls:
            lines.append(f"RECENT_BALLS: {' '.join(s.recent_balls[-6:])}")
        return "\n".join(lines)
