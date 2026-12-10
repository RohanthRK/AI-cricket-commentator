from __future__ import annotations

from typing import Optional

from app.cricket.models import CricketEvent, EventType, MatchState, ScoreboardSnapshot


def overs_to_legal_balls(overs: float) -> Optional[int]:
    """
    Convert cricket over notation (e.g. 14.5) to total legal balls (89).

    Handles floating-point representation noise (e.g. 14.499999) and transient
    '.6' displays before the scoreboard rolls to the next whole over.
    """
    if overs < 0:
        return None
    whole = int(overs + 1e-6)
    frac = round((overs - whole) * 10)
    if frac < 0 or frac > 6:
        return None
    if frac == 6:
        return (whole + 1) * 6
    return whole * 6 + frac


def _normalize_badge(badge: Optional[str], wickets_delta: int) -> Optional[str]:
    if not badge:
        return None
    b = badge.strip().upper()
    if wickets_delta > 0 and b in {"W", "OUT", "WICKET"}:
        return "WICKET"
    if b in {"WD", "WIDE"}:
        return "WIDE"
    if b in {"NB", "NO BALL", "NO_BALL"}:
        return "NO_BALL"
    return badge.strip()


class CricketStateTracker:
    """
    Deterministic cricket state machine with OCR/vision glitch rejection.

    Maintains authoritative score, overs, partnership, milestones, and emits
    validated CricketEvent objects when meaningful match state changes occur.
    """

    def __init__(
        self,
        total_overs: int = 20,
        min_confidence: float = 0.55,
        single_event_per_ball: bool = False,
    ) -> None:
        self.total_overs = total_overs
        self.min_confidence = min_confidence
        self.single_event_per_ball = single_event_per_ball
        self.state: Optional[MatchState] = None
        self._pending_anomaly: Optional[tuple[int, int, int]] = None

    def update(self, snap: ScoreboardSnapshot) -> list[CricketEvent]:
        if not snap.scoreboard_visible or snap.confidence < self.min_confidence:
            return []

        if snap.runs is None or snap.wickets is None or snap.overs is None:
            return []

        legal_balls = overs_to_legal_balls(snap.overs)
        if legal_balls is None:
            return []

        # Initial match lock-on: pre-mark milestones already passed before tuning in
        if self.state is None:
            self.state = self._build_initial_state(snap, legal_balls)
            chase_note = (
                f" Chasing {self.state.target}, needing {self.state.runs_needed} off {self.state.balls_remaining} balls."
                if self.state.target is not None
                else ""
            )
            return [
                CricketEvent(
                    event_type=EventType.MATCH_INIT,
                    urgency=3,
                    role="play_by_play",
                    detail=(
                        f"Joining live play: {self.state.batting_team} {self.state.runs}/{self.state.wickets} "
                        f"in {self.state.overs_str} overs.{chase_note}"
                    ),
                    snapshot_badge=None,
                    state=self.state.model_copy(deep=True),
                )
            ]

        prev = self.state

        # Detect start of a new innings (score reset near 0.x - 2.0 overs or target appeared)
        if self._is_new_innings(prev, snap, legal_balls):
            new_innings = prev.innings + 1
            self.state = self._build_initial_state(snap, legal_balls, innings=new_innings)
            self._pending_anomaly = None
            return [
                CricketEvent(
                    event_type=EventType.INNINGS_BREAK,
                    urgency=4,
                    role="analyst",
                    detail=(
                        f"New innings underway! {self.state.batting_team} begin their chase"
                        + (f" of {self.state.target}." if self.state.target else ".")
                    ),
                    snapshot_badge=None,
                    state=self.state.model_copy(deep=True),
                )
            ]

        runs_delta = snap.runs - prev.runs
        wickets_delta = snap.wickets - prev.wickets
        balls_delta = legal_balls - prev.legal_balls

        # Reject backward jumps from transient OCR glitches
        if runs_delta < 0 or wickets_delta < 0 or balls_delta < 0:
            return []

        # Ignore identical core score/ball readings (just flicker or unchanged)
        if runs_delta == 0 and wickets_delta == 0 and balls_delta == 0:
            self._merge_player_metadata(prev, snap)
            return []

        # Guard against sudden impossible single-frame OCR misreads (e.g. +50 runs on 1 ball).
        # Require 2 consecutive matching readings before accepting an anomalous jump.
        sig = (snap.runs, snap.wickets, legal_balls)
        is_anomalous = (
            (balls_delta <= 1 and runs_delta > 7)
            or wickets_delta > 1
            or balls_delta > 6
        )
        if is_anomalous:
            if self._pending_anomaly != sig:
                self._pending_anomaly = sig
                return []
        self._pending_anomaly = None

        prev_over_num = prev.legal_balls // 6
        curr_over_num = legal_balls // 6
        norm_badge = _normalize_badge(snap.last_ball_badge, wickets_delta)

        next_state = prev.model_copy(deep=True)
        next_state.runs = snap.runs
        next_state.wickets = snap.wickets
        next_state.legal_balls = legal_balls
        self._merge_player_metadata(next_state, snap)

        if wickets_delta > 0:
            next_state.partnership_runs = 0
            next_state.partnership_balls = 0
        else:
            next_state.partnership_runs += runs_delta
            next_state.partnership_balls += balls_delta

        ball_symbol = self._format_ball_symbol(
            runs_delta=runs_delta,
            wickets_delta=wickets_delta,
            balls_delta=balls_delta,
            badge=norm_badge,
        )
        if ball_symbol:
            next_state.recent_balls.append(ball_symbol)
            next_state.recent_balls = next_state.recent_balls[-12:]

        events: list[CricketEvent] = []

        # Primary ball/delivery event
        primary_type, urgency, detail = self._classify_delivery(
            runs_delta=runs_delta,
            wickets_delta=wickets_delta,
            balls_delta=balls_delta,
            badge=norm_badge,
            state=next_state,
        )
        events.append(
            CricketEvent(
                event_type=primary_type,
                runs_delta=runs_delta,
                wickets_delta=wickets_delta,
                balls_delta=balls_delta,
                urgency=urgency,
                role="play_by_play",
                detail=detail,
                snapshot_badge=norm_badge,
                state=next_state.model_copy(deep=True),
            )
        )

        # Collect any newly crossed milestones & over completion into AT MOST ONE analyst event,
        # or fold into the primary event when `single_event_per_ball` is enabled (--fast / single mode).
        milestone_msgs = self._check_new_milestones(prev, next_state, runs_delta)
        over_ended = (legal_balls % 6 == 0) and (curr_over_num > prev_over_num) and legal_balls > 0

        if over_ended or milestone_msgs:
            analyst_parts: list[str] = []
            if milestone_msgs:
                analyst_parts.extend(milestone_msgs)
            if over_ended:
                analyst_parts.append(
                    f"End of over {curr_over_num}: {next_state.batting_team} "
                    f"{next_state.runs}/{next_state.wickets} (CRR {next_state.crr:.2f})."
                )
            if self.single_event_per_ball:
                events[0].detail = f"{events[0].detail} {' '.join(analyst_parts)}".strip()
                if milestone_msgs:
                    events[0].urgency = max(events[0].urgency, 4)
            else:
                analyst_type = EventType.OVER_COMPLETE if over_ended else EventType.MILESTONE
                analyst_urgency = 4 if milestone_msgs else 3
                events.append(
                    CricketEvent(
                        event_type=analyst_type,
                        urgency=analyst_urgency,
                        role="analyst",
                        detail=" ".join(analyst_parts),
                        state=next_state.model_copy(deep=True),
                    )
                )

        self.state = next_state
        return events

    def _build_initial_state(
        self,
        snap: ScoreboardSnapshot,
        legal_balls: int,
        innings: int = 1,
    ) -> MatchState:
        state = MatchState(
            innings=innings,
            batting_team=snap.batting_team or "Batting",
            bowling_team=snap.bowling_team or "Bowling",
            runs=snap.runs or 0,
            wickets=snap.wickets or 0,
            legal_balls=legal_balls,
            total_overs=self.total_overs,
            target=snap.target,
            striker=snap.striker,
            striker_runs=snap.striker_runs,
            striker_balls=snap.striker_balls,
            non_striker=snap.non_striker,
            non_striker_runs=snap.non_striker_runs,
            non_striker_balls=snap.non_striker_balls,
            bowler=snap.bowler,
            bowler_figures=snap.bowler_figures,
        )
        for team_mark in (50, 100, 150, 200, 250, 300, 350):
            if state.runs >= team_mark:
                state.announced_team_milestones.add(team_mark)
        if state.striker and state.striker_runs is not None:
            for mark in (50, 100, 150, 200):
                if state.striker_runs >= mark:
                    state.announced_batter_milestones.add(f"{state.striker}:{mark}")
        if state.non_striker and state.non_striker_runs is not None:
            for mark in (50, 100, 150, 200):
                if state.non_striker_runs >= mark:
                    state.announced_batter_milestones.add(f"{state.non_striker}:{mark}")
        return state

    @staticmethod
    def _is_new_innings(
        prev: MatchState,
        snap: ScoreboardSnapshot,
        legal_balls: int,
    ) -> bool:
        if prev.legal_balls >= 18 and legal_balls <= 12 and (snap.runs or 0) < prev.runs:
            return True
        if prev.target is None and snap.target is not None and legal_balls < prev.legal_balls:
            return True
        return False

    @staticmethod
    def _merge_player_metadata(target: MatchState, snap: ScoreboardSnapshot) -> None:
        if snap.batting_team:
            target.batting_team = snap.batting_team
        if snap.bowling_team:
            target.bowling_team = snap.bowling_team
        if snap.striker:
            target.striker = snap.striker
        if snap.striker_runs is not None:
            target.striker_runs = snap.striker_runs
        if snap.striker_balls is not None:
            target.striker_balls = snap.striker_balls
        if snap.non_striker:
            target.non_striker = snap.non_striker
        if snap.non_striker_runs is not None:
            target.non_striker_runs = snap.non_striker_runs
        if snap.non_striker_balls is not None:
            target.non_striker_balls = snap.non_striker_balls
        if snap.bowler:
            target.bowler = snap.bowler
        if snap.bowler_figures:
            target.bowler_figures = snap.bowler_figures
        if snap.target is not None:
            target.target = snap.target

    @staticmethod
    def _format_ball_symbol(
        runs_delta: int,
        wickets_delta: int,
        balls_delta: int,
        badge: Optional[str],
    ) -> str:
        if wickets_delta > 0:
            return "W" if runs_delta == 0 else f"W+{runs_delta}"
        if balls_delta == 0 and runs_delta > 0:
            b = (badge or "").upper()
            if "NO_BALL" in b or "NB" in b:
                return f"{runs_delta}nb"
            if "WIDE" in b or "WD" in b:
                return f"{runs_delta}wd"
            return f"{runs_delta}ex"
        if balls_delta > 0:
            return str(runs_delta)
        return ""

    @staticmethod
    def _classify_delivery(
        runs_delta: int,
        wickets_delta: int,
        balls_delta: int,
        badge: Optional[str],
        state: MatchState,
    ) -> tuple[EventType, int, str]:
        batter = state.striker or "The batter"
        bowler = state.bowler or "the bowler"

        if wickets_delta > 0:
            return (
                EventType.WICKET,
                5,
                f"WICKET! {bowler} dismisses a batter — {state.batting_team} now {state.runs}/{state.wickets}!",
            )
        if balls_delta == 0 and runs_delta > 0:
            tag = badge or "extra"
            return (
                EventType.EXTRAS_OR_NO_BALL,
                2,
                f"Extra ({tag}) — {runs_delta} run(s) added, delivery to be re-bowled.",
            )
        if runs_delta == 6 or (badge and badge.strip().upper() in {"6", "SIX"} and runs_delta >= 6):
            return (
                EventType.BOUNDARY_SIX,
                5,
                f"SIX! {batter} hits {bowler} over the rope for 6 runs!",
            )
        if runs_delta == 4 or (badge and badge.strip().upper() in {"4", "FOUR"} and runs_delta == 4):
            return (
                EventType.BOUNDARY_FOUR,
                4,
                f"FOUR! {batter} scores a boundary off {bowler}.",
            )
        if runs_delta == 0 and balls_delta >= 1:
            urgency = 3 if state.phase in ("DEATH_OVERS", "FINAL_OVER") and state.target else 1
            return (
                EventType.BALL_DOT,
                urgency,
                f"Dot ball from {bowler} to {batter}.",
            )
        return (
            EventType.RUNS_SCORED,
            2,
            f"{runs_delta} run(s) taken by {batter} off {bowler}.",
        )

    @staticmethod
    def _check_new_milestones(
        prev: MatchState,
        state: MatchState,
        runs_delta: int,
    ) -> list[str]:
        msgs: list[str] = []
        if state.target is not None and prev.runs < state.target <= state.runs:
            msgs.append(f"TARGET REACHED! {state.batting_team} have chased down {state.target}!")

        if runs_delta > 0:
            for team_mark in (50, 100, 150, 200, 250, 300, 350):
                if (
                    prev.runs < team_mark <= state.runs
                    and team_mark not in state.announced_team_milestones
                ):
                    state.announced_team_milestones.add(team_mark)
                    if team_mark >= 100:
                        msgs.append(f"Team {team_mark} up for {state.batting_team} ({state.runs}/{state.wickets}).")

        if state.striker and state.striker_runs is not None:
            for mark in (50, 100, 150, 200):
                key = f"{state.striker}:{mark}"
                if state.striker_runs >= mark and key not in state.announced_batter_milestones:
                    state.announced_batter_milestones.add(key)
                    label = "half-century" if mark == 50 else ("century" if mark == 100 else f"{mark}")
                    msgs.append(f"Milestone: {state.striker} reaches {state.striker_runs} ({label})!")
        return msgs
