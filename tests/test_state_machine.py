from __future__ import annotations

from app.cricket.models import EventType, ScoreboardSnapshot
from app.cricket.state_machine import CricketStateTracker, overs_to_legal_balls


def test_overs_to_legal_balls():
    assert overs_to_legal_balls(0.0) == 0
    assert overs_to_legal_balls(0.4) == 4
    assert overs_to_legal_balls(14.5) == 89
    assert overs_to_legal_balls(14.6) == 90
    assert overs_to_legal_balls(20.0) == 120
    assert overs_to_legal_balls(-1.0) is None
    assert overs_to_legal_balls(1.8) is None


def test_ball_progression_four_wicket_and_over_complete():
    tracker = CricketStateTracker(total_overs=20)

    ev0 = tracker.update(
        ScoreboardSnapshot(
            runs=140, wickets=2, overs=14.4, batting_team="IND",
            striker="Kohli", striker_runs=47, striker_balls=30, bowler="Starc", target=180,
        )
    )
    assert len(ev0) == 1
    assert ev0[0].event_type == EventType.MATCH_INIT
    # 100 milestone was already passed at 140 -> must NOT re-trigger later
    assert 100 in ev0[0].state.announced_team_milestones

    # Four -> Kohli reaches 51 (milestone) + boundary 4
    ev1 = tracker.update(
        ScoreboardSnapshot(
            runs=144, wickets=2, overs=14.5, batting_team="IND",
            striker="Kohli", striker_runs=51, striker_balls=31, bowler="Starc",
        )
    )
    types1 = [e.event_type for e in ev1]
    assert EventType.BOUNDARY_FOUR in types1
    assert EventType.MILESTONE in types1
    assert tracker.state is not None
    assert tracker.state.partnership_runs == 4
    assert tracker.state.rrr is not None

    # Wicket on 15.0 -> WICKET + single merged OVER_COMPLETE analyst event (no duplicate milestone)
    ev2 = tracker.update(
        ScoreboardSnapshot(
            runs=144, wickets=3, overs=15.0, batting_team="IND",
            striker="Kohli", striker_runs=51, striker_balls=32, bowler="Starc",
            last_ball_badge="W",
        )
    )
    types2 = [e.event_type for e in ev2]
    assert types2 == [EventType.WICKET, EventType.OVER_COMPLETE]
    assert ev2[0].snapshot_badge == "WICKET"
    assert tracker.state.partnership_runs == 0


def test_fact_sheet_has_exact_chase_math():
    tracker = CricketStateTracker(total_overs=20)
    tracker.update(ScoreboardSnapshot(runs=168, wickets=4, overs=18.4, target=186))
    ev = tracker.update(ScoreboardSnapshot(runs=172, wickets=4, overs=18.5, target=186))[0]
    facts = ev.to_fact_sheet()
    assert "Need 14 runs from 7 balls remaining" in facts
    assert "CURRENT_SCORE: Batting 172/4" in facts
    assert "OVERS_BOWLED: 18.5" in facts


def test_glitch_rejection_and_two_frame_confirmation():
    tracker = CricketStateTracker(total_overs=20)
    tracker.update(ScoreboardSnapshot(runs=42, wickets=1, overs=5.2))

    assert tracker.update(ScoreboardSnapshot(scoreboard_visible=False, confidence=0.0)) == []
    assert tracker.update(ScoreboardSnapshot(runs=32, wickets=1, overs=5.2)) == []
    assert tracker.update(ScoreboardSnapshot(runs=92, wickets=1, overs=5.3)) == []

    ev = tracker.update(ScoreboardSnapshot(runs=43, wickets=1, overs=5.3))
    assert len(ev) == 1
    assert ev[0].event_type == EventType.RUNS_SCORED
    assert ev[0].runs_delta == 1


def test_innings_break_detection():
    tracker = CricketStateTracker(total_overs=20)
    tracker.update(ScoreboardSnapshot(runs=175, wickets=6, overs=19.5))

    ev = tracker.update(ScoreboardSnapshot(runs=4, wickets=0, overs=0.1, target=176))
    assert len(ev) == 1
    assert ev[0].event_type == EventType.INNINGS_BREAK
    assert tracker.state is not None
    assert tracker.state.innings == 2
    assert tracker.state.target == 176


def test_highlight_jump_mid_over_does_not_trigger_over_complete():
    tracker = CricketStateTracker(total_overs=20)
    tracker.update(ScoreboardSnapshot(runs=31, wickets=1, overs=1.5, target=244))
    # Jump from 1.5 -> 2.3 (e.g. highlight skip): NOT end of over 2!
    ev = tracker.update(
        ScoreboardSnapshot(runs=45, wickets=1, overs=2.3, last_ball_badge="6", target=244)
    )
    types = [e.event_type for e in ev]
    assert EventType.OVER_COMPLETE not in types
    assert EventType.BOUNDARY_SIX in types


def test_single_event_per_ball_merges_over_complete():
    tracker = CricketStateTracker(total_overs=20, single_event_per_ball=True)
    tracker.update(ScoreboardSnapshot(runs=77, wickets=7, overs=12.4))
    events = tracker.update(ScoreboardSnapshot(runs=82, wickets=7, overs=13.0))
    assert len(events) == 1
    assert events[0].event_type == EventType.RUNS_SCORED
    assert "End of over 13" in events[0].detail
