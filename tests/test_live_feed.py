from __future__ import annotations

import json

from app.cricket.live_feed import (
    LiveBallUpdate,
    LiveCricketFeed,
    parse_cricbuzz_comm_json,
    parse_cricbuzz_match_id,
    parse_cricbuzz_miniscore_html,
)
from app.cricket.models import MatchState, ScoreboardSnapshot


def test_parse_cricbuzz_match_id():
    assert parse_cricbuzz_match_id("148001") == "148001"
    assert (
        parse_cricbuzz_match_id(
            "https://www.cricbuzz.com/live-cricket-scores/155837/engwu19-vs-indwu19"
        )
        == "155837"
    )
    assert parse_cricbuzz_match_id("not-a-match") is None


def test_parse_cricbuzz_comm_json_and_enrich_no_spoiler():
    payload = {
        "matchCommentary": {
            "1000": {
                "commType": "commentary",
                "commText": "Bumrah to Roy, 1 run, tucked to square leg",
                "inningsId": 1,
                "event": ["none", "all"],
                "ballMetric": 3.3,
                "teamName": "ENG",
                "overSeparator": None,
                "batsmanDetails": {"playerName": "Jason Roy"},
                "bowlerDetails": {"playerName": "Jasprit Bumrah"},
                "timestamp": 1000,
            },
            "2000": {
                "commType": "commentary",
                "commText": "Bumrah to Bairstow, <b>FOUR</b>, booming outswinger edged past slip!",
                "inningsId": 1,
                "event": ["four", "all"],
                "ballMetric": 3.4,
                "teamName": "ENG",
                "overSeparator": {
                    "overNumber": 4,
                    "batTeamObj": {"teamName": "ENG", "teamScore": "17-0"},
                    "batStrikerObj": {"playerName": "Jonny Bairstow", "playerScore": "8(9)"},
                    "batNonStrikerObj": {"playerName": "Jason Roy", "playerScore": "8(14)"},
                    "bowlerObj": {"playerName": "Jasprit Bumrah", "playerScore": "1.4-0-11-0"},
                },
                "batsmanDetails": {"playerName": "Jonny Bairstow"},
                "bowlerDetails": {"playerName": "Jasprit Bumrah"},
                "timestamp": 2000,
            },
        }
    }

    updates = parse_cricbuzz_comm_json(payload)
    assert len(updates) == 2
    assert updates[1].striker == "Jonny Bairstow"
    assert updates[1].bowler == "Jasprit Bumrah"
    assert updates[1].ball_commentary == "Bumrah to Bairstow, FOUR, booming outswinger edged past slip!"

    feed = LiveCricketFeed("148001")
    for upd in updates:
        feed._balls_by_key[(1, f"{upd.overs:.1f}")] = upd
    feed.latest_comm = updates[-1]

    # When broadcast is still at 3.3, do NOT leak 3.4's commentary note!
    snap_33 = ScoreboardSnapshot(runs=11, wickets=0, overs=3.3, batting_team="ENG")
    enriched_33, note_33 = feed.enrich_snapshot(snap_33, prev_state=None)
    assert enriched_33.striker == "Jason Roy"
    assert enriched_33.bowler == "Jasprit Bumrah"
    assert note_33 == "Bumrah to Roy, 1 run, tucked to square leg"

    # Once broadcast reaches 3.4, buffered delivery metadata + note unlock immediately
    snap_34 = ScoreboardSnapshot(runs=17, wickets=0, overs=3.4, batting_team="ENG")
    prev = MatchState(innings=1, batting_team="ENG", runs=11, wickets=0, legal_balls=21)
    enriched_34, note_34 = feed.enrich_snapshot(snap_34, prev_state=prev)
    assert enriched_34.striker == "Jonny Bairstow"
    assert enriched_34.striker_runs == 8
    assert enriched_34.bowler == "Jasprit Bumrah"
    assert "booming outswinger" in (note_34 or "")


def test_parse_cricbuzz_miniscore_html_escaped_rsc():
    mini_obj = {
        "inningsId": 2,
        "batTeam": {"teamScore": 123, "teamWkts": 3},
        "batsmanStriker": {"name": "Samaira Raghav", "runs": 22, "balls": 15},
        "batsmanNonStriker": {"name": "Kumari Palak", "runs": 6, "balls": 3},
        "bowlerStriker": {"name": "Phoebe Brett", "overs": "3.4", "maidens": 0, "runs": 21, "wickets": 1},
        "overs": 16.4,
        "target": 120,
        "status": "India Women U19 won by 7 wkts",
        "matchScoreDetails": {
            "inningsScoreList": [
                {"inningsId": 1, "batTeamName": "ENGWU19"},
                {"inningsId": 2, "batTeamName": "INDWU19"},
            ]
        },
    }
    escaped = json.dumps(mini_obj).replace('"', '\\"')
    fake_html = f'<script>self.__next_f.push([1,"\\"miniscore\\":{escaped},\\"matchHeader\\":{{}}"])</script>'
    parsed = parse_cricbuzz_miniscore_html(fake_html)
    assert isinstance(parsed, LiveBallUpdate)
    assert parsed.batting_team == "INDWU19"
    assert parsed.bowling_team == "ENGWU19"
    assert parsed.runs == 123
    assert parsed.wickets == 3
    assert parsed.overs == 16.4
    assert parsed.target == 120
    assert parsed.striker == "Samaira Raghav"
    assert parsed.bowler == "Phoebe Brett"
    assert parsed.bowler_figures == "3.4-0-21-1"
