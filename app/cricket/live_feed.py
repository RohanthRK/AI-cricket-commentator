from __future__ import annotations

import asyncio
import contextlib
import html
import json
import re
from dataclasses import dataclass, field
from typing import Optional

import httpx

from app.cricket.models import MatchState, ScoreboardSnapshot

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_CB_MATCH_ID_RE = re.compile(r"(?:live-cricket-scores|cricket-scores|commentary|comm)/(\d+)")
_CB_LINK_RE = re.compile(r'(/live-cricket-scores/(\d+)/([a-z0-9-]+))')
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PLAYER_SCORE_RE = re.compile(r"(\d+)\((\d+)\)")
_TEAM_SCORE_RE = re.compile(r"(\d+)\s*[-/]\s*(\d+)")


def parse_cricbuzz_match_id(target: str) -> Optional[str]:
    """Extract numeric Cricbuzz match ID from a URL or raw numeric ID string."""
    t = (target or "").strip()
    if not t:
        return None
    if t.isdigit():
        return t
    m = _CB_MATCH_ID_RE.search(t)
    if m:
        return m.group(1)
    head = t.split("/", 1)[0].strip()
    return head if head.isdigit() else None


def _clean_comm_html(raw: Optional[str]) -> str:
    if not raw:
        return ""
    stripped = _HTML_TAG_RE.sub("", raw)
    return re.sub(r"\s+", " ", html.unescape(stripped)).strip()


def _norm_over_key(overs: Optional[float]) -> Optional[str]:
    if overs is None or overs < 0:
        return None
    whole = int(overs + 1e-6)
    frac = round((overs - whole) * 10)
    if frac < 0 or frac > 6:
        return None
    if frac == 6:
        return f"{whole + 1}.0"
    return f"{whole}.{frac}"


def _extract_json_object_after(text: str, key: str) -> Optional[dict]:
    """Extract a balanced JSON object value for `key` from raw or backslash-escaped Next.js payloads."""
    for escaped in (False, True):
        needle = f'\\"{key}\\":' if escaped else f'"{key}":'
        idx = text.find(needle)
        if idx == -1:
            continue

        chunk = text[idx + len(needle) : idx + len(needle) + 65536]
        if escaped:
            # Unescape Next.js RSC payload slice once into normal JSON before brace scanning.
            chunk = chunk.replace("\\\\", "\\").replace('\\"', '"')

        start = chunk.find("{")
        if start == -1:
            continue

        depth = 0
        in_str = False
        esc_char = False
        end = -1
        for pos in range(start, len(chunk)):
            ch = chunk[pos]
            if in_str:
                if esc_char:
                    esc_char = False
                elif ch == "\\":
                    esc_char = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = pos + 1
                        break
        if end == -1:
            continue
        try:
            obj = json.loads(chunk[start:end])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


@dataclass
class LiveMatchSummary:
    match_id: str
    slug: str
    url: str
    title: str


@dataclass
class LiveBallUpdate:
    innings: int = 1
    overs: Optional[float] = None
    runs: Optional[int] = None
    wickets: Optional[int] = None
    batting_team: Optional[str] = None
    bowling_team: Optional[str] = None
    striker: Optional[str] = None
    striker_runs: Optional[int] = None
    striker_balls: Optional[int] = None
    non_striker: Optional[str] = None
    non_striker_runs: Optional[int] = None
    non_striker_balls: Optional[int] = None
    bowler: Optional[str] = None
    bowler_figures: Optional[str] = None
    target: Optional[int] = None
    event_tags: list[str] = field(default_factory=list)
    ball_commentary: Optional[str] = None
    match_status: Optional[str] = None
    timestamp_ms: int = 0


def parse_cricbuzz_comm_json(payload: dict) -> list[LiveBallUpdate]:
    """Parse Cricbuzz `/api/mcenter/comm/{id}` JSON into chronological LiveBallUpdate records."""
    comm_map = payload.get("matchCommentary") or {}
    if not isinstance(comm_map, dict):
        return []

    raw_items = sorted(
        (v for v in comm_map.values() if isinstance(v, dict)),
        key=lambda x: int(x.get("timestamp") or 0),
    )

    updates: list[LiveBallUpdate] = []
    latest_bat_team: Optional[str] = None
    latest_runs: Optional[int] = None
    latest_wkts: Optional[int] = None
    latest_striker: Optional[str] = None
    latest_s_runs: Optional[int] = None
    latest_s_balls: Optional[int] = None
    latest_non_striker: Optional[str] = None
    latest_ns_runs: Optional[int] = None
    latest_ns_balls: Optional[int] = None
    latest_bowler: Optional[str] = None
    latest_bowler_fig: Optional[str] = None

    for item in raw_items:
        over_sep = item.get("overSeparator")
        if isinstance(over_sep, dict):
            bt = over_sep.get("batTeamObj") or {}
            if bt.get("teamName"):
                latest_bat_team = str(bt["teamName"]).strip()
            tm = _TEAM_SCORE_RE.search(str(bt.get("teamScore") or ""))
            if tm:
                latest_runs = int(tm.group(1))
                latest_wkts = int(tm.group(2))

            bs = over_sep.get("batStrikerObj") or {}
            if bs.get("playerName"):
                latest_striker = str(bs["playerName"]).strip()
            sm = _PLAYER_SCORE_RE.search(str(bs.get("playerScore") or ""))
            if sm:
                latest_s_runs, latest_s_balls = int(sm.group(1)), int(sm.group(2))

            bns = over_sep.get("batNonStrikerObj") or {}
            if bns.get("playerName"):
                latest_non_striker = str(bns["playerName"]).strip()
            nsm = _PLAYER_SCORE_RE.search(str(bns.get("playerScore") or ""))
            if nsm:
                latest_ns_runs, latest_ns_balls = int(nsm.group(1)), int(nsm.group(2))

            bw = over_sep.get("bowlerObj") or {}
            if bw.get("playerName"):
                latest_bowler = str(bw["playerName"]).strip()
            if bw.get("playerScore"):
                latest_bowler_fig = str(bw["playerScore"]).strip()

        metric = item.get("ballMetric")
        overs_val: Optional[float] = None
        if metric is not None:
            try:
                overs_val = float(metric)
            except (TypeError, ValueError):
                overs_val = None
        elif isinstance(over_sep, dict) and over_sep.get("overNumber") is not None:
            try:
                overs_val = float(int(over_sep["overNumber"]))
            except (TypeError, ValueError):
                overs_val = None

        bat_det = item.get("batsmanDetails") or {}
        bowl_det = item.get("bowlerDetails") or {}
        striker_name = str(bat_det.get("playerName") or "").strip() or latest_striker
        bowler_name = str(bowl_det.get("playerName") or "").strip() or latest_bowler
        team_name = str(item.get("teamName") or "").strip() or latest_bat_team
        comm_text = _clean_comm_html(item.get("commText"))
        events = [str(e) for e in (item.get("event") or []) if e]

        if overs_val is None and not comm_text:
            continue

        updates.append(
            LiveBallUpdate(
                innings=int(item.get("inningsId") or 1),
                overs=overs_val,
                runs=latest_runs,
                wickets=latest_wkts,
                batting_team=team_name or None,
                striker=striker_name or None,
                striker_runs=latest_s_runs if striker_name == latest_striker else None,
                striker_balls=latest_s_balls if striker_name == latest_striker else None,
                non_striker=latest_non_striker if latest_non_striker != striker_name else None,
                non_striker_runs=latest_ns_runs if latest_non_striker != striker_name else None,
                non_striker_balls=latest_ns_balls if latest_non_striker != striker_name else None,
                bowler=bowler_name or None,
                bowler_figures=latest_bowler_fig if bowler_name == latest_bowler else None,
                event_tags=events,
                ball_commentary=comm_text or None,
                timestamp_ms=int(item.get("timestamp") or 0),
            )
        )

    return updates


def parse_cricbuzz_miniscore_html(page_html: str) -> Optional[LiveBallUpdate]:
    """Extract live miniscore snapshot embedded inside a Cricbuzz match page."""
    mini = _extract_json_object_after(page_html, "miniscore")
    if not mini:
        return None

    bat_team = mini.get("batTeam") or {}
    striker = mini.get("batsmanStriker") or {}
    non_striker = mini.get("batsmanNonStriker") or {}
    bowler = mini.get("bowlerStriker") or {}
    match_details = mini.get("matchScoreDetails") or {}

    innings_list = match_details.get("inningsScoreList") or []
    batting_team = None
    bowling_team = None
    innings_id = int(mini.get("inningsId") or 1)
    if isinstance(innings_list, list):
        for inn in innings_list:
            if not isinstance(inn, dict):
                continue
            if inn.get("inningsId") == innings_id and inn.get("batTeamName"):
                batting_team = str(inn["batTeamName"]).strip()
            elif inn.get("batTeamName"):
                bowling_team = str(inn["batTeamName"]).strip()

    overs_val: Optional[float] = None
    if mini.get("overs") is not None:
        try:
            overs_val = float(mini["overs"])
        except (TypeError, ValueError):
            overs_val = None

    target_val: Optional[int] = None
    if mini.get("target") not in (None, 0):
        try:
            target_val = int(mini["target"])
        except (TypeError, ValueError):
            target_val = None

    b_fig = None
    if bowler.get("overs") is not None:
        b_fig = (
            f"{bowler.get('overs')}-{bowler.get('maidens', 0)}-"
            f"{bowler.get('runs', 0)}-{bowler.get('wickets', 0)}"
        )

    return LiveBallUpdate(
        innings=innings_id,
        overs=overs_val,
        runs=int(bat_team["teamScore"]) if bat_team.get("teamScore") is not None else None,
        wickets=int(bat_team["teamWkts"]) if bat_team.get("teamWkts") is not None else None,
        batting_team=batting_team,
        bowling_team=bowling_team,
        striker=str(striker.get("name") or "").strip() or None,
        striker_runs=int(striker["runs"]) if striker.get("runs") is not None else None,
        striker_balls=int(striker["balls"]) if striker.get("balls") is not None else None,
        non_striker=str(non_striker.get("name") or "").strip() or None,
        non_striker_runs=int(non_striker["runs"]) if non_striker.get("runs") is not None else None,
        non_striker_balls=int(non_striker["balls"]) if non_striker.get("balls") is not None else None,
        bowler=str(bowler.get("name") or "").strip() or None,
        bowler_figures=b_fig,
        target=target_val,
        match_status=str(mini.get("status") or "").strip() or None,
    )


async def fetch_cricbuzz_live_matches(
    client: Optional[httpx.AsyncClient] = None,
) -> list[LiveMatchSummary]:
    """Fetch current cricket matches listed on Cricbuzz Live Scores."""
    own_client = client is None
    http = client or httpx.AsyncClient(headers=_DEFAULT_HEADERS, timeout=8.0, follow_redirects=True)
    try:
        resp = await http.get("https://www.cricbuzz.com/cricket-match/live-scores")
        resp.raise_for_status()
        seen_ids: set[str] = set()
        matches: list[LiveMatchSummary] = []
        for path, mid, slug in _CB_LINK_RE.findall(resp.text):
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            title = slug.replace("-", " ").upper()
            matches.append(
                LiveMatchSummary(
                    match_id=mid,
                    slug=slug,
                    url=f"https://www.cricbuzz.com{path}",
                    title=title,
                )
            )
        return matches
    finally:
        if own_client:
            await http.aclose()


class LiveCricketFeed:
    """
    Background live cricket web feed poller (Cricbuzz public endpoints).

    Since web feeds often lead live OTT/cable streams by 5-15 seconds, this client
    buffers ball-by-ball updates indexed by (innings, over.ball) so the commentator
    has exact batter, bowler, target, and pre-fetched delivery commentary ready
    the moment the ball arrives on screen—without spoiling outcomes ahead of video.
    """

    def __init__(
        self,
        match_url_or_id: str,
        poll_interval_sec: float = 2.5,
    ) -> None:
        self.raw_target = match_url_or_id.strip()
        self.match_id = parse_cricbuzz_match_id(self.raw_target)
        self.page_url = (
            self.raw_target
            if self.raw_target.startswith("http")
            else (f"https://www.cricbuzz.com/live-cricket-scores/{self.match_id}" if self.match_id else "")
        )
        self.poll_interval_sec = max(1.0, poll_interval_sec)
        self._http = httpx.AsyncClient(headers=_DEFAULT_HEADERS, timeout=7.0, follow_redirects=True)
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._balls_by_key: dict[tuple[int, str], LiveBallUpdate] = {}
        self.latest_mini: Optional[LiveBallUpdate] = None
        self.latest_comm: Optional[LiveBallUpdate] = None
        self.last_error: str = ""
        self._poll_count: int = 0

    @property
    def enabled(self) -> bool:
        return bool(self.match_id)

    def start(self) -> None:
        if not self.enabled or self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await self._http.aclose()

    async def poll_once(self) -> None:
        if not self.match_id:
            return
        try:
            comm_url = f"https://www.cricbuzz.com/api/mcenter/comm/{self.match_id}"
            resp = await self._http.get(comm_url)
            if resp.status_code == 200 and resp.content:
                updates = parse_cricbuzz_comm_json(resp.json())
                for upd in updates:
                    ov_key = _norm_over_key(upd.overs)
                    if ov_key is not None:
                        self._balls_by_key[(upd.innings, ov_key)] = upd
                if updates:
                    self.latest_comm = updates[-1]

            # Refresh rich miniscore (runs, striker/non-striker stats, bowler figs, target)
            # on startup and periodically every ~4 polls (~10s).
            if (self._poll_count % 4 == 0 or self.latest_mini is None) and self.page_url:
                page_resp = await self._http.get(self.page_url)
                if page_resp.status_code == 200:
                    mini = parse_cricbuzz_miniscore_html(page_resp.text)
                    if mini is not None:
                        self.latest_mini = mini
                        ov_key = _norm_over_key(mini.overs)
                        if ov_key is not None and (mini.innings, ov_key) not in self._balls_by_key:
                            self._balls_by_key[(mini.innings, ov_key)] = mini
            self.last_error = ""
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
        finally:
            self._poll_count += 1

    async def _poll_loop(self) -> None:
        while self._running:
            await self.poll_once()
            await asyncio.sleep(self.poll_interval_sec)

    def lookup_ball(self, innings: int, overs: Optional[float]) -> Optional[LiveBallUpdate]:
        ov_key = _norm_over_key(overs)
        if ov_key is None:
            return None
        return self._balls_by_key.get((innings, ov_key))

    def enrich_snapshot(
        self,
        snap: ScoreboardSnapshot,
        prev_state: Optional[MatchState] = None,
    ) -> tuple[ScoreboardSnapshot, Optional[str]]:
        """
        Enrich screen-captured snapshot with pre-fetched live feed metadata.

        Prefers exact `(innings, snap.overs)` match from the feed buffer so screen
        timing controls WHEN an event is announced, while authoritative web data supplies
        clean player names, bowler, target, and delivery description.
        """
        if not self.enabled:
            return snap, None

        innings = prev_state.innings if prev_state is not None else 1
        matched = self.lookup_ball(innings, snap.overs)
        fallback = self.latest_mini or self.latest_comm

        src = matched or fallback
        if src is None:
            return snap, None

        # Only blend fallback if teams plausibly match (avoid polluting wrong innings)
        if matched is None and snap.batting_team and src.batting_team:
            st = snap.batting_team.upper()
            ft = src.batting_team.upper()
            if st not in ft and ft not in st:
                return snap, None

        enriched = snap.model_copy()
        if not enriched.batting_team and src.batting_team:
            enriched.batting_team = src.batting_team
        if not enriched.bowling_team and src.bowling_team:
            enriched.bowling_team = src.bowling_team
        if enriched.target is None and src.target is not None:
            enriched.target = src.target

        if matched is not None:
            # Exact delivery synchronized: authoritatively fill striker/non-striker/bowler
            if matched.striker:
                enriched.striker = matched.striker
            if matched.striker_runs is not None:
                enriched.striker_runs = matched.striker_runs
            if matched.striker_balls is not None:
                enriched.striker_balls = matched.striker_balls
            if matched.non_striker and not enriched.non_striker:
                enriched.non_striker = matched.non_striker
            if matched.bowler:
                enriched.bowler = matched.bowler
            if matched.bowler_figures:
                enriched.bowler_figures = matched.bowler_figures
        else:
            # Fallback only fills missing fields so we never overwrite a delayed stream's striker
            if not enriched.striker and src.striker:
                enriched.striker = src.striker
            if not enriched.non_striker and src.non_striker:
                enriched.non_striker = src.non_striker
            if not enriched.bowler and src.bowler:
                enriched.bowler = src.bowler
            if not enriched.bowler_figures and src.bowler_figures:
                enriched.bowler_figures = src.bowler_figures

        hint = matched.ball_commentary if matched else None
        return enriched, hint

    def buffered_summary(self) -> str:
        latest = self.latest_mini or self.latest_comm
        if latest is None:
            return "connecting..."
        team = latest.batting_team or ""
        score = f"{latest.runs}/{latest.wickets}" if latest.runs is not None else ""
        ov = f"({latest.overs})" if latest.overs is not None else ""
        return f"{team} {score} {ov} | {latest.striker or '?'} vs {latest.bowler or '?'}".strip()
