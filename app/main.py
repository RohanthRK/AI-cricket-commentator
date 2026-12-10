from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import httpx

from app.capture.region_selector import RegionSelector, prompt_select_window, run_interactive_calibration
from app.capture.screen import FrameRingBuffer, ScreenCapture, encode_jpeg
from app.capture.window import (
    check_window_capture_status,
    find_window_by_title,
    get_window_rect,
    is_window_focused,
)
from app.commentary.engine import CommentaryEngine
from app.commentary.llm_client import LLMClient
from app.cricket.live_feed import LiveCricketFeed, fetch_cricbuzz_live_matches
from app.cricket.models import CricketEvent, ScoreboardSnapshot
from app.cricket.state_machine import CricketStateTracker
from app.perception.change_detector import ScoreboardChangeDetector
from app.perception.scoreboard_reader import ScoreboardReader
from app.tts.speaker import SpeechItem, SpeechPipeline
from app.utils.config import PROJECT_ROOT, Settings, load_settings, save_region_to_settings
from app.utils.cost import SessionCostTracker


def _sanitize_error(exc: Exception) -> str:
    return re.sub(r"([?&]key=)[^&\s'\"]+", r"\1***", str(exc))


def _log_event(log_path: Path, event: CricketEvent, text: str, role: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "event": event.event_type.value,
        "role": role,
        "score": f"{event.state.runs}/{event.state.wickets}",
        "overs": event.state.overs_str,
        "text": text,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def _emit_single_event(
    ev: CricketEvent,
    engine: CommentaryEngine,
    speaker: SpeechPipeline,
    cost: SessionCostTracker,
    log_path: Path,
    action_frames: list[bytes],
) -> None:
    tag = "ANALYST" if (ev.role == "analyst" and engine.cfg.mode == "dual") else "LIVE"
    print(
        f"\n[{ev.state.overs_str} | {ev.state.batting_team} {ev.state.runs}/{ev.state.wickets}] "
        f"({ev.event_type.value}) [{tag}]"
    )

    collected: list[str] = []
    try:
        async for seg in engine.stream_event_sentences(ev, action_frames_jpeg=action_frames):
            print(f"  {seg.text}")
            collected.append(seg.text)
            await speaker.enqueue(
                SpeechItem(text=seg.text, role=seg.role, urgency=seg.urgency)
            )
    except httpx.HTTPError as exc:
        print(f"  [Commentary API warning: {_sanitize_error(exc)}]")

    if collected:
        _log_event(log_path, ev, " ".join(collected), tag.lower())
        print(f"  [{cost.summary_line()}]")


async def _emit_ambient_chatter(
    engine: CommentaryEngine,
    speaker: SpeechPipeline,
    cost: SessionCostTracker,
    log_path: Path,
    state,
    frame_jpeg: Optional[bytes] = None,
    frames_jpeg: Optional[list[bytes]] = None,
) -> None:
    collected: list[str] = []
    role_used = "play_by_play"
    try:
        async for seg in engine.stream_ambient_chatter(
            state=state,
            screen_frame_jpeg=frame_jpeg,
            screen_frames_jpeg=frames_jpeg,
        ):
            role_used = seg.role
            if not collected:
                speaker_tag = "AIDEN" if seg.role == "analyst" else "RYAN"
                score_str = f"{state.overs_str} | {state.batting_team} {state.runs}/{state.wickets}" if state else "LIVE BOX"
                print(f"\n[{score_str}] (BOX_CHATTER) [{speaker_tag}]")
            print(f"  {seg.text}")
            collected.append(seg.text)
            await speaker.enqueue(
                SpeechItem(text=seg.text, role=seg.role, urgency=seg.urgency)
            )
    except (httpx.HTTPError, asyncio.CancelledError):
        return

    if collected and state is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "event": "AMBIENT_CHATTER",
            "role": role_used,
            "score": f"{state.runs}/{state.wickets}",
            "overs": state.overs_str,
            "text": " ".join(collected),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  [{cost.summary_line()}]")


async def handle_events(
    events: list[CricketEvent],
    engine: CommentaryEngine,
    speaker: SpeechPipeline,
    cost: SessionCostTracker,
    log_path: Path,
    action_frames: list[bytes],
    background_tasks: Optional[set[asyncio.Task]] = None,
) -> None:
    for ev in events:
        if not engine.should_speak(ev):
            continue

        if ev.role == "play_by_play" and ev.event_type.value in (
            "BOUNDARY_FOUR",
            "BOUNDARY_SIX",
            "WICKET",
        ):
            shouted = speaker.enqueue_instant_stinger(ev.event_type.value, urgency=ev.urgency)
            if shouted:
                ev.lead_in_spoken = shouted

        is_analyst = ev.role == "analyst" and engine.cfg.mode == "dual"
        if is_analyst and background_tasks is not None:
            # Run analyst asynchronously so scoreboard polling never blocks
            task = asyncio.create_task(
                _emit_single_event(ev, engine, speaker, cost, log_path, action_frames)
            )
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)
        else:
            await _emit_single_event(ev, engine, speaker, cost, log_path, action_frames)


def _resolve_capture_rects(
    settings: Settings,
    capture: ScreenCapture,
    locked_hwnd: Optional[int],
    monitor_only: bool = False,
) -> tuple[Optional[int], Optional[tuple[int, int, int, int]], Optional[tuple[int, int, int, int]], str]:
    """
    Resolve absolute screen coordinates for scoreboard_region (and optional action_region).

    When `locked_hwnd` (or `target_window_title`) is set, coordinates are relative to
    that window and capture pauses automatically whenever it is minimized, closed, or covered.
    """
    roi = settings.capture.scoreboard_region
    assert roi is not None
    act = settings.capture.action_region

    target_title = settings.capture.target_window_title
    if monitor_only or (locked_hwnd is None and not target_title):
        roi_rect = (
            capture.info.left + roi.left,
            capture.info.top + roi.top,
            roi.width,
            roi.height,
        )
        act_rect = (
            (capture.info.left + act.left, capture.info.top + act.top, act.width, act.height)
            if act is not None
            else (capture.info.left, capture.info.top, capture.info.width, capture.info.height)
        )
        return None, roi_rect, act_rect, ""

    hwnd = locked_hwnd
    win_rect = get_window_rect(hwnd) if hwnd else None
    if hwnd is None or win_rect is None:
        if target_title:
            win = find_window_by_title(target_title)
            if win is None:
                return None, None, None, f"waiting for window '{target_title[:45]}'"
            hwnd = win.hwnd
            if win.minimized:
                return hwnd, None, None, "target window is minimized"
            win_rect = (win.left, win.top, win.width, win.height)
        else:
            return hwnd, None, None, "target window closed or minimized"

    wl, wt, ww, wh = win_rect
    roi_rect = (wl + roi.left, wt + roi.top, roi.width, roi.height)
    can_cap, reason = check_window_capture_status(
        hwnd=hwnd,
        roi_screen_rect=roi_rect,
        require_foreground=settings.capture.require_foreground,
        pause_when_covered=settings.capture.pause_when_covered,
    )
    if not can_cap:
        return hwnd, None, None, reason

    act_rect = (
        (wl + act.left, wt + act.top, act.width, act.height)
        if act is not None
        else (wl, wt, ww, wh)
    )
    return hwnd, roi_rect, act_rect, ""


async def run_test_roi(settings: Settings) -> None:
    """Grab one frame from the configured scoreboard_region and verify vision extraction."""
    cost = SessionCostTracker()
    llm = LLMClient(settings.llm, cost_tracker=cost)
    llm.validate_credentials()

    if settings.capture.scoreboard_region is None:
        print("No scoreboard_region configured. Run with --select-region first.")
        await llm.close()
        return

    capture = ScreenCapture(monitor_index=settings.capture.monitor_index)
    locked_hwnd: Optional[int] = None
    monitor_only = False
    if settings.capture.target_window_title:
        win = find_window_by_title(settings.capture.target_window_title)
        if win is not None:
            locked_hwnd = win.hwnd
    else:
        chosen = prompt_select_window()
        if chosen is None:
            monitor_only = True
        else:
            locked_hwnd = chosen.hwnd
            print(f"\nSwitch to '{chosen.title[:60]}' now — waiting to capture...")
            while not is_window_focused(locked_hwnd):
                await asyncio.sleep(0.25)
            await asyncio.sleep(0.2)

    _, roi_rect, _, pause_reason = _resolve_capture_rects(
        settings, capture, locked_hwnd, monitor_only=monitor_only
    )
    if roi_rect is None:
        print(f"Cannot capture ROI right now: {pause_reason}")
        print("Bring the target window into view (or recalibrate with --select-region) and retry.")
        await llm.close()
        return

    frame = capture.grab_screen_rect(*roi_rect)

    debug_img = PROJECT_ROOT / "logs" / "test_roi.jpg"
    debug_img.parent.mkdir(parents=True, exist_ok=True)
    debug_img.write_bytes(encode_jpeg(frame, max_width=1920, quality=90))

    reader = ScoreboardReader(llm, model=settings.llm.vision_model)
    t0 = time.perf_counter()
    try:
        snap = await reader.read(frame)
    except httpx.HTTPError as exc:
        print(f"Saved ROI capture to: {debug_img}")
        print(f"Vision API error: {_sanitize_error(exc)}")
        await llm.close()
        return
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Saved ROI capture to: {debug_img}")
    print(f"Vision latency: {elapsed_ms:.0f}ms | {cost.summary_line()}")
    print("Parsed ScoreboardSnapshot:")
    print(snap.model_dump_json(indent=2))
    if snap.scoreboard_visible and snap.runs is not None and snap.overs is None:
        print("\nTip: Score was read, but 'overs' is null — recalibrate (--select-region) so the overs counter is inside the rectangle.")
    if reader.last_error:
        print(f"Parse error: {reader.last_error}")
        print(f"Raw response: {reader.last_raw_response}")
    await llm.close()


async def run_live(settings: Settings, debug: bool = False) -> None:
    cost = SessionCostTracker()
    llm = LLMClient(settings.llm, cost_tracker=cost)
    llm.validate_credentials()

    capture = ScreenCapture(monitor_index=settings.capture.monitor_index)

    if settings.capture.scoreboard_region is None:
        print("No scoreboard_region configured yet. Launching interactive calibrator...")
        region = run_interactive_calibration(
            target="scoreboard",
            monitor_index=settings.capture.monitor_index,
        )
        if region is None:
            print("Calibration cancelled. Exiting.")
            await llm.close()
            return
        settings = load_settings()

    roi = settings.capture.scoreboard_region
    assert roi is not None

    detector = ScoreboardChangeDetector(
        diff_threshold=settings.capture.diff_threshold,
        settle_ms=settings.capture.settle_ms,
        min_extract_interval_sec=settings.capture.min_extract_interval_sec,
    )
    reader = ScoreboardReader(
        llm,
        model=settings.llm.vision_model,
        use_local_ocr=settings.capture.use_local_ocr,
    )
    tracker = CricketStateTracker(
        total_overs=settings.match.total_overs,
        single_event_per_ball=(settings.commentary.mode == "single"),
    )
    engine = CommentaryEngine(llm, settings.llm, settings.commentary)
    speaker = SpeechPipeline(settings.tts)
    # Start TTS warmup & pre-open Gemini TLS connection in background immediately
    speaker.start()
    warmup_net_task = asyncio.create_task(llm.warm_connection())

    # Optional pre-fetch live cricket web feed (pre-loads batter/bowler/score ahead of stream)
    live_feed: Optional[LiveCricketFeed] = None
    feed_target = (settings.match.live_feed_url or "").strip()
    if feed_target.lower() in ("pick", "auto"):
        try:
            matches = await fetch_cricbuzz_live_matches()
            if matches:
                print("\nLive Matches on Cricbuzz:")
                print("-" * 44)
                print("  [0] None (screen OCR + AI vision only)")
                for idx, m in enumerate(matches[:15], start=1):
                    print(f"  [{idx}] {m.title[:62]} (id={m.match_id})")
                raw_m = input("\nSelect live match number (Enter for [0]): ").strip()
                if raw_m.isdigit() and 1 <= int(raw_m) <= min(15, len(matches)):
                    feed_target = matches[int(raw_m) - 1].url
                else:
                    feed_target = ""
            else:
                print("No live matches found on Cricbuzz right now; using screen OCR + AI vision.")
                feed_target = ""
        except Exception as exc:
            print(f"Could not fetch Cricbuzz match list ({_sanitize_error(exc)}); using screen OCR.")
            feed_target = ""

    if feed_target:
        live_feed = LiveCricketFeed(
            feed_target,
            poll_interval_sec=settings.match.live_feed_poll_sec,
        )
        if live_feed.enabled:
            live_feed.start()
        else:
            print(f"Unrecognized --live-match value '{feed_target}'; ignoring live web feed.")
            live_feed = None

    # Always ask which window to watch unless --window was provided on CLI
    locked_hwnd: Optional[int] = None
    monitor_only = False
    chosen_label = "Entire Monitor (unlocked)"

    if settings.capture.target_window_title:
        win = find_window_by_title(settings.capture.target_window_title)
        if win is not None:
            locked_hwnd = win.hwnd
            chosen_label = win.title
        else:
            print(f"No open window matched '{settings.capture.target_window_title}'. Pick a window:")
            chosen = prompt_select_window()
            if chosen is None:
                monitor_only = True
            else:
                locked_hwnd = chosen.hwnd
                chosen_label = chosen.title
    else:
        chosen = prompt_select_window()
        if chosen is None:
            monitor_only = True
        else:
            locked_hwnd = chosen.hwnd
            chosen_label = chosen.title

    need_ring_buffer = settings.llm.attach_action_frames != "never"
    ring_buffer: Optional[FrameRingBuffer] = (
        FrameRingBuffer(
            max_seconds=settings.capture.ring_buffer_seconds,
            sample_fps=settings.capture.ring_buffer_fps,
            max_width=settings.capture.ring_buffer_width,
        )
        if need_ring_buffer
        else None
    )

    log_path = PROJECT_ROOT / "logs" / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    poll_interval = 1.0 / settings.capture.poll_fps

    print("=" * 64)
    print("AI Cricket Commentator — LIVE MODE")
    print(f"Provider: {settings.llm.provider} | Vision: {settings.llm.vision_model} | Comm: {settings.llm.commentary_model}")
    print(f"TTS: {settings.tts.provider} | Mode: {settings.commentary.mode} | Poll: {settings.capture.poll_fps} FPS")
    print(f"Action Frames: {settings.llm.attach_action_frames} (max {settings.llm.max_action_frames} over {settings.capture.action_lookback_sec}s)")
    if live_feed is not None:
        print(f"Live Web Feed: match_id={live_feed.match_id} (poll {settings.match.live_feed_poll_sec}s)")
    print(f"Target Window: {chosen_label}")
    print(f"Scoreboard ROI: {roi.as_dict()} | Action ROI: {settings.capture.action_region.as_dict() if settings.capture.action_region else 'Full Window'}")
    print("Press Ctrl+C to stop.")
    print("=" * 64)

    last_pause_reason = ""
    waiting_for_initial_switch = locked_hwnd is not None
    if waiting_for_initial_switch:
        print(f"\n[Waiting for you to switch to '{chosen_label[:60]}'...]")

    bg_tasks: set[asyncio.Task] = set()
    ambient_task: Optional[asyncio.Task] = None
    last_ambient_ts: float = 0.0
    same_state_chatter_count: int = 0
    warned_roi_clip: bool = False
    last_act_frame_ts: float = 0.0

    try:
        while True:
            loop_start = time.monotonic()

            if waiting_for_initial_switch and locked_hwnd is not None:
                if not is_window_focused(locked_hwnd):
                    await asyncio.sleep(0.25)
                    continue
                _, roi_rect, _, reason = _resolve_capture_rects(
                    settings, capture, locked_hwnd, monitor_only=monitor_only
                )
                if roi_rect is None:
                    await asyncio.sleep(0.25)
                    continue
                waiting_for_initial_switch = False
                if locked_hwnd is not None and not warned_roi_clip:
                    wrect = get_window_rect(locked_hwnd)
                    if wrect is not None and (roi.top + roi.height) > (wrect[3] + 10):
                        warned_roi_clip = True
                        print(
                            f"[ROI Tip: scoreboard_region bottom ({roi.top + roi.height}px) extends past window height ({wrect[3]}px) — "
                            f"put video in Fullscreen (F11) or run --calibrate to fix!]"
                        )
                print("[Switched to target window — reading started!]")

            locked_hwnd, roi_rect, act_rect, pause_reason = _resolve_capture_rects(
                settings, capture, locked_hwnd, monitor_only=monitor_only
            )
            if roi_rect is None:
                if ambient_task and not ambient_task.done():
                    ambient_task.cancel()
                if pause_reason != last_pause_reason:
                    print(f"[Paused: {pause_reason}]")
                    last_pause_reason = pause_reason
                await asyncio.sleep(0.4)
                continue

            if last_pause_reason:
                print("[Resumed: target window visible]")
                last_pause_reason = ""

            roi_frame = capture.grab_screen_rect(*roi_rect)

            latest_act_frame = None
            if act_rect is not None and ring_buffer is not None and ring_buffer.is_due(loop_start):
                latest_act_frame = capture.grab_screen_rect(*act_rect)
                ring_buffer.push_if_due(latest_act_frame, ts=loop_start)
                last_act_frame_ts = loop_start
            elif (
                act_rect is not None
                and ring_buffer is None
                and settings.commentary.continuous_chatter
                and (loop_start - last_act_frame_ts) >= 0.35
            ):
                latest_act_frame = capture.grab_screen_rect(*act_rect)
                last_act_frame_ts = loop_start

            triggered_ball_event = False
            settled = detector.push(
                roi_frame,
                now=loop_start,
                focus_boxes=reader.local_ocr.learned_boxes or None,
            )
            if settled is not None:
                if debug:
                    dbg_path = PROJECT_ROOT / "logs" / "last_scoreboard.jpg"
                    dbg_path.parent.mkdir(parents=True, exist_ok=True)
                    dbg_path.write_bytes(encode_jpeg(settled, max_width=1920, quality=90))

                t_vis = time.perf_counter()
                try:
                    snapshot = await reader.read(settled, prev_state=tracker.state)
                except httpx.HTTPError as exc:
                    print(f"[Vision API warning: {_sanitize_error(exc)}]")
                    await asyncio.sleep(5.0)
                    continue
                vis_ms = (time.perf_counter() - t_vis) * 1000.0
                src_label = reader.last_source.upper() if reader.last_source != "cloud" else "Vision"

                if not snapshot.scoreboard_visible or snapshot.runs is None or snapshot.overs is None:
                    if debug:
                        err = f" ({reader.last_error})" if reader.last_error else ""
                        print(
                            f"[{src_label} {vis_ms:.0f}ms] Scoreboard unreadable/hidden "
                            f"(visible={snapshot.scoreboard_visible}, runs={snapshot.runs}, "
                            f"wickets={snapshot.wickets}, overs={snapshot.overs}, conf={snapshot.confidence:.2f}){err}"
                        )
                        if snapshot.scoreboard_visible and snapshot.runs is not None and snapshot.overs is None:
                            print("  Tip: 'overs' was not detected inside ROI — recalibrate with --select-region to include overs.")
                else:
                    web_ball_note: Optional[str] = None
                    if live_feed is not None:
                        snapshot, web_ball_note = live_feed.enrich_snapshot(
                            snapshot, prev_state=tracker.state
                        )
                    if debug:
                        feed_note = f" | feed={live_feed.buffered_summary()}" if live_feed is not None else ""
                        print(
                            f"[{src_label} {vis_ms:.0f}ms] {snapshot.batting_team or ''} "
                            f"{snapshot.runs}/{snapshot.wickets} ({snapshot.overs}) conf={snapshot.confidence:.2f}{feed_note}"
                        )

                    events = tracker.update(snapshot)
                    if events:
                        same_state_chatter_count = 0
                        if web_ball_note:
                            for ev in events:
                                ev.web_ball_note = web_ball_note
                        triggered_ball_event = True
                        if ambient_task and not ambient_task.done():
                            ambient_task.cancel()
                        action_frames = (
                            ring_buffer.sample_recent(
                                count=settings.llm.max_action_frames,
                                lookback_sec=settings.capture.action_lookback_sec,
                                end_offset_sec=settings.capture.action_end_offset_sec,
                            )
                            if ring_buffer is not None
                            else []
                        )
                        await handle_events(
                            events=events,
                            engine=engine,
                            speaker=speaker,
                            cost=cost,
                            log_path=log_path,
                            action_frames=action_frames,
                            background_tasks=bg_tasks,
                        )

            # Double-buffered continuous chatter: 2 crisp tactical exchanges after a ball,
            # then occasional replay/live-motion remarks without inventing fake balls on static screens.
            tts_active = settings.tts.provider != "none"
            ready_for_next_dialogue = (
                (speaker.active_count() < 2 if tts_active else True)
                and (speaker.is_busy() or speaker.idle_seconds(loop_start) >= settings.commentary.ambient_idle_sec)
            )
            video_moving = ring_buffer.recent_motion() >= 0.010 if ring_buffer is not None else True
            chatter_gap = (
                settings.commentary.ambient_min_gap_sec
                if same_state_chatter_count < 2
                else 8.0
            )
            chatter_allowed = (
                tracker.state is not None
                and (same_state_chatter_count < 2 or (video_moving and same_state_chatter_count < 4))
            )
            if (
                not triggered_ball_event
                and settings.commentary.continuous_chatter
                and chatter_allowed
                and (ambient_task is None or ambient_task.done())
                and not bg_tasks
                and ready_for_next_dialogue
                and (loop_start - last_ambient_ts) >= chatter_gap
            ):
                last_ambient_ts = loop_start
                same_state_chatter_count += 1
                ambient_frames: list[bytes] = []
                if settings.commentary.ambient_attach_frame or tracker.state is None:
                    if ring_buffer is not None:
                        ambient_frames = ring_buffer.sample_recent(count=1, lookback_sec=0.8)
                    if not ambient_frames and latest_act_frame is not None:
                        ambient_frames = [encode_jpeg(latest_act_frame, max_width=384, quality=65)]
                ambient_task = asyncio.create_task(
                    _emit_ambient_chatter(
                        engine=engine,
                        speaker=speaker,
                        cost=cost,
                        log_path=log_path,
                        state=tracker.state,
                        frames_jpeg=ambient_frames or None,
                    )
                )

            elapsed = time.monotonic() - loop_start
            sleep_for = max(0.01, poll_interval - elapsed)
            await asyncio.sleep(sleep_for)

    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nStopping commentator...")
    finally:
        warmup_net_task.cancel()
        if live_feed is not None:
            await live_feed.stop()
        if ambient_task and not ambient_task.done():
            ambient_task.cancel()
        for t in list(bg_tasks):
            t.cancel()
        await speaker.stop()
        await llm.close()
        print(f"Final session summary -> {cost.summary_line()}")


async def run_video(settings: Settings, video_path: Path, speed: float = 1.0, debug: bool = False) -> None:
    """Run the full perception + state machine + commentary + TTS pipeline on a recorded video."""
    if not video_path.exists():
        raise ValueError(f"Video file not found: {video_path}")

    cost = SessionCostTracker()
    llm = LLMClient(settings.llm, cost_tracker=cost)
    llm.validate_credentials()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        await llm.close()
        raise ValueError(f"Could not open video: {video_path}")

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        await llm.close()
        raise ValueError(f"Video has no readable frames: {video_path}")

    roi = settings.capture.scoreboard_region
    if roi is None:
        print("No scoreboard_region configured yet. Select it on the first video frame...")
        region = RegionSelector(first_frame, title="scoreboard region").select()
        if region is None:
            cap.release()
            await llm.close()
            print("Region selection cancelled.")
            return
        save_region_to_settings(region, key="scoreboard_region")
        settings = load_settings()
        roi = settings.capture.scoreboard_region
        assert roi is not None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_frames = max(1, int(round(fps / settings.capture.poll_fps)))

    detector = ScoreboardChangeDetector(
        diff_threshold=settings.capture.diff_threshold,
        settle_ms=settings.capture.settle_ms,
        min_extract_interval_sec=settings.capture.min_extract_interval_sec,
    )
    reader = ScoreboardReader(
        llm,
        model=settings.llm.vision_model,
        use_local_ocr=settings.capture.use_local_ocr,
    )
    tracker = CricketStateTracker(
        total_overs=settings.match.total_overs,
        single_event_per_ball=(settings.commentary.mode == "single"),
    )
    engine = CommentaryEngine(llm, settings.llm, settings.commentary)
    speaker = SpeechPipeline(settings.tts)
    speaker.start()

    ring_buffer = (
        FrameRingBuffer(
            max_seconds=settings.capture.ring_buffer_seconds,
            sample_fps=settings.capture.ring_buffer_fps,
            max_width=settings.capture.ring_buffer_width,
        )
        if settings.llm.attach_action_frames != "never"
        else None
    )

    log_path = PROJECT_ROOT / "logs" / f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    print("=" * 64)
    print(f"AI Cricket Commentator — VIDEO MODE ({video_path.name})")
    print(f"Video FPS: {fps:.1f} | Speed: {speed}x | Scoreboard ROI: {roi.as_dict()}")
    print("=" * 64)

    frame_idx = 0
    try:
        frame = first_frame
        while frame is not None:
            sim_ts = frame_idx / fps
            h, w = frame.shape[:2]
            x1 = max(0, min(roi.left, w - 1))
            y1 = max(0, min(roi.top, h - 1))
            x2 = min(w, x1 + roi.width)
            y2 = min(h, y1 + roi.height)
            roi_frame = frame[y1:y2, x1:x2]

            if ring_buffer is not None:
                ring_buffer.push_if_due(frame, ts=sim_ts)

            settled = detector.push(roi_frame, now=sim_ts)
            if settled is not None:
                t_vis = time.perf_counter()
                try:
                    snapshot = await reader.read(settled, prev_state=tracker.state)
                except httpx.HTTPError as exc:
                    print(f"[Video {sim_ts:.1f}s | Vision API warning: {_sanitize_error(exc)}]")
                    snapshot = ScoreboardSnapshot(scoreboard_visible=False, confidence=0.0)
                vis_ms = (time.perf_counter() - t_vis) * 1000.0
                if not snapshot.scoreboard_visible or snapshot.runs is None or snapshot.overs is None:
                    if debug:
                        print(f"[Video {sim_ts:.1f}s | Vision {vis_ms:.0f}ms] Unreadable/hidden")
                else:
                    if debug:
                        print(f"[Video {sim_ts:.1f}s | Vision {vis_ms:.0f}ms] {snapshot.runs}/{snapshot.wickets} ({snapshot.overs})")
                    events = tracker.update(snapshot)
                    if events:
                        action_frames = (
                            ring_buffer.sample_recent(
                                count=settings.llm.max_action_frames,
                                lookback_sec=settings.capture.action_lookback_sec,
                                now=sim_ts,
                                end_offset_sec=settings.capture.action_end_offset_sec,
                            )
                            if ring_buffer is not None
                            else []
                        )
                        await handle_events(
                            events=events,
                            engine=engine,
                            speaker=speaker,
                            cost=cost,
                            log_path=log_path,
                            action_frames=action_frames,
                        )

            for _ in range(step_frames):
                ok, frame = cap.read()
                frame_idx += 1
                if not ok:
                    frame = None
                    break

            if speed > 0:
                await asyncio.sleep((step_frames / fps) / speed)

        await speaker.drain()
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nStopping video replay...")
    finally:
        cap.release()
        await speaker.stop()
        await llm.close()
        print(f"\nVideo summary -> {cost.summary_line()}")


async def run_simulation(settings: Settings) -> None:
    """Dry-run a realistic T20 death-overs chase without screen capture."""
    cost = SessionCostTracker()
    llm = LLMClient(settings.llm, cost_tracker=cost)
    llm.validate_credentials()

    tracker = CricketStateTracker(total_overs=20)
    engine = CommentaryEngine(llm, settings.llm, settings.commentary)
    speaker = SpeechPipeline(settings.tts)
    speaker.start()

    log_path = PROJECT_ROOT / "logs" / f"sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    simulated_snapshots = [
        ScoreboardSnapshot(
            runs=168, wickets=4, overs=18.4, batting_team="IND", bowling_team="AUS",
            striker="Kohli", striker_runs=48, striker_balls=31,
            non_striker="Pandya", non_striker_runs=22,
            bowler="Starc", bowler_figures="3.4-0-38-1", target=186,
        ),
        ScoreboardSnapshot(
            runs=172, wickets=4, overs=18.5, batting_team="IND", bowling_team="AUS",
            striker="Kohli", striker_runs=52, striker_balls=32,
            non_striker="Pandya", non_striker_runs=22,
            bowler="Starc", bowler_figures="3.5-0-42-1", target=186, last_ball_badge="4",
        ),
        ScoreboardSnapshot(
            runs=172, wickets=5, overs=19.0, batting_team="IND", bowling_team="AUS",
            striker="Kohli", striker_runs=52, striker_balls=33,
            non_striker="Pandya", non_striker_runs=22,
            bowler="Starc", bowler_figures="4.0-0-42-2", target=186, last_ball_badge="W",
        ),
        ScoreboardSnapshot(
            runs=178, wickets=5, overs=19.1, batting_team="IND", bowling_team="AUS",
            striker="Pandya", striker_runs=28, striker_balls=14,
            non_striker="Jadeja", non_striker_runs=0,
            bowler="Cummins", bowler_figures="3.1-0-36-1", target=186, last_ball_badge="6",
        ),
    ]

    print("=" * 64)
    print("AI Cricket Commentator — SIMULATION MODE")
    print("=" * 64)

    bg_tasks: set[asyncio.Task] = set()
    try:
        for snap in simulated_snapshots:
            events = tracker.update(snap)
            await handle_events(
                events=events,
                engine=engine,
                speaker=speaker,
                cost=cost,
                log_path=log_path,
                action_frames=[],
                background_tasks=bg_tasks,
            )
            await asyncio.sleep(2.2)

        if bg_tasks:
            await asyncio.gather(*list(bg_tasks), return_exceptions=True)
        await speaker.drain()
    finally:
        await speaker.stop()
        await llm.close()
        print(f"\nSimulation summary -> {cost.summary_line()}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Real-time AI Cricket Commentator")
    parser.add_argument(
        "--select-region",
        "--calibrate",
        dest="select_region",
        action="store_true",
        help="Pick target window and calibrate scoreboard + wide action region in config/settings.yaml.",
    )
    parser.add_argument(
        "--calibrate-action",
        action="store_true",
        help="Calibrate ONLY the wide pitch/field action_region (keeps existing scoreboard_region).",
    )
    parser.add_argument(
        "--live-match",
        type=str,
        default=None,
        help="Cricbuzz live match URL, match ID, or 'pick' to pre-fetch live batters/bowler/score ahead of broadcast.",
    )
    parser.add_argument(
        "--all-visuals",
        action="store_true",
        help="Attach full sequential pitch/action frames on every single ball.",
    )
    parser.add_argument(
        "--window",
        type=str,
        default=None,
        help="Window title substring for --select-region (or override target window).",
    )
    parser.add_argument(
        "--test-roi",
        action="store_true",
        help="Capture one frame of scoreboard_region, save logs/test_roi.jpg, and print parsed JSON.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Run the full pipeline on a recorded cricket video file (.mp4/.mkv).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for --video mode (default 1.0).",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run a simulated T20 chase through the commentary & TTS pipeline.",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable audio playback (print live commentary text only).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print per-trigger vision readings and save logs/last_scoreboard.jpg.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Ultra-snappy highlight mode (single commentator, 15-word punchy calls, 1.20x voice).",
    )
    args = parser.parse_args()

    settings = load_settings()
    if args.no_tts:
        settings.tts.provider = "none"
    if args.fast:
        settings.commentary.mode = "single"
        settings.commentary.max_words_ball = 16
        settings.commentary.commentate_dot_balls = True
        settings.commentary.continuous_chatter = True
        settings.commentary.ambient_idle_sec = 1.8
        settings.tts.kokoro_speed = 1.20

    if args.live_match:
        settings.match.live_feed_url = args.live_match
    if args.all_visuals:
        settings.llm.attach_action_frames = "always"

    if args.calibrate_action:
        run_interactive_calibration(
            target="action",
            monitor_index=settings.capture.monitor_index,
            window_query=args.window,
        )
        return

    if args.select_region:
        run_interactive_calibration(
            target="both",
            monitor_index=settings.capture.monitor_index,
            window_query=args.window,
        )
        return

    if args.window:
        settings.capture.target_window_title = args.window

    try:
        if args.test_roi:
            asyncio.run(run_test_roi(settings))
        elif args.video is not None:
            asyncio.run(run_video(settings, args.video, speed=args.speed, debug=args.debug))
        elif args.simulate:
            asyncio.run(run_simulation(settings))
        else:
            asyncio.run(run_live(settings, debug=args.debug))
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
