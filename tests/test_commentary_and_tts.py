from __future__ import annotations

import asyncio
import httpx

from app.commentary.engine import CommentaryEngine
from app.commentary.llm_client import LLMClient
from app.cricket.models import CricketEvent, EventType, MatchState
from app.tts.speaker import SpeechItem, SpeechPipeline
from app.utils.config import CommentaryConfig, LLMConfig, TTSConfig, load_settings, save_region_to_settings


class _FakeLLM:
    async def stream_text(self, **kwargs):
        for chunk in ["What a ", "strike! ", "That races ", "to the boundary."]:
            yield chunk


class _FakeLongLLM:
    async def stream_text(self, **kwargs):
        for chunk in [
            "Fifty up for Kohli in magnificent style under immense death-overs pressure in this thrilling chase tonight. ",
            "That puts Australia right on the back foot heading into the final over!",
        ]:
            yield chunk


def test_commentary_engine_streams_sentences_and_gates_images():
    llm = _FakeLLM()
    engine = CommentaryEngine(
        llm_client=llm,  # type: ignore[arg-type]
        llm_config=LLMConfig(attach_action_frames="key_events"),
        comm_config=CommentaryConfig(anti_repetition_window=4),
    )

    state = MatchState(batting_team="IND", runs=150, wickets=3, legal_balls=91, striker="Surya")
    dot_ev = CricketEvent(event_type=EventType.BALL_DOT, urgency=1, state=state)
    four_ev = CricketEvent(event_type=EventType.BOUNDARY_FOUR, urgency=4, state=state)
    analyst_ev = CricketEvent(event_type=EventType.WICKET, urgency=5, role="analyst", state=state)

    # In dual mode, play_by_play stays pure-text (low latency) while analyst gets action frames
    assert engine._select_images(dot_ev, [b"img1"]) == []
    assert engine._select_images(four_ev, [b"img1", b"img2"]) == []
    assert engine._select_images(analyst_ev, [b"img1", b"img2"]) == [b"img1", b"img2"]

    # In single mode, play_by_play receives key-event action frames
    single_eng = CommentaryEngine(
        llm_client=llm,  # type: ignore[arg-type]
        llm_config=LLMConfig(attach_action_frames="key_events"),
        comm_config=CommentaryConfig(mode="single"),
    )
    assert single_eng._select_images(four_ev, [b"img1", b"img2"]) == [b"img1", b"img2"]

    async def _collect(eng, ev):
        return [seg async for seg in eng.stream_event_sentences(ev)]

    segments = asyncio.run(_collect(engine, four_ev))
    # First sentence >=12 chars flushes immediately for minimal TTS latency
    assert [s.text for s in segments] == [
        "What a strike!",
        "That races to the boundary.",
    ]
    assert len(engine._recent_lines) == 1

    # Longer analyst response splits cleanly across TTS chunks
    long_eng = CommentaryEngine(
        llm_client=_FakeLongLLM(),  # type: ignore[arg-type]
        llm_config=LLMConfig(),
        comm_config=CommentaryConfig(mode="dual"),
    )
    over_ev = CricketEvent(event_type=EventType.OVER_COMPLETE, urgency=3, role="analyst", state=state)
    long_segs = asyncio.run(_collect(long_eng, over_ev))
    assert len(long_segs) == 2


def test_speech_pipeline_drops_stale_low_priority():
    async def _run():
        pipe = SpeechPipeline(TTSConfig(provider="edge", drop_stale_low_priority=True))
        await pipe.enqueue(SpeechItem(text="Ambient chatter.", urgency=1))
        # Real ball event (urgency=2) pre-empts ambient chatter (urgency=1)
        await pipe.enqueue(SpeechItem(text="Single taken.", urgency=2))

        items = []
        while not pipe._queue.empty():
            items.append(pipe._queue.get_nowait())
        assert [i.text for i in items] == ["Single taken."]

        await pipe.enqueue(SpeechItem(text="Dot ball.", urgency=2))
        await pipe.enqueue(SpeechItem(text="BOWLED HIM!", urgency=5))
        items2 = []
        while not pipe._queue.empty():
            items2.append(pipe._queue.get_nowait())
        assert [i.text for i in items2] == ["BOWLED HIM!"]

        # Stale routine ball (>0.8s old) is dropped when a newer ball arrives,
        # while a recent high-urgency item (<4.0s old) is preserved.
        stale_ball = SpeechItem(text="Old single.", urgency=2, created_at=0.0)
        await pipe._queue.put(stale_ball)
        fresh_six = SpeechItem(text="MASSIVE SIX!", urgency=4)
        await pipe._queue.put(fresh_six)
        await pipe.enqueue(SpeechItem(text="Another single.", urgency=2))
        items3 = []
        while not pipe._queue.empty():
            items3.append(pipe._queue.get_nowait())
        assert [i.text for i in items3] == ["MASSIVE SIX!", "Another single."]

    asyncio.run(_run())


def test_commentary_engine_ambient_chatter_alternates_hosts():
    llm = _FakeLLM()
    engine = CommentaryEngine(
        llm_client=llm,  # type: ignore[arg-type]
        llm_config=LLMConfig(),
        comm_config=CommentaryConfig(mode="dual", continuous_chatter=True),
    )
    state = MatchState(batting_team="SRH", runs=101, wickets=8, legal_balls=100, target=244)

    async def _collect():
        # Simulate Ryan speaking a ball event first, then ambient should pick Aiden, then Ryan
        ball_ev = CricketEvent(event_type=EventType.BALL_DOT, urgency=2, state=state)
        b = [s async for s in engine.stream_event_sentences(ball_ev)]
        s1 = [s async for s in engine.stream_ambient_chatter(state=state)]
        s2 = [s async for s in engine.stream_ambient_chatter(state=state)]
        return b, s1, s2

    b, s1, s2 = asyncio.run(_collect())
    assert b[0].role == "play_by_play"
    assert s1[0].role == "analyst"
    assert s1[0].urgency == 1
    assert s1[0].event_type == EventType.AMBIENT_CHATTER
    assert s2[0].role == "play_by_play"


def test_smart_action_frame_selection_and_web_delivery_note():
    class _SpyLLM:
        def __init__(self) -> None:
            self.last_images: list[bytes] = []

        async def stream_text(self, **kwargs):
            self.last_images = kwargs.get("images_jpeg") or []
            yield "Outswinger edged to slip, what a catch!"

    llm = _SpyLLM()
    engine = CommentaryEngine(
        llm_client=llm,  # type: ignore[arg-type]
        llm_config=LLMConfig(attach_action_frames="smart", max_action_frames=4),
        comm_config=CommentaryConfig(mode="dual"),
    )
    state = MatchState(batting_team="ENG", runs=17, wickets=1, legal_balls=22)
    frames = [b"f1", b"f2", b"f3", b"f4"]

    dot_ev = CricketEvent(event_type=EventType.BALL_DOT, urgency=2, state=state)
    four_ev = CricketEvent(
        event_type=EventType.BOUNDARY_FOUR,
        urgency=4,
        state=state,
        web_ball_note="Bumrah to Bairstow, FOUR, punched off back foot",
    )

    assert engine._select_images(dot_ev, frames) == [b"f3", b"f4"]
    assert engine._select_images(four_ev, frames) == frames
    assert "LIVE_WEB_DELIVERY_NOTE: Bumrah to Bairstow" in four_ev.to_fact_sheet()

    async def _run():
        return [s async for s in engine.stream_ambient_chatter(state=state, screen_frames_jpeg=[b"a1", b"a2"])]

    segs = asyncio.run(_run())
    assert len(segs) == 1
    assert llm.last_images == [b"a1", b"a2"]


def test_save_and_load_region_config(tmp_path):
    cfg_path = tmp_path / "settings.yaml"
    cfg_path.write_text("match:\n  format: T20\n  total_overs: 20\n", encoding="utf-8")

    save_region_to_settings(
        {"left": 100, "top": 800, "width": 500, "height": 90},
        key="scoreboard_region",
        path=cfg_path,
    )
    settings = load_settings(cfg_path)
    assert settings.capture.scoreboard_region is not None
    assert settings.capture.scoreboard_region.left == 100
    assert settings.capture.scoreboard_region.width == 500
    assert settings.match.total_overs == 20


def test_llm_client_retries_429_and_succeeds():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            },
        )

    async def _run():
        client = LLMClient(LLMConfig(provider="gemini", gemini_api_key="test-key"), max_retries=2)
        await client._http.aclose()
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        res = await client.generate_json(
            model="gemini-2.5-flash-lite",
            system_prompt="sys",
            user_prompt="usr",
        )
        await client.close()
        return res

    out = asyncio.run(_run())
    assert out == '{"ok": true}'
    assert attempts == 2


def test_scoreboard_reader_fails_over_to_fallback_on_429():
    import numpy as np
    from app.perception.scoreboard_reader import ScoreboardReader

    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "gemini-3.1-flash-lite" in url:
            seen_models.append("gemini-3.1-flash-lite")
            return httpx.Response(429, json={"error": "quota exceeded"})
        seen_models.append("gemini-2.5-flash")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"scoreboard_visible": true, "runs": 120, "wickets": 2, "overs": 14.1, "confidence": 0.95}'
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20},
            },
        )

    async def _run():
        cfg = LLMConfig(
            provider="gemini",
            gemini_api_key="test-key",
            vision_model="gemini-3.1-flash-lite",
            fallback_models=["gemini-2.5-flash"],
        )
        client = LLMClient(cfg, max_retries=0)
        await client._http.aclose()
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        reader = ScoreboardReader(client, cfg.vision_model)
        img = np.zeros((40, 200, 3), dtype=np.uint8)
        snap1 = await reader.read(img)
        snap2 = await reader.read(img)
        await client.close()
        return snap1, snap2

    snap1, snap2 = asyncio.run(_run())
    assert snap1.runs == 120
    assert snap2.runs == 120
    # Second call should skip the cooled-down primary directly to fallback
    assert seen_models == ["gemini-3.1-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash"]


def test_kokoro_voice_blend_resolution():
    import numpy as np
    from app.tts.speaker import KokoroTTSBackend

    class _FakeKokoro:
        def get_voice_style(self, name):
            return np.array([1.0, 0.0]) if name == "bm_fable" else np.array([0.0, 1.0])

    backend = KokoroTTSBackend(TTSConfig())
    backend._kokoro = _FakeKokoro()
    backend._available_voices = {"bm_fable", "am_fenrir", "bm_daniel"}

    style = backend._resolve_voice_style("0.6*bm_fable+0.4*am_fenrir", "bm_george")
    assert np.allclose(style, [0.6, 0.4])
    assert backend._resolve_voice_style("bm_daniel", "bm_george") == "bm_daniel"


def test_qwen3_emotion_instruct_scales_with_urgency():
    from app.tts.speaker import emotion_instruct_for

    calm = emotion_instruct_for("play_by_play", 1)
    four = emotion_instruct_for("play_by_play", 4)
    six = emotion_instruct_for("play_by_play", 5)
    assert "ecstatic" in six.lower() or "explosive" in six.lower()
    assert "enthusiastic" in four.lower()
    assert calm != six


def test_503_triggers_instant_failover_without_retry_delay():
    import numpy as np
    from app.perception.scoreboard_reader import ScoreboardReader

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "gemini-3.1-flash-lite" in url:
            calls.append("primary-503")
            return httpx.Response(503, json={"error": {"code": 503, "message": "overloaded"}})
        calls.append("fallback-200")
        if ":streamGenerateContent" in url:
            sse = (
                'data: {"candidates":[{"content":{"parts":[{"text":"Clean strike!"}]}}],'
                '"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":3}}\n\n'
            )
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"scoreboard_visible": true, "runs": 15, "wickets": 0, "overs": 3.5, "confidence": 0.95}'}]}}],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 15},
            },
        )

    async def _run():
        cfg = LLMConfig(
            provider="gemini",
            gemini_api_key="test-key",
            vision_model="gemini-3.1-flash-lite",
            commentary_model="gemini-3.1-flash-lite",
            fallback_models=["gemini-2.5-flash-lite"],
        )
        # Even with max_retries=2, failover must happen after 1st 503 on non-last candidates
        client = LLMClient(cfg, max_retries=2)
        await client._http.aclose()
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        reader = ScoreboardReader(client, cfg.vision_model)
        img = np.zeros((40, 200, 3), dtype=np.uint8)
        snap = await reader.read(img)

        engine = CommentaryEngine(client, cfg, CommentaryConfig(mode="single"))
        ev = CricketEvent(
            event_type=EventType.BOUNDARY_FOUR,
            urgency=4,
            state=MatchState(batting_team="ENG", runs=15, wickets=0, legal_balls=23),
        )
        segs = [s async for s in engine.stream_event_sentences(ev)]
        await client.close()
        return snap, segs

    snap, segs = asyncio.run(_run())
    assert snap.runs == 15
    assert [s.text for s in segs] == ["Clean strike!"]
    # Exactly 1 primary 503 attempt + 1 fallback vision + 1 fallback commentary (primary skipped via cooldown)
    assert calls == ["primary-503", "fallback-200", "fallback-200"]


def test_double_buffer_active_count_and_overs_disambiguation():
    from app.tts.speaker import PlayJob, SynthesizedAudio

    async def _run():
        pipe = SpeechPipeline(TTSConfig(provider="edge", drop_stale_low_priority=True))
        await pipe.enqueue(SpeechItem(text="First line.", urgency=2))
        assert pipe.active_count() == 1
        assert pipe.pending_ahead_count() == 1

        pipe._sync_playback_queue.put(
            PlayJob(
                urgency=1,
                created_at=0.0,
                sample_rate=24000,
                audio=SynthesizedAudio(pcm16_bytes=b"\x00\x00", sample_rate=24000),
            )
        )
        pipe._active_items += 1
        # Real ball event clears stale urgency=1 from BOTH _queue and _sync_playback_queue
        await pipe.enqueue(SpeechItem(text="FOUR!", urgency=4))
        assert pipe._sync_playback_queue.empty()
        assert pipe.active_count() == 1

    asyncio.run(_run())

    st = MatchState(batting_team="ENG", runs=40, wickets=0, legal_balls=50, total_overs=50)
    ev = CricketEvent(event_type=EventType.MATCH_INIT, urgency=3, state=st)
    sheet = ev.to_fact_sheet()
    assert "ENG 40/0" in sheet
    assert "OVERS_BOWLED: 8.2 (8 overs and 2 balls" in sheet
    assert "never confuse overs '8.2' with runs!" in sheet


def test_instant_stinger_and_lead_in_continuation_prompt():
    from app.tts.speaker import SynthesizedAudio

    pipe = SpeechPipeline(TTSConfig(provider="qwen3", drop_stale_low_priority=True))
    assert pipe._qwen3 is not None
    pipe._qwen3.stingers = {
        "BOUNDARY_FOUR": [
            ("CRACK! Shot!", SynthesizedAudio(pcm16_bytes=b"\x01\x02\x03\x04", sample_rate=24000))
        ]
    }
    phrase = pipe.enqueue_instant_stinger("BOUNDARY_FOUR", urgency=4)
    assert phrase == "CRACK! Shot!"
    assert not pipe._sync_playback_queue.empty()
    assert pipe.active_count() == 1

    ev = CricketEvent(
        event_type=EventType.BOUNDARY_FOUR,
        urgency=4,
        lead_in_spoken=phrase,
        state=MatchState(batting_team="ENG", runs=45, wickets=1, legal_balls=54, total_overs=50),
    )
    eng = CommentaryEngine(
        llm_client=_FakeLLM(),  # type: ignore[arg-type]
        llm_config=LLMConfig(),
        comm_config=CommentaryConfig(),
    )
    prompt = eng._build_user_prompt(ev, word_limit=14, has_action_images=True, is_analyst=False)
    assert "ALREADY shouted 'CRACK! Shot!'" in prompt
