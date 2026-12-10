from __future__ import annotations

import asyncio
import contextlib
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import edge_tts
import httpx
import miniaudio
import numpy as np

from app.utils.config import PROJECT_ROOT, TTSConfig

_KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.fp16.onnx"
)
_KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)


@dataclass
class SpeechItem:
    text: str
    role: str = "play_by_play"  # "play_by_play" | "analyst"
    urgency: int = 2
    created_at: float = field(default_factory=time.monotonic)


@dataclass
class SynthesizedAudio:
    pcm16_bytes: bytes
    sample_rate: int
    nchannels: int = 1


@dataclass
class PlayJob:
    urgency: int
    created_at: float
    sample_rate: int
    audio: Optional[SynthesizedAudio] = None
    pcm_queue: Optional[queue.Queue[Optional[bytes]]] = None
    stop_flag: threading.Event = field(default_factory=threading.Event)


def _resolve_project_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _float_to_pcm16_bytes(samples: np.ndarray, gain: float = 1.0) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if gain != 1.0:
        arr = np.tanh(arr * gain)
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def emotion_instruct_for(role: str, urgency: int) -> str:
    """Natural-language emotion prompt driving Qwen3-TTS vocal excitement."""
    if urgency >= 5:
        return (
            "Speak as an ecstatic live cricket stadium commentator shouting with "
            "explosive excitement, rising pitch, and dramatic punch!"
        )
    if urgency == 4:
        return (
            "Speak as an enthusiastic live TV cricket commentator with bright, "
            "rising excitement and lively broadcast energy!"
        )
    if role == "analyst":
        return (
            "Speak as a sharp, passionate former cricketer analyzing the match "
            "in an engaging, authoritative TV broadcast tone."
        )
    return "Speak in a crisp, upbeat live TV cricket commentator tone with natural warmth."


def ensure_kokoro_files(model_path: Path, voices_path: Path) -> None:
    """Download Kokoro ONNX weights once if not already present locally."""
    downloads = [
        (model_path, _KOKORO_MODEL_URL, "Kokoro FP16 ONNX model (~169 MB)"),
        (voices_path, _KOKORO_VOICES_URL, "Kokoro voices bundle (~26 MB)"),
    ]
    for dst, url, label in downloads:
        if dst.exists() and dst.stat().st_size > 1024:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {label} to {dst} (one-time setup)...", flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_bytes(256 * 1024):
                    f.write(chunk)
        tmp.replace(dst)


class Qwen3TTSBackend:
    """
    GPU-accelerated streaming local TTS via FasterQwen3TTS (CUDA graphs).

    Supports natural-language emotion steering (`instruct`) so boundaries and wickets
    sound genuinely hyped while routine balls stay conversational.
    """

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._model = None
        self._lock = threading.Lock()
        self.stingers: dict[str, list[tuple[str, SynthesizedAudio]]] = {}
        self._stinger_idx: int = 0

    def load_and_warmup(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import torch

            cache_dir = PROJECT_ROOT / "models" / "hf_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(cache_dir))
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

            from faster_qwen3_tts import FasterQwen3TTS

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32

            t0 = time.perf_counter()
            try:
                model = FasterQwen3TTS.from_pretrained(
                    self.cfg.qwen3_model,
                    device=device,
                    dtype=dtype,
                    cache_dir=str(cache_dir),
                    local_files_only=True,
                )
            except Exception:
                model = FasterQwen3TTS.from_pretrained(
                    self.cfg.qwen3_model,
                    device=device,
                    dtype=dtype,
                    cache_dir=str(cache_dir),
                )
            if device == "cuda":
                # Warm up the streaming CUDA graph directly so the first live ball hits ~310-550ms TTFA
                list(
                    model.generate_custom_voice_streaming(
                        text="Ready.",
                        speaker=self.cfg.qwen3_play_by_play_speaker,
                        language="English",
                        instruct="Speak with bright broadcast energy!",
                        chunk_size=self.cfg.qwen3_chunk_size,
                        temperature=0.8,
                        max_new_tokens=60,
                    )
                )
            self._model = model
            self._warm_stingers(model)
            ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"[Qwen3-TTS ready in {ms:.0f}ms on {device.upper()} | "
                f"speakers: {self.cfg.qwen3_play_by_play_speaker} / {self.cfg.qwen3_analyst_speaker}]"
            )

    def _warm_stingers(self, model) -> None:
        """Pre-synthesize crisp <1s stadium reaction lead-ins into RAM for instant <25ms play."""
        specs = {
            "BOUNDARY_FOUR": [
                ("CRACK! Shot!", 4),
                ("FOUR! Clean strike!", 4),
            ],
            "BOUNDARY_SIX": [
                ("MASSIVE! Into the stands!", 5),
                ("BANG! Clean out of the park!", 5),
            ],
            "WICKET": [
                ("GONE! Huge wicket!", 5),
                ("STRUCK! Big breakthrough!", 5),
            ],
        }
        built: dict[str, list[tuple[str, SynthesizedAudio]]] = {}
        for ev_name, items in specs.items():
            entries: list[tuple[str, SynthesizedAudio]] = []
            for phrase, urg in items:
                try:
                    chunks: list[bytes] = []
                    sr_out = 24000
                    for chunk, sr, _ in model.generate_custom_voice_streaming(
                        text=phrase,
                        speaker=self.cfg.qwen3_play_by_play_speaker,
                        language="English",
                        instruct=emotion_instruct_for("play_by_play", urg),
                        chunk_size=self.cfg.qwen3_chunk_size,
                        temperature=0.78,
                        max_new_tokens=48,
                    ):
                        sr_out = int(sr)
                        pcm = _float_to_pcm16_bytes(chunk)
                        if pcm:
                            chunks.append(pcm)
                    if chunks:
                        entries.append(
                            (phrase, SynthesizedAudio(pcm16_bytes=b"".join(chunks), sample_rate=sr_out))
                        )
                except Exception:
                    continue
            if entries:
                built[ev_name] = entries
        self.stingers = built

    def pop_stinger(self, event_type_name: str) -> Optional[tuple[str, SynthesizedAudio]]:
        entries = self.stingers.get(event_type_name)
        if not entries:
            return None
        self._stinger_idx = (self._stinger_idx + 1) % len(entries)
        return entries[self._stinger_idx]

    def synthesize_sync(
        self,
        text: str,
        role: str,
        urgency: int = 2,
        cancel_flag: Optional[threading.Event] = None,
    ) -> Optional[SynthesizedAudio]:
        """Pre-synthesize full PCM16 audio on GPU into RAM while previous audio plays."""
        if self._model is None:
            self.load_and_warmup()
        assert self._model is not None

        speaker = (
            self.cfg.qwen3_analyst_speaker
            if role == "analyst"
            else self.cfg.qwen3_play_by_play_speaker
        )
        instruct = emotion_instruct_for(role, urgency)

        chunks: list[bytes] = []
        sr_out = 24000
        with self._lock:
            stream = self._model.generate_custom_voice_streaming(
                text=text,
                speaker=speaker,
                language="English",
                instruct=instruct,
                chunk_size=self.cfg.qwen3_chunk_size,
                temperature=0.82 if urgency >= 4 else 0.75,
                max_new_tokens=160,
            )
            for chunk, sr, _timing in stream:
                if cancel_flag is not None and cancel_flag.is_set():
                    return None
                sr_out = int(sr)
                pcm = _float_to_pcm16_bytes(chunk)
                if pcm:
                    chunks.append(pcm)
        if not chunks:
            return None
        return SynthesizedAudio(pcm16_bytes=b"".join(chunks), sample_rate=sr_out, nchannels=1)

    def start_streaming_job(
        self,
        text: str,
        role: str,
        urgency: int,
        created_at: float,
    ) -> tuple[Optional[PlayJob], threading.Event]:
        """Start streaming GPU generation and return as soon as the first audio chunk is ready."""
        if self._model is None:
            self.load_and_warmup()
        assert self._model is not None

        speaker = (
            self.cfg.qwen3_analyst_speaker
            if role == "analyst"
            else self.cfg.qwen3_play_by_play_speaker
        )
        instruct = emotion_instruct_for(role, urgency)

        pcm_queue: queue.Queue[Optional[bytes]] = queue.Queue()
        sr_holder = [24000]
        stop_flag = threading.Event()
        first_chunk_ready = threading.Event()
        done_producing = threading.Event()
        gen_error: list[Exception] = []

        def _producer() -> None:
            try:
                with self._lock:
                    stream = self._model.generate_custom_voice_streaming(
                        text=text,
                        speaker=speaker,
                        language="English",
                        instruct=instruct,
                        chunk_size=self.cfg.qwen3_chunk_size,
                        temperature=0.82 if urgency >= 4 else 0.75,
                        max_new_tokens=160,
                    )
                    for chunk, sr, _timing in stream:
                        if stop_flag.is_set():
                            break
                        sr_holder[0] = int(sr)
                        pcm = _float_to_pcm16_bytes(chunk)
                        if pcm:
                            pcm_queue.put(pcm)
                            first_chunk_ready.set()
            except Exception as exc:
                gen_error.append(exc)
            finally:
                first_chunk_ready.set()
                pcm_queue.put(None)
                done_producing.set()

        prod_thread = threading.Thread(target=_producer, daemon=True)
        prod_thread.start()

        first_chunk_ready.wait(timeout=15.0)
        if gen_error:
            done_producing.set()
            raise gen_error[0]

        if stop_flag.is_set():
            return None, done_producing

        job = PlayJob(
            urgency=urgency,
            created_at=created_at,
            sample_rate=sr_holder[0],
            pcm_queue=pcm_queue,
            stop_flag=stop_flag,
        )
        return job, done_producing

    def stream_and_play_blocking(
        self,
        text: str,
        role: str,
        urgency: int,
        stop_flag: threading.Event,
    ) -> None:
        job, done_producing = self.start_streaming_job(text, role, urgency, time.monotonic())
        if job is None:
            return
        if stop_flag.is_set():
            job.stop_flag.set()
            return
        _play_single_job_chain_blocking(
            first_job=job,
            pull_next=lambda _sr: None,
            on_job_done=lambda _j: None,
            global_stop=stop_flag,
        )
        done_producing.wait(timeout=2.0)


class KokoroTTSBackend:
    """Zero-cost local neural TTS via Kokoro-82M ONNX."""

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._kokoro = None
        self._lock = threading.Lock()
        self._available_voices: set[str] = set()

    def load_and_warmup(self) -> None:
        with self._lock:
            if self._kokoro is not None:
                return
            from kokoro_onnx import Kokoro

            model_path = _resolve_project_path(self.cfg.kokoro_model_path)
            voices_path = _resolve_project_path(self.cfg.kokoro_voices_path)
            ensure_kokoro_files(model_path, voices_path)

            t0 = time.perf_counter()
            kokoro = Kokoro(str(model_path), str(voices_path))
            voices = set(kokoro.get_voices())
            self._available_voices = voices
            self._kokoro = kokoro
            warmup_style = self._resolve_voice_style(self.cfg.play_by_play_voice, "bm_george")
            kokoro.create(
                "Ready.",
                voice=warmup_style,
                speed=self.cfg.kokoro_speed,
                lang=self.cfg.kokoro_lang,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            print(f"[Kokoro TTS ready in {ms:.0f}ms | voice: {self.cfg.play_by_play_voice}]")

    @staticmethod
    def _pick_voice(requested: str, available: set[str], default_voice: str) -> str:
        if requested in available:
            return requested
        if default_voice in available:
            return default_voice
        return next(iter(sorted(available)))

    def _resolve_voice_style(self, spec: str, default_voice: str):
        assert self._kokoro is not None
        if "+" not in spec and "*" not in spec:
            return self._pick_voice(spec.strip(), self._available_voices, default_voice)

        blended = None
        total_w = 0.0
        for part in spec.split("+"):
            part = part.strip()
            if "*" in part:
                w_str, v_name = part.split("*", 1)
                weight = float(w_str.strip())
                v_name = v_name.strip()
            else:
                weight = 1.0
                v_name = part
            if v_name not in self._available_voices:
                continue
            vec = self._kokoro.get_voice_style(v_name)
            blended = (vec * weight) if blended is None else (blended + vec * weight)
            total_w += weight

        if blended is None or total_w <= 0:
            return self._pick_voice(default_voice, self._available_voices, default_voice)
        return blended / total_w

    def synthesize_sync(self, text: str, role: str, urgency: int = 2) -> SynthesizedAudio:
        if self._kokoro is None:
            self.load_and_warmup()
        assert self._kokoro is not None

        req = self.cfg.analyst_voice if role == "analyst" else self.cfg.play_by_play_voice
        fallback = "bm_daniel" if role == "analyst" else "bm_george"
        voice_or_style = self._resolve_voice_style(req, fallback)

        if urgency >= 5:
            speed = min(1.38, self.cfg.kokoro_speed * 1.07)
            gain = 1.18
        elif urgency == 4:
            speed = min(1.34, self.cfg.kokoro_speed * 1.04)
            gain = 1.10
        elif urgency <= 2:
            speed = max(0.95, self.cfg.kokoro_speed * 0.97)
            gain = 0.96
        else:
            speed = self.cfg.kokoro_speed
            gain = 1.0

        lang = (
            "en-us"
            if isinstance(voice_or_style, str) and voice_or_style.startswith(("am_", "af_", "hm_", "hf_"))
            else self.cfg.kokoro_lang
        )
        with self._lock:
            samples, sample_rate = self._kokoro.create(
                text,
                voice=voice_or_style,
                speed=speed,
                lang=lang,
            )
        pcm16 = _float_to_pcm16_bytes(samples, gain=gain)
        return SynthesizedAudio(pcm16_bytes=pcm16, sample_rate=int(sample_rate), nchannels=1)


async def synthesize_edge_mp3(text: str, voice: str, rate: str = "+0%") -> bytes:
    """Synthesize speech to in-memory MP3 bytes using Edge Neural TTS ($0)."""
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    audio_buf = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            audio_buf.extend(chunk["data"])
    return bytes(audio_buf)


def decode_mp3_to_pcm16(mp3_bytes: bytes) -> Optional[SynthesizedAudio]:
    if not mp3_bytes:
        return None
    decoded = miniaudio.decode(
        mp3_bytes,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=24000,
    )
    if decoded.num_frames <= 0:
        return None
    return SynthesizedAudio(
        pcm16_bytes=bytes(decoded.samples),
        sample_rate=int(decoded.sample_rate),
        nchannels=int(decoded.nchannels),
    )


def _play_single_job_chain_blocking(
    first_job: PlayJob,
    pull_next,
    on_job_done,
    global_stop: threading.Event,
) -> None:
    """
    Play `first_job` and seamlessly chain any pre-synthesized queued `PlayJob`
    with matching sample_rate on the same open PlaybackDevice (0ms gap, zero overlap).
    """
    finished = threading.Event()
    leftover = bytearray()
    state: dict[str, object] = {
        "job": first_job,
        "offset": 0,
    }

    def _playback_gen():
        frame_count = yield b""
        try:
            while not global_stop.is_set():
                curr: PlayJob = state["job"]  # type: ignore[assignment]
                bytes_needed = max(1, int(frame_count)) * 2

                while len(leftover) < bytes_needed:
                    if global_stop.is_set():
                        return

                    if curr.stop_flag.is_set():
                        leftover.clear()
                        on_job_done(curr)
                        nxt_job = pull_next(first_job.sample_rate)
                        if nxt_job is None:
                            return
                        curr = nxt_job
                        state["job"] = curr
                        state["offset"] = 0
                        continue

                    if curr.audio is not None:
                        pcm_all = curr.audio.pcm16_bytes
                        off = int(state["offset"])  # type: ignore[arg-type]
                        if off < len(pcm_all):
                            take = min(len(pcm_all) - off, max(bytes_needed - len(leftover), 4096))
                            leftover.extend(pcm_all[off : off + take])
                            state["offset"] = off + take
                            continue
                        # Current buffered audio finished -> chain next pre-synthesized job seamlessly!
                        on_job_done(curr)
                        nxt_job = pull_next(first_job.sample_rate)
                        if nxt_job is None:
                            if leftover:
                                out = bytes(leftover)
                                leftover.clear()
                                yield out
                            return
                        curr = nxt_job
                        state["job"] = curr
                        state["offset"] = 0
                        continue

                    assert curr.pcm_queue is not None
                    try:
                        chunk = curr.pcm_queue.get(timeout=0.05)
                    except queue.Empty:
                        # Pad brief silence slice while live streaming producer emits next GPU chunk
                        chunk = b"\x00" * bytes_needed
                    if chunk is None:
                        on_job_done(curr)
                        nxt_job = pull_next(first_job.sample_rate)
                        if nxt_job is None:
                            if leftover:
                                out = bytes(leftover)
                                leftover.clear()
                                yield out
                            return
                        curr = nxt_job
                        state["job"] = curr
                        state["offset"] = 0
                        continue
                    leftover.extend(chunk)

                out = bytes(leftover[:bytes_needed])
                del leftover[:bytes_needed]
                frame_count = yield out
        finally:
            finished.set()

    gen = _playback_gen()
    next(gen)

    with miniaudio.PlaybackDevice(
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=first_job.sample_rate,
    ) as device:
        device.start(gen)
        while not finished.is_set() and not global_stop.is_set():
            finished.wait(timeout=0.04)


def play_pcm16_blocking(audio: SynthesizedAudio, stop_flag: threading.Event) -> None:
    """Play PCM16 bytes via miniaudio until finished or interrupted."""
    if not audio.pcm16_bytes or stop_flag.is_set():
        return

    finished = threading.Event()
    raw_stream = miniaudio.stream_raw_pcm_memory(
        audio.pcm16_bytes,
        nchannels=audio.nchannels,
        sample_width=2,
    )

    def _playback_gen():
        frame_count = yield b""
        try:
            while not stop_flag.is_set():
                chunk = raw_stream.send(frame_count)
                frame_count = yield chunk
        except StopIteration:
            pass
        finally:
            finished.set()

    gen = _playback_gen()
    next(gen)

    with miniaudio.PlaybackDevice(
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=audio.nchannels,
        sample_rate=audio.sample_rate,
    ) as device:
        device.start(gen)
        while not finished.is_set() and not stop_flag.is_set():
            finished.wait(timeout=0.05)


class SpeechPipeline:
    """
    Double-buffered async TTS pipeline with zero silence gap & zero overlap:
    - Stage 1 (`_synth_worker`): Synthesizes upcoming text on GPU/Kokoro into RAM
      while the current dialogue is already playing out of the speaker.
    - Stage 2 (`_playback_worker`): Chains consecutive ready PCM buffers inside a
      single continuous PlaybackDevice stream (0ms gap, zero overlap).
    """

    def __init__(self, config: TTSConfig) -> None:
        self.cfg = config
        self._queue: asyncio.Queue[SpeechItem] = asyncio.Queue()
        self._sync_playback_queue: queue.Queue[Optional[PlayJob]] = queue.Queue()
        self._worker_task: Optional[asyncio.Task] = None
        self._playback_task: Optional[asyncio.Task] = None
        self._warmup_task: Optional[asyncio.Task] = None
        self._stop_playback = threading.Event()
        self._synth_cancel = threading.Event()
        self._current_job: Optional[PlayJob] = None
        self._current_urgency: int = 0
        self._synth_urgency: int = 0
        self._is_playing: bool = False
        self._is_synthesizing: bool = False
        self._active_items: int = 0
        self._last_speech_end_ts: float = time.monotonic()
        self._running = False
        self._qwen3 = Qwen3TTSBackend(config) if config.provider == "qwen3" else None
        self._kokoro = KokoroTTSBackend(config) if config.provider in ("kokoro", "qwen3") else None

    def is_busy(self) -> bool:
        """True while audio is playing, synthesizing, or waiting in queue."""
        return (
            self._is_playing
            or self._is_synthesizing
            or self._active_items > 0
            or not self._queue.empty()
            or not self._sync_playback_queue.empty()
        )

    def active_count(self) -> int:
        """Total dialogues currently playing + synthesizing + queued ahead (target <= 2)."""
        return max(
            self._active_items,
            (1 if self._is_playing else 0) + self._queue.qsize() + self._sync_playback_queue.qsize(),
        )

    def pending_ahead_count(self) -> int:
        """Count upcoming dialogues already queued, synthesizing, or pre-synthesized in RAM."""
        return max(0, self.active_count() - (1 if self._is_playing else 0))

    def idle_seconds(self, now: Optional[float] = None) -> float:
        """Seconds elapsed since the speaker finished talking (0.0 if currently speaking)."""
        if self.is_busy():
            return 0.0
        curr = now if now is not None else time.monotonic()
        return max(0.0, curr - self._last_speech_end_ts)

    def start(self) -> None:
        if self.cfg.provider == "none" or self._running:
            return
        self._running = True
        self._stop_playback.clear()
        if self._qwen3 is not None:
            self._warmup_task = asyncio.create_task(asyncio.to_thread(self._qwen3.load_and_warmup))
        elif self._kokoro is not None:
            self._warmup_task = asyncio.create_task(asyncio.to_thread(self._kokoro.load_and_warmup))
        self._worker_task = asyncio.create_task(self._worker_loop())
        self._playback_task = asyncio.create_task(asyncio.to_thread(self._playback_thread_loop))

    async def drain(self) -> None:
        if not self._running:
            return
        await self._queue.join()
        await asyncio.to_thread(self._sync_playback_queue.join)

    async def stop(self) -> None:
        self._running = False
        self._stop_playback.set()
        self._synth_cancel.set()
        if self._current_job is not None:
            self._current_job.stop_flag.set()
        self._sync_playback_queue.put(None)
        for task in (self._warmup_task, self._worker_task, self._playback_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._warmup_task = None
        self._worker_task = None
        self._playback_task = None

    def enqueue_instant_stinger(self, event_type_name: str, urgency: int = 4) -> Optional[str]:
        """
        Immediately enqueue a pre-cached <1s stadium reaction into playback RAM (~1ms)
        while the LLM streams the exact batter/bowler follow-up in parallel.
        """
        if self.cfg.provider == "none" or self._qwen3 is None:
            return None
        if self._warmup_task is not None and not self._warmup_task.done():
            return None
        picked = self._qwen3.pop_stinger(event_type_name)
        if picked is None:
            return None
        phrase, audio = picked
        if self.cfg.drop_stale_low_priority:
            self._drop_stale_items(min_urgency=4, max_age_sec=1.2)
            if self._is_synthesizing and self._synth_urgency < 4:
                self._synth_cancel.set()
            if self._current_urgency < 4 and self._current_job is not None:
                self._current_job.stop_flag.set()
        self._active_items += 1
        self._sync_playback_queue.put(
            PlayJob(
                urgency=urgency,
                created_at=time.monotonic(),
                sample_rate=audio.sample_rate,
                audio=audio,
            )
        )
        return phrase

    async def enqueue(self, item: SpeechItem) -> None:
        if self.cfg.provider == "none" or not item.text.strip():
            return

        if self.cfg.drop_stale_low_priority:
            if item.urgency >= 4:
                self._drop_stale_items(min_urgency=4, max_age_sec=1.2)
                if self._is_synthesizing and self._synth_urgency < 4:
                    self._synth_cancel.set()
                if self._current_urgency < 4 and self._current_job is not None:
                    self._current_job.stop_flag.set()
            elif item.urgency >= 2:
                # Real ball event pre-empts ambient filler (urgency=1) and stale routine balls (>0.8s)
                self._drop_stale_items(
                    min_urgency=2,
                    max_age_sec=0.8,
                    high_urgency_max_age_sec=4.0,
                )
                if self._is_synthesizing and self._synth_urgency == 1:
                    self._synth_cancel.set()
                if self._current_urgency == 1 and self._current_job is not None:
                    self._current_job.stop_flag.set()

        self._active_items += 1
        await self._queue.put(item)

    def _drop_stale_items(
        self,
        min_urgency: int,
        max_age_sec: float,
        high_urgency_max_age_sec: Optional[float] = None,
    ) -> None:
        now = time.monotonic()
        kept: list[SpeechItem] = []
        while not self._queue.empty():
            try:
                existing = self._queue.get_nowait()
                age = now - existing.created_at
                limit = (
                    high_urgency_max_age_sec
                    if high_urgency_max_age_sec is not None and existing.urgency >= 4
                    else max_age_sec
                )
                keep = existing.urgency >= min_urgency and age <= limit
                if keep:
                    kept.append(existing)
                else:
                    self._active_items = max(0, self._active_items - 1)
                self._queue.task_done()
            except asyncio.QueueEmpty:
                break
        for k in kept:
            self._queue.put_nowait(k)

        kept_jobs: list[PlayJob] = []
        while not self._sync_playback_queue.empty():
            try:
                job = self._sync_playback_queue.get_nowait()
                if job is None:
                    self._sync_playback_queue.task_done()
                    continue
                age = now - job.created_at
                limit = (
                    high_urgency_max_age_sec
                    if high_urgency_max_age_sec is not None and job.urgency >= 4
                    else max_age_sec
                )
                if job.urgency >= min_urgency and age <= limit:
                    kept_jobs.append(job)
                else:
                    job.stop_flag.set()
                    self._active_items = max(0, self._active_items - 1)
                self._sync_playback_queue.task_done()
            except queue.Empty:
                break
        for kj in kept_jobs:
            self._sync_playback_queue.put(kj)

    def _edge_voice_for_role(self, role: str) -> str:
        if role == "analyst":
            return self.cfg.edge_analyst_voice
        return self.cfg.edge_play_by_play_voice

    async def _synthesize_fallback(self, item: SpeechItem) -> Optional[SynthesizedAudio]:
        if self._kokoro is not None:
            try:
                return await asyncio.to_thread(
                    self._kokoro.synthesize_sync, item.text, item.role, item.urgency
                )
            except Exception as exc:
                print(f"  [Kokoro TTS fallback to Edge due to: {exc}]")

        voice = self._edge_voice_for_role(item.role)
        try:
            mp3 = await asyncio.wait_for(
                synthesize_edge_mp3(item.text, voice=voice, rate=self.cfg.rate),
                timeout=8.0,
            )
        except Exception:
            if voice != "en-GB-RyanNeural":
                mp3 = await asyncio.wait_for(
                    synthesize_edge_mp3(item.text, voice="en-GB-RyanNeural", rate=self.cfg.rate),
                    timeout=8.0,
                )
            else:
                raise
        return decode_mp3_to_pcm16(mp3)

    def _playback_thread_loop(self) -> None:
        """Sequential single-device player: chains buffered jobs with 0ms gap and zero overlap."""
        deferred_job: Optional[PlayJob] = None

        def _pull_matching(sr: int) -> Optional[PlayJob]:
            nonlocal deferred_job
            while self._running and not self._stop_playback.is_set():
                try:
                    nxt = self._sync_playback_queue.get_nowait()
                except queue.Empty:
                    return None
                if nxt is None:
                    self._sync_playback_queue.task_done()
                    return None
                if nxt.stop_flag.is_set():
                    self._sync_playback_queue.task_done()
                    continue
                if nxt.sample_rate != sr:
                    deferred_job = nxt
                    return None
                self._current_job = nxt
                self._current_urgency = nxt.urgency
                return nxt
            return None

        def _on_done(job: PlayJob) -> None:
            self._active_items = max(0, self._active_items - 1)
            self._last_speech_end_ts = time.monotonic()
            self._sync_playback_queue.task_done()

        while self._running and not self._stop_playback.is_set():
            if deferred_job is not None:
                job = deferred_job
                deferred_job = None
            else:
                try:
                    job = self._sync_playback_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
            if job is None:
                self._sync_playback_queue.task_done()
                break
            if job.stop_flag.is_set():
                self._active_items = max(0, self._active_items - 1)
                self._sync_playback_queue.task_done()
                continue

            self._current_job = job
            self._current_urgency = job.urgency
            self._is_playing = True
            try:
                _play_single_job_chain_blocking(
                    first_job=job,
                    pull_next=_pull_matching,
                    on_job_done=_on_done,
                    global_stop=self._stop_playback,
                )
            except Exception as exc:
                print(f"  [TTS playback error: {exc}]")
                self._active_items = max(0, self._active_items - 1)
                with contextlib.suppress(ValueError):
                    self._sync_playback_queue.task_done()
            finally:
                self._current_job = None
                self._current_urgency = 0
                self._is_playing = False
                self._last_speech_end_ts = time.monotonic()

    async def _worker_loop(self) -> None:
        while self._running:
            item = await self._queue.get()
            self._synth_cancel.clear()
            self._synth_urgency = item.urgency
            self._is_synthesizing = True
            enqueued_for_playback = False

            try:
                qwen_ready = (
                    self._qwen3 is not None
                    and (self._warmup_task is None or self._warmup_task.done())
                )
                if qwen_ready:
                    assert self._qwen3 is not None
                    try:
                        # Cold start: stream chunks directly to playback (~143ms TTFA).
                        # Double-buffered follow-up: pre-synthesize into RAM while previous audio plays!
                        playback_idle = not self._is_playing and self._sync_playback_queue.empty()
                        if playback_idle:
                            job, done_producing = await asyncio.to_thread(
                                self._qwen3.start_streaming_job,
                                item.text,
                                item.role,
                                item.urgency,
                                item.created_at,
                            )
                            if job is not None and not self._synth_cancel.is_set():
                                self._sync_playback_queue.put(job)
                                enqueued_for_playback = True
                                await asyncio.to_thread(done_producing.wait, 15.0)
                            elif job is not None:
                                job.stop_flag.set()
                        else:
                            audio = await asyncio.to_thread(
                                self._qwen3.synthesize_sync,
                                item.text,
                                item.role,
                                item.urgency,
                                self._synth_cancel,
                            )
                            if audio is not None and not self._synth_cancel.is_set():
                                self._sync_playback_queue.put(
                                    PlayJob(
                                        urgency=item.urgency,
                                        created_at=item.created_at,
                                        sample_rate=audio.sample_rate,
                                        audio=audio,
                                    )
                                )
                                enqueued_for_playback = True
                        continue
                    except Exception as exc:
                        print(f"  [Qwen3-TTS fallback due to: {exc}]")
                        self._qwen3 = None

                audio = await self._synthesize_fallback(item)
                if audio is not None and not self._synth_cancel.is_set():
                    self._sync_playback_queue.put(
                        PlayJob(
                            urgency=item.urgency,
                            created_at=item.created_at,
                            sample_rate=audio.sample_rate,
                            audio=audio,
                        )
                    )
                    enqueued_for_playback = True
            except Exception as exc:
                print(f"  [TTS synth error: {exc}]")
            finally:
                if not enqueued_for_playback:
                    self._active_items = max(0, self._active_items - 1)
                self._is_synthesizing = False
                self._synth_urgency = 0
                self._queue.task_done()
