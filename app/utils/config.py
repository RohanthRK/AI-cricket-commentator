from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class Region(BaseModel):
    left: int = Field(ge=0)
    top: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    def as_dict(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


class CaptureConfig(BaseModel):
    monitor_index: int = Field(default=1, ge=1)
    target_window_title: Optional[str] = None
    require_foreground: bool = False
    pause_when_covered: bool = True
    use_local_ocr: bool = True
    scoreboard_region: Optional[Region] = None
    action_region: Optional[Region] = None
    poll_fps: float = Field(default=12.0, gt=0.1, le=30.0)
    diff_threshold: float = Field(default=0.015, gt=0.0, le=1.0)
    settle_ms: int = Field(default=45, ge=0, le=3000)
    min_extract_interval_sec: float = Field(default=0.6, ge=0.2, le=30.0)
    ring_buffer_seconds: float = Field(default=6.0, ge=0.0, le=30.0)
    ring_buffer_fps: float = Field(default=5.0, gt=0.1, le=15.0)
    ring_buffer_width: int = Field(default=384, ge=160, le=1920)
    action_lookback_sec: float = Field(default=4.0, ge=0.5, le=15.0)
    action_end_offset_sec: float = Field(default=0.7, ge=0.0, le=5.0)


class MatchConfig(BaseModel):
    format: Literal["T20", "ODI", "TEST"] = "T20"
    total_overs: int = Field(default=20, ge=1, le=450)
    live_feed_url: Optional[str] = None
    live_feed_poll_sec: float = Field(default=2.5, ge=1.0, le=30.0)


class LLMConfig(BaseModel):
    provider: Literal["gemini", "openai"] = "gemini"
    vision_model: str = "gemini-flash-lite-latest"
    commentary_model: str = "gemini-flash-lite-latest"
    analyst_model: str = "gemini-flash-lite-latest"
    fallback_models: list[str] = Field(
        default_factory=lambda: [
            "gemini-2.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash",
        ]
    )
    attach_action_frames: Literal["never", "key_events", "smart", "always"] = "smart"
    max_action_frames: int = Field(default=2, ge=1, le=8)
    request_timeout_sec: float = Field(default=15.0, gt=1.0, le=60.0)
    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"


class CommentaryConfig(BaseModel):
    mode: Literal["single", "dual"] = "dual"
    style: str = "energetic_broadcast"
    language: str = "English"
    max_words_ball: int = Field(default=14, ge=8, le=120)
    max_words_over: int = Field(default=28, ge=15, le=200)
    max_words_ambient: int = Field(default=15, ge=8, le=100)
    anti_repetition_window: int = Field(default=8, ge=0, le=20)
    min_seconds_between_calls: float = Field(default=0.5, ge=0.0, le=30.0)
    commentate_dot_balls: bool = True
    continuous_chatter: bool = True
    ambient_idle_sec: float = Field(default=0.0, ge=0.0, le=30.0)
    ambient_min_gap_sec: float = Field(default=2.0, ge=0.2, le=60.0)
    ambient_attach_frame: bool = True


class TTSConfig(BaseModel):
    provider: Literal["qwen3", "kokoro", "edge", "none"] = "qwen3"
    # Qwen3-TTS (RTX GPU streaming with real emotion instruct control)
    qwen3_model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    qwen3_play_by_play_speaker: str = "Ryan"
    qwen3_analyst_speaker: str = "Aiden"
    qwen3_chunk_size: int = Field(default=2, ge=2, le=24)
    # Kokoro-ONNX fallback (CPU local)
    play_by_play_voice: str = "0.55*bm_fable+0.45*am_fenrir"
    analyst_voice: str = "bm_daniel"
    kokoro_lang: str = "en-gb"
    kokoro_speed: float = Field(default=1.16, ge=0.5, le=2.0)
    kokoro_model_path: str = "models/kokoro/kokoro-v1.0.fp16.onnx"
    kokoro_voices_path: str = "models/kokoro/voices-v1.0.bin"
    # Used when provider == "edge"
    edge_play_by_play_voice: str = "en-GB-RyanNeural"
    edge_analyst_voice: str = "en-IN-PrabhatNeural"
    rate: str = "+8%"
    drop_stale_low_priority: bool = True


class Settings(BaseModel):
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    match: MatchConfig = Field(default_factory=MatchConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    commentary: CommentaryConfig = Field(default_factory=CommentaryConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)


def load_settings(path: Path | str = DEFAULT_SETTINGS_PATH) -> Settings:
    """Load YAML settings and overlay API credentials from .env / environment."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    settings_path = Path(path)
    raw: dict[str, Any] = {}
    if settings_path.exists():
        loaded = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    settings = Settings.model_validate(raw)

    env_provider = os.getenv("LLM_PROVIDER")
    if env_provider in ("gemini", "openai"):
        settings.llm.provider = env_provider  # type: ignore[assignment]

    if os.getenv("GEMINI_API_KEY"):
        settings.llm.gemini_api_key = os.environ["GEMINI_API_KEY"]
    if os.getenv("OPENAI_API_KEY"):
        settings.llm.openai_api_key = os.environ["OPENAI_API_KEY"]
    if os.getenv("OPENAI_BASE_URL"):
        settings.llm.openai_base_url = os.environ["OPENAI_BASE_URL"]

    return settings


def save_capture_calibration(
    scoreboard_region: Optional[dict[str, int]] = None,
    action_region: Optional[dict[str, int]] = None,
    target_window_title: Optional[str] = "__KEEP__",
    path: Path | str = DEFAULT_SETTINGS_PATH,
) -> Path:
    """Persist window selection and/or capture regions into config/settings.yaml."""
    settings_path = Path(path)
    settings_path.parent.mkdir(parents=True, exist_ok=True)

    raw: dict[str, Any] = {}
    if settings_path.exists():
        loaded = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    capture_section = raw.setdefault("capture", {})
    if not isinstance(capture_section, dict):
        capture_section = {}
        raw["capture"] = capture_section

    if target_window_title != "__KEEP__":
        capture_section["target_window_title"] = target_window_title
    if scoreboard_region is not None:
        capture_section["scoreboard_region"] = Region.model_validate(scoreboard_region).as_dict()
    if action_region is not None:
        capture_section["action_region"] = Region.model_validate(action_region).as_dict()

    settings_path.write_text(
        yaml.safe_dump(raw, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return settings_path


def save_region_to_settings(
    region: dict[str, int],
    key: Literal["scoreboard_region", "action_region"] = "scoreboard_region",
    path: Path | str = DEFAULT_SETTINGS_PATH,
) -> Path:
    """Persist a selected capture region into config/settings.yaml without dropping other keys."""
    if key == "scoreboard_region":
        return save_capture_calibration(scoreboard_region=region, path=path)
    return save_capture_calibration(action_region=region, path=path)
