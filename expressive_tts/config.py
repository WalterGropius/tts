"""Runtime configuration, sourced from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SAMPLE_RATE = 24_000
"""Kokoro's native output rate. Everything downstream assumes this."""

MAX_PHONEME_TOKENS = 510
"""Hard limit imposed by the voice-pack tensor (510 length buckets)."""

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _default_threads() -> int:
    # Vercel exposes a small, fixed core count; oversubscribing hurts more than
    # it helps because ORT spins busy-wait threads.
    return max(1, min(4, os.cpu_count() or 2))


@dataclass(frozen=True)
class Settings:
    hf_repo: str = os.environ.get("TTS_HF_REPO", "onnx-community/Kokoro-82M-v1.0-ONNX")
    model_variant: str = os.environ.get("TTS_MODEL_VARIANT", "model")
    model_dir: Path = Path(os.environ.get("TTS_MODEL_DIR", str(REPO_ROOT / "models")))
    cache_dir: Path = Path(os.environ.get("TTS_CACHE_DIR", "/tmp/expressive-tts"))

    threads: int = _env_int("TTS_THREADS", _default_threads())
    default_voice: str = os.environ.get("TTS_DEFAULT_VOICE", "af_heart")
    default_emotion: str = os.environ.get("TTS_DEFAULT_EMOTION", "neutral")

    g2p_backend: str = os.environ.get("TTS_G2P_BACKEND", "auto")  # auto|misaki|espeak
    max_chars: int = _env_int("TTS_MAX_CHARS", 8_000)

    # Auto-inserted breaths are what make long turns sound human rather than
    # read-aloud. Disable for lowest possible latency.
    auto_breath: bool = _env_bool("TTS_AUTO_BREATH", True)

    api_keys: tuple[str, ...] = field(default_factory=lambda: tuple(
        k.strip() for k in os.environ.get("TTS_API_KEYS", "").split(",") if k.strip()
    ))
    allowed_origins: tuple[str, ...] = field(default_factory=lambda: tuple(
        o.strip() for o in os.environ.get("TTS_ALLOWED_ORIGINS", "*").split(",") if o.strip()
    ))

    warm_on_boot: bool = _env_bool("TTS_WARM_ON_BOOT", True)
    stream_chunk_ms: int = _env_int("TTS_STREAM_CHUNK_MS", 120)
    peak_ceiling: float = _env_float("TTS_PEAK_CEILING", 0.92)

    @property
    def model_filename(self) -> str:
        return f"onnx/{self.model_variant}.onnx"

    @property
    def auth_required(self) -> bool:
        return bool(self.api_keys)


settings = Settings()
