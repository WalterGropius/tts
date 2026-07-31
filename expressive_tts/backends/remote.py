"""Client for the GPU worker.

Talks to the Modal app in ``worker/``. The worker streams raw PCM16 chunks so
this side does no decoding - it slices the byte stream into segments and hands
them up unchanged, which keeps time-to-first-audio equal to the worker's own.

Failure policy is explicit: a GPU worker can be cold, rate-limited, or down,
and a voice API that goes silent is worse than one that sounds plainer than you
hoped. On any failure this raises ``BackendUnavailable`` so the caller can fall
back to the local CPU engine.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator

import numpy as np

from ..config import SAMPLE_RATE
from ..pipeline import AudioSegment, Metrics, SynthesisOptions
from .base import BackendUnavailable
from .translate import dropped_cues, to_csm, to_orpheus

log = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = float(os.environ.get("TTS_REMOTE_TIMEOUT", "120"))
_CONNECT_TIMEOUT = float(os.environ.get("TTS_REMOTE_CONNECT_TIMEOUT", "45"))


class RemoteBackend:
    """Streams audio from an expressive model running on a GPU."""

    name = "remote"

    def __init__(self, url: str | None = None, token: str | None = None,
                 model: str | None = None) -> None:
        self.url = (url or os.environ.get("TTS_REMOTE_URL", "")).rstrip("/")
        self.token = token or os.environ.get("TTS_REMOTE_TOKEN", "")
        self.model = (model or os.environ.get("TTS_REMOTE_MODEL", "orpheus")).lower()
        if self.model not in {"orpheus", "csm"}:
            raise ValueError(f"unknown remote model {self.model!r}")
        self._last_error: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.url)

    def health(self) -> dict[str, object]:
        return {
            "backend": "remote",
            "model": self.model,
            "url_configured": self.configured,
            "last_error": self._last_error,
        }

    # -- request building --------------------------------------------------

    def _prompt(self, text: str, opts: SynthesisOptions) -> tuple[str, list[str]]:
        emotion = opts.resolved_emotion()
        if self.model == "orpheus":
            return to_orpheus(text, emotion), dropped_cues(text, "orpheus")
        return to_csm(text, emotion), dropped_cues(text, "csm")

    def _payload(self, text: str, opts: SynthesisOptions) -> dict[str, object]:
        prompt, dropped = self._prompt(text, opts)
        if dropped:
            log.info("cues not expressible by %s, dropped: %s", self.model, dropped)
        return {
            "text": prompt,
            "model": self.model,
            "voice": opts.voice or "",
            "emotion": opts.emotion or "",
            "speed": opts.speed,
            "seed": opts.seed,
            "sample_rate": SAMPLE_RATE,
        }

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    # -- streaming ---------------------------------------------------------

    def stream(self, text: str, opts: SynthesisOptions | None = None,
               *, low_latency: bool = True) -> Iterator[AudioSegment]:
        if not self.configured:
            raise BackendUnavailable("TTS_REMOTE_URL is not set")
        opts = opts or SynthesisOptions()

        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise BackendUnavailable("httpx is required for the remote backend") from exc

        payload = self._payload(text, opts)
        timeout = httpx.Timeout(_DEFAULT_TIMEOUT, connect=_CONNECT_TIMEOUT)
        started = time.perf_counter()
        carry = b""
        emitted = False

        try:
            with httpx.Client(timeout=timeout) as client:
                with client.stream("POST", f"{self.url}/stream",
                                   json=payload, headers=self._headers()) as response:
                    if response.status_code >= 400:
                        response.read()
                        raise BackendUnavailable(
                            f"worker returned {response.status_code}: "
                            f"{response.text[:200]}")
                    for chunk in response.iter_bytes():
                        if not chunk:
                            continue
                        carry += chunk
                        # A chunk boundary can split a sample in half.
                        usable = len(carry) - (len(carry) % 2)
                        if usable <= 0:
                            continue
                        audio = _pcm16_to_float(carry[:usable])
                        carry = carry[usable:]
                        emitted = True
                        yield AudioSegment(
                            audio, "speech", "", opts.emotion or "neutral",
                            time.perf_counter() - started)
                        started = time.perf_counter()
        except BackendUnavailable:
            raise
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise BackendUnavailable(f"remote worker failed: {exc}") from exc

        if not emitted:
            raise BackendUnavailable("worker returned no audio")
        self._last_error = None

    def synthesize(self, text: str, opts: SynthesisOptions | None = None,
                   ) -> tuple[np.ndarray, Metrics]:
        started = time.perf_counter()
        metrics = Metrics()
        parts: list[np.ndarray] = []
        for segment in self.stream(text, opts, low_latency=False):
            if not parts:
                metrics.first_audio_seconds = time.perf_counter() - started
            parts.append(segment.audio)
            metrics.chunks += 1

        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        metrics.audio_seconds = len(audio) / SAMPLE_RATE
        metrics.generate_seconds = time.perf_counter() - started
        return audio, metrics


def _pcm16_to_float(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)
