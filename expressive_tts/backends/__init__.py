"""Engine selection.

``TTS_BACKEND`` picks the default:

    kokoro   local CPU (fast, plainer)
    remote   GPU worker (expressive, needs TTS_REMOTE_URL)
    auto     remote when configured, else kokoro

With ``TTS_REMOTE_FALLBACK=1`` (the default) a remote failure degrades to the
local engine instead of failing the request - a plainer voice beats silence.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator

import numpy as np

from ..config import settings
from ..pipeline import AudioSegment, Metrics, SynthesisOptions, shared_pipeline
from .base import Backend, BackendUnavailable
from .remote import RemoteBackend

log = logging.getLogger(__name__)


class KokoroBackend:
    """The local CPU engine, wrapped to satisfy the Backend protocol."""

    name = "kokoro"

    def __init__(self) -> None:
        self._pipeline = shared_pipeline()

    def stream(self, text: str, opts: SynthesisOptions | None = None,
               *, low_latency: bool = True) -> Iterator[AudioSegment]:
        return self._pipeline.stream(text, opts, low_latency=low_latency)

    def synthesize(self, text: str, opts: SynthesisOptions | None = None,
                   ) -> tuple[np.ndarray, Metrics]:
        return self._pipeline.synthesize(text, opts)

    def warm(self, voice: str | None = None) -> dict[str, float]:
        return self._pipeline.warm(voice)

    def health(self) -> dict[str, object]:
        from ..engine import engine
        return {"backend": "kokoro", **engine.info()}


class FallbackBackend:
    """Tries the expressive engine, falls back to the local one."""

    name = "auto"

    def __init__(self, primary: Backend, secondary: Backend) -> None:
        self.primary = primary
        self.secondary = secondary

    def stream(self, text: str, opts: SynthesisOptions | None = None,
               *, low_latency: bool = True) -> Iterator[AudioSegment]:
        try:
            # Materialise the first segment inside the try so a connection
            # failure surfaces here rather than mid-playback, when it is too
            # late to switch engines without a seam.
            iterator = self.primary.stream(text, opts, low_latency=low_latency)
            first = next(iterator)
        except StopIteration:
            log.warning("%s produced nothing; using %s",
                        self.primary.name, self.secondary.name)
            yield from self.secondary.stream(text, opts, low_latency=low_latency)
            return
        except BackendUnavailable as exc:
            log.warning("%s unavailable (%s); using %s",
                        self.primary.name, exc, self.secondary.name)
            yield from self.secondary.stream(text, opts, low_latency=low_latency)
            return

        yield first
        yield from iterator

    def synthesize(self, text: str, opts: SynthesisOptions | None = None,
                   ) -> tuple[np.ndarray, Metrics]:
        try:
            return self.primary.synthesize(text, opts)
        except BackendUnavailable as exc:
            log.warning("%s unavailable (%s); using %s",
                        self.primary.name, exc, self.secondary.name)
            return self.secondary.synthesize(text, opts)

    def health(self) -> dict[str, object]:
        return {
            "backend": "auto",
            "primary": self.primary.health(),
            "secondary": self.secondary.health(),
        }


_backend: Backend | None = None
_lock = threading.Lock()


def _build(choice: str) -> Backend:
    choice = (choice or "auto").lower()
    if choice == "kokoro":
        return KokoroBackend()

    remote = RemoteBackend()
    if choice == "remote":
        if not remote.configured:
            raise BackendUnavailable(
                "TTS_BACKEND=remote but TTS_REMOTE_URL is not set")
        if _fallback_enabled():
            return FallbackBackend(remote, KokoroBackend())
        return remote

    # auto
    if remote.configured:
        return FallbackBackend(remote, KokoroBackend())
    return KokoroBackend()


def _fallback_enabled() -> bool:
    return os.environ.get("TTS_REMOTE_FALLBACK", "1").strip().lower() not in \
        {"0", "false", "no", "off"}


def get_backend(name: str | None = None) -> Backend:
    """The process-wide backend, or a freshly built one if ``name`` is given."""
    if name:
        return _build(name)
    global _backend
    if _backend is None:
        with _lock:
            if _backend is None:
                _backend = _build(os.environ.get("TTS_BACKEND", "auto"))
                log.info("backend: %s", _backend.name)
    return _backend


def reset_backend() -> None:
    """Drop the cached backend - used by tests and after config changes."""
    global _backend
    with _lock:
        _backend = None


__all__ = [
    "Backend", "BackendUnavailable", "KokoroBackend", "RemoteBackend",
    "FallbackBackend", "get_backend", "reset_backend", "settings",
]
