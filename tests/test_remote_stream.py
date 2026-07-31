"""The remote backend against a real HTTP worker.

Stubs verify control flow; this verifies the wire. A mock worker streams PCM16
over chunked HTTP exactly as the Modal app does, so the byte-slicing, the
odd-byte carry across chunk boundaries, and the error paths are all exercised
for real rather than mocked away.
"""

from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from expressive_tts.backends import BackendUnavailable, RemoteBackend
from expressive_tts.pipeline import SynthesisOptions

SR = 24_000


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_app(mode: str) -> FastAPI:
    api = FastAPI()

    @api.post("/stream")
    async def stream(request: Request) -> StreamingResponse:
        body = await request.json()
        if mode == "unauthorized":
            raise HTTPException(401, "invalid worker token")
        if mode == "error":
            raise HTTPException(500, "model exploded")
        if not (body.get("text") or "").strip():
            raise HTTPException(400, "text is required")

        def chunks():
            if mode == "empty":
                return
            tone = (0.25 * np.sin(
                2 * np.pi * 220 * np.arange(SR) / SR)).astype(np.float32)
            raw = (tone * 32767).astype("<i2").tobytes()
            # Deliberately ragged, including an odd-length chunk that splits a
            # sample in half - the client must carry the stray byte over.
            for size in (4001, 8000, 12345, len(raw)):
                if not raw:
                    break
                yield raw[:size]
                raw = raw[size:]

        return StreamingResponse(chunks(), media_type="audio/L16")

    return api


class _Server:
    def __init__(self, mode: str) -> None:
        self.port = _free_port()
        config = uvicorn.Config(_make_app(mode), host="127.0.0.1",
                                port=self.port, log_level="error")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        deadline = time.time() + 15
        while not self.server.started and time.time() < deadline:
            time.sleep(0.05)
        if not self.server.started:
            raise RuntimeError("mock worker did not start")
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


def test_streams_audio_from_a_real_worker():
    with _Server("ok") as url:
        backend = RemoteBackend(url=url, model="orpheus")
        segments = list(backend.stream("Hello [laugh] there"))

    assert len(segments) > 1, "should arrive in multiple chunks, not one blob"
    audio = np.concatenate([s.audio for s in segments])
    assert audio.dtype == np.float32
    # One second of tone survived the round trip intact.
    assert abs(len(audio) - SR) <= 2
    assert -1.0 <= float(audio.min()) and float(audio.max()) <= 1.0
    assert float(np.abs(audio).max()) == pytest.approx(0.25, abs=0.01)


def test_odd_chunk_boundaries_do_not_corrupt_samples():
    """A 4001-byte chunk splits a sample; the carry must keep audio clean."""
    with _Server("ok") as url:
        audio = np.concatenate(
            [s.audio for s in RemoteBackend(url=url).stream("hi")])
    # A dropped or shifted byte turns the tone into broadband noise; check the
    # signal is still a clean 220 Hz sinusoid.
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    peak_hz = float(np.fft.rfftfreq(len(audio), 1 / SR)[int(np.argmax(spectrum))])
    assert peak_hz == pytest.approx(220.0, abs=3.0)


def test_synthesize_concatenates_and_reports_metrics():
    with _Server("ok") as url:
        audio, metrics = RemoteBackend(url=url).synthesize("hello")
    assert metrics.audio_seconds == pytest.approx(1.0, abs=0.01)
    assert metrics.chunks > 1
    assert metrics.first_audio_seconds > 0
    assert audio.size == pytest.approx(SR, abs=2)


def test_worker_error_becomes_backend_unavailable():
    with _Server("error") as url:
        with pytest.raises(BackendUnavailable, match="500"):
            list(RemoteBackend(url=url).stream("hello"))


def test_auth_failure_becomes_backend_unavailable():
    with _Server("unauthorized") as url:
        with pytest.raises(BackendUnavailable, match="401"):
            list(RemoteBackend(url=url, token="wrong").stream("hello"))


def test_empty_response_becomes_backend_unavailable():
    """Silence must be an error so the caller can fall back."""
    with _Server("empty") as url:
        with pytest.raises(BackendUnavailable, match="no audio"):
            list(RemoteBackend(url=url).stream("hello"))


def test_unreachable_worker_becomes_backend_unavailable():
    backend = RemoteBackend(url=f"http://127.0.0.1:{_free_port()}")
    with pytest.raises(BackendUnavailable):
        list(backend.stream("hello"))
    assert backend.health()["last_error"]


def test_fallback_uses_kokoro_when_worker_is_down(pipeline):
    """End to end: a dead GPU worker still produces speech."""
    from expressive_tts.backends import FallbackBackend, KokoroBackend

    dead = RemoteBackend(url=f"http://127.0.0.1:{_free_port()}")
    backend = FallbackBackend(dead, KokoroBackend())
    segments = list(backend.stream("The worker is down but I still talk.",
                                   SynthesisOptions(auto_breath=False)))
    assert segments
    assert sum(s.duration for s in segments) > 0.5


test_fallback_uses_kokoro_when_worker_is_down.pytestmark = pytest.mark.model
