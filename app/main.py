"""HTTP + WebSocket API.

Endpoints
---------
``GET  /health``            liveness and engine state
``GET  /v1/voices``         voice catalogue
``GET  /v1/emotions``       emotion presets and non-verbal cues
``POST /v1/speech``         one-shot synthesis (wav / pcm / mp3)
``POST /v1/speech/stream``  chunked audio, first bytes in ~0.4 s
``WS   /v1/realtime``       conversational duplex stream

The WebSocket endpoint is the one to use when replacing a realtime voice API:
push LLM text deltas in as they arrive and audio frames come back before the
sentence is finished.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

# Vercel runs the entrypoint from the project root; make the sibling package
# importable regardless of how the runtime sets up sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import (  # noqa: E402
    FastAPI,
    Header,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from expressive_tts import __version__, voices  # noqa: E402
from expressive_tts import audio as audio_codec
from expressive_tts.backends import get_backend  # noqa: E402
from expressive_tts.chunker import find_flush_point  # noqa: E402
from expressive_tts.config import SAMPLE_RATE, settings  # noqa: E402
from expressive_tts.emotions import EMOTIONS, emotion_aliases  # noqa: E402
from expressive_tts.engine import engine  # noqa: E402
from expressive_tts.markup import strip_markup  # noqa: E402
from expressive_tts.nonverbals import cue_catalog  # noqa: E402
from expressive_tts.pipeline import SynthesisOptions, shared_pipeline  # noqa: E402

log = logging.getLogger("expressive_tts.api")
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.warm_on_boot:
        # Off the event loop: loading the graph takes ~1 s and would otherwise
        # block readiness checks on the same worker.
        asyncio.get_running_loop().run_in_executor(None, _warm_quietly)
    yield


def _warm_quietly() -> None:
    try:
        timings = shared_pipeline().warm()
        log.info("warmed: %s", {k: round(v, 3) for k, v in timings.items()})
    except Exception:  # pragma: no cover - warmup must never break boot
        log.exception("warmup failed; first request will pay the cost")


app = FastAPI(
    title="Expressive TTS",
    version=__version__,
    description="Expressive CPU text-to-speech with emotion, breathing and "
                "non-verbal cues. Kokoro-82M on onnxruntime.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins) or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def _check_key(supplied: str | None) -> None:
    """No-op unless TTS_API_KEYS is set, so local dev needs no ceremony."""
    if not settings.auth_required:
        return
    token = (supplied or "").removeprefix("Bearer ").strip()
    if token not in settings.api_keys:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


def _auth_from_ws(websocket: WebSocket) -> bool:
    if not settings.auth_required:
        return True
    supplied = (websocket.headers.get("authorization")
                or websocket.query_params.get("api_key") or "")
    return supplied.removeprefix("Bearer ").strip() in settings.api_keys


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class SpeechRequest(BaseModel):
    text: str = Field(..., description="Text, optionally with expressive markup.")
    voice: str | None = Field(None, description="Voice id, e.g. 'af_heart'.")
    emotion: str | None = Field(None, description="Emotion preset name.")
    intensity: float = Field(1.0, ge=0.0, le=2.0)
    speed: float = Field(1.0, ge=0.5, le=2.0)
    pitch: float = Field(0.0, ge=-6.0, le=6.0, description="Semitones.")
    format: str = Field("wav", pattern="^(wav|pcm|mp3)$")
    bitrate: int = Field(96, ge=32, le=320, description="mp3 only.")
    auto_breath: bool | None = None
    seed: int | None = None

    def to_options(self) -> SynthesisOptions:
        try:
            voice = voices.resolve(self.voice, settings.default_voice)
        except KeyError as exc:
            raise HTTPException(400, f"unknown voice {exc.args[0]!r}") from exc
        return SynthesisOptions(
            voice=voice,
            emotion=self.emotion or settings.default_emotion,
            intensity=self.intensity,
            speed=self.speed,
            pitch=self.pitch,
            auto_breath=self.auto_breath,
            seed=self.seed,
        )


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "version": __version__,
        "engine": engine.info(),
        "backend": get_backend().health(),
        "mp3": audio_codec.mp3_available(),
    })


@app.get("/v1/voices")
def list_voices(english_only: bool = Query(False)) -> JSONResponse:
    return JSONResponse({
        "default": settings.default_voice,
        "recommended": list(voices.RECOMMENDED),
        "voices": voices.catalog(english_only=english_only),
    })


@app.get("/v1/emotions")
def list_emotions() -> JSONResponse:
    return JSONResponse({
        "default": settings.default_emotion,
        "emotions": [
            {
                "name": e.name,
                "description": e.description,
                "speed": e.speed,
                "pitch": e.pitch,
                "breathiness": e.breathiness,
                "brightness": e.brightness,
            }
            for e in EMOTIONS.values()
        ],
        "aliases": emotion_aliases(),
        "cues": cue_catalog(),
    })


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

@app.post("/v1/speech")
async def speech(req: SpeechRequest,
                 authorization: str | None = Header(None)) -> Response:
    _check_key(authorization)
    _validate_length(req.text)
    if req.format == "mp3" and not audio_codec.mp3_available():
        raise HTTPException(503, "mp3 encoding unavailable; use wav or pcm")

    pipeline = get_backend()
    opts = req.to_options()

    def render() -> tuple[bytes, dict]:
        wave, metrics = pipeline.synthesize(req.text, opts)
        if wave.size == 0:
            raise HTTPException(400, "nothing to speak")
        payload = audio_codec.encode(wave, req.format, SAMPLE_RATE, req.bitrate)
        return payload, metrics.as_dict()

    body, metrics = await asyncio.to_thread(render)
    return Response(
        content=body,
        media_type=audio_codec.MIME[req.format],
        headers={
            "X-Audio-Duration": str(metrics["audio_seconds"]),
            "X-Generate-Seconds": str(metrics["generate_seconds"]),
            "X-Realtime-Factor": str(metrics["realtime_factor"]),
            "X-Sample-Rate": str(SAMPLE_RATE),
            "Cache-Control": "no-store",
        },
    )


@app.post("/v1/speech/stream")
async def speech_stream(req: SpeechRequest,
                        authorization: str | None = Header(None)) -> StreamingResponse:
    """Chunked audio, emitted as each unit finishes rendering."""
    _check_key(authorization)
    _validate_length(req.text)
    if req.format == "mp3" and not audio_codec.mp3_available():
        raise HTTPException(503, "mp3 encoding unavailable; use wav or pcm")

    pipeline = get_backend()
    opts = req.to_options()
    fmt = req.format

    async def body():
        queue: asyncio.Queue = asyncio.Queue(maxsize=64)
        loop = asyncio.get_running_loop()

        def produce() -> None:
            try:
                for segment in pipeline.stream(req.text, opts):
                    loop.call_soon_threadsafe(queue.put_nowait, segment.audio)
            except Exception as exc:  # surfaced to the consumer below
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        # Rendering is CPU-bound and synchronous; keep it off the event loop so
        # the socket keeps draining while the next chunk is generated.
        task = asyncio.get_running_loop().run_in_executor(None, produce)

        mp3 = audio_codec.MP3Stream(SAMPLE_RATE, req.bitrate) if fmt == "mp3" else None
        if fmt == "wav":
            yield audio_codec.streaming_wav_header(SAMPLE_RATE)

        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    log.error("stream failed: %s", item)
                    break
                if fmt == "mp3":
                    data = mp3.encode(item)
                else:
                    data = audio_codec.encode_pcm(item)
                if data:
                    yield data
            if mp3 is not None:
                tail = mp3.flush()
                if tail:
                    yield tail
        finally:
            await task

    return StreamingResponse(
        body(),
        media_type=audio_codec.MIME[fmt],
        headers={
            "X-Sample-Rate": str(SAMPLE_RATE),
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


def _validate_length(text: str) -> None:
    if not text or not text.strip():
        raise HTTPException(400, "text is required")
    if len(text) > settings.max_chars:
        raise HTTPException(
            413, f"text exceeds {settings.max_chars} characters "
                 f"({len(text)} supplied)")


# ---------------------------------------------------------------------------
# Realtime WebSocket
# ---------------------------------------------------------------------------

@app.websocket("/v1/realtime")
async def realtime(websocket: WebSocket) -> None:
    """Duplex conversational synthesis.

    Client -> server (JSON text frames)::

        {"type": "configure", "voice": "af_heart", "emotion": "warm"}
        {"type": "append",    "text": "partial text from your LLM"}
        {"type": "flush"}                      force-render what is buffered
        {"type": "speak",     "text": "..."}   one-shot, renders immediately
        {"type": "cancel"}                     stop and drop buffered text

    Server -> client::

        {"type": "ready",  "sample_rate": 24000, ...}
        {"type": "chunk",  "kind": "speech", "text": "...", "duration": 1.2}
        <binary frame: little-endian PCM16 mono @ 24 kHz>
        {"type": "flushed", "duration": 3.4}
        {"type": "error",  "message": "..."}

    Each metadata frame describes the binary frame that follows it, so a client
    can align captions with audio without decoding anything.
    """
    if not _auth_from_ws(websocket):
        await websocket.close(code=4401, reason="unauthorized")
        return

    await websocket.accept()
    pipeline = get_backend()
    loop = asyncio.get_running_loop()

    opts = SynthesisOptions(voice=settings.default_voice,
                            emotion=settings.default_emotion)
    buffer = ""
    generation = 0
    active: asyncio.Task | None = None

    await websocket.send_text(json.dumps({
        "type": "ready",
        "sample_rate": SAMPLE_RATE,
        "format": "pcm_s16le",
        "channels": 1,
        "voice": opts.voice,
        "emotion": opts.emotion,
        "version": __version__,
    }))

    async def render(text: str, my_generation: int) -> None:
        """Stream one utterance, abandoning it if the turn was cancelled."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=64)

        def produce() -> None:
            try:
                for segment in pipeline.stream(text, opts):
                    loop.call_soon_threadsafe(queue.put_nowait, segment)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        worker = loop.run_in_executor(None, produce)
        started = time.perf_counter()
        spoken = 0.0
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if generation != my_generation:
                    continue  # cancelled: drain the producer, emit nothing
                if isinstance(item, Exception):
                    await websocket.send_text(json.dumps(
                        {"type": "error", "message": str(item)}))
                    continue
                if item.audio.size == 0:
                    continue
                await websocket.send_text(json.dumps({
                    "type": "chunk",
                    "kind": item.kind,
                    "text": strip_markup(item.text) if item.kind == "speech" else item.text,
                    "emotion": item.emotion,
                    "duration": round(item.duration, 3),
                }))
                await websocket.send_bytes(audio_codec.encode_pcm(item.audio))
                spoken += item.duration
        finally:
            await worker

        if generation == my_generation:
            await websocket.send_text(json.dumps({
                "type": "flushed",
                "duration": round(spoken, 3),
                "elapsed": round(time.perf_counter() - started, 3),
            }))

    async def dispatch(text: str) -> None:
        nonlocal active
        if active is not None and not active.done():
            await active
        active = asyncio.create_task(render(text, generation))

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps(
                    {"type": "error", "message": "expected a JSON text frame"}))
                continue

            kind = message.get("type", "append")

            if kind == "configure":
                opts = _merge_options(opts, message)
                await websocket.send_text(json.dumps({
                    "type": "configured",
                    "voice": opts.voice,
                    "emotion": opts.emotion,
                    "speed": opts.speed,
                    "pitch": opts.pitch,
                }))

            elif kind == "append":
                buffer += message.get("text", "")
                # Speak as soon as a sentence lands rather than waiting for the
                # LLM to finish - this is what makes the reply feel immediate.
                cut = find_flush_point(buffer)
                if cut:
                    ready, buffer = buffer[:cut], buffer[cut:]
                    if ready.strip():
                        await dispatch(ready)

            elif kind == "flush":
                if buffer.strip():
                    ready, buffer = buffer, ""
                    await dispatch(ready)

            elif kind == "speak":
                buffer = ""
                text = message.get("text", "")
                if text.strip():
                    opts = _merge_options(opts, message)
                    await dispatch(text)

            elif kind == "cancel":
                generation += 1
                buffer = ""
                if active is not None and not active.done():
                    active.cancel()
                await websocket.send_text(json.dumps({"type": "cancelled"}))

            elif kind == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))

            else:
                await websocket.send_text(json.dumps(
                    {"type": "error", "message": f"unknown type {kind!r}"}))

    except WebSocketDisconnect:
        pass
    except Exception:  # pragma: no cover - defensive
        log.exception("realtime session failed")
    finally:
        generation += 1
        if active is not None and not active.done():
            active.cancel()


def _merge_options(current: SynthesisOptions, message: dict) -> SynthesisOptions:
    try:
        voice = voices.resolve(message.get("voice"), current.voice)
    except KeyError:
        voice = current.voice
    return SynthesisOptions(
        voice=voice,
        emotion=message.get("emotion", current.emotion),
        intensity=float(message.get("intensity", current.intensity)),
        speed=float(message.get("speed", current.speed)),
        pitch=float(message.get("pitch", current.pitch)),
        auto_breath=message.get("auto_breath", current.auto_breath),
        seed=message.get("seed", current.seed),
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    page = Path(__file__).resolve().parent.parent / "public" / "index.html"
    if page.exists():
        return HTMLResponse(page.read_text(encoding="utf-8"))
    return HTMLResponse(f"<h1>Expressive TTS {__version__}</h1>"
                        "<p>See <a href='/docs'>/docs</a>.</p>")
