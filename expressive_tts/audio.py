"""Output encoding: WAV, raw PCM, MP3.

For live conversation, ``pcm`` is the format you want: no container, no
encoder delay, and the browser can schedule frames straight into Web Audio.
``wav`` is the convenient default for one-shot requests, and ``mp3`` exists for
bandwidth-constrained clients that will tolerate encoder latency.
"""

from __future__ import annotations

import io
import struct
import wave

import numpy as np

from .config import SAMPLE_RATE

FORMATS = ("wav", "pcm", "mp3")

MIME = {
    "wav": "audio/wav",
    "pcm": "audio/L16",
    "mp3": "audio/mpeg",
}


def encode_wav(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(_pcm16(audio))
    return buf.getvalue()


def encode_pcm(audio: np.ndarray) -> bytes:
    return _pcm16(audio)


def encode_mp3(audio: np.ndarray, sample_rate: int = SAMPLE_RATE,
               bitrate: int = 96) -> bytes:
    encoder = _mp3_encoder(sample_rate, bitrate)
    # lameenc hands back bytearray; ASGI responses require immutable bytes.
    return bytes(encoder.encode(_pcm16(audio))) + bytes(encoder.flush())


def encode(audio: np.ndarray, fmt: str = "wav", sample_rate: int = SAMPLE_RATE,
           bitrate: int = 96) -> bytes:
    fmt = fmt.lower()
    if fmt == "wav":
        return encode_wav(audio, sample_rate)
    if fmt == "pcm":
        return encode_pcm(audio)
    if fmt == "mp3":
        return encode_mp3(audio, sample_rate, bitrate)
    raise ValueError(f"unsupported format {fmt!r}; expected one of {FORMATS}")


def streaming_wav_header(sample_rate: int = SAMPLE_RATE) -> bytes:
    """A WAV header for content of unknown length.

    Sizes are set to the maximum so players treat the stream as open-ended
    instead of stopping at a declared length. Standard practice for streamed
    WAV; players that seek will misbehave, which is fine for live audio.
    """
    data_size = 0xFFFFFFFF - 36
    return b"".join([
        b"RIFF", struct.pack("<I", 0xFFFFFFFF), b"WAVE",
        b"fmt ", struct.pack("<IHHIIHH", 16, 1, 1, sample_rate,
                             sample_rate * 2, 2, 16),
        b"data", struct.pack("<I", data_size),
    ])


class MP3Stream:
    """Incremental MP3 encoder for chunked responses."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, bitrate: int = 96) -> None:
        self._encoder = _mp3_encoder(sample_rate, bitrate)

    def encode(self, audio: np.ndarray) -> bytes:
        return bytes(self._encoder.encode(_pcm16(audio)))

    def flush(self) -> bytes:
        return bytes(self._encoder.flush())


def mp3_available() -> bool:
    try:
        import lameenc  # noqa: F401
    except ImportError:
        return False
    return True


def _mp3_encoder(sample_rate: int, bitrate: int):
    try:
        import lameenc
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "mp3 output requires the 'lameenc' package; install it or request "
            "format=wav / format=pcm"
        ) from exc
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(1)
    encoder.set_quality(5)
    return encoder


def _pcm16(audio: np.ndarray) -> bytes:
    if audio.size == 0:
        return b""
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()
