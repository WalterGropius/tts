"""ONNX inference: session management, voice packs, raw synthesis.

Model resolution is deliberately layered so a deploy cannot be bricked by a
build-step failure:

    TTS_MODEL_PATH env  ->  bundled ./models  ->  /tmp cache  ->  Hugging Face

The bundled path is the one you want in production (no cold-start network),
but the Hugging Face fallback means a function that shipped without weights
still answers, just with a slower first request.

Choice of weights, measured on 4 cores:

    model.onnx        (fp32, 325 MB)  load 1.1 s   RTF 0.21
    model_fp16.onnx   (fp16, 163 MB)  load 6.2 s   RTF 0.21
    model_quantized   (int8,  92 MB)  load 0.9 s   RTF 1.13   <- slower than realtime
    model_q8f16       (int8,  86 MB)  segfaults in onnxruntime

fp32 wins outright: quantisation buys nothing on this architecture because the
dequantise overhead dominates, and fp16 pays a large one-off casting cost at
load. The usual "quantise for CPU" instinct is wrong here.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from .config import MAX_PHONEME_TOKENS, SAMPLE_RATE, settings

log = logging.getLogger(__name__)

_VOICE_SHAPE = (510, 1, 256)


class ModelUnavailable(RuntimeError):
    pass


class KokoroEngine:
    """Wraps the ONNX session and the voice packs.

    onnxruntime sessions are thread-safe for ``run``; the lock here only guards
    lazy initialisation and the voice cache.
    """

    def __init__(self) -> None:
        self._session = None
        self._vocab: dict[str, int] = {}
        self._voices: dict[str, np.ndarray] = {}
        self._voice_means: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._ready = False
        self._source = "unloaded"
        self._load_seconds = 0.0

    # -- lifecycle ---------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self._ready

    def info(self) -> dict[str, object]:
        return {
            "ready": self._ready,
            "variant": settings.model_variant,
            "source": self._source,
            "load_seconds": round(self._load_seconds, 3),
            "threads": settings.threads,
            "sample_rate": SAMPLE_RATE,
            "voices_resident": len(self._voices),
        }

    def load(self) -> None:
        if self._ready:
            return
        with self._load_lock:
            if self._ready:
                return
            started = time.perf_counter()
            import onnxruntime as ort

            model_path, source = self._resolve(settings.model_filename)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = settings.threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Serial execution avoids ORT's thread pool fighting the event loop
            # for the handful of cores a serverless instance actually gets.
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

            self._session = ort.InferenceSession(
                str(model_path), opts, providers=["CPUExecutionProvider"])

            tokenizer_path, _ = self._resolve("tokenizer.json")
            with open(tokenizer_path, encoding="utf-8") as fh:
                self._vocab = json.load(fh)["model"]["vocab"]

            self._source = source
            self._load_seconds = time.perf_counter() - started
            self._ready = True
            log.info("engine ready in %.2fs from %s", self._load_seconds, source)

    def _resolve(self, relative: str) -> tuple[Path, str]:
        """Locate a repo file, downloading only as a last resort."""
        override = None
        if relative.endswith(".onnx"):
            import os
            override = os.environ.get("TTS_MODEL_PATH")
        if override and Path(override).exists():
            return Path(override), "env"

        bundled = settings.model_dir / relative
        if bundled.exists():
            return bundled, "bundled"

        cached = settings.cache_dir / relative
        if cached.exists():
            return cached, "tmp-cache"

        log.warning("%s not bundled; downloading from %s", relative, settings.hf_repo)
        from huggingface_hub import hf_hub_download

        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(
            settings.hf_repo, relative, cache_dir=str(settings.cache_dir / "hf"))
        return Path(path), "huggingface"

    # -- voices ------------------------------------------------------------

    def voice_pack(self, voice_id: str) -> np.ndarray:
        pack = self._voices.get(voice_id)
        if pack is not None:
            return pack
        with self._lock:
            if voice_id in self._voices:
                return self._voices[voice_id]
            path, _ = self._resolve(f"voices/{voice_id}.bin")
            data = np.fromfile(path, dtype=np.float32)
            if data.size != int(np.prod(_VOICE_SHAPE)):
                raise ModelUnavailable(
                    f"voice {voice_id!r} has {data.size} floats, "
                    f"expected {int(np.prod(_VOICE_SHAPE))}")
            pack = data.reshape(_VOICE_SHAPE)
            self._voices[voice_id] = pack
            self._voice_means[voice_id] = pack[:, :, 128:].mean(axis=0)
            return pack

    def voice_mean_prosody(self, voice_id: str) -> np.ndarray:
        """Average prosodic style for a voice - the anchor for emotion scaling."""
        if voice_id not in self._voice_means:
            self.voice_pack(voice_id)
        return self._voice_means[voice_id]

    # -- inference ---------------------------------------------------------

    def tokenize(self, phonemes: str) -> list[int]:
        vocab = self._vocab
        return [vocab[ch] for ch in phonemes if ch in vocab]

    def synthesize(self, phonemes: str, voice_id: str, speed: float = 1.0,
                   style: np.ndarray | None = None) -> np.ndarray:
        """Phonemes -> waveform. Returns float32 at 24 kHz."""
        self.load()
        tokens = self.tokenize(phonemes)
        if not tokens:
            return np.zeros(0, dtype=np.float32)
        if len(tokens) > MAX_PHONEME_TOKENS:
            raise ValueError(
                f"{len(tokens)} phoneme tokens exceeds the {MAX_PHONEME_TOKENS} "
                "limit; split the text before calling synthesize()")

        if style is None:
            style = self.voice_pack(voice_id)[len(tokens)]

        inputs = {
            "input_ids": np.array([[0, *tokens, 0]], dtype=np.int64),
            "style": np.ascontiguousarray(style, dtype=np.float32),
            "speed": np.array([float(np.clip(speed, 0.5, 2.0))], dtype=np.float32),
        }
        waveform = self._session.run(None, inputs)[0]
        return np.asarray(waveform, dtype=np.float32).reshape(-1)

    def base_style(self, phonemes: str, voice_id: str) -> np.ndarray:
        """The unmodulated (1, 256) style vector for this utterance length."""
        n = len(self.tokenize(phonemes))
        n = min(max(n, 0), MAX_PHONEME_TOKENS - 1)
        return self.voice_pack(voice_id)[n]

    def warm(self, voice_id: str | None = None) -> float:
        """Run one tiny inference so the first real request is not the slow one."""
        started = time.perf_counter()
        self.load()
        self.synthesize("hɐlˈO.", voice_id or settings.default_voice)
        return time.perf_counter() - started


engine = KokoroEngine()
