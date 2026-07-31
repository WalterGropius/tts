"""The synthesis pipeline: marked-up text in, expressive audio out.

Per request:

1. Parse markup into spans, cues and pauses.
2. Split spans into token-budgeted chunks, biased short at the start so the
   first audio lands fast.
3. For each chunk: phonemise, modulate the style vector for the active
   emotion, run the model, apply the DSP chain.
4. Render cues (model-synthesised for voiced, DSP for breath) and pauses.
5. Optionally insert breaths at natural boundaries.

Results stream as they are produced - the caller gets audio for sentence one
while sentence four is still being generated.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from . import dsp, voices
from .chunker import Chunk, plan_chunks, split_sentences
from .config import SAMPLE_RATE, settings
from .emotions import Emotion, apply_style, get_emotion
from .engine import engine
from .g2p import shared_g2p
from .markup import Cue, Pause, parse
from .nonverbals import CUES, CueSpec

log = logging.getLogger(__name__)

# Silence after punctuation, before emotion scaling. Tuned by ear against
# natural conversational pacing rather than to any standard.
_PAUSE_SENTENCE = 0.30
_PAUSE_PARAGRAPH = 0.52
_PAUSE_CLAUSE = 0.13

_ENDS_STRONG = re.compile(r"[.!?…][\"'”’)\]]*\s*$")

# Words in the first streamed chunk. Generation cost tracks *output* length, so
# a short opener is what buys low time-to-first-audio: measured 405 ms at five
# words versus 640 ms at eight. Everything after it generates ~5x faster than
# it plays, so the buffer never runs dry.
_FIRST_CHUNK_WORDS = 5


@dataclass
class SynthesisOptions:
    voice: str = ""
    emotion: str = ""
    intensity: float = 1.0
    speed: float = 1.0
    pitch: float = 0.0
    auto_breath: bool | None = None
    seed: int | None = None
    sample_rate: int = SAMPLE_RATE

    def resolved_voice(self) -> str:
        return voices.resolve(self.voice, settings.default_voice)

    def resolved_emotion(self) -> Emotion:
        base = get_emotion(self.emotion or settings.default_emotion)
        return base.scaled(self.intensity)


@dataclass
class AudioSegment:
    """One rendered unit, plus what it came from."""

    audio: np.ndarray
    kind: str                    # speech | cue | pause
    text: str = ""
    emotion: str = "neutral"
    generate_seconds: float = 0.0

    @property
    def duration(self) -> float:
        return len(self.audio) / SAMPLE_RATE


@dataclass
class Metrics:
    chunks: int = 0
    cues: int = 0
    breaths: int = 0
    audio_seconds: float = 0.0
    generate_seconds: float = 0.0
    first_audio_seconds: float = 0.0
    fields: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        return self.generate_seconds / self.audio_seconds if self.audio_seconds else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "chunks": self.chunks,
            "cues": self.cues,
            "breaths": self.breaths,
            "audio_seconds": round(self.audio_seconds, 3),
            "generate_seconds": round(self.generate_seconds, 3),
            "first_audio_seconds": round(self.first_audio_seconds, 3),
            "realtime_factor": round(self.rtf, 4),
        }


class Pipeline:
    """Stateless per-request, with process-wide caches for cues and phonemes."""

    def __init__(self) -> None:
        self._g2p = shared_g2p()
        self._cue_cache: dict[str, np.ndarray] = {}
        self._phoneme_cache: dict[str, str] = {}
        self._lock = threading.Lock()

    # -- helpers -----------------------------------------------------------

    def phonemize(self, text: str) -> str:
        key = text.strip()
        if not key:
            return ""
        cached = self._phoneme_cache.get(key)
        if cached is not None:
            return cached
        result = self._g2p(key)
        if len(self._phoneme_cache) < 4096:
            self._phoneme_cache[key] = result
        return result

    def _count_tokens(self, text: str) -> int:
        engine.load()
        return len(engine.tokenize(self.phonemize(text)))

    # -- rendering ---------------------------------------------------------

    def _render_speech(self, text: str, voice: str, emotion: Emotion,
                       opts: SynthesisOptions, emphasis: float = 1.0) -> np.ndarray:
        phonemes = self.phonemize(text)
        if not phonemes:
            return np.zeros(0, dtype=np.float32)

        style = engine.base_style(phonemes, voice)
        style = apply_style(style, emotion, engine.voice_mean_prosody(voice))

        # Pitch is applied by resampling, which also scales duration. Rather
        # than undo that with a time-stretch, we pre-compensate the model's own
        # speed input: generate `ratio` times longer, then resample back. The
        # model predicts genuine durations for the new speed, so this costs one
        # polyphase filter instead of a WSOLA pass and sounds better.
        ratio = dsp.semitone_ratio(emotion.pitch + opts.pitch)
        speed = float(np.clip(emotion.speed * opts.speed / ratio, 0.5, 2.0))

        audio = engine.synthesize(phonemes, voice, speed=speed, style=style)
        if audio.size == 0:
            return audio
        audio = dsp.resample_pitch(audio, ratio)

        audio = dsp.trim_silence(audio, threshold_db=-46.0, pad_ms=18.0)
        return self._apply_dsp(audio, emotion, opts, emphasis)

    def _apply_dsp(self, audio: np.ndarray, emotion: Emotion,
                   opts: SynthesisOptions, emphasis: float = 1.0) -> np.ndarray:
        if emotion.brightness:
            audio = dsp.spectral_tilt(audio, emotion.brightness)
        if emotion.breathiness:
            audio = dsp.add_breathiness(audio, emotion.breathiness)
        if emotion.tremor:
            audio = dsp.jitter(audio, emotion.tremor)

        gain = emotion.energy * (emphasis if emphasis != 1.0 else 1.0)
        if abs(gain - 1.0) > 1e-3:
            audio = audio * np.float32(gain)
        return dsp.soft_limit(audio, settings.peak_ceiling)

    def _render_cue(self, cue: Cue, voice: str, opts: SynthesisOptions,
                    speech_level: float) -> np.ndarray:
        spec = CUES.get(cue.name)
        if spec is None:
            return np.zeros(0, dtype=np.float32)
        intensity = float(np.clip(cue.intensity, 0.1, 2.0))

        if spec.kind == "breath":
            body = dsp.synth_breath(
                "inhale" if spec.name != "exhale" else "exhale",
                duration=spec.duration,
                intensity=spec.gain * intensity * cue.emotion.breath_intensity,
                seed=opts.seed,
            )
        else:
            body = self._voiced_cue(spec, voice)
            if body.size:
                body = body * np.float32(spec.gain * intensity)
                if spec.breathiness:
                    body = dsp.add_breathiness(body, spec.breathiness)
                # Sit the cue just under the surrounding speech so it reads as
                # part of the same performance rather than an edit.
                body = _match_level(body, speech_level * 0.9)

        if body.size == 0:
            return body
        body = dsp.fade(body, 12.0, 20.0)
        return np.concatenate([
            dsp.silence(spec.lead_pause * cue.emotion.pause_scale),
            body,
            dsp.silence(spec.tail_pause * cue.emotion.pause_scale),
        ])

    def _voiced_cue(self, spec: CueSpec, voice: str) -> np.ndarray:
        """Model-synthesised cue, cached per (voice, cue).

        The cue's fixed pitch offset is baked in here rather than applied per
        request, so it is paid once per process.
        """
        key = f"{voice}:{spec.name}"
        cached = self._cue_cache.get(key)
        if cached is not None:
            return cached
        with self._lock:
            if key in self._cue_cache:
                return self._cue_cache[key]
            ratio = dsp.semitone_ratio(spec.pitch)
            audio = engine.synthesize(
                spec.phonemes or "", voice,
                speed=float(np.clip(spec.speed / ratio, 0.5, 2.0)))
            audio = dsp.resample_pitch(audio, ratio)
            # These come out wrapped in ~0.4 s of silence, which would wreck
            # the timing of an inserted cue.
            audio = dsp.trim_silence(audio, threshold_db=-40.0, pad_ms=10.0)
            self._cue_cache[key] = audio
            return audio

    def _breath_before(self, chunk_text: str, emotion: Emotion,
                       opts: SynthesisOptions, speech_level: float,
                       rng: np.random.Generator) -> np.ndarray | None:
        """Decide whether a breath belongs here, and render it if so.

        People breathe where syntax lets them and where they need to. Longer
        upcoming phrases raise the odds; higher-arousal emotions raise them
        further.
        """
        words = len(chunk_text.split())
        if words < 6:
            return None
        probability = min(0.85, (words - 5) / 26.0) * emotion.breath_rate
        if rng.random() > probability:
            return None
        duration = float(np.clip(0.22 + words / 90.0, 0.2, 0.44))
        breath = dsp.synth_breath(
            "inhale",
            duration=duration,
            intensity=emotion.breath_intensity * (0.75 + 0.3 * rng.random()),
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        return _match_level(breath, speech_level * 0.13)

    # -- public API --------------------------------------------------------

    def stream(self, text: str, opts: SynthesisOptions | None = None,
               *, low_latency: bool = True) -> Iterator[AudioSegment]:
        """Yield segments as they are rendered."""
        opts = opts or SynthesisOptions()
        engine.load()

        voice = opts.resolved_voice()
        base_emotion = opts.resolved_emotion()
        script = parse(text, base_emotion, 1.0)
        if script.is_empty():
            return

        seed = opts.seed if opts.seed is not None else _stable_seed(text, voice)
        rng = np.random.default_rng(seed)
        auto_breath = settings.auto_breath if opts.auto_breath is None else opts.auto_breath

        # Request-local; the Pipeline itself is shared between concurrent calls
        # and must stay stateless apart from its caches.
        speech_level = 0.075   # refined from real output after the first chunk
        first_speech = True

        for event in script.events:
            if isinstance(event, Pause):
                yield AudioSegment(dsp.silence(event.seconds), "pause")
                continue

            if isinstance(event, Cue):
                started = time.perf_counter()
                audio = self._render_cue(event, voice, opts, speech_level)
                if audio.size:
                    yield AudioSegment(audio, "cue", event.name, event.emotion.name,
                                       time.perf_counter() - started)
                continue

            if not event.text.strip():
                continue

            emotion = event.emotion
            # Plan one sentence at a time. Planning needs phoneme counts, so
            # planning the whole turn up front would mean phonemising all of it
            # before a single sample reached the caller.
            for sentence in split_sentences(event.text):
                chunks = plan_chunks(
                    sentence,
                    self._count_tokens,
                    first_chunk_words=_FIRST_CHUNK_WORDS
                    if (low_latency and first_speech) else 0,
                )
                for chunk in chunks:
                    started = time.perf_counter()
                    if auto_breath and not first_speech:
                        breath = self._breath_before(
                            chunk.text, emotion, opts, speech_level, rng)
                        if breath is not None and breath.size:
                            yield AudioSegment(breath, "cue", "breath", emotion.name,
                                               time.perf_counter() - started)
                            started = time.perf_counter()

                    audio = self._render_speech(
                        chunk.text, voice, emotion, opts, event.emphasis)
                    if audio.size == 0:
                        continue
                    level = max(dsp.rms(audio), 1e-4)
                    if first_speech:
                        speech_level = level
                        first_speech = False
                    else:
                        speech_level = 0.7 * speech_level + 0.3 * level

                    audio = np.concatenate([audio, self._tail_pause(chunk, emotion)])
                    yield AudioSegment(audio, "speech", chunk.text, emotion.name,
                                       time.perf_counter() - started)

    @staticmethod
    def _tail_pause(chunk: Chunk, emotion: Emotion) -> np.ndarray:
        """Silence to append after a chunk, decided by its own punctuation.

        Position alone is not enough. A chunk can be the last of its span
        without ending a sentence - text interrupted by a cue ("Well [laugh]
        that happened") or split mid-phrase to get the first audio out sooner.
        Those joins must be seamless; giving them a sentence-length gap puts
        dead air in the middle of a breath group.
        """
        text = chunk.text.rstrip()
        if _ENDS_STRONG.search(text):
            base = _PAUSE_PARAGRAPH if chunk.ends_paragraph else _PAUSE_SENTENCE
        elif text.endswith((",", ";", ":", "—", "–")):
            base = _PAUSE_CLAUSE
        else:
            base = 0.0
        return dsp.silence(base * emotion.pause_scale)

    def synthesize(self, text: str, opts: SynthesisOptions | None = None,
                   ) -> tuple[np.ndarray, Metrics]:
        """Render everything and return one waveform."""
        started = time.perf_counter()
        metrics = Metrics()
        segments: list[np.ndarray] = []

        for segment in self.stream(text, opts, low_latency=False):
            if not segments:
                metrics.first_audio_seconds = time.perf_counter() - started
            segments.append(segment.audio)
            metrics.generate_seconds += segment.generate_seconds
            if segment.kind == "speech":
                metrics.chunks += 1
            elif segment.kind == "cue":
                metrics.cues += 1
                if segment.text in {"breath", "inhale", "exhale", "sharp_breath"}:
                    metrics.breaths += 1

        if not segments:
            return np.zeros(0, dtype=np.float32), metrics

        audio = dsp.crossfade_concat(segments, overlap_ms=6.0)
        audio = dsp.normalize_peak(audio, settings.peak_ceiling)
        metrics.audio_seconds = len(audio) / SAMPLE_RATE
        metrics.generate_seconds = time.perf_counter() - started
        return audio, metrics

    def warm(self, voice: str | None = None,
             cues: tuple[str, ...] = ("breath", "laugh", "sigh", "hmm")) -> dict[str, float]:
        """Pre-build the caches a first request would otherwise pay for.

        Cue synthesis is a full model pass each; doing it lazily means the
        first user to trigger a laugh waits for one. Warming the common few
        costs well under a second and is amortised over the instance's life.
        """
        voice = voice or settings.default_voice
        timings: dict[str, float] = {}
        started = time.perf_counter()
        engine.load()
        timings["engine"] = time.perf_counter() - started

        started = time.perf_counter()
        self._render_speech("Ready.", voice, get_emotion("neutral"), SynthesisOptions())
        timings["speech"] = time.perf_counter() - started

        started = time.perf_counter()
        for name in cues:
            spec = CUES.get(name)
            if spec is not None and spec.phonemes:
                self._voiced_cue(spec, voice)
        timings["cues"] = time.perf_counter() - started
        return timings


_pipeline: Pipeline | None = None
_pipeline_lock = threading.Lock()


def shared_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = Pipeline()
    return _pipeline


def _match_level(audio: np.ndarray, target_rms: float) -> np.ndarray:
    current = dsp.rms(audio)
    if current < 1e-6 or target_rms <= 0:
        return audio
    return (audio * np.float32(target_rms / current)).astype(np.float32)


def _stable_seed(text: str, voice: str) -> int:
    """Deterministic per-(text, voice) seed: identical requests sound identical."""
    digest = hashlib.blake2b(f"{voice}\x00{text}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2**31 - 1)
