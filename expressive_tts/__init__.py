"""Expressive CPU text-to-speech.

Kokoro-82M on onnxruntime, wrapped in an expressive layer that adds emotion,
breathing and non-verbal vocalisation - fast enough for live conversation on
serverless CPU.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .config import SAMPLE_RATE, settings
from .emotions import EMOTIONS, Emotion, get_emotion
from .engine import engine
from .markup import parse, strip_markup
from .nonverbals import CUES, cue_names
from .pipeline import AudioSegment, Metrics, Pipeline, SynthesisOptions, shared_pipeline
from .voices import VOICES, Voice

__all__ = [
    "SAMPLE_RATE",
    "settings",
    "EMOTIONS",
    "Emotion",
    "get_emotion",
    "engine",
    "parse",
    "strip_markup",
    "CUES",
    "cue_names",
    "AudioSegment",
    "Metrics",
    "Pipeline",
    "SynthesisOptions",
    "shared_pipeline",
    "VOICES",
    "Voice",
    "__version__",
]
