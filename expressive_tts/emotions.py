"""Emotion presets and style-vector modulation.

Kokoro is a StyleTTS2 derivative: the 256-dim voice vector splits into two
functionally distinct halves, which we verified empirically by swapping each
half between voices and measuring output duration --

    style[:128]   -> decoder      (timbre / speaker identity)   duration unchanged
    style[128:]   -> predictor    (duration, F0, energy)        duration shifts

So we can restyle *how* a line is delivered while leaving *who* is speaking
untouched: freeze the first half, modulate the second. Scaling the prosodic
half's deviation from the voice's own mean raises pitch variance and quickens
delivery without moving median pitch - a clean arousal axis.

Everything the model cannot express natively (absolute pitch, breathiness,
brightness, tremor, pause length, breathing) is applied afterwards in dsp.py.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Emotion:
    """A delivery style.

    Attributes map onto three stages: the style vector fed to the model, the
    model's own ``speed`` input, and the post-hoc DSP chain.
    """

    name: str
    description: str

    # --- style vector (prosodic half only) ---
    prosody_gain: float = 1.0     # deviation scale about the voice mean; >1 = animated
    prosody_bias: float = 1.0     # raw magnitude scale; shifts median pitch/energy

    # --- model input ---
    speed: float = 1.0

    # --- DSP ---
    pitch: float = 0.0            # semitones
    energy: float = 1.0           # linear gain
    breathiness: float = 0.0      # 0-1
    brightness: float = 0.0       # -1 dark .. +1 bright
    tremor: float = 0.0           # 0-1

    # --- timing / breathing ---
    pause_scale: float = 1.0      # multiplies clause and sentence gaps
    breath_rate: float = 1.0      # multiplies auto-breath probability
    breath_intensity: float = 1.0

    def blended(self, other: Emotion, weight: float) -> Emotion:
        """Linear interpolation towards ``other`` (used for intensity ramps)."""
        w = float(np.clip(weight, 0.0, 1.0))

        def mix(a: float, b: float) -> float:
            return a * (1.0 - w) + b * w

        return replace(
            self,
            name=f"{self.name}~{other.name}",
            prosody_gain=mix(self.prosody_gain, other.prosody_gain),
            prosody_bias=mix(self.prosody_bias, other.prosody_bias),
            speed=mix(self.speed, other.speed),
            pitch=mix(self.pitch, other.pitch),
            energy=mix(self.energy, other.energy),
            breathiness=mix(self.breathiness, other.breathiness),
            brightness=mix(self.brightness, other.brightness),
            tremor=mix(self.tremor, other.tremor),
            pause_scale=mix(self.pause_scale, other.pause_scale),
            breath_rate=mix(self.breath_rate, other.breath_rate),
            breath_intensity=mix(self.breath_intensity, other.breath_intensity),
        )

    def scaled(self, intensity: float) -> Emotion:
        """Interpolate between neutral and this emotion.

        ``intensity`` may exceed 1.0 to exaggerate, which extrapolates rather
        than interpolates; values are clamped downstream where it matters.
        """
        i = float(np.clip(intensity, 0.0, 2.0))
        if abs(i - 1.0) < 1e-6:
            return self
        base = NEUTRAL

        def ex(a: float, b: float) -> float:
            return a + (b - a) * i

        return replace(
            self,
            prosody_gain=ex(base.prosody_gain, self.prosody_gain),
            prosody_bias=ex(base.prosody_bias, self.prosody_bias),
            speed=ex(base.speed, self.speed),
            pitch=ex(base.pitch, self.pitch),
            energy=ex(base.energy, self.energy),
            breathiness=float(np.clip(ex(base.breathiness, self.breathiness), 0.0, 1.0)),
            brightness=float(np.clip(ex(base.brightness, self.brightness), -1.0, 1.0)),
            tremor=float(np.clip(ex(base.tremor, self.tremor), 0.0, 1.0)),
            pause_scale=max(0.1, ex(base.pause_scale, self.pause_scale)),
            breath_rate=max(0.0, ex(base.breath_rate, self.breath_rate)),
            breath_intensity=max(0.0, ex(base.breath_intensity, self.breath_intensity)),
        )


NEUTRAL = Emotion("neutral", "Balanced conversational delivery.")

_PRESETS: tuple[Emotion, ...] = (
    NEUTRAL,
    Emotion("warm", "Friendly and relaxed - a good default for assistants.",
            prosody_gain=1.08, speed=0.97, pitch=-0.2, breathiness=0.14,
            brightness=-0.06, pause_scale=1.12, breath_rate=1.1),
    Emotion("happy", "Bright, smiling, upbeat.",
            prosody_gain=1.35, prosody_bias=1.06, speed=1.05, pitch=0.9,
            energy=1.08, brightness=0.3, pause_scale=0.9),
    Emotion("excited", "High arousal, fast and animated.",
            prosody_gain=1.7, prosody_bias=1.12, speed=1.14, pitch=1.7,
            energy=1.18, brightness=0.45, pause_scale=0.72, breath_rate=1.5,
            breath_intensity=1.3),
    Emotion("sad", "Low, slow, heavy.",
            prosody_gain=0.7, prosody_bias=0.9, speed=0.88, pitch=-1.3,
            energy=0.86, breathiness=0.3, brightness=-0.4, pause_scale=1.5,
            breath_rate=1.3, breath_intensity=1.2),
    Emotion("tender", "Soft, close, affectionate.",
            prosody_gain=0.85, speed=0.9, pitch=-0.4, energy=0.82,
            breathiness=0.45, brightness=-0.2, tremor=0.15, pause_scale=1.35,
            breath_rate=1.4),
    Emotion("calm", "Measured and steady - good for guidance or bad news.",
            prosody_gain=0.82, speed=0.93, pitch=-0.5, energy=0.94,
            breathiness=0.18, brightness=-0.15, pause_scale=1.3),
    Emotion("serious", "Firm and deliberate.",
            prosody_gain=0.9, prosody_bias=0.95, speed=0.94, pitch=-0.9,
            energy=1.02, brightness=-0.1, pause_scale=1.15),
    Emotion("angry", "Tense, forceful, clipped.",
            prosody_gain=1.55, prosody_bias=1.1, speed=1.08, pitch=0.5,
            energy=1.22, brightness=0.35, pause_scale=0.7, tremor=0.1),
    Emotion("whisper", "Confidential, barely voiced.",
            prosody_gain=0.75, speed=0.95, pitch=-0.3, energy=0.5,
            breathiness=0.92, brightness=0.1, pause_scale=1.25,
            breath_rate=1.8, breath_intensity=1.5),
    Emotion("playful", "Teasing, light, sing-song.",
            prosody_gain=1.45, speed=1.06, pitch=1.1, energy=1.05,
            brightness=0.25, pause_scale=0.85),
    Emotion("curious", "Open, questioning, leaning in.",
            prosody_gain=1.25, speed=1.0, pitch=0.5, brightness=0.12,
            pause_scale=1.05),
    Emotion("empathetic", "Gentle and attentive - for difficult moments.",
            prosody_gain=0.88, speed=0.9, pitch=-0.6, energy=0.88,
            breathiness=0.38, brightness=-0.25, pause_scale=1.45,
            breath_rate=1.5, breath_intensity=1.15),
    Emotion("confident", "Grounded and assured.",
            prosody_gain=1.15, prosody_bias=1.03, speed=1.0, pitch=-0.3,
            energy=1.1, brightness=0.05, pause_scale=0.95),
    Emotion("nervous", "Hesitant, unsteady, quick breaths.",
            prosody_gain=1.3, speed=1.04, pitch=0.6, energy=0.92,
            breathiness=0.35, brightness=0.1, tremor=0.55, pause_scale=0.9,
            breath_rate=2.0, breath_intensity=1.2),
    Emotion("tired", "Flat, dragging, low energy.",
            prosody_gain=0.65, prosody_bias=0.92, speed=0.85, pitch=-1.1,
            energy=0.8, breathiness=0.42, brightness=-0.45, pause_scale=1.6,
            breath_rate=1.6, breath_intensity=1.35),
    Emotion("awe", "Hushed wonder.",
            prosody_gain=1.1, speed=0.87, pitch=0.2, energy=0.85,
            breathiness=0.5, brightness=0.05, pause_scale=1.5,
            breath_rate=1.4, breath_intensity=1.2),
    Emotion("narrator", "Even, articulate storytelling.",
            prosody_gain=1.05, speed=0.96, energy=1.0, brightness=-0.02,
            pause_scale=1.2, breath_rate=0.9),
)

EMOTIONS: dict[str, Emotion] = {e.name: e for e in _PRESETS}

_ALIASES = {
    "default": "neutral", "friendly": "warm", "cheerful": "happy",
    "joy": "happy", "enthusiastic": "excited", "energetic": "excited",
    "sorrow": "sad", "melancholy": "sad", "soft": "tender", "gentle": "tender",
    "relaxed": "calm", "stern": "serious", "furious": "angry", "mad": "angry",
    "quiet": "whisper", "secret": "whisper", "fun": "playful",
    "inquisitive": "curious", "caring": "empathetic", "compassionate": "empathetic",
    "assertive": "confident", "anxious": "nervous", "worried": "nervous",
    "sleepy": "tired", "exhausted": "tired", "wonder": "awe", "story": "narrator",
}


def _canonical(name: str) -> str:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    return _ALIASES.get(key, key)


def is_emotion(name: str) -> bool:
    """True if ``name`` is a known preset or alias."""
    return _canonical(name) in EMOTIONS


def emotion_names() -> list[str]:
    return list(EMOTIONS)


def emotion_aliases() -> dict[str, str]:
    return dict(_ALIASES)


def get_emotion(name: str | None) -> Emotion:
    if not name:
        return NEUTRAL
    return EMOTIONS.get(_canonical(name), NEUTRAL)


def apply_style(style: np.ndarray, emotion: Emotion, voice_mean_prosody: np.ndarray) -> np.ndarray:
    """Return a modulated copy of a (1, 256) style vector.

    Only the prosodic half is touched, so speaker identity survives intact.
    ``voice_mean_prosody`` is that voice's average prosody across all length
    buckets - the anchor we scale deviations around.
    """
    out = np.array(style, dtype=np.float32, copy=True)
    pros = out[:, 128:]
    gain = float(np.clip(emotion.prosody_gain, 0.2, 2.5))
    bias = float(np.clip(emotion.prosody_bias, 0.5, 1.6))
    out[:, 128:] = (voice_mean_prosody + (pros - voice_mean_prosody) * gain) * bias
    return out
