"""Emotion presets and style-vector modulation."""

from __future__ import annotations

import numpy as np
import pytest

from expressive_tts.emotions import (
    EMOTIONS,
    NEUTRAL,
    apply_style,
    get_emotion,
    is_emotion,
)


def test_all_presets_resolve_by_name():
    for name in EMOTIONS:
        assert get_emotion(name).name == name


def test_unknown_emotion_falls_back_to_neutral():
    assert get_emotion("banana") is NEUTRAL
    assert get_emotion(None) is NEUTRAL
    assert get_emotion("") is NEUTRAL


@pytest.mark.parametrize("alias,target", [
    ("cheerful", "happy"), ("friendly", "warm"), ("anxious", "nervous"),
    ("sleepy", "tired"), ("Compassionate", "empathetic"), ("mad", "angry"),
])
def test_aliases(alias, target):
    assert get_emotion(alias).name == target


def test_is_emotion():
    assert is_emotion("happy") and is_emotion("cheerful")
    assert not is_emotion("laugh")


def test_arousal_ordering_is_coherent():
    """High-arousal emotions should be faster and more animated than low ones."""
    excited, tired = get_emotion("excited"), get_emotion("tired")
    assert excited.speed > tired.speed
    assert excited.prosody_gain > tired.prosody_gain
    assert excited.brightness > tired.brightness


def test_whisper_is_quiet_and_breathy():
    whisper = get_emotion("whisper")
    assert whisper.energy < 0.7
    assert whisper.breathiness > 0.8


def test_sad_slows_and_lengthens_pauses():
    sad = get_emotion("sad")
    assert sad.speed < 1.0
    assert sad.pause_scale > 1.0
    assert sad.pitch < 0.0


def test_scaled_zero_is_neutral():
    scaled = get_emotion("excited").scaled(0.0)
    assert scaled.prosody_gain == pytest.approx(NEUTRAL.prosody_gain)
    assert scaled.speed == pytest.approx(NEUTRAL.speed)


def test_scaled_one_is_identity():
    assert get_emotion("excited").scaled(1.0) is get_emotion("excited")


def test_scaled_interpolates_monotonically():
    full = get_emotion("excited")
    half = full.scaled(0.5)
    assert NEUTRAL.speed < half.speed < full.speed


def test_scaled_clamps_bounded_fields():
    exaggerated = get_emotion("whisper").scaled(2.0)
    assert 0.0 <= exaggerated.breathiness <= 1.0
    assert -1.0 <= exaggerated.brightness <= 1.0


def test_blended_lands_between():
    a, b = get_emotion("sad"), get_emotion("excited")
    mid = a.blended(b, 0.5)
    assert a.speed < mid.speed < b.speed


def make_style(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    style = rng.standard_normal((1, 256)).astype(np.float32)
    mean_prosody = rng.standard_normal((1, 128)).astype(np.float32) * 0.3
    return style, mean_prosody


def test_apply_style_preserves_timbre_half():
    """Speaker identity lives in dims 0:128 and must survive any emotion."""
    style, mean = make_style()
    out = apply_style(style, get_emotion("excited"), mean)
    assert np.array_equal(out[:, :128], style[:, :128])


def test_apply_style_changes_prosody_half():
    style, mean = make_style()
    out = apply_style(style, get_emotion("excited"), mean)
    assert not np.allclose(out[:, 128:], style[:, 128:])


def test_apply_style_neutral_is_identity():
    style, mean = make_style()
    out = apply_style(style, NEUTRAL, mean)
    assert np.allclose(out, style, atol=1e-5)


def test_prosody_gain_scales_deviation_about_the_mean():
    style, mean = make_style()
    emotion = get_emotion("excited")
    out = apply_style(style, emotion, mean)
    expected = (mean + (style[:, 128:] - mean) * emotion.prosody_gain) * emotion.prosody_bias
    assert np.allclose(out[:, 128:], expected, atol=1e-5)


def test_apply_style_does_not_mutate_input():
    style, mean = make_style()
    original = style.copy()
    apply_style(style, get_emotion("angry"), mean)
    assert np.array_equal(style, original)


def test_apply_style_output_is_float32_and_shaped():
    style, mean = make_style()
    out = apply_style(style, get_emotion("sad"), mean)
    assert out.dtype == np.float32
    assert out.shape == (1, 256)
