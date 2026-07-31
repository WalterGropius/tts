"""Signal processing - properties rather than exact sample values."""

from __future__ import annotations

import numpy as np
import pytest

from expressive_tts import dsp
from expressive_tts.config import SAMPLE_RATE


def tone(freq: float = 200.0, seconds: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def dominant_freq(x: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / sr)[int(np.argmax(spectrum))])


def test_trim_silence_removes_padding():
    padded = np.concatenate([dsp.silence(0.4), tone(seconds=0.5), dsp.silence(0.4)])
    trimmed = dsp.trim_silence(padded)
    assert trimmed.size < padded.size
    assert 0.4 * SAMPLE_RATE < trimmed.size < 0.65 * SAMPLE_RATE


def test_trim_silence_on_pure_silence():
    assert dsp.trim_silence(dsp.silence(0.3)).size == 0


def test_trim_silence_on_empty():
    assert dsp.trim_silence(np.zeros(0, dtype=np.float32)).size == 0


def test_fade_zeroes_the_edges():
    faded = dsp.fade(tone(), 10.0, 10.0)
    assert abs(float(faded[0])) < 1e-3
    assert abs(float(faded[-1])) < 1e-3


def test_crossfade_concat_length_and_continuity():
    a, b = tone(seconds=0.4), tone(seconds=0.4)
    joined = dsp.crossfade_concat([a, b], overlap_ms=8.0)
    assert a.size + b.size - int(0.008 * SAMPLE_RATE) - 1 <= joined.size <= a.size + b.size
    # No discontinuity spike at the seam.
    assert float(np.abs(np.diff(joined)).max()) < 0.2


def test_crossfade_concat_filters_empties():
    result = dsp.crossfade_concat([np.zeros(0, dtype=np.float32), tone(seconds=0.2)])
    assert result.size == int(0.2 * SAMPLE_RATE)


def test_crossfade_concat_all_empty():
    assert dsp.crossfade_concat([]).size == 0


@pytest.mark.parametrize("semitones", [-4.0, -2.0, 2.0, 4.0])
def test_pitch_shift_moves_pitch_and_keeps_duration(semitones):
    src = tone(220.0)
    shifted = dsp.pitch_shift(src, semitones)
    assert shifted.size == src.size
    expected = 220.0 * 2 ** (semitones / 12.0)
    assert dominant_freq(shifted) == pytest.approx(expected, rel=0.06)


def test_pitch_shift_noop_below_threshold():
    src = tone()
    assert dsp.pitch_shift(src, 0.0) is src


def test_resample_pitch_scales_pitch_and_length():
    src = tone(200.0)
    ratio = 2 ** (3 / 12.0)
    out = dsp.resample_pitch(src, ratio)
    assert out.size == pytest.approx(src.size / ratio, rel=0.02)
    assert dominant_freq(out) == pytest.approx(200.0 * ratio, rel=0.05)


def test_semitone_ratio():
    assert dsp.semitone_ratio(12.0) == pytest.approx(2.0)
    assert dsp.semitone_ratio(0.0) == pytest.approx(1.0)


def test_wsola_changes_duration_not_pitch():
    src = tone(200.0, seconds=1.0)
    slower = dsp.wsola(src, 0.5)
    assert slower.size == pytest.approx(src.size * 2, rel=0.05)
    assert dominant_freq(slower) == pytest.approx(200.0, rel=0.05)


def test_spectral_tilt_direction():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(SAMPLE_RATE).astype(np.float32) * 0.1

    def high_ratio(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
        return float(spec[freqs > 4000].sum() / max(spec[freqs < 1000].sum(), 1e-9))

    assert high_ratio(dsp.spectral_tilt(noise, 1.0)) > high_ratio(noise)
    assert high_ratio(dsp.spectral_tilt(noise, -1.0)) < high_ratio(noise)


def test_breathiness_adds_energy_without_destroying_signal():
    src = tone()
    breathy = dsp.add_breathiness(src, 0.6)
    assert breathy.size == src.size
    assert dsp.rms(breathy) > dsp.rms(src) * 0.8
    # The original tone is still the dominant component.
    assert dominant_freq(breathy) == pytest.approx(200.0, rel=0.05)


def test_breathiness_zero_is_noop():
    src = tone()
    assert dsp.add_breathiness(src, 0.0) is src


def test_synth_breath_is_unvoiced_and_bounded():
    """A breath must be noise, not a pitched vowel - that is the whole point."""
    breath = dsp.synth_breath("inhale", duration=0.35, seed=3)
    assert 0.3 * SAMPLE_RATE < breath.size <= 0.36 * SAMPLE_RATE
    assert float(np.abs(breath).max()) <= 0.2

    spectrum = np.abs(np.fft.rfft(breath))
    peak = float(spectrum.max())
    mean = float(spectrum.mean())
    # Voiced audio has a sharp harmonic stack (high peak-to-mean); noise does not.
    assert peak / mean < 25.0


def test_synth_breath_is_deterministic_with_a_seed():
    assert np.allclose(dsp.synth_breath(seed=7), dsp.synth_breath(seed=7))


def test_exhale_is_darker_than_inhale():
    def centroid(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
        return float((spec * freqs).sum() / max(spec.sum(), 1e-9))

    assert centroid(dsp.synth_breath("exhale", seed=1)) < \
        centroid(dsp.synth_breath("inhale", seed=1))


def test_soft_limit_bounds_output():
    loud = tone() * 4.0
    limited = dsp.soft_limit(loud, 0.95)
    assert float(np.abs(limited).max()) <= 1.0


def test_soft_limit_leaves_quiet_audio_untouched():
    quiet = tone() * 0.2
    assert np.allclose(dsp.soft_limit(quiet, 0.95), quiet)


def test_normalize_peak():
    assert float(np.abs(dsp.normalize_peak(tone() * 5.0, 0.9)).max()) == pytest.approx(0.9, rel=1e-3)


def test_to_pcm16_round_trip():
    src = tone(seconds=0.1)
    restored = np.frombuffer(dsp.to_pcm16(src), dtype="<i2").astype(np.float32) / 32767.0
    assert np.allclose(restored, src, atol=1e-3)
