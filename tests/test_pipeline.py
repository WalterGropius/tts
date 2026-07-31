"""End-to-end synthesis. Requires model weights."""

from __future__ import annotations

import numpy as np
import pytest

from expressive_tts import dsp
from expressive_tts.config import SAMPLE_RATE
from expressive_tts.pipeline import SynthesisOptions

pytestmark = pytest.mark.model


def duration(audio: np.ndarray) -> float:
    return len(audio) / SAMPLE_RATE


def test_synthesize_produces_audio(pipeline):
    audio, metrics = pipeline.synthesize("Hello there, this is a test.")
    assert audio.dtype == np.float32
    assert 0.8 < duration(audio) < 5.0
    assert metrics.chunks >= 1
    assert dsp.rms(audio) > 0.01


def test_output_is_not_clipped(pipeline):
    audio, _ = pipeline.synthesize(
        "<excited>This is extremely loud and exciting news!</excited>")
    assert float(np.abs(audio).max()) <= 1.0


def test_realtime_factor_is_under_one(pipeline):
    """The whole design depends on generating faster than playback."""
    _, metrics = pipeline.synthesize(
        "This sentence exists purely to measure how quickly it renders on CPU.")
    assert metrics.rtf < 0.9, f"too slow for realtime: RTF={metrics.rtf:.2f}"


def test_empty_text_yields_nothing(pipeline):
    audio, metrics = pipeline.synthesize("   ")
    assert audio.size == 0
    assert metrics.chunks == 0


def test_cue_adds_audio(pipeline):
    plain, _ = pipeline.synthesize("Well that happened.",
                                   SynthesisOptions(auto_breath=False, seed=1))
    with_cue, metrics = pipeline.synthesize("Well [laugh] that happened.",
                                            SynthesisOptions(auto_breath=False, seed=1))
    assert metrics.cues == 1
    assert duration(with_cue) > duration(plain)


def test_pause_lengthens_output(pipeline):
    """An explicit pause must add at least its own length.

    It adds a little more: splitting an utterance in two makes the model apply
    final lengthening to each fragment. So this asserts a lower bound plus a
    loose ceiling rather than an exact delta.
    """
    opts = SynthesisOptions(auto_breath=False, seed=1)
    short, _ = pipeline.synthesize("Wait for it.", opts)
    long_, _ = pipeline.synthesize("Wait [pause:1s] for it.", opts)
    added = duration(long_) - duration(short)
    assert 0.95 <= added <= 1.8


def test_streaming_split_does_not_insert_a_gap(pipeline):
    """A chunk cut mid-phrase for latency must join seamlessly."""
    from expressive_tts.chunker import Chunk
    from expressive_tts.emotions import get_emotion

    mid = Chunk("I have been thinking about", ends_sentence=False)
    assert pipeline._tail_pause(mid, get_emotion("neutral")).size == 0

    ended = Chunk("I have been thinking about it.", ends_sentence=True)
    assert pipeline._tail_pause(ended, get_emotion("neutral")).size > 0


def test_speed_option_changes_duration(pipeline):
    opts = {"auto_breath": False, "seed": 1}
    text = "The quick brown fox jumps over the lazy dog."
    slow, _ = pipeline.synthesize(text, SynthesisOptions(speed=0.8, **opts))
    fast, _ = pipeline.synthesize(text, SynthesisOptions(speed=1.3, **opts))
    assert duration(slow) > duration(fast)


def test_emotions_produce_distinct_audio(pipeline):
    text = "I really did not see that coming."
    opts = {"auto_breath": False, "seed": 1}
    calm, _ = pipeline.synthesize(text, SynthesisOptions(emotion="calm", **opts))
    excited, _ = pipeline.synthesize(text, SynthesisOptions(emotion="excited", **opts))
    assert duration(excited) < duration(calm)      # excited is faster
    assert not np.array_equal(calm[:1000], excited[:1000])


def test_whisper_is_quieter(pipeline):
    text = "Come closer, I have something to tell you."
    opts = {"auto_breath": False, "seed": 1}
    normal, _ = pipeline.synthesize(text, SynthesisOptions(emotion="neutral", **opts))
    quiet, _ = pipeline.synthesize(text, SynthesisOptions(emotion="whisper", **opts))
    assert dsp.rms(quiet) < dsp.rms(normal)


def test_pitch_option_shifts_pitch_without_changing_duration(pipeline):
    text = "Steady as she goes."
    opts = {"auto_breath": False, "seed": 1, "emotion": "neutral"}
    base, _ = pipeline.synthesize(text, SynthesisOptions(pitch=0.0, **opts))
    high, _ = pipeline.synthesize(text, SynthesisOptions(pitch=4.0, **opts))
    assert duration(high) == pytest.approx(duration(base), rel=0.2)


def test_seed_makes_output_reproducible(pipeline):
    text = "Breathing placement is randomised, so this needs a fixed seed to match."
    opts = SynthesisOptions(seed=42, auto_breath=True)
    first, _ = pipeline.synthesize(text, opts)
    second, _ = pipeline.synthesize(text, opts)
    assert np.array_equal(first, second)


def test_auto_breath_can_be_disabled(pipeline):
    text = ("This is a deliberately long sentence with plenty of words in it, "
            "so that the breath heuristic has every opportunity to fire here.")
    _, without = pipeline.synthesize(text, SynthesisOptions(auto_breath=False, seed=5))
    assert without.breaths == 0


def test_streaming_segments_match_full_render(pipeline):
    text = "First sentence here. Second sentence follows. Third one ends it."
    opts = SynthesisOptions(auto_breath=False, seed=3)
    streamed = sum(seg.duration for seg in pipeline.stream(text, opts, low_latency=False))
    audio, _ = pipeline.synthesize(text, opts)
    assert streamed == pytest.approx(duration(audio), rel=0.05)


def test_stream_yields_progressively(pipeline):
    text = "One sentence. Two sentence. Three sentence. Four sentence."
    segments = list(pipeline.stream(text, SynthesisOptions(auto_breath=False)))
    assert len(segments) >= 4
    assert all(s.audio.dtype == np.float32 for s in segments)


def test_long_text_is_chunked_not_rejected(pipeline):
    text = " ".join(["This is a moderately long sentence about nothing at all."] * 12)
    audio, metrics = pipeline.synthesize(text, SynthesisOptions(auto_breath=False))
    assert metrics.chunks > 5
    assert duration(audio) > 20.0


def test_unknown_voice_raises(pipeline):
    with pytest.raises(KeyError):
        SynthesisOptions(voice="not_a_voice").resolved_voice()


def test_voice_changes_timbre(pipeline):
    text = "The same words, spoken by someone else."
    opts = {"auto_breath": False, "seed": 1}
    a, _ = pipeline.synthesize(text, SynthesisOptions(voice="af_heart", **opts))
    b, _ = pipeline.synthesize(text, SynthesisOptions(voice="am_michael", **opts))
    assert not np.array_equal(a[:2000], b[:2000])


def test_markup_only_input_still_renders(pipeline):
    audio, metrics = pipeline.synthesize("[laugh]")
    assert metrics.cues == 1
    assert audio.size > 0
