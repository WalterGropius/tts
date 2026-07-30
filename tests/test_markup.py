"""Markup parsing - no model required."""

from __future__ import annotations

import pytest

from expressive_tts.markup import Cue, Pause, Span, parse, strip_markup


def kinds(text: str) -> list[str]:
    return [type(e).__name__ for e in parse(text).events]


def spans(text: str) -> list[Span]:
    return [e for e in parse(text).events if isinstance(e, Span) and e.text.strip()]


def cues(text: str) -> list[Cue]:
    return [e for e in parse(text).events if isinstance(e, Cue)]


def test_plain_text_is_a_single_span():
    events = parse("Hello there.").events
    assert len(events) == 1
    assert isinstance(events[0], Span)
    assert events[0].text == "Hello there."


def test_cue_is_extracted():
    parsed = cues("Well [laugh] that happened.")
    assert [c.name for c in parsed] == ["laugh"]


def test_cue_aliases_resolve():
    assert [c.name for c in cues("[laughs] [sighs] [breathe]")] == \
        ["laughs", "sighs", "breathe"]


def test_cue_intensity():
    assert cues("[laugh:0.4]")[0].intensity == pytest.approx(0.4)


@pytest.mark.parametrize("markup,seconds", [
    ("[pause:400ms]", 0.4),
    ("[pause:1.5s]", 1.5),
    ("[pause:250]", 0.25),
    ("[pause]", 0.35),
])
def test_pause_durations(markup, seconds):
    pause = [e for e in parse(markup).events if isinstance(e, Pause)][0]
    assert pause.seconds == pytest.approx(seconds)


def test_emotion_span_applies_to_enclosed_text_only():
    parsed = spans("calm words <excited>loud words</excited> calm again")
    assert parsed[0].emotion.name == "neutral"
    assert parsed[1].emotion.name == "excited"
    assert parsed[2].emotion.name == "neutral"


def test_paren_emotion_syntax():
    parsed = spans("(sad) this is heavy (/sad) back to normal")
    assert parsed[0].emotion.name == "sad"
    assert parsed[1].emotion.name == "neutral"


def test_nested_emotion_spans_restore_outer():
    parsed = spans("<sad>low <excited>high</excited> low again</sad>")
    assert [s.emotion.name for s in parsed] == ["sad", "excited", "sad"]


def test_emotion_intensity_scales_towards_neutral():
    full = spans("<excited>x</excited>")[0].emotion
    half = spans("<excited:0.5>x</excited>")[0].emotion
    assert 1.0 < half.prosody_gain < full.prosody_gain


def test_unknown_tags_survive_as_literal_text():
    """A caller writing [TODO] should hear it, not lose it silently."""
    text = parse("check [TODO] this <notanemotion>here</notanemotion>").plain_text
    assert "[TODO]" in text
    assert "<notanemotion>" in text


def test_emphasis_markers():
    parsed = spans("this is **important** and this is ~quiet~")
    weights = {s.text.strip(): s.emphasis for s in parsed}
    assert weights["important"] > 1.0
    assert weights["quiet"] < 1.0


def test_unbalanced_close_tag_is_literal():
    assert "</excited>" in parse("stray </excited> tag").plain_text


def test_strip_markup():
    assert strip_markup("[breath] Hi <happy>there</happy> **friend**") == "Hi there friend"


def test_base_emotion_applies_outside_spans():
    from expressive_tts.emotions import get_emotion
    parsed = parse("outside <sad>inside</sad>", get_emotion("happy"))
    got = [s.emotion.name for s in parsed.events if isinstance(s, Span) and s.text.strip()]
    assert got == ["happy", "sad"]


def test_empty_script_detected():
    assert parse("").is_empty()
    assert parse("   ").is_empty()
    assert not parse("[laugh]").is_empty()
