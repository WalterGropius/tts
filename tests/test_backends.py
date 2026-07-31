"""Backend selection, markup translation and remote-worker behaviour.

No GPU and no weights needed: the remote worker is stubbed, which is the point
of the abstraction - the contract is a stream of PCM16 bytes.
"""

from __future__ import annotations

import numpy as np
import pytest

from expressive_tts.backends import (
    BackendUnavailable,
    FallbackBackend,
    RemoteBackend,
    get_backend,
    reset_backend,
)
from expressive_tts.backends.translate import dropped_cues, to_csm, to_orpheus
from expressive_tts.emotions import get_emotion
from expressive_tts.pipeline import AudioSegment, Metrics, SynthesisOptions

# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def test_orpheus_uses_native_tags():
    out = to_orpheus("Well [laugh] that happened.")
    assert "<laugh>" in out
    assert "[laugh]" not in out


def test_orpheus_maps_near_synonyms():
    assert "<chuckle>" in to_orpheus("[giggle] right")
    assert "<sniffle>" in to_orpheus("[sniff] sorry")
    assert "<cough>" in to_orpheus("[clear_throat] anyway")


def test_orpheus_drops_cues_it_cannot_express():
    """A breath tag has no Orpheus equivalent and must not be read aloud."""
    out = to_orpheus("[breath] Hello there.")
    assert "breath" not in out.lower()
    assert "<" not in out
    assert "Hello there." in out


def test_orpheus_strips_emotion_spans():
    out = to_orpheus("<excited>This is great</excited>")
    assert "excited" not in out
    assert "This is great" in out


def test_csm_has_no_tags():
    out = to_csm("Well [laugh] that happened. [breath] Really.")
    assert "<" not in out
    assert "[" not in out
    assert "haha" in out


def test_csm_pause_becomes_punctuation():
    assert "..." in to_csm("Wait [pause:800ms] really?")


def test_csm_emotion_hint_applied():
    assert to_csm("I am so happy", get_emotion("excited")).endswith("!")
    assert to_csm("I am so tired", get_emotion("sad")).endswith("...")


def test_translation_never_leaks_literal_markup():
    messy = "[breath] Hi <happy>there</happy> [laugh] [pause:300ms] **friend** [tsk]"
    for out in (to_orpheus(messy), to_csm(messy)):
        assert "[" not in out and "]" not in out
        assert "**" not in out
        assert "happy" not in out


def test_dropped_cues_reported():
    assert "breath" in dropped_cues("[breath] hi [laugh]", "orpheus")
    assert "laugh" not in dropped_cues("[breath] hi [laugh]", "orpheus")


# ---------------------------------------------------------------------------
# Remote backend
# ---------------------------------------------------------------------------

def test_remote_requires_a_url(monkeypatch):
    monkeypatch.delenv("TTS_REMOTE_URL", raising=False)
    backend = RemoteBackend(url="")
    assert not backend.configured
    with pytest.raises(BackendUnavailable):
        list(backend.stream("hello"))


def test_remote_rejects_unknown_model():
    with pytest.raises(ValueError):
        RemoteBackend(url="http://x", model="whisper-the-cat")


def test_remote_payload_translates_markup():
    backend = RemoteBackend(url="http://worker", model="orpheus")
    payload = backend._payload("Hi [laugh] there", SynthesisOptions(emotion="warm"))
    assert "<laugh>" in payload["text"]
    assert payload["model"] == "orpheus"
    assert payload["sample_rate"] == 24000


def test_remote_health_reports_configuration():
    health = RemoteBackend(url="http://worker", model="csm").health()
    assert health["model"] == "csm"
    assert health["url_configured"] is True


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------

class _Stub:
    """Stands in for a backend; either yields audio or fails."""

    def __init__(self, name, fail=False, seconds=0.5, empty=False):
        self.name = name
        self.fail = fail
        self.seconds = seconds
        self.empty = empty
        self.calls = 0

    def stream(self, text, opts=None, *, low_latency=True):
        self.calls += 1
        if self.fail:
            raise BackendUnavailable(f"{self.name} is down")
        if self.empty:
            return
        n = int(24000 * self.seconds)
        yield AudioSegment(np.zeros(n, dtype=np.float32), "speech", text)

    def synthesize(self, text, opts=None):
        self.calls += 1
        if self.fail:
            raise BackendUnavailable(f"{self.name} is down")
        return np.zeros(int(24000 * self.seconds), dtype=np.float32), Metrics()

    def health(self):
        return {"backend": self.name}


def test_fallback_prefers_primary():
    primary, secondary = _Stub("remote"), _Stub("kokoro")
    segments = list(FallbackBackend(primary, secondary).stream("hi"))
    assert len(segments) == 1
    assert primary.calls == 1 and secondary.calls == 0


def test_fallback_switches_when_primary_fails():
    """A GPU worker that is cold or down must not silence the voice."""
    primary, secondary = _Stub("remote", fail=True), _Stub("kokoro")
    segments = list(FallbackBackend(primary, secondary).stream("hi"))
    assert len(segments) == 1
    assert secondary.calls == 1


def test_fallback_switches_when_primary_returns_nothing():
    primary, secondary = _Stub("remote", empty=True), _Stub("kokoro")
    assert len(list(FallbackBackend(primary, secondary).stream("hi"))) == 1
    assert secondary.calls == 1


def test_fallback_failure_detected_before_any_audio_is_emitted():
    """Switching mid-playback would be audible, so the first segment is eager."""
    primary, secondary = _Stub("remote", fail=True), _Stub("kokoro")
    gen = FallbackBackend(primary, secondary).stream("hi")
    first = next(gen)          # must already be the fallback's audio
    assert secondary.calls == 1
    assert first.audio.size > 0


def test_fallback_synthesize_switches():
    primary, secondary = _Stub("remote", fail=True), _Stub("kokoro")
    audio, _ = FallbackBackend(primary, secondary).synthesize("hi")
    assert audio.size > 0 and secondary.calls == 1


def test_fallback_health_reports_both():
    health = FallbackBackend(_Stub("remote"), _Stub("kokoro")).health()
    assert health["primary"]["backend"] == "remote"
    assert health["secondary"]["backend"] == "kokoro"


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def test_auto_uses_kokoro_without_a_remote_url(monkeypatch):
    monkeypatch.delenv("TTS_REMOTE_URL", raising=False)
    reset_backend()
    assert get_backend("auto").name == "kokoro"


def test_auto_uses_remote_when_configured(monkeypatch):
    monkeypatch.setenv("TTS_REMOTE_URL", "https://worker.modal.run")
    reset_backend()
    backend = get_backend("auto")
    assert backend.name == "auto"
    assert backend.primary.name == "remote"


def test_explicit_remote_without_url_raises(monkeypatch):
    monkeypatch.delenv("TTS_REMOTE_URL", raising=False)
    reset_backend()
    with pytest.raises(BackendUnavailable):
        get_backend("remote")


def test_fallback_can_be_disabled(monkeypatch):
    monkeypatch.setenv("TTS_REMOTE_URL", "https://worker.modal.run")
    monkeypatch.setenv("TTS_REMOTE_FALLBACK", "0")
    reset_backend()
    assert get_backend("remote").name == "remote"
    monkeypatch.delenv("TTS_REMOTE_FALLBACK")
    reset_backend()
