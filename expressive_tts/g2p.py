"""Grapheme-to-phoneme conversion.

Two backends, tried in order:

1. ``misaki`` - Kokoro's own front-end. Best quality: a curated lexicon plus
   spaCy part-of-speech tagging, so heteronyms come out right ("I *read* the
   book" vs "I will *read* it") and numbers, currency and years expand
   properly ("$4.50" -> "four dollars and fifty cents").
2. ``espeak-ng`` - rule-based fallback via phonemizer. Always available,
   noticeably worse on English proper nouns and heteronyms.

The service degrades to (2) rather than failing if spaCy's model is missing,
which keeps a deploy alive when the build could not fetch it.
"""

from __future__ import annotations

import logging
import re
import threading

from .config import settings

log = logging.getLogger(__name__)

_ARROWS = re.compile(r"[↓↑→↗↘]")


def _quiet_phonemizer() -> None:
    """Silence phonemizer's per-call word-count warnings.

    It logs whenever espeak's token count differs from the input's, which is
    routine for contractions, acronyms and symbols - not actionable, and noisy
    enough to dominate the logs. Called after import, since importing
    phonemizer installs the logger.
    """
    logging.getLogger("phonemizer").setLevel(logging.ERROR)


class G2P:
    """Thread-safe phonemiser with a lazily initialised backend."""

    def __init__(self, backend: str | None = None, british: bool = False) -> None:
        self._requested = (backend or settings.g2p_backend or "auto").lower()
        self._british = british
        self._lock = threading.Lock()
        self._impl = None
        self._name = "uninitialised"

    @property
    def backend_name(self) -> str:
        self._ensure()
        return self._name

    def _ensure(self) -> None:
        if self._impl is not None:
            return
        with self._lock:
            if self._impl is not None:
                return
            if self._requested in {"auto", "misaki"}:
                try:
                    self._impl = _MisakiBackend(self._british)
                    self._name = "misaki"
                    return
                except Exception as exc:  # pragma: no cover - env dependent
                    if self._requested == "misaki":
                        raise
                    log.warning("misaki unavailable (%s); falling back to espeak", exc)
            self._impl = _EspeakBackend(self._british)
            self._name = "espeak"

    def __call__(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        self._ensure()
        phonemes = self._impl(text)
        # The vocab contains intonation arrows but the English checkpoint does
        # not respond to them; they only waste token budget.
        return _ARROWS.sub("", phonemes or "").strip()


class _MisakiBackend:
    def __init__(self, british: bool) -> None:
        from misaki import en, espeak

        try:
            fallback = espeak.EspeakFallback(british=british)
        except Exception as exc:  # pragma: no cover - env dependent
            log.warning("espeak fallback unavailable inside misaki: %s", exc)
            fallback = None
        self._g2p = en.G2P(trf=False, british=british, fallback=fallback)
        _quiet_phonemizer()

    def __call__(self, text: str) -> str:
        phonemes, _ = self._g2p(text)
        return phonemes


class _EspeakBackend:
    """Standalone espeak-ng path, mirroring misaki's symbol mapping."""

    def __init__(self, british: bool) -> None:
        import espeakng_loader
        import phonemizer
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self._british = british
        self._backend = phonemizer.backend.EspeakBackend(
            language=f"en-{'gb' if british else 'us'}",
            preserve_punctuation=True,
            with_stress=True,
            tie="^",
        )
        _quiet_phonemizer()

    # Espeak emits diphthongs as tied pairs; Kokoro encodes them as single
    # symbols. Longest-first so 'e^ɪ' wins over 'e'.
    _MAP = sorted(
        {
            "ʔˌn̩": "ʔn", "ʔn̩": "ʔn",
            "a^ɪ": "I", "a^ʊ": "W", "d^ʒ": "ʤ", "e^ɪ": "A", "e": "A",
            "t^ʃ": "ʧ", "ɔ^ɪ": "Y", "ə^l": "ᵊl",
            "ʲo": "jo", "ʲə": "jə", "ʲ": "", "ɚ": "əɹ", "r": "ɹ",
            "x": "k", "ç": "k", "ɐ": "ə", "ɬ": "l", "̃": "",
        }.items(),
        key=lambda kv: -len(kv[0]),
    )

    def __call__(self, text: str) -> str:
        out = self._backend.phonemize([text])
        if not out:
            return ""
        ps = out[0].strip()
        for old, new in self._MAP:
            ps = ps.replace(old, new)
        ps = re.sub(r"(\S)̩", r"ᵊ\1", ps).replace(chr(809), "")
        if self._british:
            ps = ps.replace("e^ə", "ɛː").replace("iə", "ɪə").replace("ə^ʊ", "Q")
        else:
            ps = (ps.replace("o^ʊ", "O").replace("ɜːɹ", "ɜɹ").replace("ɜː", "ɜɹ")
                    .replace("ɪə", "iə").replace("ː", ""))
        ps = ps.replace("o", "ɔ").replace("ɾ", "T").replace("ʔ", "t")
        return ps.replace("^", "")


_shared: G2P | None = None
_shared_lock = threading.Lock()


def shared_g2p() -> G2P:
    global _shared
    if _shared is None:
        with _shared_lock:
            if _shared is None:
                _shared = G2P()
    return _shared
