"""Parser for the inline expressive markup language.

The text a caller sends is a script, not a string. It may carry non-verbal
cues, emotion spans and explicit pauses:

    "[breath] Okay... <excited>this actually worked!</excited> [laugh]"
    "I'm not sure. [sigh] (sad) Maybe we should stop. (/sad)"
    "Wait [pause:400ms] did you hear that? [gasp]"

Recognised forms
----------------
``[cue]``                 non-verbal: laugh, sigh, breath, gasp, hmm, ...
``[cue:0.7]``             non-verbal with intensity
``[pause:400ms]``         explicit silence (``ms`` or ``s``; bare number = ms)
``<emotion>...</emotion>`` emotion span
``<emotion:0.6>...``      emotion span with intensity
``(emotion) ... (/emotion)`` alternate span syntax, friendlier for LLM output
``**word**``              emphasis
``~word~``                de-emphasis

Unknown tags are passed through as literal text rather than dropped, so a
caller who writes "[TODO]" hears it instead of silently losing it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .emotions import NEUTRAL, Emotion, get_emotion, is_emotion
from .nonverbals import CUES

# Cue names that also read as ordinary English words are only treated as cues
# inside brackets, which the grammar already guarantees.
_TAG = re.compile(
    r"""
    \[\s*(?P<cue>[a-zA-Z_]+)\s*(?::\s*(?P<carg>[0-9.]+\s*(?:ms|s)?))?\s*\]
  | <\s*(?P<open>[a-zA-Z_]+)\s*(?::\s*(?P<oarg>[0-9.]+))?\s*>
  | <\s*/\s*(?P<close>[a-zA-Z_]+)\s*>
  | \(\s*(?P<popen>[a-zA-Z_]+)\s*(?::\s*(?P<parg>[0-9.]+))?\s*\)
  | \(\s*/\s*(?P<pclose>[a-zA-Z_]+)\s*\)
    """,
    re.VERBOSE,
)

_EMPHASIS = re.compile(r"\*\*(?P<strong>[^*]+)\*\*|~(?P<weak>[^~]+)~")


@dataclass
class Span:
    """A run of text sharing one delivery style."""

    text: str
    emotion: Emotion
    emphasis: float = 1.0


@dataclass
class Cue:
    """A non-verbal vocalisation."""

    name: str
    intensity: float = 1.0
    emotion: Emotion = NEUTRAL


@dataclass
class Pause:
    """Explicit silence."""

    seconds: float


Event = Span | Cue | Pause


@dataclass
class Script:
    events: list[Event] = field(default_factory=list)

    @property
    def plain_text(self) -> str:
        return "".join(e.text for e in self.events if isinstance(e, Span))

    def is_empty(self) -> bool:
        return not any(
            isinstance(e, (Cue, Pause)) or e.text.strip()
            for e in self.events
        )


def _parse_duration(raw: str | None, default: float) -> float:
    if not raw:
        return default
    raw = raw.strip().lower()
    try:
        if raw.endswith("ms"):
            return float(raw[:-2]) / 1000.0
        if raw.endswith("s"):
            return float(raw[:-1])
        return float(raw) / 1000.0  # bare numbers read as milliseconds
    except ValueError:
        return default


def _parse_float(raw: str | None, default: float) -> float:
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def parse(text: str, base_emotion: Emotion | None = None,
          base_intensity: float = 1.0) -> Script:
    """Turn marked-up text into an ordered list of events."""
    base = (base_emotion or NEUTRAL).scaled(base_intensity)
    stack: list[Emotion] = [base]
    script = Script()
    pos = 0

    def emit_text(chunk: str) -> None:
        if not chunk:
            return
        for piece, weight in _split_emphasis(chunk):
            if piece:
                script.events.append(Span(piece, stack[-1], weight))

    for m in _TAG.finditer(text):
        literal = text[pos:m.start()]
        pos = m.end()

        if (cue := m.group("cue")) is not None:
            key = cue.lower()
            arg = m.group("carg")
            if key in {"pause", "break", "wait"}:
                emit_text(literal)
                script.events.append(Pause(_parse_duration(arg, 0.35)))
                continue
            if key in CUES:
                emit_text(literal)
                script.events.append(
                    Cue(key, _parse_float(arg, 1.0), stack[-1]))
                continue
            # Not a cue we know - keep the original text verbatim.
            emit_text(literal + m.group(0))
            continue

        if (opener := m.group("open") or m.group("popen")) is not None:
            if is_emotion(opener):
                emit_text(literal)
                arg = m.group("oarg") or m.group("parg")
                stack.append(get_emotion(opener).scaled(_parse_float(arg, 1.0)))
                continue
            emit_text(literal + m.group(0))
            continue

        if (closer := m.group("close") or m.group("pclose")) is not None:
            if len(stack) > 1 and is_emotion(closer):
                emit_text(literal)
                stack.pop()
                continue
            emit_text(literal + m.group(0))
            continue

    emit_text(text[pos:])
    return script


def _split_emphasis(chunk: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    pos = 0
    for m in _EMPHASIS.finditer(chunk):
        if m.start() > pos:
            out.append((chunk[pos:m.start()], 1.0))
        if m.group("strong"):
            out.append((m.group("strong"), 1.35))
        else:
            out.append((m.group("weak"), 0.75))
        pos = m.end()
    if pos < len(chunk):
        out.append((chunk[pos:], 1.0))
    return out or [(chunk, 1.0)]


def strip_markup(text: str) -> str:
    """Plain text with every tag removed - handy for logging and captions."""
    return _EMPHASIS.sub(
        lambda m: m.group("strong") or m.group("weak"),
        _TAG.sub("", text),
    ).strip()
