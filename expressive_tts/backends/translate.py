"""Translate the markup language into each model's native controls.

The point of keeping one markup language is that a caller writes a script once
and it works on whichever engine is configured. What differs is how each model
takes direction:

``kokoro``   no native controls at all. Cues are separately synthesised audio,
             emotion is a style-vector modulation. Handled in ``pipeline.py``.

``orpheus``  has a small closed vocabulary of inline paralinguistic tags:
             <laugh> <chuckle> <sigh> <cough> <sniffle> <groan> <yawn> <gasp>.
             Our cue names map onto it directly; cues with no equivalent are
             dropped rather than spoken as literal text.

``csm``      has no tag vocabulary. It is a *conversational* model: expressivity
             comes from context - the preceding turns and a reference clip - so
             emotion is carried by speaker/reference selection instead, and
             cues degrade to punctuation the model responds to.

Anything a model cannot express is removed, never passed through, because these
models will happily read "[laugh]" aloud as the word.
"""

from __future__ import annotations

import re

from ..emotions import Emotion
from ..markup import Cue, Pause, Span, parse

# Orpheus' documented tag set. Anything outside it is not understood.
ORPHEUS_TAGS = {
    "laugh": "<laugh>",
    "chuckle": "<chuckle>",
    "giggle": "<chuckle>",
    "snort": "<chuckle>",
    "sigh": "<sigh>",
    "groan": "<groan>",
    "yawn": "<yawn>",
    "gasp": "<gasp>",
    "sharp_breath": "<gasp>",
    "cough": "<cough>",
    "clear_throat": "<cough>",
    "sniff": "<sniffle>",
    "sob": "<sniffle>",
    # Breaths have no Orpheus tag. A sigh is the closest vocalisation, but
    # substituting one changes the meaning of the line, so they are dropped and
    # left to the model's own phrasing.
}

# Emotion is not directly controllable on either remote model. The nearest
# honest lever is a short stage direction the model has seen in training-like
# text, plus punctuation and pacing. Keep these terse - long prefixes get read.
_CSM_EMOTION_HINT = {
    "excited": "!", "happy": "!", "angry": "!",
    "sad": "...", "tired": "...", "tender": "...", "calm": "...",
    "whisper": "...", "empathetic": "...", "awe": "...",
}

_PAUSE_DOTS = {0.2: ",", 0.4: "...", 0.8: "...", 1.5: "..."}


def to_orpheus(text: str, base_emotion: Emotion | None = None) -> str:
    """Render markup as an Orpheus prompt with native tags."""
    script = parse(text, base_emotion)
    out: list[str] = []
    for event in script.events:
        if isinstance(event, Span):
            out.append(event.text)
        elif isinstance(event, Cue):
            tag = ORPHEUS_TAGS.get(event.name)
            if tag:
                out.append(f" {tag} ")
        elif isinstance(event, Pause):
            out.append(_pause_to_punctuation(event.seconds))
    return _tidy(" ".join(out))


def to_csm(text: str, base_emotion: Emotion | None = None) -> str:
    """Render markup as plain text for CSM.

    CSM has no tag vocabulary, so cues become punctuation that shapes delivery.
    Emotion is applied by the caller via reference-audio selection, not here.
    """
    script = parse(text, base_emotion)
    out: list[str] = []
    for event in script.events:
        if isinstance(event, Span):
            out.append(event.text)
        elif isinstance(event, Cue):
            # A laugh written as "haha" is spoken; written as "[laugh]" it is
            # read out as the literal word. Only the few that work as text.
            spoken = {"laugh": "haha", "chuckle": "heh", "hmm": "hmm",
                      "uh": "uh", "um": "um", "mhm": "mhm"}.get(event.name)
            if spoken:
                out.append(f" {spoken} ")
        elif isinstance(event, Pause):
            out.append(_pause_to_punctuation(event.seconds))
    body = _tidy(" ".join(out))
    if base_emotion is not None:
        hint = _CSM_EMOTION_HINT.get(base_emotion.name)
        if hint and not body.endswith(("...", "!", "?")):
            body = body.rstrip(".") + hint
    return body


def _pause_to_punctuation(seconds: float) -> str:
    if seconds < 0.25:
        return ","
    return " ... "


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text.strip()


def dropped_cues(text: str, target: str) -> list[str]:
    """Cue names this target cannot express - useful for warning the caller."""
    script = parse(text)
    names = [e.name for e in script.events if isinstance(e, Cue)]
    if target == "orpheus":
        return sorted({n for n in names if n not in ORPHEUS_TAGS})
    if target == "csm":
        keep = {"laugh", "chuckle", "hmm", "uh", "um", "mhm"}
        return sorted({n for n in names if n not in keep})
    return []
