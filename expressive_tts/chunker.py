"""Splitting text into synthesis units.

Two competing pressures:

* The voice pack has 510 length buckets, so an utterance cannot exceed 510
  phoneme tokens. This is a hard constraint.
* For live conversation, time-to-first-audio is dominated by the length of the
  *first* unit. Shorter first chunk = faster response.

So we split aggressively at the start of a turn and relax afterwards, which
front-loads the latency win without chopping long passages into choppy
fragments. Splits prefer sentence ends, then clause boundaries, then any
whitespace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import MAX_PHONEME_TOKENS

# Abbreviations whose trailing period must not end a sentence. Python's re
# only allows fixed-width lookbehind, so instead of one clever pattern we mask
# these periods with a sentinel, split, then restore them.
_ABBREV = (
    "Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|Lt|Sgt|Capt|Gen|Rev|Hon|Ave|Blvd|Rd"
    "|vs|etc|approx|dept|est|fig|vol|op|cf|al|Inc|Ltd|Co|Jan|Feb|Mar|Apr"
    "|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
# Captures only the whitespace so the terminator and any closing quote stay
# with the sentence; re.split would otherwise eat them.
_SENTENCE = re.compile(r"[.!?…][\"'”’)\]]*(\s+)")
_CLAUSE = re.compile(r"(?<=[,;:—–])\s+")
_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
_ABBREV_DOT = re.compile(rf"\b(?:{_ABBREV})\.", re.IGNORECASE)
# Single-letter initials and dotted acronyms: "J. R. R." / "e.g." / "U.S.A."
_INITIALS = re.compile(r"\b(?:[A-Za-z]\.){1,}")

_MASK = "\x00"


@dataclass(frozen=True)
class Chunk:
    text: str
    ends_sentence: bool
    ends_paragraph: bool = False


def split_sentences(text: str) -> list[str]:
    """Sentence split that survives decimals, abbreviations and ellipses."""
    text = text.strip()
    if not text:
        return []
    shielded = _DECIMAL.sub(_MASK, text)
    shielded = _ABBREV_DOT.sub(lambda m: m.group(0).replace(".", _MASK), shielded)
    shielded = _INITIALS.sub(lambda m: m.group(0).replace(".", _MASK), shielded)

    parts: list[str] = []
    start = 0
    for match in _SENTENCE.finditer(shielded):
        piece = shielded[start:match.start(1)].strip()
        if piece:
            parts.append(piece)
        start = match.end(1)
    tail = shielded[start:].strip()
    if tail:
        parts.append(tail)
    return [p.replace(_MASK, ".") for p in parts]


def _split_clauses(sentence: str) -> list[str]:
    return [p.strip() for p in _CLAUSE.split(sentence) if p.strip()]


def _split_words(text: str, max_words: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def plan_chunks(text: str, count_tokens, *, first_chunk_words: int = 0,
                max_tokens: int = MAX_PHONEME_TOKENS - 8) -> list[Chunk]:
    """Split ``text`` into units that each fit the model's token budget.

    ``count_tokens`` maps a string to its phoneme-token count. It is called a
    handful of times per chunk, so it should be cheap - in practice that means
    the same G2P instance the synthesiser will use, whose lexicon lookups are
    already warm.

    ``first_chunk_words`` caps the first unit for latency. 0 disables it.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    units: list[Chunk] = []
    for idx, sentence in enumerate(sentences):
        pieces = [sentence]
        if count_tokens(sentence) > max_tokens:
            pieces = _split_clauses(sentence)
            expanded: list[str] = []
            for piece in pieces:
                if count_tokens(piece) > max_tokens:
                    # Fall back to a word count that comfortably fits; English
                    # averages ~4 phoneme tokens per word.
                    expanded.extend(_split_words(piece, max(4, max_tokens // 5)))
                else:
                    expanded.append(piece)
            pieces = expanded
        for j, piece in enumerate(pieces):
            units.append(Chunk(piece, ends_sentence=(j == len(pieces) - 1)))
        if units and idx == len(sentences) - 1:
            units[-1] = Chunk(units[-1].text, units[-1].ends_sentence, True)

    if first_chunk_words > 0 and units:
        units = _shorten_first(units, first_chunk_words)

    return _merge_runts(units, count_tokens, max_tokens)


def _shorten_first(units: list[Chunk], max_words: int) -> list[Chunk]:
    head = units[0]
    words = head.text.split()
    if len(words) <= max_words * 1.6:
        return units
    # Prefer a clause boundary, but only if it is genuinely short - otherwise
    # the whole point (getting audio out fast) is lost to a long first clause.
    clauses = _split_clauses(head.text)
    if len(clauses) > 1 and len(clauses[0].split()) <= max_words:
        first, rest = clauses[0], " ".join(clauses[1:])
    else:
        first, rest = " ".join(words[:max_words]), " ".join(words[max_words:])
    return [Chunk(first, False), Chunk(rest, head.ends_sentence, head.ends_paragraph),
            *units[1:]]


def _merge_runts(units: list[Chunk], count_tokens, max_tokens: int) -> list[Chunk]:
    """Glue very short fragments onto their neighbour.

    A two-word chunk costs a full inference pass for a fraction of a second of
    audio, which is a bad trade everywhere except the first chunk.
    """
    if len(units) < 2:
        return units
    out: list[Chunk] = [units[0]]
    for unit in units[1:]:
        prev = out[-1]
        if len(unit.text.split()) <= 2 and not prev.ends_paragraph:
            merged = f"{prev.text} {unit.text}".strip()
            if count_tokens(merged) <= max_tokens:
                out[-1] = Chunk(merged, unit.ends_sentence, unit.ends_paragraph)
                continue
        out.append(unit)
    return out


_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*\s*$")
_CLAUSE_END = re.compile(r"[,;:—–]\s*$")


def find_flush_point(buffer: str, min_chars: int = 24) -> int:
    """Where to cut a growing buffer of streamed LLM text.

    Returns an index into ``buffer``, or 0 for "not yet". Sentence ends win;
    a clause end is accepted once enough text has accumulated to be worth a
    synthesis pass.
    """
    if len(buffer.strip()) < min_chars:
        return 0
    best = 0
    for match in re.finditer(r"[.!?…][\"'”’)\]]*(?:\s|$)", buffer):
        best = match.end()
    if best:
        return best
    if len(buffer) >= min_chars * 3:
        for match in re.finditer(r"[,;:—–]\s", buffer):
            best = match.end()
    return best
