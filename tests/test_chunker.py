"""Sentence splitting, token budgeting and streaming flush points."""

from __future__ import annotations

import pytest

from expressive_tts.chunker import find_flush_point, plan_chunks, split_sentences


# Stand-in for the real phonemiser: English averages ~4 phoneme tokens/word.
def fake_tokens(text: str) -> int:
    return len(text.split()) * 4


def test_basic_sentence_split():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_decimals_do_not_split():
    assert split_sentences("It costs 4.50 today.") == ["It costs 4.50 today."]


def test_abbreviations_do_not_split():
    assert split_sentences("Dr. Smith arrived on Jan. 3.") == \
        ["Dr. Smith arrived on Jan. 3."]


def test_initials_do_not_split():
    assert len(split_sentences("J. R. R. Tolkien wrote it.")) == 1


def test_quoted_sentence_end():
    assert split_sentences('He said "stop." Then he left.') == \
        ['He said "stop."', "Then he left."]


def test_ellipsis_ends_a_sentence():
    assert len(split_sentences("Well... I suppose so.")) == 2


def test_empty_input():
    assert split_sentences("   ") == []


def test_chunks_respect_token_budget():
    long_text = " ".join(["word"] * 400) + "."
    chunks = plan_chunks(long_text, fake_tokens, max_tokens=200)
    assert chunks
    assert all(fake_tokens(c.text) <= 200 for c in chunks)


def test_chunks_preserve_all_words():
    text = ("First sentence here, with a clause. Second one follows; "
            "and it has parts. Third and last.")
    chunks = plan_chunks(text, fake_tokens)
    assert " ".join(c.text for c in chunks).split() == text.split()


def test_last_chunk_marked_paragraph_end():
    chunks = plan_chunks(
        "This is the first sentence. This is the second sentence. And this ends it.",
        fake_tokens)
    assert len(chunks) > 1
    assert chunks[-1].ends_paragraph
    assert not chunks[0].ends_paragraph


def test_tiny_sentences_merge_into_one_chunk():
    """Three one-word sentences are not worth three inference passes."""
    assert len(plan_chunks("One. Two. Three.", fake_tokens)) == 1


def test_first_chunk_shortened_for_latency():
    text = ("I have been thinking about what you said yesterday and I think "
            "you were right about all of it.")
    chunks = plan_chunks(text, fake_tokens, first_chunk_words=5)
    assert len(chunks[0].text.split()) <= 8
    assert len(chunks) > 1


def test_short_text_is_not_split_for_latency():
    chunks = plan_chunks("Sure thing.", fake_tokens, first_chunk_words=5)
    assert len(chunks) == 1


def test_runt_fragments_are_merged():
    chunks = plan_chunks("This is a normal sentence, ok.", fake_tokens)
    assert all(len(c.text.split()) > 2 for c in chunks)


@pytest.mark.parametrize("buffer,expected", [
    ("", False),
    ("too short", False),
    ("This is a complete sentence that ends here. ", True),
    ("No terminator yet but quite a lot of words accumulating here", False),
])
def test_flush_point_detection(buffer, expected):
    assert bool(find_flush_point(buffer)) is expected


def test_flush_point_cuts_after_last_sentence():
    buffer = "First one. Second one. Trailing partial"
    cut = find_flush_point(buffer)
    assert buffer[:cut].strip() == "First one. Second one."


def test_flush_point_falls_back_to_clause_when_long():
    buffer = ("this run of text has no sentence terminator at all, "
              "but it does contain a clause boundary and is long enough")
    assert find_flush_point(buffer) > 0
