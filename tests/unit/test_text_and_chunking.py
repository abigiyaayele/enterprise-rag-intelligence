import pytest

from app.ingestion.chunking import chunk_blocks
from app.ingestion.text import count_tokens, normalize, split_sentences
from app.ingestion.types import Block


def test_normalize_removes_invisible_characters_and_fixes_ligatures():
    assert (
        normalize("con\ufb01dential\u200b  data\u00a0here\r\nnext")
        == "confidential data here\nnext"
    )


def test_split_sentences_keeps_decimals_together():
    text = "The rate is 0.42 USD. It covers fuel."
    assert split_sentences(text) == ["The rate is 0.42 USD.", "It covers fuel."]


def sentences(count: int) -> str:
    return " ".join(f"Sentence number {i} has seven words." for i in range(count))


def test_chunks_stay_within_the_limit_and_lose_nothing():
    chunks = chunk_blocks([Block(sentences(40))], max_tokens=50, overlap=0)
    assert all(count_tokens(c.text) <= 50 for c in chunks)
    assert " ".join(c.text for c in chunks) == sentences(40)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_neighbouring_chunks_share_whole_sentences():
    first, second = chunk_blocks([Block(sentences(10))], max_tokens=50, overlap=10)[:2]
    assert split_sentences(first.text)[-1] == split_sentences(second.text)[0]


def test_overlap_never_pushes_a_chunk_over_the_limit():
    text = f"{sentences(5)} {' '.join(['word'] * 45)}."
    chunks = chunk_blocks([Block(text)], max_tokens=50, overlap=30)
    assert all(count_tokens(c.text) <= 50 for c in chunks)


def test_a_chunk_never_crosses_a_section_border():
    blocks = [Block("Leave is 20 days.", "Leave"), Block("Pay is monthly.", "Pay")]
    assert [(c.heading, c.text) for c in chunk_blocks(blocks, 200, 40)] == [
        ("Leave", "Leave is 20 days."),
        ("Pay", "Pay is monthly."),
    ]


def test_without_sections_the_headings_become_text():
    blocks = [Block("Leave is 20 days.", "Leave"), Block("Pay is monthly.", "Pay")]
    (chunk,) = chunk_blocks(blocks, 200, 40, respect_headings=False)
    assert chunk.text == "Leave\nLeave is 20 days.\nPay\nPay is monthly."


def test_a_chunk_reports_the_pages_it_covers():
    blocks = [Block("End of page one.", "A", 1), Block("Start of page two.", "A", 2)]
    (chunk,) = chunk_blocks(blocks, 200, 0)
    assert (chunk.page_start, chunk.page_end) == (1, 2)


def test_a_sentence_longer_than_a_chunk_is_cut():
    long_sentence = " ".join(f"word{i}" for i in range(130)) + "."
    chunks = chunk_blocks([Block(long_sentence)], max_tokens=50, overlap=0)
    assert len(chunks) == 3
    assert " ".join(c.text for c in chunks) == long_sentence


def test_overlap_must_be_smaller_than_the_chunk():
    with pytest.raises(ValueError, match="overlap"):
        chunk_blocks([Block("text")], max_tokens=50, overlap=50)
