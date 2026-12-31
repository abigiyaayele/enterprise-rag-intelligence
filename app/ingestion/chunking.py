"""Split a document into overlapping passages for search."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby

from app.ingestion.text import count_tokens, split_sentences
from app.ingestion.types import Block, Chunk


@dataclass(frozen=True)
class _Piece:
    text: str
    tokens: int
    page: int | None
    starts_block: bool


def chunk_blocks(
    blocks: list[Block], max_tokens: int, overlap: int, respect_headings: bool = True
) -> list[Chunk]:
    """Pack whole sentences into chunks of at most ``max_tokens``.

    With ``respect_headings`` a chunk never crosses a section border, so each one is about a
    single topic and can be cited by its section. Without it, the document is one long text cut
    by size alone, which is the baseline in the experiments.
    """
    if not 0 <= overlap < max_tokens:
        raise ValueError("overlap must be at least 0 and smaller than max_tokens")
    chunks: list[Chunk] = []
    sections: Iterable[tuple[str, Iterable[Block]]]
    if respect_headings:
        sections = groupby(blocks, key=lambda block: block.heading)
    else:
        sections = [("", _headings_as_text(blocks))]
    for heading, section in sections:
        pieces = [p for block in section for p in _pieces(block, max_tokens)]
        for group in _pack(pieces, max_tokens, overlap):
            pages = [p.page for p in group if p.page is not None]
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    text=_join(group),
                    heading=heading,
                    page_start=min(pages, default=None),
                    page_end=max(pages, default=None),
                    token_count=sum(p.tokens for p in group),
                )
            )
    return chunks


def _headings_as_text(blocks: list[Block]) -> list[Block]:
    result: list[Block] = []
    for heading, section in groupby(blocks, key=lambda block: block.heading):
        members = list(section)
        if heading:
            result.append(Block(heading, page=members[0].page))
        result.extend(members)
    return result


def _pieces(block: Block, max_tokens: int) -> list[_Piece]:
    """Cut a block into sentences, and cut a sentence only when it is too long by itself."""
    pieces: list[_Piece] = []
    for sentence in split_sentences(block.text):
        if count_tokens(sentence) <= max_tokens:
            parts = [sentence]
        else:
            parts = _split_long(sentence, max_tokens)
        for part in parts:
            pieces.append(_Piece(part, count_tokens(part), block.page, not pieces))
    return pieces


def _split_long(sentence: str, max_tokens: int) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for word in sentence.split():
        # A single "word" such as a long URL can exceed the limit. It then stands alone.
        tokens = count_tokens(word)
        if current and size + tokens > max_tokens:
            parts.append(" ".join(current))
            current, size = [], 0
        current.append(word)
        size += tokens
    parts.append(" ".join(current))
    return parts


def _pack(pieces: list[_Piece], max_tokens: int, overlap: int) -> list[list[_Piece]]:
    groups: list[list[_Piece]] = []
    current: list[_Piece] = []
    for piece in pieces:
        if current and sum(p.tokens for p in current) + piece.tokens > max_tokens:
            groups.append(current)
            current = _tail(current, min(overlap, max_tokens - piece.tokens))
        current = [*current, piece]
    if current:
        groups.append(current)
    return groups


def _tail(pieces: list[_Piece], budget: int) -> list[_Piece]:
    """Take the last whole sentences that fit in the overlap budget."""
    tail: list[_Piece] = []
    for piece in reversed(pieces):
        budget -= piece.tokens
        if budget < 0:
            break
        tail.insert(0, piece)
    return tail


def _join(pieces: list[_Piece]) -> str:
    text = pieces[0].text
    for piece in pieces[1:]:
        text += ("\n" if piece.starts_block else " ") + piece.text
    return text
