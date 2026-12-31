from uuid import UUID

import pytest

from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.types import RetrievedChunk


def chunk(number: int, score: float = 0.0, pages=(None, None)) -> RetrievedChunk:
    return RetrievedChunk(number, UUID(int=1), "T", "f", "Section", "text", *pages, score)


def test_agreement_between_lists_beats_one_first_place():
    merged = reciprocal_rank_fusion([[chunk(1), chunk(2)], [chunk(3), chunk(2)]])
    assert merged[0].chunk_id == 2
    assert merged[0].score == pytest.approx(2 / 62)
    assert sorted(c.chunk_id for c in merged) == [1, 2, 3]


def test_fusion_ignores_the_scale_of_the_scores():
    small = reciprocal_rank_fusion([[chunk(1, 0.9)], [chunk(2, 30.0)]])
    assert small[0].score == small[1].score


@pytest.mark.parametrize(
    ("pages", "location"),
    [((2, 2), "p. 2, Section"), ((2, 3), "pp. 2-3, Section"), ((None, None), "Section")],
)
def test_location(pages, location):
    assert chunk(1, pages=pages).location == location
