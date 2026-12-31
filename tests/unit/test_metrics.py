import pytest

from app.evaluation.metrics import confidence_interval, ndcg, percentile, precision, reciprocal_rank


def test_ranking_metrics_on_worked_examples():
    flags = [False, True, False, True]
    assert reciprocal_rank(flags) == 0.5
    assert precision(flags, 4) == 0.5
    # Gains: 1/log2(3) + 1/log2(5). Ideal: 1 + 1/log2(3).
    assert ndcg(flags, relevant_total=2, k=4) == pytest.approx((0.6309 + 0.4307) / 1.6309, abs=1e-3)
    assert ndcg([True, True], relevant_total=2, k=10) == 1.0
    assert reciprocal_rank([]) == 0.0


def test_percentile_and_interval():
    assert percentile([5, 1, 3], 50) == 3
    low, high = confidence_interval([1.0] * 5 + [0.0] * 5)
    assert 0.1 <= low < 0.5 < high <= 0.9
    assert confidence_interval([1.0] * 10) == (1.0, 1.0)
