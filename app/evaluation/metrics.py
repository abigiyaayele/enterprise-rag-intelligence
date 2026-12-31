"""Ranking metrics. Each takes one flag per result, in rank order: is it relevant?"""

import math
import random
from collections.abc import Sequence


def hit_rate(flags: Sequence[bool]) -> float:
    return float(any(flags))


def precision(flags: Sequence[bool], k: int) -> float:
    return sum(flags[:k]) / k


def reciprocal_rank(flags: Sequence[bool]) -> float:
    return next((1 / rank for rank, flag in enumerate(flags, start=1) if flag), 0.0)


def ndcg(flags: Sequence[bool], relevant_total: int, k: int) -> float:
    """Normalised discounted cumulative gain for yes/no relevance."""
    gain = sum(1 / math.log2(rank + 1) for rank, f in enumerate(flags[:k], start=1) if f)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(relevant_total, k) + 1))
    return gain / ideal if ideal else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], percent: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(len(ordered) * percent / 100), len(ordered) - 1)] if ordered else 0.0


def confidence_interval(values: Sequence[float], samples: int = 2000) -> tuple[float, float]:
    """95% bootstrap interval of the mean: how much the result depends on which questions we asked.

    The seed is fixed so that the report does not change between runs.
    """
    if not values:
        return 0.0, 0.0
    generator = random.Random(0)  # noqa: S311 - statistics, not security
    means = sorted(mean(generator.choices(values, k=len(values))) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]
