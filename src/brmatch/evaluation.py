"""Quality of a clustering against ground truth: pairwise precision, recall and F1."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float
    true_pairs: int
    predicted_pairs: int
    correct_pairs: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pairs(counts: Counter[Any]) -> int:
    return sum(n * (n - 1) // 2 for n in counts.values())


def pairwise_scores(predicted: Sequence[object], truth: Sequence[object]) -> Scores:
    """Pairwise metrics: a pair of records is positive when both are in the same cluster.

    Computed from cluster sizes, so it is linear in the number of records.
    """
    if len(predicted) != len(truth):
        raise ValueError("predicted and truth must have the same length")
    true_pairs = _pairs(Counter(truth))
    predicted_pairs = _pairs(Counter(predicted))
    correct_pairs = _pairs(Counter(zip(predicted, truth, strict=True)))
    precision = correct_pairs / predicted_pairs if predicted_pairs else 1.0
    recall = correct_pairs / true_pairs if true_pairs else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Scores(
        round(precision, 4), round(recall, 4), round(f1, 4), true_pairs, predicted_pairs, correct_pairs
    )
