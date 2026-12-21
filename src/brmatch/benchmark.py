"""Reproducible quality benchmark on synthetic data: brmatch vs simple baselines."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from brmatch.evaluation import pairwise_scores
from brmatch.matching import cluster_by_key, deduplicate
from brmatch.synthetic import GeneratorConfig, generate_people, profile_names

Method = Callable[[Sequence[Mapping[str, str]]], list[int]]

METHODS: dict[str, Method] = {
    "exact name": lambda records: cluster_by_key(records, "name"),
    "exact CPF": lambda records: cluster_by_key(records, "cpf"),
    "brmatch": lambda records: deduplicate(records).clusters,
}


@dataclass(frozen=True)
class BenchmarkRow:
    method: str
    profile: str
    precision: float
    recall: float
    f1: float


def run_benchmark(entities: int = 3000, seeds: Sequence[int] = (1, 2, 3)) -> list[BenchmarkRow]:
    """Mean pairwise precision, recall and F1 per method and profile, over several seeds."""
    rows = []
    for profile in profile_names():
        datasets = [
            generate_people(GeneratorConfig(entities=entities, profile=profile, seed=seed)) for seed in seeds
        ]
        for name, method in METHODS.items():
            scores = [pairwise_scores(method(d), [r["entity_id"] for r in d]) for d in datasets]
            rows.append(
                BenchmarkRow(
                    method=name,
                    profile=profile,
                    precision=round(sum(s.precision for s in scores) / len(scores), 4),
                    recall=round(sum(s.recall for s in scores) / len(scores), 4),
                    f1=round(sum(s.f1 for s in scores) / len(scores), 4),
                )
            )
    return rows


def to_markdown(rows: Sequence[BenchmarkRow]) -> str:
    lines = ["| method | profile | precision | recall | F1 |", "|---|---|---|---|---|"]
    lines += [
        f"| {r.method} | {r.profile} | {r.precision:.3f} | {r.recall:.3f} | **{r.f1:.3f}** |" for r in rows
    ]
    return "\n".join(lines)
