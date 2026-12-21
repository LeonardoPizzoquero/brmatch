"""Baseline: brmatch's own deduplication, unchanged."""

from brmatch.matching import deduplicate


def resolve(records: list[dict[str, str]]) -> list[int]:
    return deduplicate(records).clusters
