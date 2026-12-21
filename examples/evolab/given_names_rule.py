"""ACCEPTED candidate, folded into brmatch 0.2 (``_compare_given_names`` in matching.py).

Dev (8 states): F1 0.99485 vs 0.99408 for the baseline, 47 pairs recovered, no new wrong links.
Holdout (BA, CE, GO, MT, TO 2012x2016, never used before): F1 0.99062 vs 0.98998,
44 pairs recovered for 3 new wrong links.

brmatch + given-names rule (surname changes).

Link two records that brmatch rejected when:
- both names have 3+ tokens and share the first two (the given names),
- the birth dates are identical, and
- a coincidence is unlikely: the expected number of other people in the dataset
  with the same two given names AND the same birth date is below MAX_EXPECTED.

expected = (records with these given names) * (records born that day) / (records)

This targets surname changes (marriage, divorce) without trusting common
combinations such as MARIA JOSE + a popular birth date.
"""

from collections import Counter

from brmatch.matching import Features, candidate_pairs, canonicalize, compare_features

MAX_EXPECTED = 0.001


class _Union:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def resolve(records: list[dict[str, str]]) -> list[int]:
    feats = [Features.from_record(canonicalize(r)) for r in records]
    n = len(feats)
    given_names = Counter(f.tokens[:2] for f in feats if len(f.tokens) >= 3)
    births = Counter(f.birth for f in feats if f.birth)
    union = _Union(n)
    for i, j in candidate_pairs(feats):
        a, b = feats[i], feats[j]
        if compare_features(a, b).match or (
            a.birth
            and a.birth == b.birth
            and len(a.tokens) >= 3
            and len(b.tokens) >= 3
            and a.tokens[:2] == b.tokens[:2]
            and given_names[a.tokens[:2]] * births[a.birth] / n < MAX_EXPECTED
        ):
            union.union(i, j)
    return [union.find(i) for i in range(n)]
