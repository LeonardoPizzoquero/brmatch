"""REJECTED candidate, kept as a lesson: it overfit the development states.

Dev (SE, AL, PB 2020x2024): F1 0.99586 vs 0.99447 for the baseline.
Holdout (ES, SC, PI, RN, MS 2016x2020): F1 0.99184 vs 0.99197: it recovered
52 pairs but added 67 wrong links ("name differs, same birth"), 41 of them in PI.

brmatch + name rarity.

Pairs brmatch rejects get a second chance when the shared evidence is rare:
- same birth date, same first name, and the shared name tokens carry at least
  MIN_SHARED_BITS of information (rare surnames are strong evidence, MARIA/SILVA are not)
Token information = -log2(document frequency / records), computed on the dataset itself.
"""

import math
from collections import Counter

from brmatch.matching import Features, candidate_pairs, canonicalize, compare_features

MIN_SHARED_BITS = 8.0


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
    df = Counter(t for f in feats for t in set(f.tokens))
    bits = {t: -math.log2(c / n) for t, c in df.items()}
    union = _Union(n)
    for i, j in candidate_pairs(feats):
        a, b = feats[i], feats[j]
        if compare_features(a, b).match:
            union.union(i, j)
            continue
        if a.birth and a.birth == b.birth and a.tokens and b.tokens and a.tokens[0] == b.tokens[0]:
            shared = set(a.tokens) & set(b.tokens)
            if len(shared) >= 2 and sum(bits[t] for t in shared) >= MIN_SHARED_BITS:
                union.union(i, j)
    return [union.find(i) for i in range(n)]
