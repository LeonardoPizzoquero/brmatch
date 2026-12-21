# Round 6 (Claude Sonnet), candidate #44, 168 lines.
# ACCEPTED on the 2010 x 2014 general-election holdout.
#
# Written by `evolab evolve`, kept exactly as submitted (only reformatted). Not in the library:
# accepted candidates are reviewed and rewritten in a later round, with a fresh holdout.

"""Combine: parent #28 plus #18's strict first-name + birth-year block (last-name typos), one Features parse."""

from collections import Counter, defaultdict
from itertools import combinations

from brmatch.matching import Features, deduplicate
from brmatch.text import name_similarity

MAX_EXPECTED = 0.05
MIN_SIM = 0.85
PHON_SIM = 0.88
PHON_EXPECTED = 0.5
EQ_SIM = 0.9
EQ_EXPECTED = 0.05
FY_SIM = 0.9
FY_EXPECTED = 0.2
RARE_SIM = 0.88
RARE_EXPECTED = 0.02


def _date_close(a: str, b: str) -> bool:
    if not a or not b or a == b or len(a) != len(b):
        return False
    diff = [k for k, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(diff) == 1:
        return True
    if len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]:
        return True
    ya, ma, da = a.split("-")
    yb, mb, db = b.split("-")
    return ya == yb and ma == db and da == mb


def _remap_unique(cands, labels):
    partners: dict[int, set[int]] = defaultdict(set)
    for a, b in cands:
        partners[a].add(b)
        partners[b].add(a)
    remap = {b: a for a, b in cands if len(partners[a]) == 1 and len(partners[b]) == 1}
    return [remap.get(label, label) for label in labels]


def _pass_one(labels, toks, births, share, size):
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i, (t, b) in enumerate(zip(toks, births)):
        if len(t) >= 2 and b:
            blocks[("y", t[0], t[-1], b[:4])].append(i)
            blocks[("m", t[0], t[-1], b[5:])].append(i)
            blocks[("ly", t[-1], b[:4])].append(i)
            blocks[("lm", t[-1], b[5:])].append(i)

    cands: set[tuple[int, int]] = set()
    for key, members in blocks.items():
        limit = 12 if key[0] in ("y", "m") else 8
        if not 2 <= len(members) <= limit:
            continue
        if not 2 <= len({labels[i] for i in members}) <= 3:
            continue
        for i, j in combinations(members, 2):
            li, lj = labels[i], labels[j]
            if li == lj or not _date_close(births[i], births[j]):
                continue
            if name_similarity(toks[i], toks[j]) < MIN_SIM:
                continue
            expected = (
                max(share[toks[i][0]], share[toks[j][0]]) * max(share[toks[i][-1]], share[toks[j][-1]]) / size
            )
            if expected >= MAX_EXPECTED:
                continue
            cands.add((min(li, lj), max(li, lj)))
    return _remap_unique(cands, labels)


def _pass_two(labels, feats, share, size):
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i, f in enumerate(feats):
        if len(f.tokens) >= 2 and f.birth:
            blocks[("p", f.first_key, f.last_key)].append(i)
            blocks[("e", f.last_key, f.birth)].append(i)
            blocks[("fy", f.first_key, f.tokens[0][:1], f.birth[:4])].append(i)
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for key, members in blocks.items():
        kind = key[0]
        if not 2 <= len(members) <= (8 if kind == "fy" else 12):
            continue
        people: dict[int, list[int]] = defaultdict(list)
        for i in members:
            people[find(labels[i])].append(i)
        if len(people) != 2:
            continue
        left, right = people.values()
        floor = {"e": EQ_SIM, "p": PHON_SIM, "fy": FY_SIM}[kind]
        best = None
        for i in left:
            for j in right:
                a, b = feats[i], feats[j]
                if kind == "e":
                    if a.birth != b.birth:
                        continue
                elif not _date_close(a.birth, b.birth):
                    continue
                sim = name_similarity(a.tokens, b.tokens)
                if sim >= floor and (best is None or sim > best[0]):
                    best = (sim, i, j)
        if best is None:
            continue
        _, i, j = best
        a, b = feats[i], feats[j]
        expected = (
            max(share[a.tokens[0]], share[b.tokens[0]]) * max(share[a.tokens[-1]], share[b.tokens[-1]]) / size
        )
        limit = {"e": EQ_EXPECTED, "p": PHON_EXPECTED, "fy": FY_EXPECTED}[kind]
        if expected < limit:
            ri, rj = find(labels[i]), find(labels[j])
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    return [find(x) for x in labels]


def _pass_three(labels, toks, births, share, size):
    year_count = Counter(b[:4] for b in births if b)
    md_count = Counter(b[5:] for b in births if b)
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i, (t, b) in enumerate(zip(toks, births)):
        if len(t) >= 2 and b:
            for rare in sorted(set(t), key=lambda x: (share[x], x))[:2]:
                blocks[("y", rare, b[:4])].append(i)
                blocks[("m", rare, b[5:])].append(i)
    cands: set[tuple[int, int]] = set()
    for key, members in blocks.items():
        if not 2 <= len(members) <= 8:
            continue
        if not 2 <= len({labels[i] for i in members}) <= 3:
            continue
        for i, j in combinations(members, 2):
            li, lj = labels[i], labels[j]
            if li == lj or not _date_close(births[i], births[j]):
                continue
            cnt = year_count[births[i][:4]] if key[0] == "y" else md_count[births[i][5:]]
            if share[key[1]] * cnt / size >= RARE_EXPECTED:
                continue
            if name_similarity(toks[i], toks[j]) < RARE_SIM:
                continue
            cands.add((min(li, lj), max(li, lj)))
    return _remap_unique(cands, labels)


def resolve(records: list[dict[str, str]]) -> list:
    labels = list(deduplicate(records).clusters)
    feats = [
        Features.from_record({"name": r.get("name", ""), "birth_date": r.get("birth_date", "")})
        for r in records
    ]
    toks = [f.tokens for f in feats]
    births = [f.birth for f in feats]
    share: Counter = Counter(t for name in toks for t in set(name))
    size = max(len(records), 1)
    labels = _pass_one(labels, toks, births, share, size)
    labels = _pass_two(labels, feats, share, size)
    return _pass_three(labels, toks, births, share, size)
