"""ACCEPTED on the round 4 holdout. Rewritten into the library as `brmatch.batch` in 0.3 (round 5).
Written by `evolab evolve`.

Candidate #15 of a precision-focused autonomous run (`--focus`): 60 generations, Claude
Sonnet as the mutator, starting from the round 3 winner. No human edited the rules.

It keeps the round 3 rules and makes the last one stricter. Two records born on the same
day that are each other's best name match (Jaro-Winkler >= 0.92) are merged only when
- neither record has a second plausible partner that day (ambiguity guard), and
- the expected number of chance coincidences, (people born that day) x (share of the
  first name) x (share of the last name), is below 0.004.

Dev (18 states): F1 0.99467 vs 0.99452 for the round 3 winner and 0.99057 for brmatch 0.2.
Holdout (MG, RJ, AM, RO, AC 2004x2008, never used before): F1 0.98413 vs 0.98313 and
0.97703; 87 fewer wrong links than round 3 for 19 more missed pairs.
Three elections (same states, 2004-2008-2012, a diagnostic): F1 0.98618 vs 0.98628 and 0.98219.

The group-size rules here assume the shape of TSE data; `brmatch.batch` counts people instead.
"""

from collections import defaultdict

from brmatch.matching import deduplicate
from brmatch.text import name_tokens, jaro_winkler


def _parts(s):
    p = s.strip().replace("-", "/").split("/")
    if len(p) != 3:
        return None
    if len(p[0]) == 4:
        return (p[2], p[1], p[0])
    return tuple(p)


def _year_gap(a, b):
    try:
        return abs(int(a[2]) - int(b[2]))
    except (ValueError, IndexError):
        return 99


def _agree(a, b):
    ag = sum(u == v for u, v in zip(a, b))
    if ag < 2 and a[2] == b[2] and a[0] == b[1] and a[1] == b[0]:
        ag = 2
    return ag


def resolve(records: list[dict[str, str]]) -> list[int]:
    clusters = list(deduplicate(records).clusters)
    n = max(len(records), 1)
    toks_all = [tuple(name_tokens(r.get("name", ""))) for r in records]
    parts = [_parts(r.get("birth_date", "")) for r in records]
    tokfreq = defaultdict(int)
    births = defaultdict(int)
    groups = defaultdict(list)
    bg = defaultdict(list)
    bl2 = defaultdict(list)
    bbirth = defaultdict(list)
    for i, t in enumerate(toks_all):
        for x in set(t):
            tokfreq[x] += 1
        if len(t) >= 2:
            groups[t].append(i)
            if parts[i]:
                bg[(parts[i], t[0])].append(i)
                bl2[(parts[i], t[-1])].append(i)
        if parts[i]:
            births[parts[i]] += 1
            bbirth[parts[i]].append(i)
    remap = {}

    def root(c):
        while c in remap:
            c = remap[c]
        return c

    def merge(i, j):
        ci, cj = root(clusters[i]), root(clusters[j])
        if ci == cj:
            return False
        remap[max(ci, cj)] = min(ci, cj)
        return True

    for t, idx in groups.items():
        if len(idx) == 3 or len(idx) == 4:
            if len(t) >= 3:
                exp = float(n)
                for x in t:
                    exp *= tokfreq[x] / n
                if exp < 0.05:
                    for x in range(len(idx)):
                        for y in range(x + 1, len(idx)):
                            a, b = parts[idx[x]], parts[idx[y]]
                            if a and b and _agree(a, b) >= 2:
                                merge(idx[x], idx[y])
            continue
        if len(idx) != 2:
            continue
        i, j = idx
        a, b = parts[i], parts[j]
        if a and b:
            agree = _agree(a, b)
            if agree >= 2 or (len(t) >= 4 and agree >= 1):
                merge(i, j)
            elif len(t) >= 3:
                exp = float(n)
                for x in t:
                    exp *= tokfreq[x] / n
                if agree >= 1 and len(t) == 3 and exp < 0.02:
                    merge(i, j)
                elif agree == 0:
                    gap = _year_gap(a, b)
                    if exp < 0.003 and gap <= 5:
                        merge(i, j)
                    elif exp < 0.001 and gap <= 10:
                        merge(i, j)
                    elif exp < 0.0003 and gap <= 15:
                        merge(i, j)

    for (birth, first), idx in bg.items():
        if len(idx) != 2:
            continue
        i, j = idx
        shared = set(toks_all[i][1:]) & set(toks_all[j][1:])
        if not shared:
            continue
        if root(clusters[i]) == root(clusters[j]):
            continue
        s = min(tokfreq[x] for x in shared)
        if births[birth] * tokfreq[first] * s / (n * n) < 3e-4:
            merge(i, j)

    for (birth, last), idx in bl2.items():
        if len(idx) != 2:
            continue
        i, j = idx
        if root(clusters[i]) == root(clusters[j]):
            continue
        ti, tj = toks_all[i], toks_all[j]
        if ti[0] == tj[0] or len(ti[0]) < 4 or len(tj[0]) < 4:
            continue
        if ti[0][-1] != tj[0][-1]:
            continue
        if jaro_winkler(ti[0], tj[0]) < 0.92:
            continue
        if births[birth] * tokfreq[last] / n < 0.002:
            merge(i, j)

    for birth, idx in bbirth.items():
        m = len(idx)
        if m < 2 or m > 40:
            continue
        names = {i: " ".join(toks_all[i]) for i in idx}
        best = {}
        cnt = defaultdict(int)
        for x in range(m):
            i = idx[x]
            if not names[i]:
                continue
            for y in range(x + 1, m):
                j = idx[y]
                if not names[j] or root(clusters[i]) == root(clusters[j]):
                    continue
                s = jaro_winkler(names[i], names[j])
                if s < 0.92:
                    continue
                cnt[i] += 1
                cnt[j] += 1
                if s > best.get(i, (0, -1))[0]:
                    best[i] = (s, j)
                if s > best.get(j, (0, -1))[0]:
                    best[j] = (s, i)
        for i, (s, j) in best.items():
            if i < j and best.get(j, (0, -1))[1] == i:
                # ambiguity guard: both records must have a single plausible partner
                if cnt[i] > 1 or cnt[j] > 1:
                    continue
                ti, tj = toks_all[i], toks_all[j]
                if (jaro_winkler(ti[0], tj[0]) >= 0.9 and ti[-1] == tj[-1]) or ti[0] == tj[0]:
                    exp = births[birth] * (tokfreq[ti[0]] / n) * (tokfreq[ti[-1]] / n)
                    # stricter bound: fewer chance coincidences allowed
                    if exp < 0.004:
                        merge(i, j)
    return [root(c) for c in clusters]
