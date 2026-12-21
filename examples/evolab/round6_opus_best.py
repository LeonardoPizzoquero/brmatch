# Round 6 (Claude Opus 5.5 (effort high)), candidate #55, 821 lines.
# ACCEPTED on the 2010 x 2014 general-election holdout.
#
# Written by `evolab evolve`, kept exactly as submitted (only reformatted). Not in the library:
# accepted candidates are reviewed and rewritten in a later round, with a fresh holdout.

"""brmatch 0.3, plus five batch rules for pairs whose name AND birth date both differ slightly.

Rule 1, from #4: the names are close (name similarity >= 0.9, first names compatible) and the
birth dates are one typo apart. The match must be rare and unambiguous.

Rule 2, from #15: containment. Every word of the shorter name lines up inside the longer name,
so dropped or added words are allowed, including a first name. The birth dates are the same or
one typo apart. When every word lines up exactly, the dates may also agree in only two of
day, month and year, with a bound five times stricter.

Rule 3, from #7: the names are close and the birth dates are two digits apart. The chance of a
coincidence is measured from the batch's own date counts.

Rule 4: near-identical names (joined names one edit apart), blocked on 7-character affixes of
the joined name plus two date parts; dates agree in 2 of 3 parts.

Rule 5, new: near-identical names with exact, uncapped neighbourhoods. Every joined name
("ANAPAULASOUZA") is indexed by itself and all its one-character deletions, so every pair of
joined names at most one edit apart (substitution, insertion, deletion, transposition) is
found, with no block size limit. A person's plausible partners are then ALL other people
whose joined name is within one edit of theirs, whatever their birth date. Two people are
linked when:
- each is the other's only such partner (counted in people, not records);
- the names are near-identical (one word with a typo or phonetic variant, merged or split
  words, a dropped initial; never identical tokens, which are brmatch's own domain);
- the birth dates agree in 2 of 3 parts (same bounds as rule 4), or, with names of 3+ words,
  in only one part with birth years at most 10 apart. That last case is weak date evidence,
  so its expected number of chance coincidences, (records expected to carry the shared name
  words) x (share of records whose date agrees with this one in at least one part), must be
  below 0.0005;
- no pair of records across the two people contradicts the link.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

from brmatch.documents import parse_date
from brmatch.matching import deduplicate
from brmatch.text import name_similarity, name_tokens, phonetic, tokens_match

MAX_EXPECTED = 0.001
MAX_EXPECTED_CONTAIN = 0.0005
MAX_EXPECTED_CONTAIN_TWO_PARTS = 0.0001
MAX_EXPECTED_TWO_TYPOS = 0.0002
MAX_EXPECTED_NEAR_TYPO = 0.001
MAX_EXPECTED_NEAR_TWO_PARTS = 0.0003
MAX_EXPECTED_NEAR_ONE_PART = 0.0005
MAX_YEAR_GAP = 10
STRICT_NAME = 0.9
LOOSE_NAME = 0.85
CONSISTENT_NAME = 0.7
MAX_DATE_DIGITS_APART = 3
MAX_BLOCK = 400
MAX_BLOCK_PAIR = 200
MAX_BLOCK_B = 120
MAX_BLOCK_C = 80
MAX_CHECK = 12
MAX_EXTRA_WORDS = 2
MAX_KEY_TOKENS = 6
TOKEN_MATCH = 0.85
AFFIX = 7
MIN_JOINED = 12


def _split(iso: str) -> tuple[str, str, str]:
    return iso[:4], iso[5:7], iso[8:10]


def _digits(iso: str) -> str:
    return iso[:4] + iso[5:7] + iso[8:10]


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True))


def _date_agreement(a: str, b: str) -> int:
    ya, ma, da = _split(a)
    yb, mb, db = _split(b)
    agree = (ya == yb) + (ma == mb) + (da == db)
    if agree < 2 and ya == yb and da == mb and ma == db:
        return 2
    return agree


def _swapped(a: str, b: str) -> bool:
    ya, ma, da = _split(a)
    yb, mb, db = _split(b)
    return ya == yb and ma == db and da == mb


@lru_cache(maxsize=200000)
def _variants(iso: str) -> frozenset[str]:
    """Dates one typo away from ``iso``."""
    y, m, d = _split(iso)
    s = y + m + d
    out: set[str] = set()

    def add(v: str) -> None:
        out.add(f"{v[:4]}-{v[4:6]}-{v[6:8]}")

    for k in range(8):
        for c in "0123456789":
            if c != s[k]:
                add(s[:k] + c + s[k + 1 :])
    for lo, hi in ((0, 4), (4, 6), (6, 8)):
        for k in range(lo, hi - 1):
            if s[k] != s[k + 1]:
                add(s[:k] + s[k + 1] + s[k] + s[k + 2 :])
    add(y + d + m)
    if y.isdigit():
        for delta in (-1, 1):
            add(f"{int(y) + delta:04d}" + m + d)
    out.discard(iso)
    return frozenset(out)


def _contained(short: tuple[str, ...], long_: tuple[str, ...], max_fuzzy: int) -> bool:
    """Every word of ``short`` lines up, in order, with a word of ``long_``
    (exact first; otherwise a typo, phonetic variant or initial, at most ``max_fuzzy`` times)."""
    k = 0
    fuzzy = 0
    for t in short:
        hit = -1
        for x in range(k, len(long_)):
            if long_[x] == t:
                hit = x
                break
        if hit < 0:
            for x in range(k, len(long_)):
                if tokens_match(t, long_[x]) >= TOKEN_MATCH:
                    hit = x
                    fuzzy += 1
                    break
        if hit < 0 or fuzzy > max_fuzzy:
            return False
        k = hit + 1
    return True


def _within_one(a: str, b: str) -> bool:
    """Damerau-Levenshtein distance of at most one (substitution, insertion, deletion, transposition)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if la == lb:
        i = 0
        while a[i] == b[i]:
            i += 1
        if a[i + 1 :] == b[i + 1 :]:
            return True
        return i + 1 < la and a[i] == b[i + 1] and a[i + 1] == b[i] and a[i + 2 :] == b[i + 2 :]
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    if lb - la != 1:
        return False
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1 :]


def _near_name(ti: tuple[str, ...], tj: tuple[str, ...], ji: str, jj: str) -> bool:
    """Near-identical names (given that the joined strings are at most one edit apart)."""
    if ti == tj:
        return False
    if len(ti) == len(tj):
        diff = [k for k in range(len(ti)) if ti[k] != tj[k]]
        if len(diff) == 1:
            k = diff[0]
            return tokens_match(ti[k], tj[k]) >= TOKEN_MATCH
        return ji == jj
    if ji == jj:
        return True  # words merged or split
    short, long_ = (ti, tj) if len(ti) < len(tj) else (tj, ti)
    if len(long_) - len(short) != 1 or len(short) < 2:
        return False
    for k in range(len(long_)):
        if len(long_[k]) == 1 and long_[:k] + long_[k + 1 :] == short:
            return True  # a dropped initial
    return False


class _Find:
    def __init__(self, labels: list[int]) -> None:
        self.parent = list(labels)

    def find(self, i: int) -> int:
        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def labels(self) -> list[int]:
        return [self.find(i) for i in range(len(self.parent))]


def _members(labels: list[int]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        out[label].append(i)
    return out


class _Ctx:
    """Normalized records and batch frequencies shared by the rules."""

    def __init__(self, records: list[dict[str, str]]) -> None:
        self.n = len(records)
        self.size = float(self.n)
        self.tokens = [tuple(name_tokens(r.get("name", "") or "")) for r in records]
        self.token_sets = [frozenset(t) for t in self.tokens]
        self.joined = ["".join(t) for t in self.tokens]
        self.births = [parse_date(r.get("birth_date", "") or "") for r in records]
        self.valid = [len(b) == 10 for b in self.births]
        self.digits = [_digits(b) if v else "" for b, v in zip(self.births, self.valid, strict=True)]
        self.token_counts: Counter[str] = Counter(t for s in self.token_sets for t in s)
        self.birth_counts: Counter[str] = Counter(b for b in self.births if b)
        self.digit_counts: Counter[str] = Counter(d for d in self.digits if d)
        self.ym: Counter[tuple[str, str]] = Counter()
        self.yd: Counter[tuple[str, str]] = Counter()
        self.md: Counter[tuple[str, str]] = Counter()
        self.y1: Counter[str] = Counter()
        self.m1: Counter[str] = Counter()
        self.d1: Counter[str] = Counter()
        for b, v in zip(self.births, self.valid, strict=True):
            if v:
                y, m, d = _split(b)
                self.ym[(y, m)] += 1
                self.yd[(y, d)] += 1
                self.md[(m, d)] += 1
                self.y1[y] += 1
                self.m1[m] += 1
                self.d1[d] += 1
        self._date_share: dict[str, float] = {}
        self._two_typo: dict[str, float] = {}

    def date_share(self, iso: str) -> float:
        value = self._date_share.get(iso)
        if value is None:
            value = sum(self.birth_counts[v] for v in _variants(iso)) / self.size
            self._date_share[iso] = value
        return value

    def two_part_share(self, iso: str) -> float:
        y, m, d = _split(iso)
        return (self.ym[(y, m)] + self.yd[(y, d)] + self.md[(m, d)]) / self.size

    def one_part_share(self, iso: str) -> float:
        y, m, d = _split(iso)
        return (self.y1[y] + self.m1[m] + self.d1[d]) / self.size

    def two_typo_share(self, s: str) -> float:
        """Share of records whose birth date is one or two digits away from ``s`` (YYYYMMDD)."""
        value = self._two_typo.get(s)
        if value is not None:
            return value
        counts = self.digit_counts
        total = 0
        for a in range(8):
            for ca in "0123456789":
                if ca == s[a]:
                    continue
                one = s[:a] + ca + s[a + 1 :]
                total += counts.get(one, 0)
                for b in range(a + 1, 8):
                    for cb in "0123456789":
                        if cb == s[b]:
                            continue
                        total += counts.get(one[:b] + cb + one[b + 1 :], 0)
        value = total / self.size
        self._two_typo[s] = value
        return value

    def name_expectation(self, shared: frozenset[str]) -> float:
        expected = self.size
        for t in shared:
            expected *= self.token_counts[t] / self.size
        return expected


def resolve(records: list[dict[str, str]]) -> list[int]:
    labels = list(deduplicate(records).clusters)
    if len(records) < 2:
        return labels
    ctx = _Ctx(records)
    labels = _close_name_rule(labels, ctx)
    labels = _containment_rule(labels, ctx)
    labels = _two_typos_rule(labels, ctx)
    labels = _near_name_rule(labels, ctx)
    labels = _near_name_any_date_rule(labels, ctx)
    return labels


def _close_name_rule(labels: list[int], ctx: _Ctx) -> list[int]:
    """Rule 1: close name, birth date one typo apart, rare and unambiguous."""
    tokens, token_sets, births = ctx.tokens, ctx.token_sets, ctx.births
    blocks: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i in range(ctx.n):
        name, birth = tokens[i], births[i]
        if len(name) < 2 or not ctx.valid[i]:
            continue
        y, m, d = _split(birth)
        for tag, key in (("F", phonetic(name[0])), ("L", phonetic(name[-1]))):
            if not key:
                continue
            blocks[(tag, "dm", d, m, key)].append(i)
            blocks[(tag, "my", m, y, key)].append(i)
            blocks[(tag, "dy", d, y, key)].append(i)
            if d != m and d.isdigit() and int(d) <= 12:
                lo, hi = sorted((d, m))
                blocks[(tag, "sw", lo, hi, y, key)].append(i)

    partners: dict[int, set[int]] = defaultdict(set)
    best: dict[tuple[int, int], tuple[float, int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for members in blocks.values():
        if len(members) < 2 or len(members) > MAX_BLOCK:
            continue
        for i, j in combinations(members, 2):
            p, q = labels[i], labels[j]
            if p == q:
                continue
            shared = token_sets[i] & token_sets[j]
            if len(shared) < 2:
                continue
            pair = (i, j) if i < j else (j, i)
            if pair in seen:
                continue
            seen.add(pair)
            if _date_agreement(births[i], births[j]) < 2:
                continue
            similarity = name_similarity(tokens[i], tokens[j])
            if similarity < LOOSE_NAME:
                continue
            partners[p].add(q)
            partners[q].add(p)
            if similarity < STRICT_NAME or births[i] == births[j]:
                continue
            if tokens_match(tokens[i][0], tokens[j][0]) <= 0.0:
                continue
            if births[j] not in _variants(births[i]):
                continue
            expected = ctx.name_expectation(shared) * max(
                ctx.date_share(births[i]), ctx.date_share(births[j])
            )
            key = (p, q) if p < q else (q, p)
            if key not in best or expected < best[key][0]:
                best[key] = (expected, i, j)
    del blocks, seen

    members_of = _members(labels)

    def consistent(p: int, q: int) -> bool:
        for a in members_of[p][:MAX_CHECK]:
            for b in members_of[q][:MAX_CHECK]:
                if tokens[a] and tokens[b] and name_similarity(tokens[a], tokens[b]) < CONSISTENT_NAME:
                    return False
        return True

    uf = _Find(labels)
    for (p, q), (expected, _i, _j) in sorted(best.items(), key=lambda item: item[1][0]):
        if expected >= MAX_EXPECTED:
            continue
        if len(partners[p]) != 1 or len(partners[q]) != 1:
            continue
        if not consistent(p, q):
            continue
        uf.union(p, q)
    return uf.labels()


def _containment_rule(labels: list[int], ctx: _Ctx) -> list[int]:
    """Rule 2: the shorter name lines up inside the longer one; birth date equal, one typo apart,
    or (exact containment only, stricter bound) agreeing in 2 of 3 parts."""
    tokens, token_sets, births = ctx.tokens, ctx.token_sets, ctx.births
    token_counts = ctx.token_counts
    size = ctx.size
    blocks: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i in range(ctx.n):
        name, birth = tokens[i], births[i]
        if len(name) < 2 or len(birth) != 10:
            continue
        uniq = sorted({t for t in name if len(t) >= 2}, key=lambda t: (token_counts[t], t))[:MAX_KEY_TOKENS]
        if len(uniq) < 2:
            continue
        y, m, d = _split(birth)
        swap = d != m and d.isdigit() and int(d) <= 12
        lo, hi = sorted((d, m))
        for t1, t2 in combinations(sorted(uniq), 2):
            blocks[(t1, t2, "ym", y, m)].append(i)
            blocks[(t1, t2, "yd", y, d)].append(i)
            blocks[(t1, t2, "md", m, d)].append(i)
            if swap:
                blocks[(t1, t2, "sw", y, lo, hi)].append(i)

    partners: dict[int, set[int]] = defaultdict(set)
    best: dict[tuple[int, int], tuple[float, int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for members in blocks.values():
        if len(members) < 2 or len(members) > MAX_BLOCK_PAIR:
            continue
        for i, j in combinations(members, 2):
            p, q = labels[i], labels[j]
            if p == q:
                continue
            pair = (i, j) if i < j else (j, i)
            if pair in seen:
                continue
            seen.add(pair)
            ti, tj = tokens[i], tokens[j]
            short, long_ = (ti, tj) if len(ti) <= len(tj) else (tj, ti)
            strict = len(long_) - len(short) <= MAX_EXTRA_WORDS and _contained(short, long_, 1)
            plausible = strict or _contained(short, long_, 2) or name_similarity(ti, tj) >= LOOSE_NAME
            if not plausible:
                continue
            partners[p].add(q)
            partners[q].add(p)
            if not strict:
                continue
            bi, bj = births[i], births[j]
            if bi == bj:
                p_date, bound = ctx.birth_counts[bi] / size, MAX_EXPECTED_CONTAIN
            elif bj in _variants(bi):
                p_date, bound = max(ctx.date_share(bi), ctx.date_share(bj)), MAX_EXPECTED_CONTAIN
            elif ti != tj and _date_agreement(bi, bj) >= 2 and _contained(short, long_, 0):
                p_date = max(ctx.two_part_share(bi), ctx.two_part_share(bj))
                bound = MAX_EXPECTED_CONTAIN_TWO_PARTS
            else:
                continue
            shared = token_sets[i] & token_sets[j]
            if len(shared) < 2:
                continue
            score = ctx.name_expectation(shared) * p_date / bound
            key = (p, q) if p < q else (q, p)
            if key not in best or score < best[key][0]:
                best[key] = (score, i, j)
    del blocks, seen

    members_of = _members(labels)

    def consistent(p: int, q: int) -> bool:
        for a in members_of[p][:MAX_CHECK]:
            for b in members_of[q][:MAX_CHECK]:
                if not tokens[a] or not tokens[b]:
                    continue
                if len(token_sets[a] & token_sets[b]) < 2:
                    return False
                ba, bb = births[a], births[b]
                if len(ba) == 10 and len(bb) == 10 and _date_agreement(ba, bb) < 1:
                    return False
        return True

    uf = _Find(labels)
    for (p, q), (score, _i, _j) in sorted(best.items(), key=lambda item: item[1][0]):
        if score >= 1.0:
            continue
        if len(partners[p]) != 1 or len(partners[q]) != 1:
            continue
        if not consistent(p, q):
            continue
        uf.union(p, q)
    return uf.labels()


def _two_typos_rule(labels: list[int], ctx: _Ctx) -> list[int]:
    """Rule 3: close names, birth dates exactly two digits apart, rare and unambiguous."""
    tokens, token_sets, births, digits, valid = ctx.tokens, ctx.token_sets, ctx.births, ctx.digits, ctx.valid
    sim_cache: dict[tuple[tuple[str, ...], tuple[str, ...]], float] = {}

    def similarity(a: tuple[str, ...], b: tuple[str, ...]) -> float:
        key = (a, b) if a <= b else (b, a)
        value = sim_cache.get(key)
        if value is None:
            value = name_similarity(a, b)
            sim_cache[key] = value
        return value

    blocks: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i in range(ctx.n):
        name = tokens[i]
        if len(name) < 2 or not valid[i]:
            continue
        pf, pl = phonetic(name[0]), phonetic(name[-1])
        if pf and pl:
            blocks[("FL", pf, pl)].append(i)
        if len(name) >= 3:
            blocks[("F2", name[0], name[1])].append(i)
            blocks[("2L", name[1], name[-1])].append(i)

    partners: dict[int, set[int]] = defaultdict(set)
    best: dict[tuple[int, int], tuple[float, int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for members in blocks.values():
        if len(members) < 2 or len(members) > MAX_BLOCK_B:
            continue
        for i, j in combinations(members, 2):
            p, q = labels[i], labels[j]
            if p == q:
                continue
            h = _hamming(digits[i], digits[j])
            if h > 2 and not _swapped(births[i], births[j]):
                continue
            pair = (i, j) if i < j else (j, i)
            if pair in seen:
                continue
            seen.add(pair)
            sim = similarity(tokens[i], tokens[j])
            if sim < LOOSE_NAME:
                continue
            partners[p].add(q)
            partners[q].add(p)
            if h != 2 or sim < STRICT_NAME or births[j] in _variants(births[i]):
                continue
            if tokens_match(tokens[i][0], tokens[j][0]) <= 0.0:
                continue
            shared = token_sets[i] & token_sets[j]
            if len(shared) < 2:
                continue
            expected = ctx.name_expectation(shared)
            if expected >= 1.0:
                continue
            expected *= max(ctx.two_typo_share(digits[i]), ctx.two_typo_share(digits[j]))
            key = (p, q) if p < q else (q, p)
            if key not in best or expected < best[key][0]:
                best[key] = (expected, i, j)
    del blocks, seen

    members_of = _members(labels)

    def consistent(p: int, q: int) -> bool:
        for a in members_of[p][:MAX_CHECK]:
            for b in members_of[q][:MAX_CHECK]:
                if tokens[a] and tokens[b] and similarity(tokens[a], tokens[b]) < CONSISTENT_NAME:
                    return False
                if digits[a] and digits[b]:
                    if _hamming(digits[a], digits[b]) > MAX_DATE_DIGITS_APART and not _swapped(
                        births[a], births[b]
                    ):
                        return False
        return True

    uf = _Find(labels)
    for (p, q), (expected, _i, _j) in sorted(best.items(), key=lambda item: item[1][0]):
        if expected >= MAX_EXPECTED_TWO_TYPOS:
            continue
        if partners[p] != {q} or partners[q] != {p}:
            continue
        if not consistent(p, q):
            continue
        uf.union(p, q)
    return uf.labels()


def _near_name_rule(labels: list[int], ctx: _Ctx) -> list[int]:
    """Rule 4: joined names at most one edit apart, birth dates agreeing in 2 of 3 parts."""
    tokens, token_sets, joined, births = ctx.tokens, ctx.token_sets, ctx.joined, ctx.births
    size = ctx.size
    blocks: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i in range(ctx.n):
        name, text = tokens[i], joined[i]
        if len(name) < 2 or not ctx.valid[i] or len(text) < MIN_JOINED:
            continue
        y, m, d = _split(births[i])
        swap = d != m and d.isdigit() and int(d) <= 12
        lo, hi = sorted((d, m))
        for side, affix in (("P", text[:AFFIX]), ("S", text[-AFFIX:])):
            blocks[(side, affix, "ym", y, m)].append(i)
            blocks[(side, affix, "yd", y, d)].append(i)
            blocks[(side, affix, "md", m, d)].append(i)
            if swap:
                blocks[(side, affix, "sw", y, lo, hi)].append(i)

    partners: dict[int, set[int]] = defaultdict(set)
    best: dict[tuple[int, int], tuple[float, int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for members in blocks.values():
        if len(members) < 2 or len(members) > MAX_BLOCK_C:
            continue
        for i, j in combinations(members, 2):
            if i == j:
                continue
            p, q = labels[i], labels[j]
            if p == q:
                continue
            pair = (i, j) if i < j else (j, i)
            if pair in seen:
                continue
            seen.add(pair)
            if not _within_one(joined[i], joined[j]):
                continue
            bi, bj = births[i], births[j]
            if _date_agreement(bi, bj) < 2:
                continue
            partners[p].add(q)
            partners[q].add(p)
            if not _near_name(tokens[i], tokens[j], joined[i], joined[j]):
                continue
            shared = token_sets[i] & token_sets[j]
            if len(shared) >= 2:
                name_exp = ctx.name_expectation(shared)
            elif joined[i] == joined[j]:
                name_exp = max(ctx.name_expectation(token_sets[i]), ctx.name_expectation(token_sets[j]))
            else:
                continue
            if bi == bj:
                p_date, bound = ctx.birth_counts[bi] / size, MAX_EXPECTED_NEAR_TYPO
            elif bj in _variants(bi):
                p_date, bound = max(ctx.date_share(bi), ctx.date_share(bj)), MAX_EXPECTED_NEAR_TYPO
            else:
                p_date = max(ctx.two_part_share(bi), ctx.two_part_share(bj))
                bound = MAX_EXPECTED_NEAR_TWO_PARTS
            score = name_exp * p_date / bound
            key = (p, q) if p < q else (q, p)
            if key not in best or score < best[key][0]:
                best[key] = (score, i, j)
    del blocks, seen

    members_of = _members(labels)

    def consistent(p: int, q: int) -> bool:
        for a in members_of[p][:MAX_CHECK]:
            for b in members_of[q][:MAX_CHECK]:
                if not tokens[a] or not tokens[b]:
                    continue
                if (
                    not _within_one(joined[a], joined[b])
                    and name_similarity(tokens[a], tokens[b]) < CONSISTENT_NAME
                ):
                    return False
                if ctx.valid[a] and ctx.valid[b] and _date_agreement(births[a], births[b]) < 1:
                    return False
        return True

    uf = _Find(labels)
    for (p, q), (score, _i, _j) in sorted(best.items(), key=lambda item: item[1][0]):
        if score >= 1.0:
            continue
        if partners[p] != {q} or partners[q] != {p}:
            continue
        if not consistent(p, q):
            continue
        uf.union(p, q)
    return uf.labels()


def _year_gap(a: str, b: str) -> int:
    try:
        return abs(int(a[:4]) - int(b[:4]))
    except ValueError:
        return 99


def _near_name_any_date_rule(labels: list[int], ctx: _Ctx) -> list[int]:
    """Rule 5: joined names one edit apart, found exactly with a deletion index (no block caps);
    each person's only partner among all people with a joined name within one edit."""
    tokens, token_sets, joined, births, valid = ctx.tokens, ctx.token_sets, ctx.joined, ctx.births, ctx.valid
    size = ctx.size
    n = ctx.n
    min_indexed = MIN_JOINED - 1

    sid_of: dict[str, int] = {}
    strings: list[str] = []
    recs_of: list[list[int]] = []
    rec_sid = [-1] * n
    for i in range(n):
        s = joined[i]
        if len(s) < min_indexed:
            continue
        sid = sid_of.get(s)
        if sid is None:
            sid = len(strings)
            sid_of[s] = sid
            strings.append(s)
            recs_of.append([])
        recs_of[sid].append(i)
        rec_sid[i] = sid
    del sid_of
    if len(strings) < 1:
        return labels

    # Deletion index: two strings within one edit share a key (a string or one of its deletions).
    first: dict[int, int] = {}
    multi: dict[int, list[int]] = {}
    for sid, s in enumerate(strings):
        keys = {s[:k] + s[k + 1 :] for k in range(len(s))}
        keys.add(s)
        for key in keys:
            h = hash(key)
            prev = first.get(h)
            if prev is None:
                first[h] = sid
                continue
            lst = multi.get(h)
            if lst is None:
                multi[h] = [prev, sid]
            else:
                lst.append(sid)
    del first
    neighbors: dict[int, set[int]] = defaultdict(set)
    for lst in multi.values():
        for a, b in combinations(lst, 2):
            if a == b or b in neighbors[a]:
                continue
            if _within_one(strings[a], strings[b]):
                neighbors[a].add(b)
                neighbors[b].add(a)
    del multi

    people_of: list[set[int]] = [{labels[i] for i in recs} for recs in recs_of]
    members_of = _members(labels)
    strings_of: dict[int, set[int]] = defaultdict(set)
    for i in range(n):
        if rec_sid[i] >= 0:
            strings_of[labels[i]].add(rec_sid[i])

    partner_cache: dict[int, set[int]] = {}

    def partners(p: int) -> set[int]:
        out = partner_cache.get(p)
        if out is None:
            out = set()
            for sid in strings_of[p]:
                out |= people_of[sid]
                for w in neighbors.get(sid, ()):
                    out |= people_of[w]
            out.discard(p)
            partner_cache[p] = out
        return out

    def complete(p: int) -> bool:
        """Every record of the person has a name long enough to be fully indexed."""
        return all(not tokens[a] or len(joined[a]) >= MIN_JOINED for a in members_of[p])

    candidates: set[tuple[int, int]] = set()
    for sid in range(len(strings)):
        pu = people_of[sid]
        if len(pu) > 2:
            continue
        if len(pu) == 2:
            p, q = sorted(pu)
            candidates.add((p, q))
            continue
        (p,) = pu
        for w in neighbors.get(sid, ()):
            pw = people_of[w]
            if len(pw) == 1:
                (q,) = pw
                if q != p:
                    candidates.add((p, q) if p < q else (q, p))

    best: dict[tuple[int, int], tuple[float, int, int]] = {}
    for p, q in candidates:
        if partners(p) != {q} or partners(q) != {p}:
            continue
        if not complete(p) or not complete(q):
            continue
        for i in members_of[p][:MAX_CHECK]:
            for j in members_of[q][:MAX_CHECK]:
                ti, tj = tokens[i], tokens[j]
                if len(ti) < 2 or len(tj) < 2 or not valid[i] or not valid[j]:
                    continue
                ji, jj = joined[i], joined[j]
                if not _within_one(ji, jj) or not _near_name(ti, tj, ji, jj):
                    continue
                shared = token_sets[i] & token_sets[j]
                if len(shared) >= 2:
                    name_exp = ctx.name_expectation(shared)
                elif ji == jj:
                    name_exp = max(ctx.name_expectation(token_sets[i]), ctx.name_expectation(token_sets[j]))
                else:
                    continue
                bi, bj = births[i], births[j]
                agree = _date_agreement(bi, bj)
                if bi == bj:
                    p_date, bound = ctx.birth_counts[bi] / size, MAX_EXPECTED_NEAR_TYPO
                elif bj in _variants(bi):
                    p_date, bound = max(ctx.date_share(bi), ctx.date_share(bj)), MAX_EXPECTED_NEAR_TYPO
                elif agree >= 2:
                    p_date = max(ctx.two_part_share(bi), ctx.two_part_share(bj))
                    bound = MAX_EXPECTED_NEAR_TWO_PARTS
                elif agree == 1:
                    if len(ti) < 3 or len(tj) < 3 or _year_gap(bi, bj) > MAX_YEAR_GAP:
                        continue
                    p_date = max(ctx.one_part_share(bi), ctx.one_part_share(bj))
                    bound = MAX_EXPECTED_NEAR_ONE_PART
                else:
                    continue
                score = name_exp * p_date / bound
                key = (p, q)
                if key not in best or score < best[key][0]:
                    best[key] = (score, i, j)

    def consistent(p: int, q: int) -> bool:
        for a in members_of[p][:MAX_CHECK]:
            for b in members_of[q][:MAX_CHECK]:
                if not tokens[a] or not tokens[b]:
                    continue
                if (
                    not _within_one(joined[a], joined[b])
                    and name_similarity(tokens[a], tokens[b]) < LOOSE_NAME
                ):
                    return False
                if valid[a] and valid[b] and _date_agreement(births[a], births[b]) < 1:
                    return False
        return True

    uf = _Find(labels)
    for (p, q), (score, _i, _j) in sorted(best.items(), key=lambda item: item[1][0]):
        if score >= 1.0:
            continue
        if not consistent(p, q):
            continue
        uf.union(p, q)
    return uf.labels()
