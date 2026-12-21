# Round 8 (Claude Opus 5.6), candidate #39, 552 lines.
# ACCEPTED on municipal 2000 x 2004 in RS, PE, GO, MT and PB: F1 0.97991, against 0.97811 for brmatch 0.4.
#
# Written by `evolab evolve`, kept exactly as submitted (only reformatted). Its core was rewritten as
# `brmatch.coincidence` in brmatch 0.5.

"""brmatch 0.4 plus a second pass on people (clusters) with these learned quantities:

1. word boundaries: "Dal Molin"/"Dalmolin", "Sant Ana"/"Santana", "De Lima"/"Delima" are written
   the way that is most common in this batch before names are compared;
2. expected chance coincidences of EVERY matched name word and of the date relation. The name part
   starts from word frequencies (as if words were independent) and is then corrected by what the
   batch shows: how many OTHER people really carry all the matched words (empirical Bayes). Words
   that go together in families cost more; a combination that nobody else has costs less;
3. how often people in this batch have that many records, learned from the clusters themselves,
   so a merge that makes an unusually large person needs much stronger evidence;
4. the generation suffix (Filho, Neto, Junior...), which brmatch drops: sharing one is evidence as
   rare as the suffix, and two different ones contradict a link between different dates;
5. a misspelled first name is told from a twin's name by its frequency: one edit away from a name
   many people have, and carried by a single person;
6. two different second given names ("Maria Aparecida" and "Maria Jose") are twins or siblings, not
   a changed surname. Given names are learned from the batch: words that almost never end a name;
7. a last pass without any date in the key, for dates with more than one wrong digit, or missing
   or impossible ones, when only two people in the batch carry the same name words.

Two different dates that are each repeated within their person are never treated as a typo.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

from brmatch.batch import date_slip
from brmatch.documents import parse_date
from brmatch.matching import deduplicate
from brmatch.text import (
    NAME_SUFFIXES,
    jaro_winkler,
    name_similarity,
    name_tokens,
    phonetic,
    simplify,
    tokens_match,
)

# Date relations.
SAME, SLIP, PARTIAL = 2, 1, 0

# Allowed expected coincidences, before multiplying by the cluster-size prior.
LIMIT_SAME_BIRTH = 0.02
LIMIT_SLIP = 0.002
LIMIT_YEAR_DIFFERS = 0.0003
LIMIT_PART_DIFFERS = 0.0001  # same year, and only the day or only the month is different
LIMIT_WEAK_DATE = 0.0002  # dates with more than one error
LIMIT_NO_DATE = 0.02  # a date is missing or impossible: it neither confirms nor contradicts

# How many times stronger the evidence must be when the names disagree.
FIRST_DROPPED = 20.0  # one name contains the other without its first word (same birth date)
REPLACED = {SAME: 20 / 3, SLIP: 20.0}  # one word replaced
MIN_WORDS_SLIP_REPLACED = 3  # matched words required when a word was replaced and the date slipped
MISSPELLED = 0.8  # Jaro-Winkler of two leftover words that may be one badly typed word
MISSPELLED_SHARE = 10.0  # how many times more words such a loose match accepts
TYPO_SHARE = 3.0  # the same for a close match

MIN_FIRST_TYPO = 4  # shortest first name that may be a misspelling of another
KNOWN_FIRST_NAME = 10  # people with a word for it to be the correct spelling of a one-off
MIN_GIVEN = 10  # records with a word before it can be called a given name
GIVEN_LAST = 0.1  # a given name ends fewer than this share of the names that contain it
MIN_GLUED = 5  # shortest word that may be two words written together
MAX_BLOCK = 300
MAX_WORD_BLOCK = 30  # blocks that share a single name word
MAX_NAME_BLOCK = 30

TWO_DIGITS_SHARE = 0.02  # chance that two birth dates differ in at most two digits
ONE_PART_SHARE = 0.06  # chance that day, month or year agrees and the years are close
MAX_YEAR_GAP = 10
YEAR_TAIL = 0.002  # share of birth years at each end that does not define the usual range
YEARS_BEFORE, YEARS_AFTER = 15, 5  # how far outside that range a year is impossible

# Splitting needs proof that people with 3+ records are abnormal in this batch.
MIN_UNUSUAL = 10  # fewer disagreeing large clusters than this prove nothing
COMMON_LARGE = 0.02  # share of repeated people with 3+ records: large people are normal


def uniform_boundaries(names):
    """Name tokens after writing each glued/separated word pair in its most common form.

    Particles take part, so "Delima" becomes "de Lima" and then just "lima"."""
    raw = []
    for name in names:
        if name.count(",") == 1:
            surname, given = name.split(",")
            name = f"{given} {surname}"
        raw.append(simplify(name).split())
    singles = Counter(w for words in raw for w in words)
    doubles = Counter(pair for words in raw for pair in zip(words, words[1:]))

    join = {}
    split = {}
    for (x, y), count in sorted(doubles.items()):
        glued = x + y
        if len(glued) < MIN_GLUED or glued not in singles:
            continue
        if len(y) == 1 or (len(x) == 1 and x != "d"):
            continue  # an initial is not a piece of the next word
        if singles[glued] > count:
            join[x, y] = glued
        elif glued not in split or count > doubles[split[glued]]:
            split[glued] = (x, y)

    out = []
    for words in raw:
        fixed = []
        k = 0
        while k < len(words):
            word = words[k]
            glued = join.get((word, words[k + 1])) if k + 1 < len(words) else None
            if glued:
                word = glued
                k += 1
            k += 1
            fixed.extend(split.get(word, (word,)))
        out.append(tuple(name_tokens(" ".join(fixed))))
    return out


def generation_suffix(name):
    """ "filho", "neto", "junior"... when the name ends with one, else an empty string."""
    words = simplify(name).split()
    if len(words) < 2 or words[-1] not in NAME_SUFFIXES:
        return ""
    return "junior" if words[-1] == "jr" else words[-1]


def one_edit(a, b):
    """True if one letter was changed, dropped or added, or two neighbours were swapped."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    k = 0
    while k < len(a) and a[k] == b[k]:
        k += 1
    if len(a) < len(b):
        return a[k:] == b[k + 1 :]
    if a[k + 1 :] == b[k + 1 :]:
        return True
    return a[k : k + 2] == b[k : k + 2][::-1] and a[k + 2 :] == b[k + 2 :]


def weak_date_share(a, b):
    """Chance of a resemblance this loose between two different dates, or None if there is none."""
    if not a or not b or a == b or len(a) != len(b):
        return None
    if sum(x != y for x, y in zip(a, b)) <= 2:
        return TWO_DIGITS_SHARE
    if a[:4] == b[:4]:
        return ONE_PART_SHARE
    if (a[5:7] == b[5:7] or a[8:] == b[8:]) and abs(int(a[:4]) - int(b[:4])) <= MAX_YEAR_GAP:
        return ONE_PART_SHARE
    return None


def undated(births):
    """For each record, True when its birth date is missing or its year is impossible here."""
    years = sorted(int(b[:4]) for b in births if b)
    if not years:
        return [True] * len(births)
    tail = int(YEAR_TAIL * len(years))
    low = years[tail] - YEARS_BEFORE
    high = years[len(years) - 1 - tail] + YEARS_AFTER
    return [not b or not low <= int(b[:4]) <= high for b in births]


def split_unusual(clusters, tokens, births):
    """Split clusters of 3+ records that disagree, when the batch shows such people are not expected.

    Nothing is split when people with 3+ records are common in the batch, when there are too few
    disagreeing ones to tell, or when the disagreement rate seen in pairs explains them."""

    def agrees(members):
        return len({(tokens[i], births[i]) for i in members}) == 1

    pairs = Counter(agrees(m) for m in clusters if len(m) == 2)
    large = Counter(agrees(m) for m in clusters if len(m) > 2)
    total_large = large[True] + large[False]
    repeated = pairs[True] + pairs[False] + total_large
    if large[False] < MIN_UNUSUAL or total_large >= COMMON_LARGE * repeated:
        return clusters
    if 1.5 * large[True] * pairs[False] / max(pairs[True], 1) >= 0.5 * large[False]:
        return clusters

    out = []
    for members in clusters:
        if len(members) < 3 or agrees(members):
            out.append(members)
            continue
        groups = defaultdict(list)
        for i in members:
            groups[tokens[i], births[i]].append(i)
        parts = list(groups.values())
        if len(parts) == len(members) <= 30:  # all different: keep only the closest two together
            _, i, j = max(
                ((births[i] == births[j]) + name_similarity(tokens[i], tokens[j]), i, j)
                for i, j in combinations(members, 2)
            )
            parts = [[i, j]] + [[k] for k in members if k != i and k != j]
        out.extend(parts)
    return out


def resolve(records: list[dict[str, str]]) -> list[int]:
    original = deduplicate(records).clusters
    n = len(records)
    if n < 2:
        return original
    names = [r.get("name", "") or "" for r in records]
    births = [parse_date(r.get("birth_date", "") or "") or "" for r in records]
    tokens = uniform_boundaries(names)
    sounds = [tuple(phonetic(t) for t in name) for name in tokens]
    suffixes = [generation_suffix(name) for name in names]
    no_date = undated(births)
    token_counts = Counter(t for name in tokens for t in set(name))
    last_counts = Counter(name[-1] for name in tokens if len(name) >= 2)

    def is_given(t):
        """A given name: common enough to judge, and almost never the last word of a name."""
        count = token_counts[t]
        return len(t) > 1 and count >= MIN_GIVEN and last_counts[t] < GIVEN_LAST * count

    def given_conflict(a, b):
        """Two different second given names, as in "Maria Aparecida ..." and "Maria Jose ..."."""
        if len(a) < 3 or len(b) < 3:
            return False
        x, y = a[1], b[1]
        if x in b or y in a or not is_given(x) or not is_given(y):
            return False
        return tokens_match(x, y) == 0.0 and jaro_winkler(x, y) < MISSPELLED

    def split_given(members):
        """Separate siblings that were put together: every second given name contradicts the others."""
        if len(members) < 2 or any(len(tokens[i]) < 3 for i in members):
            return [members]
        groups = defaultdict(list)
        for i in members:
            groups[tokens[i][1]].append(i)
        if len(groups) < 2:
            return [members]
        parts = list(groups.values())
        if all(given_conflict(tokens[p[0]], tokens[q[0]]) for p, q in combinations(parts, 2)):
            return parts
        return [members]

    grouped = defaultdict(list)
    for i, root in enumerate(original):
        grouped[root].append(i)
    people = {}
    for members in split_unusual(list(grouped.values()), tokens, births):
        for part in split_given(members):
            people[min(part)] = list(part)
    label = [0] * n
    for root, members in people.items():
        for i in members:
            label[i] = root

    # How many people have at least s records in this batch.
    at_least = Counter()
    for size, count in Counter(len(m) for m in people.values()).items():
        for s in range(1, size + 1):
            at_least[s] += count
    # The most favourable size prior: evidence weaker than this can never be merged.
    best_prior = max((at_least[s + 1] + 0.5) / (at_least[s] + 1.0) for s in list(at_least))

    # Frequencies.
    suffix_counts = Counter(suffixes)
    token_people = Counter(t for _, t in {(label[i], t) for i in range(n) for t in tokens[i]})
    sound_counts = Counter(s for name in sounds for s in set(name))
    given_counts = Counter(name[:2] for name in tokens if len(name) >= 3)
    dated = [b for b in births if b]
    birth_counts = Counter(dated)
    year_counts = Counter(b[:4] for b in dated)
    day_counts = Counter(b[5:] for b in dated)
    year_month_counts = Counter(b[:7] for b in dated)
    year_day_counts = Counter((b[:4], b[8:]) for b in dated)

    # Records that carry each word, by spelling ("=word") and by sound.
    holders = defaultdict(set)
    for i in range(n):
        for t in tokens[i]:
            holders["=" + t].add(i)
        for s in sounds[i]:
            holders[s].add(i)

    # Lowest expectation any partner can give a name: all its words matched with equal spelling,
    # and nobody else in the batch with the same words.
    floor = []
    for name in tokens:
        value = 0.999999 * n  # tolerance for rounding
        for t in name:
            if len(t) > 1:
                value *= token_counts[t] / n
        floor.append(value / (1.0 + value))

    def suffix_share(i, j):
        """Share of records with the suffix both names carry; 1 when it says nothing."""
        if suffixes[i] and suffixes[i] == suffixes[j]:
            return suffix_counts[suffixes[i]] / n
        return 1.0

    @lru_cache(maxsize=524288)
    def date_relation(a, b):
        """(chance of this date relation divided by the coincidences it allows, relation), or None
        if unrelated."""
        if a == b:
            return birth_counts[a] / n / LIMIT_SAME_BIRTH, SAME
        slip = date_slip(a, b)
        if a[:4] == b[:4]:
            if slip:
                return 0.04 * year_counts[a[:4]] / n / LIMIT_SLIP, SLIP
            if a[5:7] == b[5:7]:
                return year_month_counts[a[:7]] / n / LIMIT_PART_DIFFERS, PARTIAL
            if a[8:] == b[8:]:
                return year_day_counts[a[:4], a[8:]] / n / LIMIT_PART_DIFFERS, PARTIAL
            return None
        if slip:
            return 0.25 * day_counts[a[5:]] / n / LIMIT_SLIP, SLIP
        return day_counts[a[5:]] / n / LIMIT_YEAR_DIFFERS, PARTIAL

    def word_share(x, y):
        """Share of records whose name would match this word as well as the pair does."""
        if x == y:
            return token_counts[x] / n  # same spelling: stronger evidence than the same sound
        return max(sound_counts[phonetic(x)], sound_counts[phonetic(y)]) / n

    def word_key(x, y):
        """The entries of ``holders`` whose records match this word as well as the pair does."""
        return ("=" + x,) if x == y else tuple(sorted({phonetic(x), phonetic(y)}))

    @lru_cache(maxsize=262144)
    def other_people(words):
        """People, besides the two compared, who carry all these words."""
        sets = []
        for key in words:
            sets.append(holders[key[0]] if len(key) == 1 else holders[key[0]] | holders[key[1]])
        sets.sort(key=len)
        common = sets[0]
        for other in sets[1:]:
            common = common & other
        return max(len({label[k] for k in common}) - 2, 0)

    def corrected(expected, words, factor, allowed):
        """Expectation from word frequencies, updated with the people who do carry the words.

        It is the mean of a Poisson rate with an exponential prior of mean ``expected`` after
        observing the other people. None if it cannot be below ``allowed``."""
        base = factor * expected / (1.0 + expected)
        if base >= allowed:
            return None
        value = base * (1.0 + other_people(frozenset(words)))
        return value if value < allowed else None

    def first_typo(x, y):
        """One first name is a one-off spelling, one edit away from a name many people have.
        Twins have similar names too, but both are usually real names."""
        if min(len(x), len(y)) < MIN_FIRST_TYPO:
            return False
        rare, known = sorted((token_people[x], token_people[y]))
        if rare > 1 or known < KNOWN_FIRST_NAME:
            return False
        if x[:-1] == y[:-1] and {x[-1], y[-1]} == {"a", "o"}:
            return False
        return one_edit(x, y)

    def first_dropped(a, b, allowed):
        """Expected people with all the words of the shorter name, when it is contained in the
        longer one with the first word dropped or moved ("Ana Maria Lima" and "Maria Lima")."""
        sounds_a, sounds_b = [phonetic(t) for t in a], [phonetic(t) for t in b]
        if sounds_a[0] not in sounds_b[:2] and sounds_b[0] not in sounds_a[:2]:
            return None
        short = {s for s, t in zip(sounds_a, a) if len(t) > 1}
        if len(short) < 2 or not short <= {s for s, t in zip(sounds_b, b) if len(t) > 1}:
            return None
        expected = float(n)
        for s in short:
            expected *= sound_counts[s] / n
        return corrected(expected, [(s,) for s in short], FIRST_DROPPED, allowed)

    def name_expectation(a, b, relation, allowed):
        """Expected people with all the matched words; None if the names conflict or if the
        expectation is not below ``allowed``."""
        if len(a) > len(b):
            a, b = b, a
        first = tokens_match(a[0], b[0])
        if first < (0.95 if relation == SAME else 0.9):  # twins often have similar first names
            if relation == PARTIAL or not first_typo(a[0], b[0]):
                return first_dropped(a, b, allowed) if relation == SAME else None
            first = 0.9
        free = list(b[1:])
        matches = [(a[0], b[0], first)]
        leftover = None
        # Equal words first and initials last, so that no word takes the partner of another.
        for t in sorted(a[1:], key=lambda t: (t not in b[1:], len(t) == 1)):
            best, where = 0.0, -1
            for k, other in enumerate(free):
                score = tokens_match(t, other)
                if score > best:
                    best, where = score, k
            if where >= 0:
                matches.append((t, free.pop(where), best))
            elif leftover is not None or first < 0.95:
                return None  # at most one unmatched word
            else:
                leftover = t
        expected = float(n)
        factor = 1.0
        words = []
        for x, y, score in matches:
            if len(x) == 1 or len(y) == 1:
                continue  # an initial neither confirms nor contradicts
            expected *= word_share(x, y)
            if score < 0.95:
                factor *= TYPO_SHARE
            words.append(word_key(x, y))
        if len(words) < 2:
            return None
        if len(a) >= 3 and a[:2] == b[:2]:
            # given names are not independent ("Maria Aparecida"): use their joint frequency
            independent = token_counts[a[0]] * token_counts[a[1]] / n
            expected *= max(1.0, given_counts[a[:2]] / independent)
        if leftover is not None:
            close, other = max(((jaro_winkler(leftover, o), o) for o in free), default=(0.0, ""))
            if close >= MISSPELLED:  # one badly typed word, not a different one
                factor *= min(MISSPELLED_SHARE * word_share(leftover, other), 1.0)
            elif relation == PARTIAL or given_conflict(a, b):
                return None  # people change surnames, not given names: these are siblings
            elif relation == SLIP and len(words) < MIN_WORDS_SLIP_REPLACED:
                return None
            else:
                factor *= REPLACED[relation]
        return corrected(expected, words, factor, allowed)

    def confirmed(i):
        """A typo is a one-off: a date seen in several records of a person is not one."""
        return sum(births[k] == births[i] for k in people[label[i]]) > 1

    def merge(ranked):
        """Strongest evidence first; each merge must also be plausible given the resulting size."""
        for ratio, i, j in sorted(ranked):
            left, right = label[i], label[j]
            if left == right:
                continue
            size_left, size_right = len(people[left]), len(people[right])
            total = size_left + size_right
            if original[i] == original[j] and total >= 3:
                continue  # this is the link that was just split
            if ratio >= (at_least[total] + 0.5) / (at_least[max(size_left, size_right)] + 1.0):
                continue
            if births[i] != births[j] and confirmed(i) and confirmed(j):
                continue  # two different dates, each repeated: not a typo
            keep, drop = min(left, right), max(left, right)
            for k in people[drop]:
                label[k] = keep
            people[keep].extend(people.pop(drop))

    named = [i for i in range(n) if len(tokens[i]) >= 2]
    usable = [i for i in named if births[i]]

    def blocks(indices, keys, largest):
        groups = defaultdict(list)
        for i in indices:
            for key in keys(i):
                groups[key].append(i)
        return [members for members in groups.values() if 2 <= len(members) <= largest]

    # Candidates: same birth date and first or last name sound; any two name words in common (by
    # sound) and the same year or day and month; or one of the two rarest words and the same year
    # or day and month, for short names whose other word was mistyped.
    def birth_keys(i):
        return {(sounds[i][0], births[i]), (sounds[i][-1], births[i])}

    def year_keys(i):
        return [(pair, births[i][:4]) for pair in combinations(sorted(set(sounds[i])), 2)]

    def day_keys(i):
        return [(pair, births[i][5:]) for pair in combinations(sorted(set(sounds[i])), 2)]

    def word_keys(i):
        rarest = sorted(set(sounds[i]), key=lambda s: (sound_counts[s], s))[:2]
        return [(s, part) for s in rarest for part in (births[i][:4], births[i][5:])]

    seen = set()
    ranked = []
    for keys, largest in (
        (birth_keys, MAX_BLOCK),
        (year_keys, MAX_BLOCK),
        (day_keys, MAX_BLOCK),
        (word_keys, MAX_WORD_BLOCK),
    ):
        for members in blocks(usable, keys, largest):
            for i, j in combinations(members, 2):
                if label[i] == label[j]:
                    continue
                dates = date_relation(births[i], births[j])
                if dates is None:
                    continue
                weight, relation = dates
                weight *= suffix_share(i, j)
                if max(floor[i], floor[j]) * weight >= best_prior or (i, j) in seen:
                    continue  # names too common to ever reach the bound
                seen.add((i, j))
                if relation != SAME and suffixes[i] and suffixes[j] and suffixes[i] != suffixes[j]:
                    continue  # "Filho" and "Neto" are relatives, not a typo
                expected = name_expectation(tokens[i], tokens[j], relation, best_prior / weight)
                if expected is not None:
                    ranked.append((expected * weight, i, j))
    merge(ranked)
    other_people.cache_clear()  # people changed

    # Last pass, without any date in the key: name words that only two people carry, and birth
    # dates that resemble each other less than one slip would explain, or that say nothing. The
    # words are any three, by sound, or the first name as spelled (siblings have similar ones) and
    # any other word.
    def name_keys(i):
        words = sorted({s for s, t in zip(sounds[i], tokens[i]) if len(t) > 1})
        keys = list(combinations(words, 3))
        first = tokens[i][0]
        if len(first) > 1:
            keys += [(first, s) for s in words if s != sounds[i][0]]
        return keys

    seen = set()
    ranked = []
    for members in blocks(named, name_keys, MAX_NAME_BLOCK):
        if len({label[i] for i in members}) != 2:
            continue
        for i, j in combinations(members, 2):
            if label[i] == label[j] or (i, j) in seen:
                continue
            seen.add((i, j))
            if suffixes[i] != suffixes[j]:
                continue
            share = weak_date_share(births[i], births[j])
            if share is not None:
                weight = share / LIMIT_WEAK_DATE
            elif no_date[i] or no_date[j]:
                weight = 1.0 / LIMIT_NO_DATE
            else:
                continue
            # Siblings: "Jose Feitosa Lima" and "Jose Carlos Feitosa Lima". The second word must match.
            if tokens_match(tokens[i][1], tokens[j][1]) < 0.9:
                continue
            weight *= suffix_share(i, j)
            expected = name_expectation(tokens[i], tokens[j], PARTIAL, best_prior / weight)
            if expected is not None:
                ranked.append((expected * weight, i, j))
    merge(ranked)
    return label
