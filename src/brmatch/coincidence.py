"""Link two people when sharing this much would be too unlikely by chance.

For a pair with the same birth date, or dates one typing slip apart, and names that agree word
by word, this estimates how many *other* people of the batch would match as well by coincidence:

1. from the frequency of every matched word and of the date, as if they were independent;
2. corrected by what the batch shows: the people who really carry all those words. Words that run
   together in families count for less, and a combination nobody else has counts for more;
3. compared with how often a person of this batch has that many records. In a batch where
   people appear twice at most, a third record needs much stronger evidence.

The idea and the limits come from the winner of round 8 of ``evolab evolve`` on TSE data (see
``evolab/tse-candidates/README.md``), reduced to the parts that changed the result.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

from brmatch.text import jaro_winkler, phonetic, tokens_match

Name = tuple[str, ...]

LIMIT_SAME_BIRTH = 0.02  # expected coincidences allowed with the same birth date
LIMIT_DATE_SLIP = 0.002  # and with dates one typing slip apart
SLIPS_IN_YEAR = 0.04  # chance that a date of the same year is one slip away
SLIPS_ON_DAY = 0.25  # chance that a date of the same day and month is one slip away
SAME_WORD = 0.95  # tokens_match of words that differ only in spelling
CLOSE_WORD = 0.9
MISSPELLED = 0.8  # Jaro-Winkler of two leftover words that may be one badly typed word
# How much stronger the evidence must be when the names disagree somewhere
TYPO_COST = 3.0
MISSPELLED_COST = 10.0
REPLACED_COST = 20 / 3  # one word replaced, same birth date
REPLACED_AND_SLIP_COST = 20.0
MIN_WORDS_REPLACED_AND_SLIP = 3
# A given name is common enough to judge and almost never the last word of a name
MIN_GIVEN_RECORDS = 10
GIVEN_LAST_SHARE = 0.1
MAX_BLOCK = 300


def date_slip(a: str, b: str) -> bool:
    """True if two ISO dates differ by one typing slip: one digit, two neighbouring digits
    swapped, or day and month swapped."""
    if not a or not b or a == b or len(a) != len(b):
        return False
    diff = [k for k, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if len(diff) == 1:
        return True
    if len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]:
        return True
    return a[:4] == b[:4] and a[5:7] == b[8:] and a[8:] == b[5:7]


@dataclass(frozen=True)
class Coincidence:
    """Records ``left`` and ``right`` are the same person: ``expected`` others would match by chance."""

    left: int
    right: int
    same_birth: bool
    expected: float


@dataclass(frozen=True)
class _Evidence:
    ratio: float  # expected coincidences, as a multiple of the ones the date relation allows
    left: int
    right: int
    same_birth: bool
    expected: float


class CoincidenceModel:
    """Frequencies of one batch: names (accent-free words) and ISO birth dates ("" if unknown)."""

    def __init__(self, tokens: Sequence[Name], births: Sequence[str], person: Sequence[int]) -> None:
        self.tokens = tokens
        self.births = births
        self.person = person
        self.size = max(len(tokens), 1)
        self.sounds = [tuple(phonetic(t) for t in name) for name in tokens]
        self.token_counts = Counter(t for name in tokens for t in set(name))
        self.sound_counts = Counter(s for name in self.sounds for s in set(name))
        self.last_counts = Counter(name[-1] for name in tokens if len(name) >= 2)
        self.given_counts = Counter(name[:2] for name in tokens if len(name) >= 3)
        dated = [b for b in births if b]
        self.birth_counts = Counter(dated)
        self.year_counts = Counter(b[:4] for b in dated)
        self.day_counts = Counter(b[5:] for b in dated)
        # Records with each word, by spelling ("=word") and by sound
        self.holders: dict[str, set[int]] = defaultdict(set)
        for i, (name, sounds) in enumerate(zip(tokens, self.sounds, strict=True)):
            for word in name:
                self.holders[f"={word}"].add(i)
            for sound in sounds:
                self.holders[sound].add(i)
        self.records: Counter[int] = Counter(person)
        # How many people have at least s records in this batch
        self.at_least: Counter[int] = Counter()
        for size, people in Counter(self.records.values()).items():
            for s in range(1, size + 1):
                self.at_least[s] += people
        self.other_people = lru_cache(maxsize=262144)(self._other_people)

    def size_prior(self, before: int, after: int) -> float:
        """How often someone with ``before`` records has ``after`` or more."""
        return (self.at_least[after] + 0.5) / (self.at_least[before] + 1.0)

    def links(self) -> list[Coincidence]:
        """Strongest evidence first; each link must also be plausible for the resulting person."""
        group = {p: p for p in self.records}
        members = {p: [p] for p in self.records}
        records = dict(self.records)
        out = []
        for e in sorted(self._evidence(), key=lambda e: (e.ratio, e.left, e.right)):
            left, right = group[self.person[e.left]], group[self.person[e.right]]
            if left == right:
                continue
            total = records[left] + records[right]
            if e.ratio >= self.size_prior(max(records[left], records[right]), total):
                continue
            for p in members[right]:
                group[p] = left
            members[left] += members.pop(right)
            records[left] = total
            out.append(Coincidence(e.left, e.right, e.same_birth, e.expected))
        return out

    def _evidence(self) -> list[_Evidence]:
        # Evidence weaker than the most favourable size prior can never be accepted
        best_prior = max(self.size_prior(s, s + 1) for s in list(self.at_least)) if self.at_least else 0.0
        floors = [self._lowest_expectation(name) for name in self.tokens]
        seen: set[tuple[int, int]] = set()
        found = []
        for block in self._blocks():
            for i, j in combinations(block, 2):
                if self.person[i] == self.person[j]:
                    continue
                weight = self._date_weight(self.births[i], self.births[j])
                if weight is None or max(floors[i], floors[j]) * weight >= best_prior or (i, j) in seen:
                    continue  # unrelated dates, or names too common to ever be enough
                seen.add((i, j))
                same_birth = self.births[i] == self.births[j]
                expected = self._expected_people(self.tokens[i], self.tokens[j], same_birth)
                if expected is not None and expected * weight < best_prior:
                    limit = LIMIT_SAME_BIRTH if same_birth else LIMIT_DATE_SLIP
                    ratio = expected * weight
                    found.append(_Evidence(ratio, i, j, same_birth, ratio * limit))
        return found

    def _blocks(self) -> Iterable[list[int]]:
        """Records with the same birth date and first or last name sound, or with two name
        sounds in common and the same birth year or the same day and month."""
        groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
        for i, (sounds, birth) in enumerate(zip(self.sounds, self.births, strict=True)):
            if len(sounds) < 2 or not birth:
                continue
            for sound in {sounds[0], sounds[-1]}:
                groups[birth, sound].append(i)
            for pair in combinations(sorted(set(sounds)), 2):
                groups["year", birth[:4], pair].append(i)
                groups["day", birth[5:], pair].append(i)
        return (g for g in groups.values() if 2 <= len(g) <= MAX_BLOCK)

    def _date_weight(self, a: str, b: str) -> float | None:
        """Chance of this relation between dates over the coincidences it allows. None: unrelated."""
        if a == b:
            return self.birth_counts[a] / self.size / LIMIT_SAME_BIRTH
        if not date_slip(a, b):
            return None
        if a[:4] == b[:4]:
            return SLIPS_IN_YEAR * self.year_counts[a[:4]] / self.size / LIMIT_DATE_SLIP
        return SLIPS_ON_DAY * self.day_counts[a[5:]] / self.size / LIMIT_DATE_SLIP

    def _lowest_expectation(self, name: Name) -> float:
        """What the best possible partner would give: every word equal, and nobody else with them."""
        expected = 0.999999 * self.size  # tolerance for rounding
        for word in name:
            if len(word) > 1:
                expected *= self.token_counts[word] / self.size
        return expected / (1.0 + expected)

    def _word_share(self, x: str, y: str) -> float:
        """Share of records that would match this word as well as the pair does."""
        if x == y:
            return self.token_counts[x] / self.size
        return max(self.sound_counts[phonetic(x)], self.sound_counts[phonetic(y)]) / self.size

    def _other_people(self, words: frozenset[tuple[str, ...]]) -> int:
        """People, besides the two compared, who carry all these words."""
        sets = sorted((set[int]().union(*(self.holders[k] for k in keys)) for keys in words), key=len)
        common = sets[0]
        for other in sets[1:]:
            common &= other
        return max(len({self.person[i] for i in common}) - 2, 0)

    def _is_given(self, word: str) -> bool:
        count = self.token_counts[word]
        return count >= MIN_GIVEN_RECORDS and self.last_counts[word] < GIVEN_LAST_SHARE * count

    def _siblings(self, a: Name, b: Name) -> bool:
        """Two different second given names: "Maria Aparecida ..." and "Maria Jose ..."."""
        if len(a) < 3 or len(b) < 3 or a[1] in b or b[1] in a:
            return False
        if min(len(a[1]), len(b[1])) < 2 or not (self._is_given(a[1]) and self._is_given(b[1])):
            return False
        return tokens_match(a[1], b[1]) == 0.0 and jaro_winkler(a[1], b[1]) < MISSPELLED

    def _expected_people(self, a: Name, b: Name, same_birth: bool) -> float | None:
        """Expected people, besides these two, whose name would match as well. None: the names conflict."""
        if len(a) > len(b):
            a, b = b, a
        # Twins often have similar first names, so with the same birth date they must be the same
        if tokens_match(a[0], b[0]) < (SAME_WORD if same_birth else CLOSE_WORD):
            return None
        matches, leftover, free = _align(a, b)
        if len(leftover) > 1 or (leftover and tokens_match(a[0], b[0]) < SAME_WORD):
            return None
        expected, cost = float(self.size), 1.0
        words = set()
        for x, y in matches:
            if len(x) == 1 or len(y) == 1:
                continue  # an initial neither confirms nor contradicts
            expected *= self._word_share(x, y)
            if tokens_match(x, y) < SAME_WORD:
                cost *= TYPO_COST
            words.add((f"={x}",) if x == y else tuple(sorted({phonetic(x), phonetic(y)})))
        if len(words) < 2:
            return None
        if len(a) >= 3 and a[:2] == b[:2]:
            # Given names are not independent ("Maria Aparecida"): use their joint frequency
            independent = self.token_counts[a[0]] * self.token_counts[a[1]] / self.size
            expected *= max(1.0, self.given_counts[a[:2]] / independent)
        for word in leftover:
            close, other = max(((jaro_winkler(word, o), o) for o in free), default=(0.0, ""))
            if close >= MISSPELLED:
                cost *= min(MISSPELLED_COST * self._word_share(word, other), 1.0)
            elif self._siblings(a, b) or (not same_birth and len(words) < MIN_WORDS_REPLACED_AND_SLIP):
                return None
            else:
                cost *= REPLACED_COST if same_birth else REPLACED_AND_SLIP_COST
        # Mean of a Poisson rate with an exponential prior, after seeing the people with these words
        return cost * expected / (1.0 + expected) * (1.0 + self.other_people(frozenset(words)))


def _align(a: Name, b: Name) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Pair the words of the shorter name ``a`` with those of ``b``: (pairs, left in a, left in b).

    Equal words go first and initials last, so that no word takes the partner of another."""
    pairs = [(a[0], b[0])]
    leftover = []
    free = list(b[1:])
    for word in sorted(a[1:], key=lambda w: (w not in b[1:], len(w) == 1)):
        best = max(free, key=lambda other: tokens_match(word, other), default="")
        if best and tokens_match(word, best) > 0:
            free.remove(best)
            pairs.append((word, best))
        else:
            leftover.append(word)
    return pairs, leftover, free
