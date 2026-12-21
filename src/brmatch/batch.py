"""Linking rules that need the whole batch: rarity and ambiguity.

Pairwise scoring (``matching.compare_features``) cannot tell "Maria da Silva" from a
rare name: both look the same to a single pair. These rules look at the whole batch,
after pairwise clustering, and link two *people found so far* (clusters) when

- the evidence they share would be very unlikely by chance, measured as the expected
  number of coincidences: (records with this value) x (share of records with that one)
  ..., computed from frequencies in the batch, and
- the link is unambiguous: in the group being considered there are exactly two people
  (or, for the strictest rule, at most four), counted as clusters, not records, so a
  person who appears ten times still counts once.

The rules were found by ``evolab evolve`` on TSE candidate data (rounds 3, 4 and 6, see
``evolab/tse-candidates/README.md``) and rewritten here so that they count people
instead of records; the original candidates assumed each person appears at most twice.
Each link carries a readable reason.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations

from brmatch.text import jaro_winkler, name_similarity, phonetic

Find = Callable[[int], int]
Union = Callable[[int, int], None]

# Expected chance coincidences allowed by each rule (fixed by the evolved candidates).
RARE_NAME_ANY_DATE = 0.05  # identical name, 3 or 4 people, birth date agrees in 2 of 3 parts
RARE_NAME_ONE_PART = 0.02  # identical 3+-word name, birth date agrees in 1 part
# identical 3+-word name, no date part in common: (expected, maximum gap between birth years)
RARE_NAME_NO_PART = ((0.003, 5), (0.001, 10), (0.0003, 15))
SHARED_NAME_PART = 3e-4  # same first name and birth date, one more name part in common
FIRST_NAME_TYPO = 0.002  # same last name and birth date, first names one typo apart
BEST_PARTNER = 0.004  # same birth date, mutual best name match
SIMILAR = 0.92  # Jaro-Winkler for "one typo apart"
SIMILAR_FIRST = 0.9
MAX_PEOPLE_PER_BIRTH_DATE = 40
MIN_TYPO_LENGTH = 4
# Birth dates one typing slip apart (round 6): group -> (expected coincidences, name similarity)
DATE_SLIP = {
    "same first and last name": (0.05, 0.85),
    "first and last name sound alike": (0.5, 0.88),
    "same first name sound and birth year": (0.2, 0.9),
    "rare name part and birth year": (0.02, 0.88),
    "rare name part and birth day and month": (0.02, 0.88),
}
SAME_LAST_NAME_AND_BIRTH = (0.05, 0.9)  # exact birth date: (expected, name similarity)
RARE_PARTS = 2  # the rarest words of a name that open a group


@dataclass(frozen=True)
class BatchLink:
    left: int
    right: int
    rule: str
    outcome: str


def _date_parts(iso: str) -> tuple[str, str, str] | None:
    parts = iso.split("-")
    return (parts[2], parts[1], parts[0]) if len(parts) == 3 else None


def date_agreement(a: tuple[str, str, str], b: tuple[str, str, str]) -> int:
    """How many of day, month and year agree; a day/month swap in the same year counts as two."""
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    if agree < 2 and a[2] == b[2] and a[0] == b[1] and a[1] == b[0]:
        return 2
    return agree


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
    pa, pb = _date_parts(a), _date_parts(b)
    return bool(pa and pb and pa[2] == pb[2] and pa[0] == pb[1] and pa[1] == pb[0])


def _year_gap(a: tuple[str, str, str], b: tuple[str, str, str]) -> int:
    try:
        return abs(int(a[2]) - int(b[2]))
    except ValueError:
        return 99


class BatchRules:
    """Frequencies of one batch and the rules that use them."""

    def __init__(self, tokens: Sequence[tuple[str, ...]], births: Sequence[str]) -> None:
        self.tokens = tokens
        self.births = births
        self.dates = [_date_parts(b) if b else None for b in births]
        self.size = max(len(tokens), 1)
        self.token_counts: Counter[str] = Counter(t for name in tokens for t in set(name))
        self.birth_counts: Counter[str] = Counter(b for b in births if b)
        self.year_counts: Counter[str] = Counter(b[:4] for b in births if b)
        self.day_month_counts: Counter[str] = Counter(b[5:] for b in births if b)

    def share(self, token: str) -> float:
        return self.token_counts[token] / self.size

    def name_expectation(self, name: tuple[str, ...]) -> float:
        """Expected number of records carrying this exact combination of name words by chance."""
        expected = float(self.size)
        for token in name:
            expected *= self.share(token)
        return expected

    def run(self, find: Find, union: Union) -> list[BatchLink]:
        links: list[BatchLink] = []
        rules = (
            self._same_name,
            self._shared_name_part,
            self._first_name_typo,
            self._best_partner,
            self._date_slip,
            self._same_last_name_and_birth,
        )
        for rule in rules:
            for link in rule(find):
                if find(link.left) != find(link.right):
                    union(link.left, link.right)
                    links.append(link)
        return links

    @staticmethod
    def _people(members: Sequence[int], find: Find) -> dict[int, list[int]]:
        people: dict[int, list[int]] = defaultdict(list)
        for i in members:
            people[find(i)].append(i)
        return people

    def _same_name(self, find: Find) -> list[BatchLink]:
        """Identical names whose birth dates only partly agree (typos in the date)."""
        groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for i, name in enumerate(self.tokens):
            if len(name) >= 2 and self.dates[i]:
                groups[name].append(i)
        links = []
        for name, members in groups.items():
            people = self._people(members, find)
            if len(people) == 2:
                link = self._same_name_pair(name, *people.values())
                if link:
                    links.append(link)
            elif 3 <= len(people) <= 4 and len(name) >= 3:
                expected = self.name_expectation(name)
                if expected >= RARE_NAME_ANY_DATE:
                    continue
                for left, right in combinations(members, 2):
                    if find(left) != find(right) and self._agree(left, right) >= 2:
                        outcome = (
                            f"identical rare name ({expected:.4f} expected by chance) among "
                            f"{len(people)} people; birth date agrees in 2 of 3 parts"
                        )
                        links.append(BatchLink(left, right, "same_name", outcome))
        return links

    def _agree(self, i: int, j: int) -> int:
        a, b = self.dates[i], self.dates[j]
        return date_agreement(a, b) if a and b else -1

    def _same_name_pair(self, name: tuple[str, ...], left: list[int], right: list[int]) -> BatchLink | None:
        i, j = max(((i, j) for i in left for j in right), key=lambda p: self._agree(*p))
        agree = self._agree(i, j)
        a, b = self.dates[i], self.dates[j]
        assert a is not None  # members were chosen with a date
        assert b is not None
        unambiguous = "identical name, no one else in the batch has it"
        if agree >= 2:
            return BatchLink(i, j, "same_name", f"{unambiguous}; birth date agrees in 2 of 3 parts")
        if len(name) < 3:
            return None
        expected = self.name_expectation(name)
        rare = f"{unambiguous}; rare ({expected:.4f} expected by chance)"
        if agree == 1 and expected < RARE_NAME_ONE_PART:
            return BatchLink(i, j, "same_name", f"{rare}; birth date agrees in 1 part")
        if agree == 0:
            gap = _year_gap(a, b)
            if any(expected < bound and gap <= years for bound, years in RARE_NAME_NO_PART):
                return BatchLink(i, j, "same_name", f"{rare}; birth years {gap} apart")
        return None

    def _pairs_of_two_people(self, key: Callable[[int], object | None], find: Find) -> list[tuple[int, int]]:
        groups: dict[object, list[int]] = defaultdict(list)
        for i in range(len(self.tokens)):
            k = key(i)
            if k is not None:
                groups[k].append(i)
        pairs = []
        for members in groups.values():
            people = self._people(members, find)
            if len(people) == 2:
                left, right = people.values()
                pairs.append((left[0], right[0]))
        return pairs

    def _shared_name_part(self, find: Find) -> list[BatchLink]:
        """Same first name and birth date and another name part in common (surname partly changed)."""

        def key(i: int) -> object | None:
            name = self.tokens[i]
            return (self.births[i], name[0]) if len(name) >= 2 and self.births[i] else None

        links = []
        for i, j in self._pairs_of_two_people(key, find):
            shared = set(self.tokens[i][1:]) & set(self.tokens[j][1:])
            if not shared:
                continue
            rarest = min(self.share(t) for t in shared)
            expected = self.birth_counts[self.births[i]] * self.share(self.tokens[i][0]) * rarest
            if expected < SHARED_NAME_PART:
                outcome = (
                    "same first name and birth date, another name part in common, no one else "
                    f"with both ({expected:.5f} expected by chance)"
                )
                links.append(BatchLink(i, j, "shared_name_part", outcome))
        return links

    def _first_name_typo(self, find: Find) -> list[BatchLink]:
        """Same last name and birth date; first names one typo apart."""

        def key(i: int) -> object | None:
            name = self.tokens[i]
            return (self.births[i], name[-1]) if len(name) >= 2 and self.births[i] else None

        links = []
        for i, j in self._pairs_of_two_people(key, find):
            first_i, first_j = self.tokens[i][0], self.tokens[j][0]
            if first_i == first_j or min(len(first_i), len(first_j)) < MIN_TYPO_LENGTH:
                continue
            similarity = jaro_winkler(first_i, first_j)
            if first_i[-1] != first_j[-1] or similarity < SIMILAR:
                continue
            expected = self.birth_counts[self.births[i]] * self.share(self.tokens[i][-1])
            if expected < FIRST_NAME_TYPO:
                outcome = (
                    f"same last name and birth date, first names one typo apart ({similarity:.2f}), "
                    f"no one else with both ({expected:.4f} expected by chance)"
                )
                links.append(BatchLink(i, j, "first_name_typo", outcome))
        return links

    def _best_partner(self, find: Find) -> list[BatchLink]:
        """Same birth date and each other's only, and best, close name match."""
        by_birth: dict[str, list[int]] = defaultdict(list)
        for i, birth in enumerate(self.births):
            if birth and self.tokens[i]:
                by_birth[birth].append(i)
        links = []
        for birth, members in by_birth.items():
            people = self._people(members, find)
            if not 2 <= len(people) <= MAX_PEOPLE_PER_BIRTH_DATE:
                continue
            links += self._best_partners_on(birth, members, find)
        return links

    def _best_partners_on(self, birth: str, members: list[int], find: Find) -> list[BatchLink]:
        names = {i: " ".join(self.tokens[i]) for i in members}
        best: dict[int, tuple[float, int, int]] = {}  # person -> (similarity, record, partner record)
        partners: dict[int, set[int]] = defaultdict(set)
        for i, j in combinations(members, 2):
            person_i, person_j = find(i), find(j)
            if person_i == person_j:
                continue
            similarity = jaro_winkler(names[i], names[j])
            if similarity < SIMILAR:
                continue
            partners[person_i].add(person_j)
            partners[person_j].add(person_i)
            if similarity > best.get(person_i, (0.0, -1, -1))[0]:
                best[person_i] = (similarity, i, j)
            if similarity > best.get(person_j, (0.0, -1, -1))[0]:
                best[person_j] = (similarity, j, i)
        links = []
        for person, (similarity, i, j) in best.items():
            other = find(j)
            if person > other or best.get(other, (0.0, -1, -1))[2] == -1:
                continue
            if find(best[other][2]) != person or len(partners[person]) > 1 or len(partners[other]) > 1:
                continue
            name_i, name_j = self.tokens[i], self.tokens[j]
            same_first = name_i[0] == name_j[0]
            close_first = jaro_winkler(name_i[0], name_j[0]) >= SIMILAR_FIRST and name_i[-1] == name_j[-1]
            if not (same_first or close_first):
                continue
            expected = self.birth_counts[birth] * self.share(name_i[0]) * self.share(name_i[-1])
            if expected < BEST_PARTNER:
                outcome = (
                    f"same birth date, each other's only close name match ({similarity:.2f}; "
                    f"{expected:.4f} expected by chance)"
                )
                links.append(BatchLink(i, j, "best_partner", outcome))
        return links

    def _first_last_expectation(self, i: int, j: int) -> float:
        """Expected records sharing the more common first name and the more common last name."""
        a, b = self.tokens[i], self.tokens[j]
        first = max(self.token_counts[a[0]], self.token_counts[b[0]])
        last = max(self.token_counts[a[-1]], self.token_counts[b[-1]])
        return first * last / self.size

    def _two_people_groups(
        self, keys: Callable[[int], list[tuple[object, ...]]], find: Find
    ) -> Iterator[tuple[tuple[object, ...], list[int], list[int]]]:
        groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
        for i, name in enumerate(self.tokens):
            if len(name) >= 2 and self.births[i]:
                for key in keys(i):
                    groups[key].append(i)
        for key, members in groups.items():
            people = self._people(members, find)
            if len(people) == 2:
                left, right = people.values()
                yield key, left, right

    def _date_slip_keys(self, i: int) -> list[tuple[object, ...]]:
        name, birth = self.tokens[i], self.births[i]
        keys: list[tuple[object, ...]] = [
            ("same first and last name", name[0], name[-1]),
            ("first and last name sound alike", phonetic(name[0]), phonetic(name[-1])),
            ("same first name sound and birth year", phonetic(name[0]), birth[:4]),
        ]
        for rare in sorted(set(name), key=lambda t: (self.token_counts[t], t))[:RARE_PARTS]:
            keys.append(("rare name part and birth year", rare, birth[:4]))
            keys.append(("rare name part and birth day and month", rare, birth[5:]))
        return keys

    def _date_slip(self, find: Find) -> list[BatchLink]:
        """Close names whose birth dates differ by one typing slip, with no one else in the group."""
        links = []
        for key, left, right in self._two_people_groups(self._date_slip_keys, find):
            group = str(key[0])
            limit, floor = DATE_SLIP[group]
            pairs = [(i, j) for i in left for j in right if date_slip(self.births[i], self.births[j])]
            if not pairs:
                continue
            similarity, i, j = max((name_similarity(self.tokens[i], self.tokens[j]), i, j) for i, j in pairs)
            if similarity < floor:
                continue
            if group.startswith("rare"):
                counts = self.year_counts if group.endswith("year") else self.day_month_counts
                date_key = self.births[i][:4] if group.endswith("year") else self.births[i][5:]
                expected = self.token_counts[str(key[1])] * counts[date_key] / self.size
            else:
                expected = self._first_last_expectation(i, j)
            if expected < limit:
                outcome = (
                    f"birth dates one typing slip apart, names close ({similarity:.2f}); two people "
                    f"with the {group} in the batch ({expected:.4f} expected by chance)"
                )
                links.append(BatchLink(i, j, "date_slip", outcome))
        return links

    def _same_last_name_and_birth(self, find: Find) -> list[BatchLink]:
        """Same last name and birth date, close names, and no one else with both."""
        limit, floor = SAME_LAST_NAME_AND_BIRTH
        links = []

        def keys(i: int) -> list[tuple[object, ...]]:
            return [(self.tokens[i][-1], self.births[i])]

        for _, left, right in self._two_people_groups(keys, find):
            similarity, i, j = max(
                (name_similarity(self.tokens[i], self.tokens[j]), i, j) for i in left for j in right
            )
            if similarity < floor:
                continue
            expected = self._first_last_expectation(i, j)
            if expected < limit:
                outcome = (
                    f"same last name and birth date, names close ({similarity:.2f}), no one else "
                    f"with both ({expected:.4f} expected by chance)"
                )
                links.append(BatchLink(i, j, "same_last_name_and_birth", outcome))
        return links
