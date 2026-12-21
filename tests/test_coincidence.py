"""The coincidence model: what is too unlikely to be two people. Fictional data."""

import random
from collections.abc import Sequence

import pytest

from brmatch import deduplicate
from brmatch.coincidence import CoincidenceModel, date_slip

FIRST = ("ana", "maria", "jose", "joao", "paula", "pedro")
MIDDLE = ("aparecida", "jose", "carlos", "regina", "", "")
LAST = ("silva", "souza", "santos", "lima", "costa", "rocha")


def crowd(size: int, seed: int = 0) -> tuple[list[tuple[str, ...]], list[str]]:
    """People with common names, all different persons, and birth dates over 40 years."""
    rng = random.Random(seed)
    names, births = [], []
    for _ in range(size):
        words = (rng.choice(FIRST), rng.choice(MIDDLE), rng.choice(LAST), rng.choice(LAST))
        names.append(tuple(w for w in words if w))
        births.append(f"{rng.randrange(1950, 1990)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}")
    return names, births


def pairs(names: list[tuple[str, ...]], births: list[str], person: Sequence[int]) -> set[tuple[int, int]]:
    links = CoincidenceModel(names, births, person).links()
    return {(min(c.left, c.right), max(c.left, c.right)) for c in links}


def with_pair(a: tuple[str, str], b: tuple[str, str], size: int = 2000) -> bool:
    """Are ``a`` and ``b`` linked, in a batch where one person in ten appears twice?"""
    names, births = crowd(size)
    person = [i if i < size * 9 // 10 else i - size * 9 // 10 for i in range(size)]
    for name, birth in (a, b):
        person.append(len(names))
        names.append(tuple(name.split()))
        births.append(birth)
    return (size, size + 1) in pairs(names, births, person)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        # one wrong digit in the date and one typo in the name
        (("joaquina benedita prates", "1970-03-12"), ("joaquina benedta prates", "1970-03-13")),
        # one surname replaced, same birth date
        (("joaquina fagundes arruda", "1970-03-12"), ("joaquina prates arruda", "1970-03-12")),
        # a dropped name in the middle, day and month swapped
        (("joaquina clementina arruda", "1970-03-12"), ("joaquina rute clementina arruda", "1970-12-03")),
    ],
)
def test_rare_agreement_is_one_person(a: tuple[str, str], b: tuple[str, str]) -> None:
    assert with_pair(a, b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        # names so common that someone else fits
        (("maria silva", "1970-03-12"), ("maria silva", "1970-03-13")),
        # siblings: two different second given names
        (("ana aparecida clementino arruda", "1970-03-12"), ("ana regina clementino arruda", "1970-03-12")),
        # twins: similar first names, same birth date
        (("juliana clementina arruda", "1970-03-12"), ("luciana clementina arruda", "1970-03-12")),
        # dates that are not one slip apart
        (("joaquina clementina arruda", "1970-03-12"), ("joaquina clementina arruda", "1971-08-25")),
        # an unknown date proves nothing
        (("joaquina clementina arruda", "1970-03-12"), ("joaquina clementina arruda", "")),
    ],
)
def test_weak_or_contradictory_evidence_stays_apart(a: tuple[str, str], b: tuple[str, str]) -> None:
    assert not with_pair(a, b)


def test_a_crowd_of_strangers_is_left_alone() -> None:
    names, births = crowd(3000, seed=1)
    exact = {
        (i, j) for i, j in pairs(names, births, range(3000)) if (names[i], births[i]) != (names[j], births[j])
    }
    assert len(exact) <= 3  # about 4.5 million pairs


def test_a_person_with_unusually_many_records_needs_more_evidence() -> None:
    names, births = crowd(400)
    model = CoincidenceModel(names, births, range(len(names)))
    assert model.size_prior(1, 2) < 0.01  # nobody appears twice here
    twice = CoincidenceModel(names * 2, births * 2, [*range(400), *range(400)])
    assert twice.size_prior(1, 2) > 0.9
    assert twice.size_prior(2, 3) < 0.01


@pytest.mark.parametrize("size", [0, 1, 2, 3])
def test_tiny_batches(size: int) -> None:
    same = {"name": "Joaquina Prates", "birth_date": "12/03/1970"}
    assert len(deduplicate([dict(same) for _ in range(size)]).clusters) == size
    assert CoincidenceModel([("ana", "prates")] * size, [""] * size, range(size)).links() == []


def test_the_link_says_how_unlikely_it_is() -> None:
    names, births = crowd(1500)
    records = [{"name": " ".join(n), "birth_date": b} for n, b in zip(names, births, strict=True)]
    records += [
        {"name": "Joaquina Clementina Prates", "birth_date": "1970-03-12"},
        {"name": "Joaquina Clementina Arruda", "birth_date": "1970-03-21"},
    ]
    result = deduplicate(records)
    for link in result.links:
        if link.rule == "coincidence":
            assert "expected to match by chance" in link.evidence[-1].outcome
    assert date_slip("1970-03-12", "1970-03-21")
