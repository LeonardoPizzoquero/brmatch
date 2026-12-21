from collections import Counter

import pytest

from brmatch import GeneratorConfig, generate_people, pairwise_scores, validate
from brmatch.synthetic import FIELDS, profile_fields, profile_names


def test_generation_is_deterministic_and_complete() -> None:
    config = GeneratorConfig(entities=200, seed=7)
    first, second = generate_people(config), generate_people(config)
    assert first == second
    assert set(first[0]) == set(FIELDS)
    assert len({r["entity_id"] for r in first}) == 200
    assert [r["record_id"] for r in first] == [str(i) for i in range(len(first))]


def test_duplicates_follow_the_requested_rate() -> None:
    records = generate_people(GeneratorConfig(entities=1000, duplicate_rate=0.3, max_duplicates=1, seed=1))
    people_with_duplicates = sum(1 for n in Counter(r["entity_id"] for r in records).values() if n > 1)
    assert 0.25 < people_with_duplicates / 1000 < 0.35


def test_original_cpfs_are_valid() -> None:
    records = generate_people(GeneratorConfig(entities=100, duplicate_rate=0.0, seed=3))
    assert all(validate("cpf", r["cpf"]).valid for r in records)


def test_shifted_profile_corrupts_more() -> None:
    standard = generate_people(GeneratorConfig(entities=2000, profile="standard", seed=5))
    shifted = generate_people(GeneratorConfig(entities=2000, profile="shifted", seed=5))

    def missing_cpf_share(records: list[dict[str, str]]) -> float:
        return sum(1 for r in records if not r["cpf"]) / len(records)

    assert missing_cpf_share(shifted) > missing_cpf_share(standard)


def test_profiles_are_listed() -> None:
    assert profile_names() == ["standard", "shifted"]
    assert "nickname" in profile_fields()


def test_unknown_profile() -> None:
    with pytest.raises(ValueError, match="unknown profile"):
        generate_people(GeneratorConfig(profile="chaotic"))


def test_pairwise_scores() -> None:
    truth = ["a", "a", "b", "b", "c"]
    perfect = pairwise_scores([1, 1, 2, 2, 3], truth)
    assert (perfect.precision, perfect.recall, perfect.f1) == (1.0, 1.0, 1.0)
    merged = pairwise_scores([1, 1, 1, 1, 1], truth)
    assert merged.recall == 1.0
    assert merged.precision == 0.2
    singletons = pairwise_scores([1, 2, 3, 4, 5], truth)
    assert singletons.recall == 0.0
    assert singletons.f1 == 0.0
    with pytest.raises(ValueError, match="same length"):
        pairwise_scores([1], truth)
