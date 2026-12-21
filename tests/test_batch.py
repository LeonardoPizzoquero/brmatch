"""Batch rules: rarity and ambiguity, counted in people (clusters), not records. Fictional data."""

from brmatch import deduplicate
from brmatch.batch import date_agreement
from brmatch.coincidence import date_slip

# Distinct fictional people with rare, unrelated names: they give the batch realistic frequencies.
CROWD = [
    {
        "name": f"Pessoa{i} Sobrenome{i} Final{i}",
        "birth_date": f"{1 + i % 28:02d}/{1 + i % 12:02d}/{1940 + i % 60}",
    }
    for i in range(1000)
]


def linked(result: object, rule: str) -> bool:
    return any(link.rule == rule for link in result.links)  # type: ignore[attr-defined]


def test_date_agreement_counts_parts_and_swaps() -> None:
    assert date_agreement(("12", "03", "1970"), ("12", "03", "1970")) == 3
    assert date_agreement(("12", "03", "1970"), ("13", "03", "1970")) == 2
    assert date_agreement(("12", "03", "1970"), ("03", "12", "1970")) == 2
    assert date_agreement(("12", "03", "1970"), ("01", "01", "1971")) == 0


def test_identical_name_with_a_date_typo_is_linked() -> None:
    pair = [
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"},
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1985"},
    ]
    result = deduplicate([*pair, *CROWD])
    assert result.clusters[0] == result.clusters[1]
    link = next(link for link in result.links if link.rule == "same_name")
    assert "2 of 3" in link.evidence[-1].outcome
    assert link.score < 6.0  # the pair alone would not reach the threshold


def test_people_are_counted_not_records() -> None:
    """A person seen three times with the same data plus one record with a date typo: two
    clusters, so the link is unambiguous, even though four records share the name."""
    same = {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"}
    typo = {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1985"}
    result = deduplicate([same, dict(same), dict(same), typo, *CROWD])
    assert len(set(result.clusters[:4])) == 1


def test_a_name_shared_by_several_people_is_ambiguous() -> None:
    homonyms = [
        {"name": "Maria Silva Santos", "birth_date": "12/03/1970"},
        {"name": "Maria Silva Santos", "birth_date": "12/03/1985"},
        {"name": "Maria Silva Santos", "birth_date": "12/08/1962"},
        {"name": "Maria Silva Santos", "birth_date": "01/01/1990"},
        {"name": "Maria Silva Santos", "birth_date": "05/05/1955"},
    ]
    crowd = [{"name": f"Maria Silva Santos{i}", "birth_date": "01/02/1960"} for i in range(50)]
    result = deduplicate([*homonyms, *crowd, *CROWD])
    assert len(set(result.clusters[:5])) == 5


def test_rules_can_be_turned_off() -> None:
    pair = [
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"},
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1985"},
    ]
    result = deduplicate([*pair, *CROWD], batch_rules=False)
    assert result.clusters[0] != result.clusters[1]


def test_rare_name_with_one_date_part_needs_rarity() -> None:
    pair = [
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"},
        {"name": "Joaquina Benedita Prates", "birth_date": "15/07/1970"},
    ]
    assert linked(deduplicate([*pair, *CROWD]), "same_name")
    common = [
        {"name": "Maria Jose Silva", "birth_date": "12/03/1970"},
        {"name": "Maria Jose Silva", "birth_date": "15/07/1970"},
    ]
    crowd = [{"name": f"Maria Jose Silva{i} Z{i}", "birth_date": "01/02/1960"} for i in range(400)]
    crowd += [{"name": f"Ana{i} Silva", "birth_date": "01/02/1961"} for i in range(400)]
    result = deduplicate([*common, *crowd])
    assert result.clusters[0] != result.clusters[1]


def test_rare_name_with_close_birth_years_is_linked() -> None:
    pair = [
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"},
        {"name": "Joaquina Benedita Prates", "birth_date": "21/08/1972"},
    ]
    result = deduplicate([*pair, *CROWD])
    assert result.clusters[0] == result.clusters[1]
    assert "years 2 apart" in result.links[-1].evidence[-1].outcome


def test_rare_name_among_three_people_links_matching_dates() -> None:
    three = [
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"},
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1985"},
        {"name": "Joaquina Benedita Prates", "birth_date": "01/10/1990"},
    ]
    result = deduplicate([*three, *CROWD])
    assert result.clusters[0] == result.clusters[1] != result.clusters[2]
    assert (
        "among 3 people"
        in next(link for link in result.links if link.rule == "same_name").evidence[-1].outcome
    )


def test_surname_partly_changed() -> None:
    pair = [
        {"name": "Josefa Clementina Arruda Bastos", "birth_date": "09/09/1966"},
        {"name": "Josefa Bastos Moreira", "birth_date": "09/09/1966"},
    ]
    result = deduplicate([*pair, *CROWD])
    assert result.clusters[0] == result.clusters[1]
    assert linked(result, "shared_name_part")


def test_first_name_typo() -> None:
    pair = [
        {"name": "Valdirene Prates", "birth_date": "09/09/1966"},
        {"name": "Valdilene Prates", "birth_date": "09/09/1966"},
    ]
    result = deduplicate([*pair, *CROWD])
    assert result.clusters[0] == result.clusters[1]
    assert linked(result, "first_name_typo") or linked(result, "pairwise")


def test_best_partner_on_the_same_birth_date() -> None:
    pair = [
        {"name": "Benedita Clementina Prates", "birth_date": "09/09/1966"},
        {"name": "Benedita Clementinha Pratis", "birth_date": "09/09/1966"},
    ]
    result = deduplicate([*pair, *CROWD])
    assert result.clusters[0] == result.clusters[1]


def test_date_slip_detects_one_typing_slip() -> None:
    assert date_slip("1970-03-12", "1970-03-13")  # one digit
    assert date_slip("1970-03-12", "1970-03-21")  # neighbours swapped
    assert date_slip("1970-03-12", "1970-12-03")  # day and month swapped
    assert not date_slip("1970-03-12", "1970-03-12")
    assert not date_slip("1970-03-12", "1971-04-12")  # two separate digits
    assert not date_slip("1970-03-12", "")


def test_close_names_with_a_date_slip_are_linked() -> None:
    pair = [
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"},
        {"name": "Joaquina Benedta Prates", "birth_date": "21/03/1970"},
    ]
    result = deduplicate([*pair, *CROWD])
    assert result.clusters[0] == result.clusters[1]
    link = next(link for link in result.links if link.rule == "coincidence")
    assert "typing slip" in link.evidence[-1].outcome


def test_date_slip_needs_close_names() -> None:
    pair = [
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"},
        {"name": "Marcolina Benedita Prates", "birth_date": "21/03/1970"},
    ]
    result = deduplicate([*pair, *CROWD])
    assert result.clusters[0] != result.clusters[1]


def test_three_versions_of_one_rare_name_are_one_person() -> None:
    trio = [
        {"name": "Joaquina Benedita Prates", "birth_date": "12/03/1970"},
        {"name": "Joaquina Benedta Prates", "birth_date": "21/03/1970"},
        {"name": "Joaquina Bendita Prates", "birth_date": "13/03/1970"},
    ]
    result = deduplicate([*trio, *CROWD])
    assert len(set(result.clusters[:3])) == 1


def test_same_last_name_and_birth_with_close_names() -> None:
    pair = [
        {"name": "Clementina Josefa Arruda", "birth_date": "09/09/1966"},
        {"name": "Clementina Jozefa Arruda", "birth_date": "09/09/1966"},
    ]
    result = deduplicate([*pair, *CROWD])
    assert result.clusters[0] == result.clusters[1]
