import pytest

from brmatch import GeneratorConfig, canonicalize, compare, deduplicate, generate_people, pairwise_scores
from brmatch.matching import canonical_column, cluster_by_key

MARIA = {
    "name": "Maria Aparecida da Silva",
    "cpf": "529.982.247-25",
    "birth_date": "12/03/1985",
    "phone": "(11) 98765-4321",
    "email": "maria.silva@gmail.com",
    "street": "Rua Sete de Setembro",
    "number": "120",
    "cep": "01310-100",
}


def fields(comparison_evidence: list[object]) -> set[str]:
    return {e.field for e in comparison_evidence}  # type: ignore[attr-defined]


def test_portuguese_headers_are_recognized() -> None:
    assert canonical_column("Data de Nascimento") == "birth_date"
    assert canonical_column("Nome Completo") == "name"
    assert canonical_column("UF") == "state"
    assert canonical_column("whatever") is None
    record = canonicalize({"Nome": "Ana", "Telefone": "", "Bairro": "Centro", "extra": "x"})
    assert record == {"name": "Ana", "neighborhood": "Centro"}
    assert canonicalize({"cliente": "Ana"}, mapping={"name": "cliente"}) == {"name": "Ana"}


def test_same_person_with_drifted_record_matches() -> None:
    other = {
        "nome": "MARIA A. SILVA",
        "cpf": "52998224725",
        "data_nascimento": "1985-03-12",
        "celular": "+55 11 8765-4321",
        "logradouro": "R. Sete de Setembro",
        "numero": "nº 120",
    }
    result = compare(MARIA, other)
    assert result.match
    assert {"cpf", "name", "birth_date", "phone", "address"} <= fields(result.evidence)


def test_two_valid_cpfs_mean_different_people() -> None:
    other = {**MARIA, "cpf": "111.444.777-35"}
    result = compare(MARIA, other)
    assert not result.match
    assert any(e.field == "cpf" and e.points < 0 for e in result.evidence)


def test_household_member_is_not_merged() -> None:
    sibling = {
        "name": "João Carlos da Silva",
        "birth_date": "02/09/1988",
        "street": MARIA["street"],
        "number": MARIA["number"],
        "cep": MARIA["cep"],
    }
    assert not compare(MARIA, sibling).match


def test_birth_typo_counts_only_for_identical_names() -> None:
    a = {"name": "Maria Aparecida da Silva", "birth_date": "12/03/1985"}
    typo = compare(a, {"name": "MARIA APARECIDA DA SILVA", "birth_date": "12/08/1985"})
    assert typo.match
    assert "one digit apart, identical names (typo)" in [e.outcome for e in typo.evidence]
    homonym = compare(a, {"name": "Maria da Silva", "birth_date": "12/08/1985"})
    assert not homonym.match


def test_precise_blocking_keys_survive_huge_name_blocks() -> None:
    twins_of_maria = [{"name": "Maria Silva", "birth_date": f"01/01/{1950 + i % 40}"} for i in range(200)]
    pair = [
        {"name": "Maria Silva", "birth_date": "07/07/1977"},
        {"name": "MARIA SILVA", "birth_date": "1977-07-07"},
    ]
    result = deduplicate([*twins_of_maria, *pair])
    assert result.clusters[-1] == result.clusters[-2]


def test_surname_change_needs_a_rare_combination_in_the_batch() -> None:
    married = [
        {"name": "Joana Darc Ferreira", "birth_date": "05/06/1980"},
        {"name": "Joana Darc Albuquerque", "birth_date": "05/06/1980"},
    ]
    assert not compare(*married).match  # pairwise, without batch statistics: too risky
    crowd = [{"name": f"Pessoa {i} Silva", "birth_date": f"{1 + i % 28:02d}/03/1970"} for i in range(6000)]
    result = deduplicate([*married, *crowd])
    assert result.clusters[0] == result.clusters[1]
    explanation = [link for link in result.links if (link.left, link.right) == (0, 1)]
    assert explanation


def test_common_given_names_on_a_common_birthday_are_not_merged() -> None:
    same_day = [
        {"name": f"Maria Jose {surname}", "birth_date": "01/01/1970"} for surname in ("Silva", "Souza")
    ]
    crowd = [{"name": f"Maria Jose X{i} Y", "birth_date": "01/01/1970"} for i in range(30)]
    result = deduplicate([*same_day, *crowd])
    assert result.clusters[0] != result.clusters[1]


@pytest.mark.parametrize(
    ("change", "outcome"),
    [
        ({"cpf": "529.982.247-35"}, "one digit apart (typo)"),
        ({"birth_date": "03/12/1985"}, "day and month swapped"),
        ({"email": "maria.silva@hotmail.com"}, "same user, other provider"),
    ],
)
def test_partial_evidence(change: dict[str, str], outcome: str) -> None:
    result = compare(MARIA, {**MARIA, **change})
    assert outcome in [e.outcome for e in result.evidence]
    assert result.match


def test_comparison_is_explainable() -> None:
    data = compare(MARIA, MARIA).to_dict()
    assert data["match"]
    assert data["score"] == sum(e["points"] for e in data["evidence"])


def test_deduplicate_beats_baselines_on_synthetic_data() -> None:
    records = generate_people(GeneratorConfig(entities=600, seed=11))
    truth = [r["entity_id"] for r in records]
    result = deduplicate(records)
    ours = pairwise_scores(result.clusters, truth)
    assert ours.f1 > 0.95
    assert ours.f1 > pairwise_scores(cluster_by_key(records, "cpf"), truth).f1
    assert ours.f1 > pairwise_scores(cluster_by_key(records, "name"), truth).f1
    assert result.cluster_count < len(records)
    assert all(link.score >= 6 for link in result.links)


def test_cluster_by_key_rejects_unknown_key() -> None:
    with pytest.raises(ValueError, match="unsupported key"):
        cluster_by_key([MARIA], "phone")


@pytest.mark.parametrize("name", ["Maria H", "H Silva", "Ana Hh", "H", "", "?", "D'", "Ñ Ç"])
def test_deduplicate_survives_odd_names(name: str) -> None:
    """Regression: a first or last name made only of silent h crashed the whole batch."""
    odd = {"name": name, "birth_date": "01/02/1980"}
    result = deduplicate([odd, {"name": "Jose Lima", "birth_date": "03/04/1970"}])
    assert result.clusters[0] != result.clusters[1]
