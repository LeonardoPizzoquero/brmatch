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
