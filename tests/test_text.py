import pytest

from brmatch import name_similarity, normalize_name, normalize_street, phonetic
from brmatch.text import house_number, jaro_winkler, name_tokens, street_core, tokens_match


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Luiz", "Luís"),
        ("Thiago", "Tiago"),
        ("Sousa", "Souza"),
        ("Rafael", "Raphael"),
        ("Jéssica", "Jessika"),
        ("Kátia", "Cátia"),
        ("Isabel", "Izabel"),
        ("Gonçalves", "Goncalves"),
        ("Wagner", "Vagner"),
    ],
)
def test_phonetic_variants_collide(a: str, b: str) -> None:
    assert phonetic(a) == phonetic(b)


@pytest.mark.parametrize(("a", "b"), [("Maria", "Mario"), ("Luciana", "Luciano"), ("Silva", "Santos")])
def test_phonetic_keeps_different_names_apart(a: str, b: str) -> None:
    assert phonetic(a) != phonetic(b)


def test_phonetic_edge_cases() -> None:
    assert phonetic("") == ""
    assert phonetic("A") == "a"
    assert phonetic("H") == phonetic("Hh") == "h"


def test_name_tokens_drop_particles_and_suffixes_and_reorder_surname_first() -> None:
    assert name_tokens("José Carlos de Oliveira Filho") == ["jose", "carlos", "oliveira"]
    assert name_tokens("SILVA, Maria Aparecida") == ["maria", "aparecida", "silva"]
    assert normalize_name("  MARIA  DA  SILVA ") == "maria silva"


@pytest.mark.parametrize(
    ("a", "b", "low"),
    [
        ("Maria A. Silva", "Maria Aparecida da Silva", 0.95),
        ("Jose Carlos Oliveira", "José Carlos de Oliveira Filho", 0.95),
        ("SILVA, MARIA", "Maria da Silva", 0.95),
        ("Thiago Souza", "Tiago Sousa", 0.9),
    ],
)
def test_same_person_names_score_high(a: str, b: str, low: float) -> None:
    assert name_similarity(name_tokens(a), name_tokens(b)) >= low


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("João Pereira", "Pedro Pereira"),
        ("Maria Aparecida da Silva", "Mario Aparecido da Silva"),
        ("Ana Costa", "Ana Ribeiro"),
    ],
)
def test_different_people_score_low(a: str, b: str) -> None:
    assert name_similarity(name_tokens(a), name_tokens(b)) < 0.7


def test_name_similarity_edge_cases() -> None:
    assert name_similarity([], ["maria"]) == 0.0
    assert name_similarity(["maria"], ["maria", "silva"]) == pytest.approx(0.8)


def test_tokens_match_initials_and_typos() -> None:
    assert tokens_match("a", "aparecida") == 0.85
    assert tokens_match("fernandes", "fernandez") > 0.9
    assert tokens_match("carlos", "paulo") == 0.0


def test_jaro_winkler() -> None:
    assert jaro_winkler("martha", "marhta") == pytest.approx(0.961, abs=1e-3)
    assert jaro_winkler("", "abc") == 0.0
    assert jaro_winkler("abc", "xyz") == 0.0
    assert jaro_winkler("same", "same") == 1.0


def test_streets_and_numbers() -> None:
    assert normalize_street("R. Dr. João Pessoa, nº 12") == "rua doutor joao pessoa 12"
    assert normalize_street("Av. Pres. Vargas") == "avenida presidente vargas"
    assert street_core("Av. Sete de Setembro") == street_core("Rua Sete de Setembro") == "sete setembro"
    assert house_number("nº 0123") == "123"
    assert house_number("s/n") == ""
