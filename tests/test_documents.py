import pytest

from brmatch import normalize_cep, normalize_email, normalize_phone, parse_date, validate
from brmatch.documents import cnpj_check_digits, cpf_check_digits, format_cep


@pytest.mark.parametrize("value", ["529.982.247-25", "52998224725", " 529 982 247 25 "])
def test_valid_cpf_in_any_format(value: str) -> None:
    result = validate("cpf", value)
    assert result.valid
    assert result.normalized == "52998224725"
    assert result.formatted == "529.982.247-25"


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("529.982.247-26", "check digits"),
        ("111.111.111-11", "repeated"),
        ("1234", "expected 11 digits"),
    ],
)
def test_invalid_cpf(value: str, reason: str) -> None:
    result = validate("cpf", value)
    assert not result.valid
    assert reason in result.reason
    assert result.formatted == ""


@pytest.mark.parametrize(
    "value",
    [
        "11.222.333/0001-81",  # numeric
        "12.ABC.345/01DE-35",  # alphanumeric example published by the Receita Federal
        "12abc34501de35",  # lowercase, no punctuation
    ],
)
def test_valid_cnpj(value: str) -> None:
    assert validate("cnpj", value).valid


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("12.ABC.345/01DE-34", "check digits do not match"),
        ("12.ABC.345/01DE-3X", "must be numeric"),
        ("00.000.000/0000-00", "repeated"),
        ("123", "expected 14"),
    ],
)
def test_invalid_cnpj(value: str, reason: str) -> None:
    result = validate("cnpj", value)
    assert not result.valid
    assert reason in result.reason


def test_check_digit_helpers() -> None:
    assert cpf_check_digits("529982247") == "25"
    assert cnpj_check_digits("12ABC34501DE") == "35"


def test_unknown_document_kind() -> None:
    with pytest.raises(ValueError, match="unknown document kind"):
        validate("rg", "123")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("(11) 98765-4321", "+5511987654321"),
        ("+55 11 98765-4321", "+5511987654321"),
        ("11 8765-4321", "+5511987654321"),  # old mobile format: ninth digit added back
        ("011 3456-7890", "+551134567890"),  # trunk zero, landline
        ("98765-4321", ""),  # no area code
        ("(01) 98765-4321", ""),  # invalid area code
        ("(11) 81234-5678", ""),  # 9-digit number not starting with 9
    ],
)
def test_normalize_phone(value: str, expected: str) -> None:
    assert normalize_phone(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("31/12/1990", "1990-12-31"),
        ("1990-12-31", "1990-12-31"),
        ("19901231", "1990-12-31"),
        ("1/2/2000", "2000-02-01"),
        ("31/02/1990", ""),
        ("yesterday", ""),
    ],
)
def test_parse_date(value: str, expected: str) -> None:
    assert parse_date(value) == expected


def test_cep_and_email() -> None:
    assert normalize_cep("01310-100") == "01310100"
    assert format_cep("01310100") == "01310-100"
    assert normalize_cep("1310-100") == ""
    assert normalize_email("  Maria.Silva@Gmail.COM ") == "maria.silva@gmail.com"
    assert normalize_email("not an email") == ""
