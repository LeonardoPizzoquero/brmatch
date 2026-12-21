"""Brazilian identifiers and contact fields: validation, normalization, formatting.

* CPF: 11 digits, two mod-11 check digits; repeated-digit numbers are invalid.
* CNPJ: 14 characters. Since 2026 the first 12 may be letters or digits
  (alphanumeric CNPJ); check digits stay numeric. Each character counts as
  ``ord(char) - 48``, so digits keep their value and ``A`` counts as 17.
* Phone: Brazilian numbers normalized to E.164 (``+55`` + area code + number).
* CEP: 8 digits.
* Dates: ISO ``YYYY-MM-DD`` from the formats people actually type.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

CPF_LENGTH = 11
CNPJ_LENGTH = 14
CEP_LENGTH = 8
COUNTRY_CODE = "55"
MOBILE_LENGTH = 9
LANDLINE_LENGTH = 8

_CPF_WEIGHTS_1 = list(range(10, 1, -1))
_CPF_WEIGHTS_2 = list(range(11, 1, -1))
_CNPJ_WEIGHTS_1 = [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
_CNPJ_WEIGHTS_2 = [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
_CNPJ_BASE = re.compile(r"^[0-9A-Z]{12}$")
_DATE_PATTERNS = (
    (re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$"), ("year", "month", "day")),
    (re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})$"), ("day", "month", "year")),
    (re.compile(r"^(\d{4})(\d{2})(\d{2})$"), ("year", "month", "day")),
)


@dataclass(frozen=True)
class Validation:
    """Outcome of validating a document number."""

    kind: str
    value: str  # the raw input
    normalized: str  # canonical form without punctuation ("" if unusable)
    valid: bool
    formatted: str  # human-readable form ("" if invalid)
    reason: str  # why it is invalid ("" if valid)


def only_digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _mod11_digit(values: list[int], weights: list[int]) -> int:
    remainder = sum(v * w for v, w in zip(values, weights, strict=True)) % 11
    return 0 if remainder < 2 else 11 - remainder


def cpf_check_digits(base: str) -> str:
    """The two check digits for the first nine digits of a CPF."""
    digits = [int(d) for d in base]
    first = _mod11_digit(digits, _CPF_WEIGHTS_1)
    second = _mod11_digit([*digits, first], _CPF_WEIGHTS_2)
    return f"{first}{second}"


def validate_cpf(value: str) -> Validation:
    digits = only_digits(value)
    if len(digits) != CPF_LENGTH:
        return Validation("cpf", value, digits, False, "", f"expected 11 digits, got {len(digits)}")
    if len(set(digits)) == 1:
        return Validation("cpf", value, digits, False, "", "repeated digits are not a valid CPF")
    if cpf_check_digits(digits[:9]) != digits[9:]:
        return Validation("cpf", value, digits, False, "", "check digits do not match")
    formatted = f"{digits[:3]}.{digits[3:6]}.{digits[6:9]}-{digits[9:]}"
    return Validation("cpf", value, digits, True, formatted, "")


def _cnpj_values(chars: str) -> list[int]:
    return [ord(c) - 48 for c in chars]


def cnpj_check_digits(base: str) -> str:
    """The two check digits for the first twelve characters of a CNPJ (numeric or alphanumeric)."""
    values = _cnpj_values(base)
    first = _mod11_digit(values, _CNPJ_WEIGHTS_1)
    second = _mod11_digit([*values, first], _CNPJ_WEIGHTS_2)
    return f"{first}{second}"


def validate_cnpj(value: str) -> Validation:
    compact = re.sub(r"[^0-9A-Za-z]", "", value).upper()
    if len(compact) != CNPJ_LENGTH:
        return Validation("cnpj", value, compact, False, "", f"expected 14 characters, got {len(compact)}")
    base, check = compact[:12], compact[12:]
    if not _CNPJ_BASE.match(base) or not check.isdigit():
        return Validation("cnpj", value, compact, False, "", "check digits must be numeric")
    if len(set(compact)) == 1:
        return Validation("cnpj", value, compact, False, "", "repeated characters are not a valid CNPJ")
    if cnpj_check_digits(base) != check:
        return Validation("cnpj", value, compact, False, "", "check digits do not match")
    formatted = f"{compact[:2]}.{compact[2:5]}.{compact[5:8]}/{compact[8:12]}-{compact[12:]}"
    return Validation("cnpj", value, compact, True, formatted, "")


def normalize_phone(value: str) -> str:
    """E.164 form of a Brazilian phone number, or "" if it cannot be one.

    Accepts country code, area code in parentheses, separators, a trunk ``0``
    and old 8-digit mobile numbers (the leading 9 is added back).
    """
    area_in_parentheses = re.search(r"\((\d{2,3})\)", value)
    if area_in_parentheses:  # "(11) 9..." or "(011) 9...": trust the written area code
        area_text = area_in_parentheses.group(1)
        area_text = area_text[1:] if len(area_text) == 3 and area_text[0] == "0" else area_text
        digits = area_text + only_digits(value[area_in_parentheses.end() :])
    else:
        digits = only_digits(value)
        if digits.startswith(COUNTRY_CODE) and len(digits) in (12, 13):
            digits = digits[2:]
        elif digits.startswith("0"):
            digits = digits[1:]  # trunk prefix
    if len(digits) not in (10, 11):
        return ""
    area, number = digits[:2], digits[2:]
    if area[0] == "0" or area[1] == "0":
        return ""
    if len(number) == LANDLINE_LENGTH and number[0] in "6789":
        number = "9" + number  # mobile number written before the ninth digit was added
    if len(number) == MOBILE_LENGTH and number[0] != "9":
        return ""
    return f"+{COUNTRY_CODE}{area}{number}"


def normalize_cep(value: str) -> str:
    digits = only_digits(value)
    return digits if len(digits) == CEP_LENGTH else ""


def format_cep(value: str) -> str:
    cep = normalize_cep(value)
    return f"{cep[:5]}-{cep[5:]}" if cep else ""


def parse_date(value: str) -> str:
    """ISO date (YYYY-MM-DD) from ISO, Brazilian (DD/MM/YYYY) or compact input; "" if invalid."""
    text = value.strip()
    for pattern, order in _DATE_PATTERNS:
        match = pattern.match(text)
        if match:
            parts = dict(zip(order, (int(g) for g in match.groups()), strict=True))
            try:
                return date(parts["year"], parts["month"], parts["day"]).isoformat()
            except ValueError:
                return ""
    return ""


def normalize_email(value: str) -> str:
    email = value.strip().lower()
    return email if re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", email) else ""


VALIDATORS = {"cpf": validate_cpf, "cnpj": validate_cnpj}


def validate(kind: str, value: str) -> Validation:
    try:
        return VALIDATORS[kind.lower()](value)
    except KeyError:
        raise ValueError(f"unknown document kind {kind!r}; choose one of {', '.join(VALIDATORS)}") from None
