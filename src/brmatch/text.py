"""Text normalization for Brazilian names and addresses, a Portuguese phonetic
key, and string similarity measures (pure Python)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache

NAME_PARTICLES = frozenset({"da", "de", "do", "das", "dos", "e", "d"})
NAME_SUFFIXES = frozenset({"filho", "filha", "neto", "neta", "junior", "jr", "sobrinho", "segundo"})

# Street-type abbreviations as written on Brazilian forms -> canonical word.
STREET_TYPES = {
    "r": "rua",
    "rua": "rua",
    "av": "avenida",
    "ave": "avenida",
    "avenida": "avenida",
    "tv": "travessa",
    "trav": "travessa",
    "travessa": "travessa",
    "al": "alameda",
    "alameda": "alameda",
    "pc": "praca",
    "pca": "praca",
    "praca": "praca",
    "rod": "rodovia",
    "rodovia": "rodovia",
    "estr": "estrada",
    "est": "estrada",
    "estrada": "estrada",
}
ADDRESS_WORDS = {
    "dr": "doutor",
    "prof": "professor",
    "pres": "presidente",
    "mal": "marechal",
    "gen": "general",
    "cel": "coronel",
    "sen": "senador",
    "sta": "santa",
    "sto": "santo",
    "s": "sao",
    "n": "",
    "no": "",
    "num": "",
    "numero": "",
}

_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def simplify(text: str) -> str:
    """Lowercase, no accents, punctuation replaced by spaces, single spaces."""
    text = strip_accents(text).lower().replace("º", " ").replace("ª", " ")
    return _SPACES.sub(" ", _NON_ALNUM.sub(" ", text)).strip()


def name_tokens(name: str) -> list[str]:
    """Meaningful tokens of a person's name: no particles (da, dos...) or suffixes (Filho, Junior).
    'SILVA, Maria Aparecida' is read as 'Maria Aparecida Silva'."""
    if name.count(",") == 1:
        surname, given = name.split(",")
        name = f"{given} {surname}"
    return [t for t in simplify(name).split() if t not in NAME_PARTICLES and t not in NAME_SUFFIXES]


def normalize_name(name: str) -> str:
    return " ".join(name_tokens(name))


def normalize_street(street: str) -> str:
    """Canonical street: expanded street type and common abbreviations, no 'nº'."""
    tokens = simplify(street).split()
    out: list[str] = []
    for i, token in enumerate(tokens):
        if i == 0 and token in STREET_TYPES:
            out.append(STREET_TYPES[token])
        else:
            expanded = ADDRESS_WORDS.get(token, token)
            if expanded:
                out.append(expanded)
    return " ".join(out)


def street_core(street: str) -> str:
    """Street name without its type ('rua', 'avenida'...), for comparing 'R. X' with 'Avenida X'."""
    tokens = normalize_street(street).split()
    if tokens and tokens[0] in STREET_TYPES.values():
        tokens = tokens[1:]
    return " ".join(t for t in tokens if t not in NAME_PARTICLES)


def house_number(value: str) -> str:
    match = re.search(r"\d+", value)
    return match.group(0).lstrip("0") if match else ""


# Ordered rewrite rules for the phonetic key. Applied to accent-free lowercase text.
_PHONETIC_RULE_SOURCE: Sequence[tuple[str, str]] = (
    (r"ph", "f"),
    (r"lh", "li"),
    (r"nh", "ni"),
    (r"ch|sh|x", "x"),
    (r"sc([ei])", r"s\1"),
    (r"ç", "s"),
    (r"qu([ei])", r"k\1"),
    (r"q", "k"),
    (r"gu([ei])", r"g\1"),
    (r"c([ei])", r"s\1"),
    (r"c", "k"),
    (r"g([ei])", r"j\1"),
    (r"y", "i"),
    (r"w", "v"),
    (r"z", "s"),
    (r"([aeiou])s([aeiou])", r"\1z\2"),
    (r"h", ""),
    (r"n$", "m"),
    (r"l$", "u"),
    (r"(.)\1+", r"\1"),
)
_PHONETIC_RULES = tuple((re.compile(pattern), replacement) for pattern, replacement in _PHONETIC_RULE_SOURCE)


@lru_cache(maxsize=65536)
def phonetic(word: str) -> str:
    """Phonetic key for a Portuguese word, so that 'Luiz'/'Luís', 'Thiago'/'Tiago',
    'Sousa'/'Souza' and 'Rafael'/'Raphael' collide.

    The key is the first letter, the consonants, and the final vowel: the final
    vowel usually marks gender, so 'Maria' and 'Mario' stay apart. Rules are
    inspired by BuscaBR-style transcription; not an implementation of a published standard."""
    text = re.sub(r"[^a-z]", "", strip_accents(word).lower())
    if not text:
        return ""
    for pattern, replacement in _PHONETIC_RULES:
        text = pattern.sub(replacement, text)
    text = text.replace("ui", "i") if text.startswith("lu") else text
    if len(text) <= 1:
        return text or "h"  # a lone silent h ("Maria H") has no other sound to keep
    final_vowel = text[-1] if text[-1] in "aeiou" else ""
    return text[0] + re.sub(r"[aeiou]", "", text[1:-1]) + (final_vowel or text[-1])


def jaro_winkler(a: str, b: str, prefix_scale: float = 0.1) -> float:
    """Jaro-Winkler similarity in [0, 1]."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(0, max(len(a), len(b)) // 2 - 1)
    a_flags = [False] * len(a)
    b_flags = [False] * len(b)
    matches = 0
    for i, char in enumerate(a):
        lo, hi = max(0, i - window), min(len(b), i + window + 1)
        for j in range(lo, hi):
            if not b_flags[j] and b[j] == char:
                a_flags[i] = b_flags[j] = True
                matches += 1
                break
    if not matches:
        return 0.0
    a_matched = [c for c, f in zip(a, a_flags, strict=True) if f]
    b_matched = [c for c, f in zip(b, b_flags, strict=True) if f]
    transpositions = sum(x != y for x, y in zip(a_matched, b_matched, strict=True)) / 2
    jaro = (matches / len(a) + matches / len(b) + (matches - transpositions) / matches) / 3
    prefix = 0
    for x, y in zip(a[:4], b[:4], strict=False):
        if x != y:
            break
        prefix += 1
    return jaro + prefix * prefix_scale * (1 - jaro)


@lru_cache(maxsize=262144)
def tokens_match(a: str, b: str) -> float:
    """Similarity of two name tokens: exact, initial ('A' vs 'Aparecida'), phonetic or typo."""
    if a == b:
        return 1.0
    if len(a) > 2 and a[:-1] == b[:-1] and {a[-1], b[-1]} == {"a", "o"}:
        return 0.0  # Mario vs Maria, Luciano vs Luciana: different people
    if (len(a) == 1 and b.startswith(a)) or (len(b) == 1 and a.startswith(b)):
        return 0.85
    if phonetic(a) == phonetic(b):
        return 0.95
    score = jaro_winkler(a, b)
    return score if score >= 0.88 else 0.0


def name_similarity(a_tokens: Sequence[str], b_tokens: Sequence[str]) -> float:
    """Similarity of two tokenized names in [0, 1].

    Each token of the shorter name is aligned to its best match in the longer
    one; first names and surnames weigh more than middle names. Missing middle
    names cost little, so 'Maria A. Silva' still matches 'Maria Aparecida da Silva'.
    """
    if not a_tokens or not b_tokens:
        return 0.0
    short, long_ = (a_tokens, b_tokens) if len(a_tokens) <= len(b_tokens) else (b_tokens, a_tokens)
    first = tokens_match(short[0], long_[0])
    last = max(tokens_match(short[-1], t) for t in long_[1:]) if len(short) > 1 and len(long_) > 1 else 0.0
    middle = [max(tokens_match(t, u) for u in long_) for t in short[1:-1]]
    middle_score = sum(middle) / len(middle) if middle else 1.0
    if len(short) == 1:
        return first * 0.8  # a single name token is weak evidence
    coverage = len(short) / len(long_)
    return 0.45 * first + 0.4 * last + 0.1 * middle_score + 0.05 * coverage
