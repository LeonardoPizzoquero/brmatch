"""Deduplication of people records: normalize, block, score pairs, cluster.

Scoring is additive evidence, in the spirit of Fellegi-Sunter: every field
adds or removes points and the explanation lists each contribution, so a human
(or an agent) can see *why* two records were linked. Pairs at or above the
threshold are linked, and linked pairs are merged into clusters.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from brmatch.batch import BatchRules
from brmatch.documents import (
    normalize_cep,
    normalize_email,
    normalize_phone,
    only_digits,
    parse_date,
    validate_cpf,
)
from brmatch.text import house_number, name_similarity, name_tokens, phonetic, simplify, street_core

DEFAULT_THRESHOLD = 6.0
MAX_EXPECTED_COINCIDENCES = 0.001
NAME_BANDS = ((0.95, "same name", 4.0), (0.85, "close name", 2.5), (0.7, "similar name", 0.5))
MAX_BLOCK_SIZE = {
    "cpf": 20,
    "phone": 20,
    "email": 20,
    "name": 60,
    "name_birth": 60,
    "name_exact_birth": 20,
    "first_name_birth": 30,
    "address": 30,
}

# Column names people use in Brazilian spreadsheets -> canonical field.
COLUMN_ALIASES = {
    "name": ("name", "full_name", "nome", "nome_completo", "nome_cliente", "razao_social"),
    "cpf": ("cpf", "documento", "doc", "cpf_cnpj"),
    "birth_date": ("birth_date", "birthdate", "dob", "data_nascimento", "nascimento", "dt_nascimento"),
    "phone": ("phone", "phone_number", "telefone", "celular", "fone", "whatsapp"),
    "email": ("email", "e_mail", "mail"),
    "street": ("street", "address", "logradouro", "endereco", "rua"),
    "number": ("number", "numero", "num", "no"),
    "complement": ("complement", "complemento"),
    "neighborhood": ("neighborhood", "district", "bairro"),
    "city": ("city", "cidade", "municipio"),
    "state": ("state", "uf", "estado"),
    "cep": ("cep", "zip", "zip_code", "postal_code"),
}
_ALIAS_TO_FIELD = {alias: name for name, aliases in COLUMN_ALIASES.items() for alias in aliases}


def canonical_column(column: str) -> str | None:
    """Canonical field for a column header ('Data de Nascimento' -> 'birth_date'), or None."""
    key = simplify(column).replace(" ", "_").replace("_de_", "_")
    return _ALIAS_TO_FIELD.get(key)


def canonicalize(record: Mapping[str, str], mapping: Mapping[str, str] | None = None) -> dict[str, str]:
    """Rename a record's columns to canonical fields, using explicit ``mapping`` first, then aliases."""
    out: dict[str, str] = {}
    explicit = {source: target for target, source in (mapping or {}).items()}
    for column, value in record.items():
        target = explicit.get(column) or canonical_column(column)
        if target and value and not out.get(target):
            out[target] = str(value)
    return out


@dataclass(frozen=True)
class Features:
    """Normalized view of a person record, ready for comparison."""

    tokens: tuple[str, ...]
    first_key: str
    last_key: str
    cpf: str
    cpf_valid: bool
    birth: str
    phone_key: str
    email: str
    email_user: str
    cep: str
    number: str
    street: str

    @classmethod
    def from_record(cls, record: Mapping[str, str]) -> Features:
        tokens = tuple(name_tokens(record.get("name", "")))
        cpf_digits = only_digits(record.get("cpf", ""))
        phone = normalize_phone(record.get("phone", ""))
        email = normalize_email(record.get("email", ""))
        return cls(
            tokens=tokens,
            first_key=phonetic(tokens[0]) if tokens else "",
            last_key=phonetic(tokens[-1]) if len(tokens) > 1 else "",
            cpf=cpf_digits if len(cpf_digits) == 11 else "",
            cpf_valid=validate_cpf(cpf_digits).valid,
            birth=parse_date(record.get("birth_date", "")),
            phone_key=phone[3:5] + phone[-8:] if phone else "",
            email=email,
            email_user=email.split("@")[0] if email else "",
            cep=normalize_cep(record.get("cep", "")),
            number=house_number(record.get("number", "")),
            street=street_core(record.get("street", "")),
        )

    def blocking_keys(self) -> list[tuple[str, str]]:
        keys = []
        if self.cpf:
            keys.append(("cpf", self.cpf))
        if self.phone_key:
            keys.append(("phone", self.phone_key))
        if self.email:
            keys.append(("email", self.email))
        if self.first_key and self.last_key:
            keys.append(("name", f"{self.first_key}|{self.last_key}"))
        if self.first_key and self.birth:
            keys.append(("name_birth", f"{self.first_key}|{self.birth[:4]}"))
            # small, precise blocks that survive in large datasets where the keys above get capped
            keys.append(("first_name_birth", f"{self.first_key}|{self.birth}"))
            keys.append(("name_exact_birth", f"{' '.join(self.tokens)}|{self.birth}"))
        if self.cep and self.number:
            keys.append(("address", f"{self.cep}|{self.number}"))
        return keys


@dataclass(frozen=True)
class Evidence:
    field: str
    outcome: str
    points: float


@dataclass
class Comparison:
    score: float
    match: bool
    evidence: list[Evidence]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hamming_one(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1


def _compare_cpf(a: Features, b: Features) -> Evidence | None:
    if not a.cpf or not b.cpf:
        return None
    if a.cpf == b.cpf:
        return Evidence("cpf", "equal", 8.0 if a.cpf_valid else 5.0)
    if a.cpf_valid and b.cpf_valid:
        return Evidence("cpf", "different valid CPFs", -10.0)
    if _hamming_one(a.cpf, b.cpf):
        return Evidence("cpf", "one digit apart (typo)", 3.0)
    return Evidence("cpf", "different", -3.0)


def _compare_name(a: Features, b: Features) -> Evidence | None:
    if not a.tokens or not b.tokens:
        return None
    similarity = name_similarity(a.tokens, b.tokens)
    for floor, label, points in (
        (0.95, "same name", 4.0),
        (0.85, "close name", 2.5),
        (0.7, "similar name", 0.5),
    ):
        if similarity >= floor:
            return Evidence("name", f"{label} ({similarity:.2f})", points)
    if similarity >= 0.6:
        return Evidence("name", f"weakly similar name ({similarity:.2f})", -1.5)
    return Evidence("name", f"different name ({similarity:.2f})", -6.0)


def _compare_birth(a: Features, b: Features) -> Evidence | None:
    if not a.birth or not b.birth:
        return None
    if a.birth == b.birth:
        return Evidence("birth_date", "equal", 3.0)
    year_a, month_a, day_a = a.birth.split("-")
    year_b, month_b, day_b = b.birth.split("-")
    if year_a == year_b and month_a == day_b and day_a == month_b:
        return Evidence("birth_date", "day and month swapped", 1.5)
    if _hamming_one(a.birth, b.birth) and a.tokens == b.tokens:
        # On TSE data, pairs with identical names whose dates differ by one digit were the same person
        # 119 times out of 124; with merely similar names the rule linked far more homonyms.
        return Evidence("birth_date", "one digit apart, identical names (typo)", 2.5)
    return Evidence("birth_date", "different", -4.0)


def _compare_contacts(a: Features, b: Features) -> list[Evidence]:
    found = []
    if a.phone_key and b.phone_key:
        same = a.phone_key == b.phone_key
        found.append(Evidence("phone", "equal" if same else "different", 3.0 if same else -0.5))
    if a.email and b.email:
        if a.email == b.email:
            found.append(Evidence("email", "equal", 3.0))
        elif a.email_user == b.email_user:
            found.append(Evidence("email", "same user, other provider", 1.5))
    return found


def _compare_address(a: Features, b: Features) -> Evidence | None:
    if not a.number or not b.number or a.number != b.number:
        return None
    if a.cep and a.cep == b.cep:
        return Evidence("address", "same CEP and number", 2.0)
    if a.street and a.street == b.street:
        return Evidence("address", "same street and number", 1.5)
    return None


@dataclass(frozen=True)
class DatasetStats:
    """Frequencies over the whole batch, for rules that depend on how common a value is."""

    size: int
    given_names: Counter[tuple[str, ...]]
    births: Counter[str]

    @classmethod
    def from_features(cls, features: Sequence[Features]) -> DatasetStats:
        return cls(
            size=len(features),
            given_names=Counter(f.tokens[:2] for f in features if len(f.tokens) >= 3),
            births=Counter(f.birth for f in features if f.birth),
        )

    def expected_coincidences(self, given_names: tuple[str, ...], birth: str) -> float:
        """Expected number of records sharing both these given names and this birth date by chance."""
        return self.given_names[given_names] * self.births[birth] / self.size if self.size else 0.0


def _compare_given_names(a: Features, b: Features, stats: DatasetStats | None) -> Evidence | None:
    """Surname changes (marriage, divorce): same two given names and same birth date, when that
    combination is too rare in the batch to be a coincidence. Found with evolab on TSE data:
    on held-out states it recovered 44 pairs for 3 wrong links."""
    if stats is None or not a.birth or a.birth != b.birth:
        return None
    if len(a.tokens) < 3 or len(b.tokens) < 3 or a.tokens[:2] != b.tokens[:2] or a.tokens == b.tokens:
        return None
    expected = stats.expected_coincidences(a.tokens[:2], a.birth)
    if expected >= MAX_EXPECTED_COINCIDENCES:
        return None
    return Evidence("name", f"same given names, surname changed ({expected:.4f} coincidences expected)", 3.0)


def compare_features(
    a: Features,
    b: Features,
    threshold: float = DEFAULT_THRESHOLD,
    stats: DatasetStats | None = None,
) -> Comparison:
    """Score a pair. ``stats`` (batch frequencies) enables the rarity-based given-names rule."""
    name = _compare_given_names(a, b, stats) or _compare_name(a, b)
    evidence = [
        e for e in (_compare_cpf(a, b), name, _compare_birth(a, b), _compare_address(a, b)) if e is not None
    ]
    evidence += _compare_contacts(a, b)
    score = round(sum(e.points for e in evidence), 2)
    return Comparison(score, score >= threshold, evidence)


def compare(a: Mapping[str, str], b: Mapping[str, str], threshold: float = DEFAULT_THRESHOLD) -> Comparison:
    """Compare two raw records (any supported column names) and explain the decision."""
    return compare_features(
        Features.from_record(canonicalize(a)), Features.from_record(canonicalize(b)), threshold
    )


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        root_i, root_j = self.find(i), self.find(j)
        if root_i != root_j:
            self.parent[max(root_i, root_j)] = min(root_i, root_j)


def candidate_pairs(features: Sequence[Features]) -> set[tuple[int, int]]:
    """Pairs sharing at least one blocking key; oversized blocks (e.g. very common names) are skipped."""
    blocks: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, feature in enumerate(features):
        for key in feature.blocking_keys():
            blocks[key].append(index)
    pairs: set[tuple[int, int]] = set()
    for (kind, _), members in blocks.items():
        if len(members) < 2 or len(members) > MAX_BLOCK_SIZE[kind]:
            continue
        for x, i in enumerate(members):
            for j in members[x + 1 :]:
                pairs.add((i, j))
    return pairs


@dataclass
class Link:
    """Why two records were put together: ``rule`` is ``"pairwise"`` when the pair's own score
    reached the threshold, otherwise the batch rule that linked them (see ``brmatch.batch``)."""

    left: int
    right: int
    score: float
    rule: str = "pairwise"
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class DedupResult:
    clusters: list[int]  # cluster id per input record (the smallest record index in the cluster)
    links: list[Link] = field(default_factory=list)
    pairs_compared: int = 0

    @property
    def cluster_count(self) -> int:
        return len(set(self.clusters))


def deduplicate(
    records: Iterable[Mapping[str, str]],
    threshold: float = DEFAULT_THRESHOLD,
    mapping: Mapping[str, str] | None = None,
    batch_rules: bool = True,
) -> DedupResult:
    """Cluster records that describe the same person.

    Unlike ``compare``, this sees the whole batch, so it can also use rarity: a surname
    change is accepted when the given names and birth date are too rare to be a coincidence,
    and, with ``batch_rules``, the rules of ``brmatch.batch`` link people whose shared name and
    birth date evidence is too unlikely by chance and unambiguous in the batch."""
    features = [Features.from_record(canonicalize(r, mapping)) for r in records]
    stats = DatasetStats.from_features(features)
    pairs = candidate_pairs(features)
    union = _UnionFind(len(features))
    links = []
    for i, j in sorted(pairs):
        comparison = compare_features(features[i], features[j], threshold, stats)
        if comparison.match:
            union.union(i, j)
            links.append(Link(i, j, comparison.score, evidence=comparison.evidence))
    if batch_rules:
        rules = BatchRules([f.tokens for f in features], [f.birth for f in features])
        for link in rules.run(union.find, union.union):
            pair = compare_features(features[link.left], features[link.right], threshold, stats)
            evidence = [*pair.evidence, Evidence("batch", link.outcome, 0.0)]
            links.append(Link(link.left, link.right, pair.score, link.rule, evidence))
    return DedupResult([union.find(i) for i in range(len(features))], links, len(pairs))


def cluster_by_key(records: Iterable[Mapping[str, str]], key: str) -> list[int]:
    """Baseline: records with the same normalized value of one field are the same person.
    Supported keys: 'cpf' (valid CPFs only) and 'name' (normalized full name)."""
    first_seen: dict[str, int] = {}
    clusters = []
    for index, record in enumerate(records):
        canonical = canonicalize(record)
        if key == "cpf":
            check = validate_cpf(canonical.get("cpf", ""))
            value = check.normalized if check.valid else ""
        elif key == "name":
            value = " ".join(name_tokens(canonical.get("name", "")))
        else:
            raise ValueError(f"unsupported key {key!r}")
        clusters.append(first_seen.setdefault(value, index) if value else index)
    return clusters
