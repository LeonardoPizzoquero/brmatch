"""brmatch: Brazilian record matching."""

from brmatch.documents import (
    Validation,
    normalize_cep,
    normalize_email,
    normalize_phone,
    parse_date,
    validate,
    validate_cnpj,
    validate_cpf,
)
from brmatch.evaluation import Scores, pairwise_scores
from brmatch.matching import Comparison, DedupResult, Evidence, canonicalize, compare, deduplicate
from brmatch.synthetic import GeneratorConfig, generate_people
from brmatch.text import name_similarity, normalize_name, normalize_street, phonetic

__all__ = [
    "Comparison",
    "DedupResult",
    "Evidence",
    "GeneratorConfig",
    "Scores",
    "Validation",
    "canonicalize",
    "compare",
    "deduplicate",
    "generate_people",
    "name_similarity",
    "normalize_cep",
    "normalize_email",
    "normalize_name",
    "normalize_phone",
    "normalize_street",
    "pairwise_scores",
    "parse_date",
    "phonetic",
    "validate",
    "validate_cnpj",
    "validate_cpf",
]
__version__ = "0.4.1"
