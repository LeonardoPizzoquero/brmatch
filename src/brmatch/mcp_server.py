"""MCP server: lets an AI agent validate Brazilian documents, compare and
deduplicate people records (with explanations), and generate test data."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from mcp.server import MCPServer

from brmatch.documents import normalize_cep, normalize_email, normalize_phone, parse_date, validate
from brmatch.matching import DEFAULT_THRESHOLD, canonicalize, compare, deduplicate
from brmatch.synthetic import GeneratorConfig, generate_people
from brmatch.text import normalize_name, normalize_street

MAX_RECORDS = 20_000
MAX_GENERATED_ENTITIES = 2_000

mcp = MCPServer("brmatch")


@mcp.tool(structured_output=True)
def validate_document(kind: str, value: str) -> dict[str, Any]:
    """Validate a Brazilian CPF or CNPJ (numeric or the alphanumeric format introduced in 2026).
    kind: "cpf" or "cnpj". Returns valid, the normalized and formatted forms, and the reason if invalid."""
    return asdict(validate(kind, value))


@mcp.tool(structured_output=True)
def normalize_record(record: dict[str, str]) -> dict[str, str]:
    """Normalize one person record. Column names may be English or Portuguese (nome, data_nascimento,
    telefone, logradouro, bairro, cep...). Returns canonical fields: name, cpf (11 digits),
    birth_date (ISO), phone (E.164), email, street, cep (8 digits); empty when unusable."""
    canonical = canonicalize(record)
    cpf = validate("cpf", canonical.get("cpf", ""))
    return {
        "name": normalize_name(canonical.get("name", "")),
        "cpf": cpf.normalized if cpf.valid else "",
        "birth_date": parse_date(canonical.get("birth_date", "")),
        "phone": normalize_phone(canonical.get("phone", "")),
        "email": normalize_email(canonical.get("email", "")),
        "street": normalize_street(canonical.get("street", "")),
        "cep": normalize_cep(canonical.get("cep", "")),
    }


@mcp.tool(structured_output=True)
def compare_records(
    record_a: dict[str, str], record_b: dict[str, str], threshold: float = DEFAULT_THRESHOLD
) -> dict[str, Any]:
    """Decide whether two people records describe the same person, and explain why.
    Returns score, match (score >= threshold) and the evidence per field (points added or removed)."""
    return compare(record_a, record_b, threshold).to_dict()


@mcp.tool(structured_output=True)
def deduplicate_records(
    records: list[dict[str, str]], threshold: float = DEFAULT_THRESHOLD
) -> dict[str, Any]:
    """Cluster people records that describe the same person. Returns one cluster id per record
    (in input order), the number of distinct people, and every link with its score."""
    if len(records) > MAX_RECORDS:
        raise ValueError(f"at most {MAX_RECORDS} records per call; use the CLI for larger files")
    result = deduplicate(records, threshold)
    return {
        "clusters": result.clusters,
        "people": result.cluster_count,
        "duplicates": len(records) - result.cluster_count,
        "links": [asdict(link) for link in result.links],
    }


@mcp.tool(structured_output=True)
def generate_test_records(
    entities: int = 50, duplicate_rate: float = 0.3, profile: str = "standard", seed: int = 0
) -> list[dict[str, str]]:
    """Synthetic Brazilian people records (fictional, valid CPFs) with known duplicates.
    entity_id is the ground truth. Useful to test a pipeline without touching personal data."""
    if entities > MAX_GENERATED_ENTITIES:
        raise ValueError(f"at most {MAX_GENERATED_ENTITIES} entities per call; use the CLI for more")
    config = GeneratorConfig(entities=entities, duplicate_rate=duplicate_rate, profile=profile, seed=seed)
    return generate_people(config)


def run() -> None:
    mcp.run()


if __name__ == "__main__":
    run()
