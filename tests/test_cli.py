import json
from pathlib import Path

import pytest

from brmatch.cli import main


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_validate(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "validate", "cnpj", "12ABC34501DE35")
    assert code == 0
    assert out.strip() == "valid: 12.ABC.345/01DE-35"
    code, out, _ = run(capsys, "validate", "cpf", "123", "--json")
    assert code == 1
    assert json.loads(out)["valid"] is False


def test_generate_dedupe_evaluate_round_trip(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    people = tmp_path / "people.csv"
    deduplicated = tmp_path / "deduplicated.csv"
    assert run(capsys, "generate", "--entities", "150", "--seed", "4", "--output", str(people))[0] == 0

    code, out, _ = run(capsys, "dedupe", str(people), "--output", str(deduplicated), "--json")
    summary = json.loads(out)
    assert code == 0
    assert summary["duplicates"] > 0
    assert "cluster_id" in deduplicated.read_text(encoding="utf-8").splitlines()[0]

    code, out, _ = run(capsys, "evaluate", str(deduplicated), "--json")
    assert code == 0
    assert json.loads(out)["f1"] > 0.9


def test_generate_to_stdout_without_truth(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "generate", "--entities", "5", "--no-truth")
    assert code == 0
    assert "entity_id" not in out.splitlines()[0]


def test_dedupe_semicolon_csv_with_portuguese_headers(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    source = tmp_path / "clientes.csv"
    source.write_text(
        "cliente;cpf;nascimento\n"
        "Maria da Silva;529.982.247-25;12/03/1985\n"
        "MARIA SILVA;52998224725;1985-03-12\n"
        "João Souza;;01/01/1970\n",
        encoding="utf-8",
    )
    code, out, err = run(capsys, "dedupe", str(source), "--map", "name=cliente")
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "cliente;cpf;nascimento;cluster_id"
    assert lines[1].split(";")[-1] == lines[2].split(";")[-1]
    assert "3 records -> 2 people" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["dedupe", "missing.csv"],
        ["dedupe", "missing.csv", "--map", "nome"],
        ["validate", "cpf", "x", "--json", "--json"],
    ],
)
def test_errors(capsys: pytest.CaptureFixture[str], argv: list[str]) -> None:
    code, _, err = run(capsys, *argv)
    assert code in (1, 2)
    if code == 2:
        assert err.startswith("error:")


def test_evaluate_missing_column(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    source = tmp_path / "x.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    code, _, err = run(capsys, "evaluate", str(source))
    assert code == 2
    assert "not found" in err


def test_benchmark(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "benchmark", "--entities", "150", "--seeds", "1", "--json")
    rows = json.loads(out)
    assert code == 0
    assert {r["method"] for r in rows} == {"exact name", "exact CPF", "brmatch"}
    best = {r["profile"]: r for r in rows if r["method"] == "brmatch"}
    assert best["standard"]["f1"] > 0.9
