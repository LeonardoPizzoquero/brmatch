"""The evolab problem's evaluator, exercised on synthetic data shaped like the TSE split
(the real data is never available in tests)."""

import importlib.util
import json
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

from brmatch import GeneratorConfig, generate_people

PROBLEM = Path(__file__).resolve().parents[1] / "evolab" / "tse-candidates"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, PROBLEM / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("tse-like")
    for state, seed in (("XA", 1), ("XB", 2)):
        people = generate_people(GeneratorConfig(entities=300, seed=seed))
        records = [{"name": p["name"], "birth_date": p["birth_date"]} for p in people]
        (root / "dev").mkdir(exist_ok=True)
        (root / "truth" / "dev").mkdir(parents=True, exist_ok=True)
        (root / "dev" / f"{state}.json").write_text(json.dumps(records), encoding="utf-8")
        truth = [p["entity_id"] for p in people]
        (root / "truth" / "dev" / f"{state}.json").write_text(json.dumps(truth), encoding="utf-8")
    return root


def run(data_dir: Path, tmp_path: Path, source: str) -> dict[str, object]:
    candidate = tmp_path / "candidate.py"
    candidate.write_text(source, encoding="utf-8")
    result: dict[str, object] = load("evaluator").evaluate(
        str(candidate), str(data_dir), "dev", str(tmp_path)
    )
    return result


def test_baseline_is_valid_with_aggregate_feedback(data_dir: Path, tmp_path: Path) -> None:
    result = run(data_dir, tmp_path, (PROBLEM / "baseline.py").read_text(encoding="utf-8"))
    assert result["valid"], result["feedback"]
    assert isinstance(result["score"], float)
    assert result["score"] > 0.8
    assert "XA:" in str(result["feedback"])


def test_everything_in_one_cluster_scores_low(data_dir: Path, tmp_path: Path) -> None:
    result = run(data_dir, tmp_path, "def resolve(records):\n    return [0] * len(records)\n")
    assert result["valid"]
    assert isinstance(result["score"], float)
    assert result["score"] < 0.1
    assert "more than 50 records" in str(result["feedback"])


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("import os\ndef resolve(r):\n    return list(range(len(r)))\n", "import of 'os'"),
        ("import brmatch.io\ndef resolve(r):\n    return list(range(len(r)))\n", "import of 'brmatch.io'"),
        ("def resolve(r):\n    open('x')\n    return []\n", "'open'"),
        ("from brmatch import matching\ndef resolve(r):\n    return []\n", "import of 'brmatch'"),
        ("from brmatch.matching import x\ndef resolve(r):\n    return x.io\n", "'io'"),
        ("def resolve(r):\n    return [1]\n", "one label per record"),
        ("def resolve(r):\n    raise RuntimeError('boom')\n", "boom"),
        ("def solve(r):\n    return []\n", "missing top-level function"),
    ],
)
def test_bad_candidates_are_rejected(data_dir: Path, tmp_path: Path, source: str, reason: str) -> None:
    result = run(data_dir, tmp_path, source)
    assert not result["valid"]
    assert reason in str(result["feedback"])


def test_crash_feedback_withholds_record_data(data_dir: Path, tmp_path: Path) -> None:
    source = (
        "def resolve(records):\n"
        "    raise ValueError('bad record: ' + records[0]['name'] + ' ' + records[0]['birth_date'])\n"
    )
    result = run(data_dir, tmp_path, source)
    assert result["valid"] is False
    feedback = str(result["feedback"])
    assert "resolve() crashed" in feedback
    assert "ValueError: <message withheld" in feedback
    assert "raise ValueError" in feedback  # the failing line of the candidate's own code is kept
    first = json.loads(sorted((data_dir / "dev").glob("*.json"))[0].read_text(encoding="utf-8"))[0]
    assert first["name"] not in feedback
    assert first["birth_date"] not in feedback


def test_redact_traceback_keeps_frames_and_types() -> None:
    evaluator = load("evaluator")
    stderr = (
        "Traceback (most recent call last):\n"
        '  File "candidate.py", line 3, in resolve\n'
        "    key = index[name]\n"
        "KeyError: 'MARIA DA SILVA'\n"
    )
    redacted = evaluator.redact_traceback(stderr)
    assert 'File "candidate.py", line 3' in redacted
    assert "KeyError: <message withheld" in redacted
    assert "MARIA" not in redacted


def test_prepare_keeps_candidacies_whose_sequence_restarts_per_municipality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Up to 2004, SQ_CANDIDATO restarts in every municipality; only true repeats are dropped."""
    prepare = load("prepare")
    header = "SQ_CANDIDATO;NM_CANDIDATO;DT_NASCIMENTO;NR_TITULO_ELEITORAL_CANDIDATO"
    rows = [
        "1;ANA SOUZA;01/02/1960;000000000001",  # municipality A
        "1;BRUNO LIMA;03/04/1970;000000000002",  # municipality B, same sequence number
        "1;BRUNO LIMA;03/04/1970;000000000002",  # second round: the same candidacy again
        "2;CARLA DIAS;05/06/1980;123",  # no valid voter registration: no ground truth
    ]
    raw = tmp_path / "raw"
    raw.mkdir()
    with zipfile.ZipFile(raw / "consulta_cand_2004.zip", "w") as archive:
        archive.writestr("consulta_cand_2004_XX.csv", "\n".join([header, *rows]).encode("latin-1"))
    monkeypatch.delenv("TSE_DATA_DIR", raising=False)

    records, truth = prepare._load(raw, "XX", (2004,))

    assert [r["name"] for r in records] == ["ANA SOUZA", "BRUNO LIMA"]
    assert len(set(truth)) == 2
