"""Real-data benchmark: link candidates across Brazilian municipal elections.

Source: TSE open data (https://dadosabertos.tse.jus.br), candidate files of
2020 and 2024. The same person often runs in both elections. The matcher sees
only the full name and the birth date (2024 files no longer publish the CPF,
and e-mails are withheld). The voter registration number (titulo eleitoral),
present in both years, is the ground truth and is never shown to the matcher.

Usage:
    python benchmarks/tse.py --download --data-dir data/tse      # ~165 MB
    python benchmarks/tse.py --data-dir data/tse --states SE AL PB
    python benchmarks/tse.py --data-dir data/tse                 # all states

The data is public but personal: it is downloaded locally and never committed.
Only aggregate metrics are printed.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brmatch.evaluation import pairwise_scores
from brmatch.matching import deduplicate
from brmatch.text import name_tokens

URL = "https://cdn.tse.jus.br/estatistica/sead/odsele/consulta_cand/consulta_cand_{year}.zip"
YEARS = (2020, 2024)
NATIONAL_FILE = "BRASIL"

Record = dict[str, str]
Method = Callable[[Sequence[Mapping[str, str]]], list[int]]


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        target = data_dir / f"consulta_cand_{year}.zip"
        if not target.exists():
            print(f"downloading {URL.format(year=year)}", file=sys.stderr)
            urllib.request.urlretrieve(URL.format(year=year), target)


def load_state(data_dir: Path, state: str) -> tuple[list[Record], list[str]]:
    """Records (name, birth date) and ground truth (titulo) for one state, both years.
    One record per candidacy: second-round duplicates of the same candidacy are dropped."""
    records: list[Record] = []
    truth: list[str] = []
    for year in YEARS:
        with zipfile.ZipFile(data_dir / f"consulta_cand_{year}.zip") as archive:
            raw = archive.read(f"consulta_cand_{year}_{state}.csv").decode("latin-1")
        seen: set[str] = set()
        for row in csv.DictReader(io.StringIO(raw), delimiter=";"):
            if row["SQ_CANDIDATO"] in seen:
                continue
            seen.add(row["SQ_CANDIDATO"])
            records.append({"name": row["NM_CANDIDATO"], "birth_date": row["DT_NASCIMENTO"]})
            truth.append(row["NR_TITULO_ELEITORAL_CANDIDATO"])
    return records, truth


def states_in(data_dir: Path) -> list[str]:
    with zipfile.ZipFile(data_dir / f"consulta_cand_{YEARS[0]}.zip") as archive:
        names = [n.removesuffix(".csv").rsplit("_", 1)[-1] for n in archive.namelist() if n.endswith(".csv")]
    return sorted(n for n in names if n != NATIONAL_FILE)


def _cluster_by(values: Sequence[str]) -> list[int]:
    first_seen: dict[str, int] = {}
    return [first_seen.setdefault(v, i) for i, v in enumerate(values)]


def exact_name(records: Sequence[Mapping[str, str]]) -> list[int]:
    return _cluster_by([" ".join(name_tokens(r["name"])) for r in records])


def exact_name_and_birth(records: Sequence[Mapping[str, str]]) -> list[int]:
    return _cluster_by([" ".join(name_tokens(r["name"])) + "|" + r["birth_date"] for r in records])


METHODS: dict[str, Method] = {
    "exact name": exact_name,
    "exact name + birth date": exact_name_and_birth,
    "brmatch": lambda records: deduplicate(records).clusters,
}


@dataclass
class Totals:
    true_pairs: int = 0
    predicted_pairs: int = 0
    correct_pairs: int = 0
    seconds: float = 0.0

    def add(self, predicted: Sequence[int], truth: Sequence[str], seconds: float) -> None:
        scores = pairwise_scores(predicted, truth)
        self.true_pairs += scores.true_pairs
        self.predicted_pairs += scores.predicted_pairs
        self.correct_pairs += scores.correct_pairs
        self.seconds += seconds

    def row(self, name: str) -> str:
        precision = self.correct_pairs / self.predicted_pairs if self.predicted_pairs else 1.0
        recall = self.correct_pairs / self.true_pairs if self.true_pairs else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        missed = self.true_pairs - self.correct_pairs
        wrong = self.predicted_pairs - self.correct_pairs
        return (
            f"| {name} | {precision:.4f} | {recall:.4f} | **{f1:.4f}** | {missed:,} | {wrong:,} | "
            f"{self.seconds:.0f}s |"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "tse")
    parser.add_argument("--download", action="store_true", help="download the TSE files first")
    parser.add_argument("--states", nargs="+", help="state codes (default: all)")
    args = parser.parse_args(argv)
    if args.download:
        download(args.data_dir)
    states = args.states or states_in(args.data_dir)

    totals = {name: Totals() for name in METHODS}
    records_seen = people = 0
    for state in states:
        records, truth = load_state(args.data_dir, state)
        records_seen += len(records)
        people += len(set(truth))
        for name, method in METHODS.items():
            start = time.perf_counter()
            predicted = method(records)
            totals[name].add(predicted, truth, time.perf_counter() - start)
        print(f"{state}: {len(records):,} records", file=sys.stderr)

    true_pairs = totals["brmatch"].true_pairs
    print(
        f"\n{len(states)} states, {records_seen:,} candidacies, {people:,} people, {true_pairs:,} true pairs"
    )
    print()
    print("| method | precision | recall | F1 | missed pairs | wrong pairs | time |")
    print("|---|---|---|---|---|---|---|")
    for name, total in totals.items():
        print(total.row(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
