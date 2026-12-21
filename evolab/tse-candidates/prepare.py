"""Build the dev and holdout instances from TSE open data.

dev:     municipal elections: SE, AL, PB with 2020 and 2024; ES, SC, PI, RN, MS with 2016 and
         2020; BA, CE, GO, MT, TO with 2012 and 2016; PE, PA, MA, PR, RS with 2008 and 2012;
         MG, RJ, AM, RO, AC with 2004 and 2008; general elections (state and federal offices)
         of 2018 and 2022, of 2010 and 2014 and of 2002 and 2006, all 27 units; SP, AP, RR with
         2000 and 2004; RS, PE, GO, MT, PB and BA, PR, CE, SC, PA with 2000 and 2004 (these groups
         were the holdouts of rounds 1 to 9: once a holdout is used for a decision, it becomes dev
         data)
holdout: municipal elections of 2000 and 2004 in MG, RJ, MA, ES and AM (never used yet; the other 8
         states of that pair stay unused, for later rounds)

Records hold only the full name and the birth date. The ground truth (voter
registration number, turned into opaque person ids) is written to a separate
``truth/`` folder that the candidate's process never reads.

The TSE files are public but personal data: they are read from
``$TSE_DATA_DIR`` (if set) or downloaded into ``data_dir/raw``, and stay local.
"""

from __future__ import annotations

import csv
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path

FEDERATION_UNITS = (
    "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA",
    "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO",
)  # fmt: skip
URL = "https://cdn.tse.jus.br/estatistica/sead/odsele/consulta_cand/consulta_cand_{year}.zip"
# split -> [(states, (first election, second election)), ...]
SPLITS: dict[str, list[tuple[tuple[str, ...], tuple[int, int]]]] = {
    "dev": [
        (("SE", "AL", "PB"), (2020, 2024)),
        (("ES", "SC", "PI", "RN", "MS"), (2016, 2020)),
        (("BA", "CE", "GO", "MT", "TO"), (2012, 2016)),
        (("PE", "PA", "MA", "PR", "RS"), (2008, 2012)),
        (("MG", "RJ", "AM", "RO", "AC"), (2004, 2008)),
        (FEDERATION_UNITS, (2018, 2022)),
        (FEDERATION_UNITS, (2010, 2014)),
        (("SP", "AP", "RR"), (2000, 2004)),
        (FEDERATION_UNITS, (2002, 2006)),
        (("RS", "PE", "GO", "MT", "PB"), (2000, 2004)),
        (("BA", "PR", "CE", "SC", "PA"), (2000, 2004)),
    ],
    "holdout": [
        (("MG", "RJ", "MA", "ES", "AM"), (2000, 2004)),
    ],
}
TITLE_LENGTH = 12


def _archive(raw_dir: Path, year: int) -> Path:
    local = Path(os.environ.get("TSE_DATA_DIR", raw_dir)) / f"consulta_cand_{year}.zip"
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(year=year), local)
    return local


def _load(raw_dir: Path, state: str, years: tuple[int, ...]) -> tuple[list[dict[str, str]], list[str]]:
    records: list[dict[str, str]] = []
    titles: list[str] = []
    for year in years:
        with zipfile.ZipFile(_archive(raw_dir, year)) as archive:
            raw = archive.read(f"consulta_cand_{year}_{state}.csv").decode("latin-1")
        seen: set[tuple[str, str]] = set()
        for row in csv.DictReader(io.StringIO(raw), delimiter=";"):
            # Second-round rows repeat a candidacy. SQ_CANDIDATO alone is not enough: up to
            # 2004 it restarts in every municipality, so pair it with the voter registration.
            candidacy = (row["SQ_CANDIDATO"], row["NR_TITULO_ELEITORAL_CANDIDATO"])
            if candidacy in seen:
                continue
            if len(row["NR_TITULO_ELEITORAL_CANDIDATO"]) != TITLE_LENGTH:
                continue  # no ground truth for this row
            seen.add(candidacy)
            records.append({"name": row["NM_CANDIDATO"], "birth_date": row["DT_NASCIMENTO"]})
            titles.append(row["NR_TITULO_ELEITORAL_CANDIDATO"])
    ids: dict[str, int] = {}
    truth = [str(ids.setdefault(title, len(ids))) for title in titles]  # opaque person ids
    return records, truth


def prepare(data_dir: Path) -> None:
    data_dir = Path(data_dir)
    for split, groups in SPLITS.items():
        records_dir = data_dir / split
        truth_dir = data_dir / "truth" / split
        records_dir.mkdir(parents=True, exist_ok=True)
        truth_dir.mkdir(parents=True, exist_ok=True)
        for states, years in groups:
            for state in states:
                _write_state(data_dir, records_dir, truth_dir, state, years)


def _write_state(
    data_dir: Path, records_dir: Path, truth_dir: Path, state: str, years: tuple[int, int]
) -> None:
    name = f"{state}-{years[0]}-{years[1]}"
    records, truth = _load(data_dir / "raw", state, years)
    (records_dir / f"{name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (truth_dir / f"{name}.json").write_text(json.dumps(truth), encoding="utf-8")
