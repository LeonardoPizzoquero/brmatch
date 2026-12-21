"""Command-line interface.

brmatch validate cpf 529.982.247-25
brmatch generate --entities 1000 --output people.csv
brmatch dedupe people.csv --output people_deduplicated.csv
brmatch evaluate people_deduplicated.csv --truth entity_id
brmatch benchmark
brmatch mcp
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from brmatch.benchmark import run_benchmark, to_markdown
from brmatch.documents import VALIDATORS, validate
from brmatch.evaluation import pairwise_scores
from brmatch.io import detect_delimiter, read_csv, to_csv
from brmatch.matching import COLUMN_ALIASES, DEFAULT_THRESHOLD, deduplicate
from brmatch.synthetic import FIELDS, GeneratorConfig, generate_people, profile_names

Handler = Callable[[argparse.Namespace], int]


def _emit(args: argparse.Namespace, data: Any, text: str) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False) if args.json else text)


def _parse_mapping(pairs: Sequence[str] | None) -> dict[str, str]:
    mapping = {}
    for pair in pairs or []:
        target, sep, source = pair.partition("=")
        if not sep or target not in COLUMN_ALIASES:
            fields = ", ".join(COLUMN_ALIASES)
            raise ValueError(f"invalid --map {pair!r}; expected FIELD=COLUMN with FIELD one of: {fields}")
        mapping[target] = source
    return mapping


def cmd_validate(args: argparse.Namespace) -> int:
    result = validate(args.kind, args.value)
    text = f"valid: {result.formatted}" if result.valid else f"invalid: {result.reason}"
    _emit(args, asdict(result), text)
    return 0 if result.valid else 1


def cmd_generate(args: argparse.Namespace) -> int:
    config = GeneratorConfig(
        entities=args.entities,
        duplicate_rate=args.duplicate_rate,
        profile=args.profile,
        seed=args.seed,
    )
    records = generate_people(config)
    columns = [c for c in FIELDS if args.with_truth or c != "entity_id"]
    csv_text = to_csv(columns, [{c: r[c] for c in columns} for r in records])
    if args.output:
        Path(args.output).write_text(csv_text, encoding="utf-8")
        print(f"wrote {len(records)} records for {args.entities} people to {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(csv_text)
    return 0


def cmd_dedupe(args: argparse.Namespace) -> int:
    path = Path(args.input)
    columns, rows = read_csv(path)
    result = deduplicate(rows, threshold=args.threshold, mapping=_parse_mapping(args.map))
    for row, cluster in zip(rows, result.clusters, strict=True):
        row[args.cluster_column] = str(cluster)
    out_columns = [*columns, args.cluster_column] if args.cluster_column not in columns else columns
    first_line = path.read_text(encoding="utf-8-sig").split("\n", 1)[0]
    csv_text = to_csv(out_columns, rows, detect_delimiter(first_line))
    if args.output:
        Path(args.output).write_text(csv_text, encoding="utf-8")
    summary = {
        "records": len(rows),
        "clusters": result.cluster_count,
        "duplicates": len(rows) - result.cluster_count,
        "pairs_compared": result.pairs_compared,
        "links": len(result.links),
        "output": args.output or "",
    }
    text = (
        f"{summary['records']} records -> {summary['clusters']} people "
        f"({summary['duplicates']} duplicates; {summary['pairs_compared']} pairs compared)"
    )
    if not args.output and not args.json:
        sys.stdout.write(csv_text)
        print(text, file=sys.stderr)
    else:
        _emit(args, summary, text)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    _, rows = read_csv(Path(args.input))
    for column in (args.truth, args.predicted):
        if rows and column not in rows[0]:
            raise ValueError(f"column {column!r} not found in {args.input}")
    scores = pairwise_scores([r[args.predicted] for r in rows], [r[args.truth] for r in rows])
    text = f"precision {scores.precision:.4f}  recall {scores.recall:.4f}  F1 {scores.f1:.4f}"
    _emit(args, scores.to_dict(), text)
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    rows = run_benchmark(entities=args.entities, seeds=args.seeds)
    _emit(args, [asdict(r) for r in rows], to_markdown(rows))
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from brmatch.mcp_server import run  # noqa: PLC0415 - mcp is an optional dependency

    run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable output")
    parser = argparse.ArgumentParser(prog="brmatch", description="Brazilian record matching.")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler: Handler, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, parents=[common], help=help_text)
        p.set_defaults(handler=handler)
        return p

    p = command("validate", cmd_validate, "validate and format a CPF or CNPJ (numeric or alphanumeric)")
    p.add_argument("kind", choices=list(VALIDATORS))
    p.add_argument("value")

    p = command("generate", cmd_generate, "generate synthetic people records with known duplicates")
    p.add_argument("--entities", type=int, default=1000, help="number of distinct people (default: 1000)")
    p.add_argument("--duplicate-rate", type=float, default=0.3, help="share of people with duplicates")
    p.add_argument("--profile", choices=profile_names(), default="standard", help="error distribution")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-truth", dest="with_truth", action="store_false", help="omit the entity_id column")
    p.add_argument("--output", metavar="FILE", help="write CSV here instead of stdout")

    p = command("dedupe", cmd_dedupe, "cluster the records of a CSV that describe the same person")
    p.add_argument("input", help="CSV file; common English and Portuguese headers are recognized")
    p.add_argument("--output", metavar="FILE", help="write the CSV with a cluster column here")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="link score threshold")
    p.add_argument("--cluster-column", default="cluster_id")
    p.add_argument("--map", action="append", metavar="FIELD=COLUMN", help="map a column, e.g. name=cliente")

    p = command("evaluate", cmd_evaluate, "pairwise precision/recall/F1 of a clustering against ground truth")
    p.add_argument("input")
    p.add_argument("--truth", default="entity_id")
    p.add_argument("--predicted", default="cluster_id")

    p = command("benchmark", cmd_benchmark, "compare brmatch with simple baselines on synthetic data")
    p.add_argument("--entities", type=int, default=3000)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])

    command("mcp", cmd_mcp, "run the MCP server over stdio")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # keep accents intact on Windows pipes
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    handler: Handler = args.handler
    try:
        return handler(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
