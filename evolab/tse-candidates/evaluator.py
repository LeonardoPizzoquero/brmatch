"""Evaluator for tse-candidates.

Gates: static check, one label per record, at most MAX_SECONDS of CPU per state.
Score (maximize) = pairwise F1 over all states of the split, counting pairs of
records that share a label against pairs that share a person id.

Feedback is aggregate only (per state and per error category), never names:
the data is public but personal.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
WORKER = HERE / "resolve_worker.py"
MAX_SECONDS = 120.0
WORKER_TIMEOUT_S = 840

ALLOWED_IMPORTS = {
    "collections", "itertools", "heapq", "math", "bisect", "functools", "operator", "re",
    "unicodedata", "typing", "dataclasses", "array", "string", "difflib", "__future__",
    "brmatch.text", "brmatch.documents", "brmatch.matching", "brmatch.batch", "brmatch.evaluation",
}  # fmt: skip
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "__builtins__",
    "breakpoint", "input",
}  # fmt: skip
BANNED_ATTRIBUTES = {"io", "cli", "benchmark", "synthetic", "read_csv", "read_text", "read_bytes", "open"}
ALLOWED_DUNDERS = {"__init__", "__name__"}


def static_check(source: str) -> str | None:
    """Return why the candidate source is rejected, or None if it passes."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for module in modules:
                root = module.split(".")[0]
                if module not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS:
                    allowed = ", ".join(sorted(ALLOWED_IMPORTS))
                    return f"import of {module!r} is not allowed (allowed: {allowed})"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"use of {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            is_dunder = attr.startswith("__") and attr.endswith("__")
            if attr in BANNED_ATTRIBUTES or (is_dunder and attr not in ALLOWED_DUNDERS):
                return f"attribute access {attr!r} is not allowed"
    if "resolve" not in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}:
        return "missing top-level function resolve(records)"
    return None


def _pairs(counts: Counter[Any]) -> int:
    return sum(n * (n - 1) // 2 for n in counts.values())


def _error_categories(records: list[dict[str, str]], labels: list[str], truth: list[str]) -> Counter[str]:
    """Aggregate kinds of mistakes, to tell the agent where it loses (no names leave this function)."""

    def same_name(i: int, j: int) -> bool:
        return " ".join(records[i]["name"].upper().split()) == " ".join(records[j]["name"].upper().split())

    categories: Counter[str] = Counter()
    by_person: dict[str, list[int]] = {}
    for index, person in enumerate(truth):
        by_person.setdefault(person, []).append(index)
    for members in by_person.values():
        for x, i in enumerate(members):
            for j in members[x + 1 :]:
                if labels[i] != labels[j]:
                    name = "same name" if same_name(i, j) else "name differs"
                    birth = (
                        "same birth"
                        if records[i]["birth_date"] == records[j]["birth_date"]
                        else "birth differs"
                    )
                    categories[f"missed: {name}, {birth}"] += 1
    by_label: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)
    for members in by_label.values():
        if len(members) > 50:
            categories["wrong: cluster with more than 50 records"] += 1
            continue
        for x, i in enumerate(members):
            for j in members[x + 1 :]:
                if truth[i] != truth[j]:
                    name = "same name" if same_name(i, j) else "name differs"
                    birth = (
                        "same birth"
                        if records[i]["birth_date"] == records[j]["birth_date"]
                        else "birth differs"
                    )
                    categories[f"wrong: {name}, {birth}"] += 1
    return categories


def redact_traceback(stderr: str) -> str:
    """Keep stack frames and exception types; drop exception messages.

    Messages can quote the records being processed (names, birth dates), and this
    feedback goes to agents, possibly remote ones.
    """
    kept = []
    for line in stderr.strip().splitlines():
        if line.startswith((" ", "\t", "Traceback", "During handling", "The above exception")):
            kept.append(line)
        else:
            kept.append(line.split(":", 1)[0] + ": <message withheld: it may quote records>")
    return "\n".join(kept)


def evaluate(candidate: str, data_dir: str, split: str, workdir: str) -> dict[str, Any]:
    source = Path(candidate).read_text(encoding="utf-8")
    rejection = static_check(source)
    if rejection:
        return {"valid": False, "feedback": f"static check failed: {rejection}"}
    records_dir = Path(data_dir) / split
    truth_dir = Path(data_dir) / "truth" / split
    proc = subprocess.run(
        [sys.executable, "-I", str(WORKER), candidate, str(records_dir)],
        capture_output=True,
        text=True,
        cwd=workdir,
        timeout=WORKER_TIMEOUT_S,
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    if not lines:
        return {"valid": False, "feedback": f"resolve() crashed:\n{redact_traceback(proc.stderr)[-1500:]}"}
    results = json.loads(lines[-1].removeprefix("RESULT "))

    totals = Counter[str]()
    per_state: dict[str, dict[str, Any]] = {}
    categories: Counter[str] = Counter()
    for path in sorted(records_dir.glob("*.json")):
        state = path.stem
        records = json.loads(path.read_text(encoding="utf-8"))
        truth = json.loads((truth_dir / path.name).read_text(encoding="utf-8"))
        result = results.get(state)
        if result is None or len(result["labels"]) != len(records):
            return {"valid": False, "feedback": f"{state}: resolve() must return one label per record"}
        if result["seconds"] > MAX_SECONDS:
            return {
                "valid": False,
                "feedback": f"{state}: took {result['seconds']:.0f}s (max {MAX_SECONDS:.0f}s)",
            }
        labels = result["labels"]
        true_pairs = _pairs(Counter(truth))
        predicted_pairs = _pairs(Counter(labels))
        correct_pairs = _pairs(Counter(zip(labels, truth, strict=True)))
        totals.update({"true": true_pairs, "predicted": predicted_pairs, "correct": correct_pairs})
        per_state[state] = {
            "records": len(records),
            "missed_pairs": true_pairs - correct_pairs,
            "wrong_pairs": predicted_pairs - correct_pairs,
            "seconds": round(result["seconds"], 1),
        }
        categories.update(_error_categories(records, labels, truth))

    precision = totals["correct"] / totals["predicted"] if totals["predicted"] else 1.0
    recall = totals["correct"] / totals["true"] if totals["true"] else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    feedback = [f"F1 {f1:.5f} (precision {precision:.5f}, recall {recall:.5f})"]
    feedback += [
        f"  {state}: {m['records']} records, {m['missed_pairs']} missed, "
        f"{m['wrong_pairs']} wrong, {m['seconds']}s"
        for state, m in per_state.items()
    ]
    feedback += [f"  {count:5d}  {kind}" for kind, count in categories.most_common()]
    return {
        "valid": True,
        "score": round(f1, 6),
        "metrics": {
            "precision": precision,
            "recall": recall,
            "states": per_state,
            "errors": dict(categories),
        },
        "feedback": "\n".join(feedback),
    }
