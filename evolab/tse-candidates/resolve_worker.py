"""python -I resolve_worker.py CANDIDATE RECORDS_DIR -> prints RESULT {json}

Runs the candidate's resolve() on every state file of one split, in processes of
their own, a few states at a time. They are given the records folder only, never the
truth folder. Seconds are CPU time, so a busy machine does not fail a candidate.
"""

import importlib.util
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

PROCESSES = max(1, min(4, (os.cpu_count() or 2) // 2))
_resolve: Callable[[list[dict[str, str]]], Any] | None = None


def load_candidate(candidate: str) -> None:
    global _resolve  # noqa: PLW0603 - one candidate per process, loaded once
    spec = importlib.util.spec_from_file_location("candidate", candidate)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {candidate}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _resolve = module.resolve


def run_state(path: str) -> tuple[str, dict[str, Any]]:
    assert _resolve is not None
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    start = time.process_time()
    labels = _resolve(records)
    return Path(path).stem, {
        "labels": [str(label) for label in labels],
        "seconds": time.process_time() - start,
    }


def main() -> None:
    candidate, records_dir = sys.argv[1:3]
    load_candidate(candidate)  # fail here, with a clear traceback, if it cannot be imported
    paths = sorted(Path(records_dir).glob("*.json"), key=lambda p: -p.stat().st_size)
    with ProcessPoolExecutor(PROCESSES, initializer=load_candidate, initargs=(candidate,)) as pool:
        try:
            results = dict(pool.map(run_state, map(str, paths)))
        except Exception as exc:
            # The child's own traceback, which names the failing line of the candidate.
            sys.stderr.write(str(exc.__cause__ or exc).strip().strip('"').strip() + "\n")
            pool.shutdown(cancel_futures=True)
            raise SystemExit(1) from None
    print("RESULT " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
