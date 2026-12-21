"""python -I resolve_worker.py CANDIDATE RECORDS_DIR -> prints RESULT {json}

Runs the candidate's resolve() on every state file of one split, in a process
of its own. It is given the records folder only, never the truth folder.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path


def main() -> None:
    candidate, records_dir = sys.argv[1:3]
    spec = importlib.util.spec_from_file_location("candidate", candidate)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {candidate}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = {}
    for path in sorted(Path(records_dir).glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        start = time.perf_counter()
        labels = module.resolve(records)
        results[path.stem] = {
            "labels": [str(label) for label in labels],
            "seconds": time.perf_counter() - start,
        }
    print("RESULT " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
