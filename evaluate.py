"""Evaluate retrieval against JSONL questions.

Each line in the dataset should contain:
{"question": "...", "sources": ["manual.pdf"]}

Run: python evaluate.py [path]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from rag import retrieve


def load_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(cases: list[dict]) -> dict[str, float]:
    if not cases:
        return {"cases": 0, "hit_rate": 0.0, "source_precision": 0.0}
    hits = 0
    precision_total = 0.0
    for case in cases:
        results = retrieve(case["question"])
        returned_sources = {hit.get("source") for hit in results}
        expected_sources = set(case.get("sources", []))
        if expected_sources & returned_sources:
            hits += 1
        precision_total += (
            len(expected_sources & returned_sources) / len(returned_sources)
            if returned_sources else 0.0
        )
    return {
        "cases": len(cases),
        "hit_rate": hits / len(cases),
        "source_precision": precision_total / len(cases),
    }


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else __import__("config").EVAL_DATASET
    if not path.exists():
        print(f"Evaluation dataset not found: {path}")
        print('Create JSONL rows like: {"question": "...", "sources": ["file.pdf"]}')
        return 2
    print(json.dumps(evaluate(load_cases(path)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
