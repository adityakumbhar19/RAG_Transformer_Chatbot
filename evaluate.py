"""Evaluate retrieval against JSONL questions.

Each line in the dataset should contain:
{"question": "...", "sources": ["manual.pdf"]}

Run: python evaluate.py [path]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rag import retrieve, stream_answer


def load_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").casefold())


def _answer_scores(reference: str, prediction: str) -> tuple[float, float]:
    reference_tokens = _tokens(reference)
    prediction_tokens = _tokens(prediction)
    if not reference_tokens or not prediction_tokens:
        return float(reference_tokens == prediction_tokens), 0.0
    overlap = sum(min(reference_tokens.count(token), prediction_tokens.count(token)) for token in set(reference_tokens))
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(reference_tokens == prediction_tokens), f1


def evaluate(cases: list[dict]) -> dict[str, float]:
    if not cases:
        return {
            "cases": 0,
            "hit_rate": 0.0,
            "source_precision": 0.0,
            "answer_cases": 0,
            "exact_match": 0.0,
            "answer_f1": 0.0,
        }
    hits = 0
    precision_total = 0.0
    answer_cases = 0
    exact_total = 0.0
    f1_total = 0.0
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
        reference = case.get("answer") or case.get("reference_answer")
        if reference:
            answer_cases += 1
            prediction = "".join(stream_answer(case["question"], results)) if results else ""
            exact, f1 = _answer_scores(reference, prediction)
            exact_total += exact
            f1_total += f1
    return {
        "cases": len(cases),
        "hit_rate": hits / len(cases),
        "source_precision": precision_total / len(cases),
        "answer_cases": answer_cases,
        "exact_match": exact_total / answer_cases if answer_cases else 0.0,
        "answer_f1": f1_total / answer_cases if answer_cases else 0.0,
    }


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else __import__("config").EVAL_DATASET
    if not path.exists():
        print(f"Evaluation dataset not found: {path}")
        print('Create JSONL rows like: {"question": "...", "sources": ["file.pdf"], "answer": "..."}')
        return 2
    print(json.dumps(evaluate(load_cases(path)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
