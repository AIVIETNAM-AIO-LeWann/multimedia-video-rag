"""Structure the evaluation queries with Gemini once and cache the result (experimental).

For every KIS/QA query of the labeling sheet, sends its English description (``query_en``) to Gemini
with the prompt of ``retrieval/llm_structure.py`` and stores ``{"whole", "parts"}`` in
``--cache`` together with the model, the model version reported by the API, the prompt and its
version, the temperature and the date. Queries already in the cache are skipped, so the script can
be resumed. Evaluation and the UI read this file (``v2-llm``).

The key is read from ``GEMINI_API_KEY`` and never written. Sending the queries to an API shares
them with Google: on the free tier Google may use the data, so check the AI Challenge data terms
first (or use a paid key). The cache contains the organisers' query text: keep it in ``artifacts/``,
never commit it.

    $env:GEMINI_API_KEY = "..."
    uv run python scripts/structure_queries.py --model gemini-3.5-flash
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

from multimedia_video_rag.retrieval.llm_structure import DEFAULT_MODEL, GeminiStructurer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sheet", type=Path, default=Path("artifacts/eval/aic2026-labeling-sheet.csv")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("artifacts/eval/query-structure-gemini.json")
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--delay", type=float, default=5.0, help="Seconds between requests.")
    args = parser.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY")

    with args.sheet.open(encoding="utf-8-sig", newline="") as stream:
        queries = [r for r in csv.DictReader(stream) if r["task"] in ("kis", "qa")]
    structurer = GeminiStructurer(args.cache, args.model, args.temperature)
    done = failed = 0
    for number, row in enumerate(queries, start=1):
        if structurer.cached(row["query_en"]) is not None:
            continue
        try:
            result = structurer.structure(row["query_en"])
        except (ValueError, RuntimeError) as error:
            failed += 1
            print(f"[{number}/{len(queries)}] {row['query_id']}: FAILED {error}", flush=True)
        else:
            done += 1
            print(
                f"[{number}/{len(queries)}] {row['query_id']}: {len(result.parts)} part(s)",
                flush=True,
            )
        time.sleep(args.delay)
    print(f"New: {done}, failed: {failed}, cache: {args.cache}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
