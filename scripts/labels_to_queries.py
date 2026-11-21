"""Turn UI labels into an evaluation query file (experimental).

Reads the labeling sheet (artifacts/eval/aic2026-labeling-sheet.csv) and the labels written
by scripts/serve_ui.py, and writes the labeled queries in the format of
``multimedia_video_rag.retrieval.evaluation``. Queries marked "not found", unlabeled queries
and conflicting labels are listed and left out; report them with the results, because
dropping queries the system cannot find makes it look better than it is.

    uv run python scripts/labels_to_queries.py --output artifacts/eval/queries.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from multimedia_video_rag.retrieval.evaluation import (
    COLUMNS,
    OPTIONAL_COLUMNS,
    load_queries,
    queries_from_labels,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sheet", type=Path, default=Path("artifacts/eval/aic2026-labeling-sheet.csv")
    )
    parser.add_argument("--labels", type=Path, default=Path("artifacts/labels/labels.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows, report = queries_from_labels(read_csv(args.sheet), read_csv(args.labels))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*COLUMNS, *OPTIONAL_COLUMNS])
        writer.writeheader()
        writer.writerows(rows)
    load_queries(args.output)  # validate what was written

    print(f"Labeled: {len(report.labeled)} -> {args.output}")
    print(f"Not found: {len(report.not_found)} {report.not_found}")
    print(f"Unlabeled: {len(report.unlabeled)}")
    for query_id, problem in report.problems.items():
        print(f"Skipped {query_id}: {problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
