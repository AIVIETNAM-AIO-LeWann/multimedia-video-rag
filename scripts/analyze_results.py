"""Compare search methods from a per-query rank file, with paired tests (experimental).

Reads ``per-query-ranks.csv`` written by scripts/evaluate_retrieval.py and writes
``analysis.md`` next to it:

1. the summary per method and task (R@k, V@k, MRR, AIC score);
2. MRR, AIC score and R@20 per tag (structure, domain, attribute, earlier screening verdict);
3. every method against ``--reference``: mean difference of reciprocal rank and of AIC score with
   a 95% bootstrap interval resampled by video, the sign-flip randomization p-value and d_z, and
   exact McNemar tests for R@1, R@5 and R@20; p-values are Holm-adjusted across methods per
   metric (``retrieval/statistics.py``).

    uv run python scripts/analyze_results.py --ranks artifacts/retrieval-eval/per-query-ranks.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from multimedia_video_rag.retrieval.evaluation import aic_score, summarize
from multimedia_video_rag.retrieval.statistics import (
    cluster_bootstrap_ci,
    effect_size,
    holm,
    mcnemar,
    minimal_detectable_effect,
    randomization_test,
)

HITS = (1, 5, 20)


def markdown(frame: pd.DataFrame) -> str:
    """A GitHub-style table (no extra dependency)."""
    if frame.empty:
        return "(none)"
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def per_query(ranks: pd.DataFrame) -> pd.DataFrame:
    table = ranks.copy()
    rank = table["rank"].to_numpy(dtype=np.float64)
    table["rr"] = np.where(np.isnan(rank), 0.0, 1.0 / np.nan_to_num(rank, nan=1.0))
    table["aic"] = [aic_score(r) for r in rank]
    for k in HITS:
        table[f"hit{k}"] = np.nan_to_num(rank, nan=np.inf) <= k
    return table


def comparisons(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    wide = table.pivot(index="query_id", columns="config")
    videos = table.drop_duplicates("query_id").set_index("query_id")["video_id"]
    rows = []
    for config in sorted(set(table["config"]) - {reference}):
        row: dict[str, object] = {"config": config, "vs": reference}
        for metric in ("rr", "aic"):
            d = (wide[metric][config] - wide[metric][reference]).to_numpy()
            low, high = cluster_bootstrap_ci(d, videos.loc[wide.index].to_numpy())
            row[f"d_{metric}"] = d.mean()
            row[f"ci_{metric}"] = f"[{low:+.3f}, {high:+.3f}]"
            row[f"p_{metric}"] = randomization_test(d)
            row[f"dz_{metric}"] = effect_size(d)
        for k in HITS:
            test = mcnemar(wide[f"hit{k}"][config], wide[f"hit{k}"][reference])
            row[f"R@{k} +/-"] = f"{test['only_first']}/{test['only_second']}"
            row[f"p_R@{k}"] = test["p"]
        rows.append(row)
    result = pd.DataFrame(rows)
    for column in [c for c in result.columns if c.startswith("p_")]:
        result[column + "_holm"] = holm(result[column].tolist()) if len(result) else []
    return result


def by_tag(table: pd.DataFrame) -> pd.DataFrame:
    exploded = table.assign(tag=table["tags"].fillna("").str.split(";")).explode("tag")
    exploded = exploded[exploded["tag"].astype(bool)]
    return (
        exploded.groupby(["tag", "config"])
        .agg(
            n=("query_id", "nunique"),
            MRR=("rr", "mean"),
            AIC=("aic", "mean"),
            R20=("hit20", "mean"),
        )
        .reset_index()
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ranks", type=Path, default=Path("artifacts/retrieval-eval/per-query-ranks.csv")
    )
    parser.add_argument(
        "--reference", default="beit3", help="Method every other one is compared with."
    )
    parser.add_argument("--output", type=Path, help="Default: analysis.md next to --ranks.")
    args = parser.parse_args()

    ranks = pd.read_csv(args.ranks)
    if args.reference not in set(ranks["config"]):
        raise SystemExit(f"Reference {args.reference!r} is not in {sorted(set(ranks['config']))}")
    table = per_query(ranks)
    n = table["query_id"].nunique()
    sections = [
        f"# Analysis of {args.ranks.name}",
        f"{n} queries; minimal detectable paired effect d_z ~ {minimal_detectable_effect(n):.2f} "
        "(alpha 0.05, power 0.8).",
        "## Summary",
        markdown(summarize(ranks).round(3)),
        f"## Against `{args.reference}`",
        "d = mean difference (method - reference); CI resampled by video; p from the sign-flip "
        "test (rr, aic) and exact McNemar (R@k, counts = only this method / only the reference); "
        "`_holm` = Holm-adjusted over methods.",
        markdown(comparisons(table, args.reference).round(4)),
        "## Per tag",
        markdown(by_tag(table).round(3)),
    ]
    output = args.output or args.ranks.with_name("analysis.md")
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("\n\n".join(sections[:6]))
    print(f"\nWritten {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
