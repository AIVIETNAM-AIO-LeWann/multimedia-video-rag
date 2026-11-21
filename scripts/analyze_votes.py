"""Count blind A/B votes from the UI and test each pair of methods (experimental).

Reads the votes written by scripts/serve_ui.py (``--votes``). For every pair of methods it keeps
the latest vote per query (a query voted twice for the same pair counts once), counts wins of each
method and ties, and runs an exact two-sided sign test on the non-tied votes; p-values are
Holm-adjusted over the pairs. With ``--sheet`` (the labeling sheet) the counts are also given per
tag. Writes ``votes-analysis.md`` next to the votes file.

    uv run python scripts/analyze_votes.py --votes artifacts/labels/ab-votes.csv `
        --sheet artifacts/eval/aic2026-labeling-sheet.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from multimedia_video_rag.retrieval.statistics import holm, sign_test


def latest_votes(votes: pd.DataFrame) -> pd.DataFrame:
    votes = votes.copy()
    pair = votes.apply(lambda r: tuple(sorted((r["method_a"], r["method_b"]))), axis=1)
    votes["first"] = [p[0] for p in pair]
    votes["second"] = [p[1] for p in pair]
    votes["query_key"] = votes["query_id"].fillna("").astype(str)
    blank = votes["query_key"] == ""
    votes.loc[blank, "query_key"] = votes.loc[blank, "query_en"].astype(str)
    votes = votes.sort_values("voted_at")
    return votes.drop_duplicates(["first", "second", "query_key"], keep="last")


def tally(votes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (first, second), group in votes.groupby(["first", "second"]):
        wins_first = int((group["winner"] == first).sum())
        wins_second = int((group["winner"] == second).sum())
        ties = int((group["winner"] == "tie").sum())
        rows.append(
            {
                "A": first,
                "B": second,
                "queries": len(group),
                "A wins": wins_first,
                "B wins": wins_second,
                "ties": ties,
                "p": sign_test(wins_first, wins_second),
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = holm(table["p"].tolist())
    return table


def markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(none)"
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--votes", type=Path, default=Path("artifacts/labels/ab-votes.csv"))
    parser.add_argument("--sheet", type=Path, help="Labeling sheet, for per-tag counts.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    votes = latest_votes(pd.read_csv(args.votes, encoding="utf-8-sig"))
    sections = [
        f"# Blind A/B votes ({args.votes.name})",
        f"{len(votes)} votes after keeping the latest per query and pair. Sign test on non-tied "
        "votes; `p_holm` is Holm-adjusted over pairs.",
        markdown(tally(votes).round(4)),
    ]
    if args.sheet:
        sheet = pd.read_csv(args.sheet, encoding="utf-8-sig")
        tags = dict(zip(sheet["query_id"], sheet["tags"].fillna(""), strict=True))
        exploded = votes.assign(
            tag=votes["query_key"].map(lambda q: tags.get(q, "")).str.split(";")
        )
        exploded = exploded.explode("tag")
        exploded = exploded[exploded["tag"].astype(bool)]
        parts = []
        for tag, group in exploded.groupby("tag"):
            table = tally(group)
            if not table.empty:
                parts.append(table.assign(tag=tag))
        if parts:
            sections += ["## Per tag", markdown(pd.concat(parts).round(4))]
    output = args.output or args.votes.with_name("votes-analysis.md")
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("\n\n".join(sections[:3]))
    print(f"\nWritten {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
