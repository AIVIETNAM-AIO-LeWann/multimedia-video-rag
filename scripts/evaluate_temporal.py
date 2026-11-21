"""Evaluate the seed papers' temporal search on labeled moments (experimental).

For every labeled KIS/QA query, a pivot keyframe is chosen in two ways:

- ``oracle``: the keyframe of the labeled video closest to the middle of the labeled interval;
- ``system``: the top-1 keyframe of a first-stage baseline (``--pivot-baseline``), scored only when
  it falls in the labeled video (otherwise the moment is counted as missed).

From the pivot, three methods predict the moment [start, end]: ``dual-query``
(arXiv:2504.08384, Alg. 4), ``abts`` (arXiv:2504.09298) and ``pivot-shot`` (the pivot's shot, a
reference). Start and end sub-queries are the first and last events of the rule-based split
(``query_structure``); a one-event query uses the same text for both. All three use BEiT-3 scores,
the encoder of 2504.09298. Metrics (``evaluation.span_metrics``): IoU with the labeled interval
widened by ``--tolerance-sec``, overlap, start and end errors in seconds.

Writes ``per-query-spans.csv``, ``summary.csv`` and ``run.json`` to ``--output-dir``.

    uv run python scripts/evaluate_temporal.py --queries artifacts/eval/queries.csv --split dev
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from multimedia_video_rag.retrieval.baselines import BASELINES, BaselineConfig, run_baseline
from multimedia_video_rag.retrieval.evaluation import load_queries, span_metrics
from multimedia_video_rag.retrieval.query_structure import structure_query
from multimedia_video_rag.retrieval.query_vectors import QueryVectorStore, normalize_text
from multimedia_video_rag.retrieval.remote_encoder import RemoteEncoder
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import DenseScorer
from multimedia_video_rag.retrieval.temporal import abts, dual_query_search, pivot_shot

METHODS = ("dual-query", "abts", "pivot-shot")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("indexes/dev"))
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    parser.add_argument("--vectors", type=Path, default=Path("artifacts/eval/query-vectors.npz"))
    parser.add_argument("--encoder-url", help="Needed only for texts missing in --vectors.")
    parser.add_argument("--pivot-baseline", default="beit3", choices=BASELINES)
    parser.add_argument("--tolerance-sec", type=float, default=2.0)
    parser.add_argument("--matrix-cache", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/temporal-eval"))
    return parser.parse_args()


def oracle_pivot(query, frames: pd.DataFrame) -> int:
    event = query.events[0]
    rows = frames.index[frames["video_id"] == query.video_id].to_numpy()
    middle = (event.start_sec + event.end_sec) / 2
    return int(rows[np.argmin(np.abs(frames["timestamp_sec"].to_numpy()[rows] - middle))])


def main() -> int:
    args = parse_args()
    queries = [q for q in load_queries(args.queries) if q.task in ("kis", "qa")]
    if args.split != "all":
        queries = [q for q in queries if q.split == args.split]
    if not queries:
        raise SystemExit(f"No KIS/QA queries for split {args.split!r}")

    index = RetrievalIndex(args.index)
    frames = index.frames
    times = frames["timestamp_sec"].to_numpy()
    encoder = None
    if args.encoder_url:
        key = os.environ.get("ENCODER_KEY")
        if not key:
            raise SystemExit("Set ENCODER_KEY to the key printed by the encoder notebook")
        encoder = RemoteEncoder(args.encoder_url, key, index.manifest)
    store = QueryVectorStore(args.vectors, index.manifest, encoder)

    parts = {}
    for q in queries:
        events = structure_query(q.task, q.query_en).events
        parts[q.query_id] = (events[0], events[-1])
    texts = [q.query_en for q in queries] + [t for pair in parts.values() for t in pair]
    try:
        vectors = store.vectors(texts)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    scorer = DenseScorer(index, args.matrix_cache or Path("artifacts/cache") / args.index.name)
    beit3 = scorer.matrices["beit3"]

    rows = []
    for query in queries:
        start_text, end_text = parts[query.query_id]
        start_scores = scorer.scores("beit3", vectors[normalize_text(start_text)]["beit3"])
        end_scores = scorer.scores("beit3", vectors[normalize_text(end_text)]["beit3"])
        top = run_baseline(
            args.pivot_baseline,
            index,
            scorer,
            vectors[normalize_text(query.query_en)],
            BaselineConfig(limit=1),
        )
        pivots = {"oracle": oracle_pivot(query, frames), "system": top[0] if top else None}
        for pivot_name, pivot in pivots.items():
            in_video = pivot is not None and frames.video_id[pivot] == query.video_id
            for method in METHODS:
                record = {
                    "query_id": query.query_id,
                    "task": query.task,
                    "pivot": pivot_name,
                    "method": method,
                    "pivot_in_video": in_video,
                }
                if not in_video:
                    record.update(iou=0.0, overlaps=0.0, start_error=np.nan, end_error=np.nan)
                    rows.append(record)
                    continue
                if method == "dual-query":
                    span = dual_query_search(pivot, start_scores, end_scores, index.video_codes)
                elif method == "abts":
                    span = abts(pivot, start_scores, end_scores, beit3, times, index.video_codes)
                else:
                    span = pivot_shot(pivot, index.video_codes, index.shot_ids)
                record.update(
                    start_sec=float(times[span.start_row]),
                    end_sec=float(times[span.end_row]),
                    **span_metrics(
                        query,
                        str(frames.video_id[pivot]),
                        float(times[span.start_row]),
                        float(times[span.end_row]),
                        args.tolerance_sec,
                    ),
                )
                rows.append(record)

    spans = pd.DataFrame(rows)
    summary = (
        spans.groupby(["pivot", "method"])
        .agg(
            n=("query_id", "count"),
            pivot_in_video=("pivot_in_video", "mean"),
            iou=("iou", "mean"),
            overlaps=("overlaps", "mean"),
            median_start_error=("start_error", "median"),
            median_end_error=("end_error", "median"),
        )
        .reset_index()
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spans.to_csv(args.output_dir / "per-query-spans.csv", index=False, encoding="utf-8")
    summary.to_csv(args.output_dir / "summary.csv", index=False, encoding="utf-8")
    run = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "queries_file": str(args.queries),
        "queries_sha256": hashlib.sha256(args.queries.read_bytes()).hexdigest(),
        "split": args.split,
        "pivot_baseline": args.pivot_baseline,
        "pivot_config": asdict(BaselineConfig(limit=1)),
        "sub_queries": "rule-based split: first and last event",
        "dual_query": {"max_steps": 20, "min_score": None, "max_gap": None},
        "abts": {"windows": [10, 15, 20], "lam_s": 1.0, "lam_t": 1.0, "neighbors": 2},
        "tolerance_sec": args.tolerance_sec,
        "index_manifest": {
            k: index.manifest.get(k) for k in ("index_schema_version", "created_at", "sources")
        },
    }
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.round(3).to_string(index=False))
    print(f"\nReports: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
