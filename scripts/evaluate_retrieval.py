"""Evaluate the search baselines on a labeled query CSV (experimental).

Query file format: ``multimedia_video_rag.retrieval.evaluation``. Baselines:
``multimedia_video_rag.retrieval.baselines``. Every ``query_en`` is searched as one vector, so TRAKE
queries are scored as frame retrieval here (a frame inside any event hits).

Query vectors are read from ``--vectors``; queries missing there are encoded in one request by
notebooks/retrieval/query-encoder-server.ipynb (``--encoder-url``, key in ``ENCODER_KEY``) and
added to the file, so later runs need no server.

Writes ``per-query-ranks.csv``, ``summary.csv`` and ``run.json`` (configuration, hashes of the
query and vector files, index and encoder revisions) to ``--output-dir``.

    $env:ENCODER_KEY = "..."
    uv run python scripts/evaluate_retrieval.py --queries artifacts/eval/queries.csv `
        --encoder-url https://xxx.trycloudflare.com --split dev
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

from multimedia_video_rag.retrieval.baselines import BaselineConfig
from multimedia_video_rag.retrieval.evaluation import (
    first_relevant_rank,
    first_video_rank,
    load_queries,
    summarize,
)
from multimedia_video_rag.retrieval.llm_structure import GeminiStructurer
from multimedia_video_rag.retrieval.methods import METHODS, MethodRunner
from multimedia_video_rag.retrieval.query_vectors import QueryVectorStore
from multimedia_video_rag.retrieval.remote_encoder import RemoteEncoder
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import DenseScorer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("indexes/dev"))
    parser.add_argument("--queries", type=Path, required=True, help="Labeled queries CSV.")
    parser.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    parser.add_argument("--vectors", type=Path, default=Path("artifacts/eval/query-vectors.npz"))
    parser.add_argument("--encoder-url", help="Needed only for queries missing in --vectors.")
    parser.add_argument("--configs", default=",".join(METHODS))
    parser.add_argument("--weight-siglip", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--tolerance-sec", type=float, default=2.0)
    parser.add_argument(
        "--no-collapse-shots", action="store_true", help="Keep several keyframes per shot."
    )
    parser.add_argument(
        "--matrix-cache",
        type=Path,
        help="FP16 vector cache (default artifacts/cache/<index name>).",
    )
    parser.add_argument(
        "--structure-cache",
        type=Path,
        default=Path("artifacts/eval/query-structure-gemini.json"),
        help="Gemini query structures for v2-llm (scripts/structure_queries.py).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/retrieval-eval"))
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    args = parse_args()
    configs = [name for name in args.configs.split(",") if name]
    unknown = set(configs) - set(METHODS)
    if unknown:
        raise SystemExit(f"Unknown configs {sorted(unknown)}; choose from {METHODS}")

    queries = load_queries(args.queries)
    if args.split != "all":
        queries = [q for q in queries if q.split == args.split]
    if not queries:
        raise SystemExit(f"No queries for split {args.split!r}")

    index = RetrievalIndex(args.index)
    unknown_videos = sorted({q.video_id for q in queries} - set(index.frames["video_id"]))
    if unknown_videos:
        raise SystemExit(f"Videos not in the index: {unknown_videos[:10]}")

    encoder = None
    if args.encoder_url:
        key = os.environ.get("ENCODER_KEY")
        if not key:
            raise SystemExit("Set ENCODER_KEY to the key printed by the encoder notebook")
        encoder = RemoteEncoder(args.encoder_url, key, index.manifest)
    store = QueryVectorStore(args.vectors, index.manifest, encoder)
    scorer = DenseScorer(index, args.matrix_cache or Path("artifacts/cache") / args.index.name)
    # Evaluation never calls Gemini: v2-llm reads the cache only (empty key), else uses the rules.
    structurer = GeminiStructurer(args.structure_cache, api_key="")
    runner = MethodRunner(index, scorer, store, structurer=structurer)
    # Encode every text of every method first, so a run needs one server request at most.
    texts = [
        t for q in queries for name in configs for t in runner.texts_for(name, q.query_en, q.task)
    ]
    try:
        store.vectors(texts)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    config = BaselineConfig(
        weight_siglip=args.weight_siglip,
        collapse_shots=not args.no_collapse_shots,
        limit=args.limit,
    )
    print(f"Queries: {len(queries)} ({args.split}) | index frames: {len(index.frames)}")

    rows = []
    for query in queries:
        for name in configs:
            frame_rows = runner.run(
                name,
                query.query_en,
                query.task,
                limit=config.limit,
                collapse=config.collapse_shots,
                weight_siglip=config.weight_siglip,
            )
            rank = first_relevant_rank(query, frame_rows, index.frames, args.tolerance_sec)
            video_rank = first_video_rank(query, frame_rows, index.frames)
            rows.append(
                {
                    "config": name,
                    "query_id": query.query_id,
                    "task": query.task,
                    "tags": ";".join(query.tags),
                    "rank": np.nan if rank is None else rank,
                    "video_rank": np.nan if video_rank is None else video_rank,
                    "video_id": query.video_id,
                    "returned": len(frame_rows),
                    "top1_frame_uid": index.frames.frame_uid[frame_rows[0]] if frame_rows else None,
                }
            )

    ranks = pd.DataFrame(rows)
    summary = summarize(ranks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(args.output_dir / "per-query-ranks.csv", index=False, encoding="utf-8")
    summary.to_csv(args.output_dir / "summary.csv", index=False, encoding="utf-8")
    run = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "queries_file": str(args.queries),
        "queries_sha256": sha256(args.queries),
        "vectors_file": str(args.vectors),
        "vectors_sha256": sha256(args.vectors),
        "split": args.split,
        "configs": configs,
        "baseline_config": asdict(config),
        "tolerance_sec": args.tolerance_sec,
        "index": str(args.index),
        "index_manifest": {
            k: index.manifest.get(k) for k in ("index_schema_version", "created_at", "sources")
        },
        "encoder_models": {m: e.get("model_revisions") for m, e in index.manifest["faiss"].items()},
    }
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.round(3).to_string(index=False))
    print(f"\nReports: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
