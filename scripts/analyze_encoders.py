"""How much do SigLIP 2 and BEiT-3 complement each other on the labeled queries? (experimental)

For every labeled KIS/QA query and each encoder, scores of the whole corpus are standardised
against the corpus (z = (s - mean) / sd). Per query it reports:

- ``z_<enc>``: z of the best keyframe inside the labeled interval (widened by ``--tolerance-sec``),
  the separation delta of that encoder for this query;
- ``rank_<enc>``: rank of that keyframe among all keyframes (no shot collapsing);
- ``rank_sum``: the same for the equal-weight sum of the two z-scores;
- ``rho``: Pearson correlation of z_siglip and z_beit3 over the whole corpus.

Summary: R@k of each encoder, of the oracle (per query, the better encoder) and of the z-sum, the
mean deltas and rho, and the Gaussian condition under which the equal-weight sum beats the
stronger encoder, delta_weak > delta_strong * (sqrt(2 (1 + rho)) - 1)
(docs/research/foundations.md 4.3). Writes ``per-query-encoders.csv`` and ``summary.json``.

    uv run python scripts/analyze_encoders.py --queries artifacts/eval/queries.csv --split dev
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from multimedia_video_rag.retrieval.evaluation import load_queries
from multimedia_video_rag.retrieval.query_vectors import QueryVectorStore, normalize_text
from multimedia_video_rag.retrieval.remote_encoder import RemoteEncoder
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import MODULES, DenseScorer

RECALL_AT = (1, 5, 20, 100)


def zscore(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(np.float64)
    return (scores - scores.mean()) / max(scores.std(), 1e-12)


def rank_of(scores: np.ndarray, row: int) -> int:
    return int(np.sum(scores > scores[row])) + 1


def sum_beats_stronger(delta_s: float, delta_b: float, rho: float) -> bool:
    strong, weak = max(delta_s, delta_b), min(delta_s, delta_b)
    return weak > strong * (math.sqrt(2 * (1 + rho)) - 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("indexes/dev"))
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    parser.add_argument("--vectors", type=Path, default=Path("artifacts/eval/query-vectors.npz"))
    parser.add_argument("--encoder-url")
    parser.add_argument("--tolerance-sec", type=float, default=2.0)
    parser.add_argument("--matrix-cache", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/encoder-analysis"))
    args = parser.parse_args()

    queries = [q for q in load_queries(args.queries) if q.task in ("kis", "qa")]
    if args.split != "all":
        queries = [q for q in queries if q.split == args.split]
    if not queries:
        raise SystemExit(f"No KIS/QA queries for split {args.split!r}")
    index = RetrievalIndex(args.index)
    encoder = None
    if args.encoder_url:
        key = os.environ.get("ENCODER_KEY")
        if not key:
            raise SystemExit("Set ENCODER_KEY to the key printed by the encoder notebook")
        encoder = RemoteEncoder(args.encoder_url, key, index.manifest)
    try:
        vectors = QueryVectorStore(args.vectors, index.manifest, encoder).vectors(
            [q.query_en for q in queries]
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    scorer = DenseScorer(index, args.matrix_cache or Path("artifacts/cache") / args.index.name)
    videos = index.frames["video_id"].to_numpy()
    times = index.frames["timestamp_sec"].to_numpy()

    rows = []
    for q in queries:
        event = q.events[0]
        relevant = np.flatnonzero(
            (videos == q.video_id)
            & (times >= event.start_sec - args.tolerance_sec)
            & (times <= event.end_sec + args.tolerance_sec)
        )
        if len(relevant) == 0:
            continue
        query_vectors = vectors[normalize_text(q.query_en)]
        z = {m: zscore(scorer.scores(m, query_vectors[m])) for m in MODULES}
        z_sum = z["siglip"] + z["beit3"]
        record = {"query_id": q.query_id, "task": q.task, "tags": ";".join(q.tags)}
        for name, values in (*z.items(), ("sum", z_sum)):
            best = int(relevant[np.argmax(values[relevant])])
            record[f"rank_{name}"] = rank_of(values, best)
            if name in MODULES:
                record[f"z_{name}"] = float(values[best])
        record["rho"] = float(np.corrcoef(z["siglip"], z["beit3"])[0, 1])
        rows.append(record)

    table = pd.DataFrame(rows)
    table["rank_oracle"] = table[["rank_siglip", "rank_beit3"]].min(axis=1)
    summary: dict[str, object] = {"queries": len(table)}
    for name in ("siglip", "beit3", "sum", "oracle"):
        summary[name] = {f"R@{k}": float((table[f"rank_{name}"] <= k).mean()) for k in RECALL_AT}
        summary[name]["MRR"] = float((1.0 / table[f"rank_{name}"]).mean())
    delta_s, delta_b = float(table["z_siglip"].mean()), float(table["z_beit3"].mean())
    rho = float(table["rho"].mean())
    summary.update(
        delta_siglip=delta_s,
        delta_beit3=delta_b,
        rho=rho,
        sum_beats_stronger=sum_beats_stronger(delta_s, delta_b, rho),
        siglip_better_queries=int((table["rank_siglip"] < table["rank_beit3"]).sum()),
        beit3_better_queries=int((table["rank_beit3"] < table["rank_siglip"]).sum()),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "per-query-encoders.csv", index=False, encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
