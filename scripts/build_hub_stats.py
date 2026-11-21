"""Compute per-keyframe hub statistics for hub correction (experimental, run once per index).

Encodes the generic scene descriptions of ``retrieval/data/hub-query-bank.txt`` with the encoder
server (notebooks/retrieval/query-encoder-server.ipynb), scores the whole corpus with each
description, and stores the mean robust z of every keyframe (see ``retrieval/calibration.py``).
The file is tied to the bank, the index build and the encoder revisions; other code refuses it
when any of them changes.

    $env:ENCODER_KEY = "..."
    uv run python scripts/build_hub_stats.py --encoder-url https://xxx.trycloudflare.com
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from multimedia_video_rag.retrieval.calibration import (
    HUB_BANK,
    hub_offsets,
    load_hub_bank,
    robust_z,
    save_hub_stats,
)
from multimedia_video_rag.retrieval.remote_encoder import RemoteEncoder
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import MODULES, DenseScorer


def default_output(index_dir: Path) -> Path:
    return Path("artifacts/cache") / index_dir.name / "hub-stats.npz"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("indexes/dev"))
    parser.add_argument("--encoder-url", required=True)
    parser.add_argument("--bank", type=Path, default=HUB_BANK)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--matrix-cache", type=Path)
    args = parser.parse_args()
    key = os.environ.get("ENCODER_KEY")
    if not key:
        raise SystemExit("Set ENCODER_KEY to the key printed by the encoder notebook")

    index = RetrievalIndex(args.index)
    texts = load_hub_bank(args.bank)
    encoder = RemoteEncoder(args.encoder_url, key, index.manifest)
    encoder.health()
    print(f"Encoding {len(texts)} bank descriptions ...", flush=True)
    vectors = encoder.encode_many(texts)
    scorer = DenseScorer(index, args.matrix_cache or Path("artifacts/cache") / args.index.name)

    def z_scores():
        for number, text in enumerate(texts, start=1):
            yield {m: robust_z(scorer.scores(m, vectors[text][m])) for m in MODULES}
            if number % 25 == 0:
                print(f"  scored {number}/{len(texts)}", flush=True)

    offsets = hub_offsets(z_scores())
    output = args.output or default_output(args.index)
    save_hub_stats(output, offsets, index.manifest, texts)
    for module, values in offsets.items():
        top = np.argsort(-values)[:3]
        print(
            f"{module}: hub offset mean {values.mean():.2f}, max {values.max():.2f} "
            f"(keyframes {[index.frames.frame_uid[i] for i in top]})"
        )
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
