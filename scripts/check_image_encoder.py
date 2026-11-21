"""Check that the encoder server prepares images like the ingest notebooks did.

A few keyframes of the index are sent to the server's ``/encode_image`` and the vectors that come
back are compared with the vectors stored in the index for the same keyframes. An image path that
differs from ingestion (a different resize, normalization, model revision...) moves query vectors
out of the index's space and ruins image search without any error, so run this after changing the
encoder notebook or starting it on a new runtime.

    $env:ENCODER_KEY = "..."
    uv run python scripts/check_image_encoder.py --encoder-url https://xxx.trycloudflare.com

The index stores FP16 vectors made by FP16 models, and BEiT-3 runs FP32 on the server, so a cosine
near 0.999 is normal; the default threshold is 0.99. Exit status is 1 below it.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from multimedia_video_rag.retrieval.keyframe_images import KeyframeImages
from multimedia_video_rag.retrieval.remote_encoder import RemoteEncoder
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import MODULES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--index", type=Path, default=Path("indexes/dev"))
    parser.add_argument("--keyframes", type=Path, default=Path("data/hf/keyframe"))
    parser.add_argument("--encoder-url", required=True, help="URL printed by the encoder notebook")
    parser.add_argument("--rows", type=int, default=8, help="How many keyframes to check.")
    parser.add_argument("--min-cosine", type=float, default=0.99)
    return parser.parse_args(argv)


def pick_rows(index: RetrievalIndex, images: KeyframeImages, count: int) -> list[int]:
    """Evenly spaced keyframes whose images are downloaded."""
    total = len(index.frames)
    candidates = np.unique(np.linspace(0, total - 1, num=max(count * 4, count), dtype=np.int64))
    frames = index.frames
    rows = [
        int(row)
        for row in candidates
        if images.available(frames.video_id.iloc[row], frames.level.iloc[row])
    ]
    if not rows:
        raise SystemExit(f"No keyframe images under {images.cache_dir}; run download_keyframes.py")
    keep = np.linspace(0, len(rows) - 1, num=min(count, len(rows)), dtype=np.int64)
    return [rows[i] for i in keep]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    key = os.environ.get("ENCODER_KEY", "")
    if not key:
        raise SystemExit("Set the ENCODER_KEY environment variable")
    index = RetrievalIndex(args.index)
    images = KeyframeImages(args.keyframes, index.frames)
    encoder = RemoteEncoder(args.encoder_url, key, index.manifest)
    encoder.health()  # also refuses a server whose model revisions differ from the index

    worst = {module: 1.0 for module in MODULES}
    print(f"{'row':>8} {'video':<10} {'siglip':>8} {'beit3':>8}")
    for row in pick_rows(index, images, args.rows):
        vectors = encoder.encode_image(images.read(row))
        cosines = {}
        for module in MODULES:
            stored = index.reconstruct(module, np.array([row]))[0]
            sent = vectors[module]
            cosines[module] = float(sent @ stored / (np.linalg.norm(sent) * np.linalg.norm(stored)))
            worst[module] = min(worst[module], cosines[module])
        video = index.frames.video_id.iloc[row]
        print(f"{row:>8} {video:<10} {cosines['siglip']:>8.4f} {cosines['beit3']:>8.4f}")

    bad = [m for m in MODULES if worst[m] < args.min_cosine]
    print(f"lowest cosine: siglip {worst['siglip']:.4f}, beit3 {worst['beit3']:.4f}")
    if bad:
        print(f"FAIL: {', '.join(bad)} below {args.min_cosine}: image preparation differs")
        return 1
    print(f"ok: every cosine >= {args.min_cosine}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
