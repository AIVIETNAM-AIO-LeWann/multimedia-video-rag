"""Corpus-calibrated evidence for one text query (experimental).

Cosine scores of SigLIP 2 and BEiT-3 live on different scales, and so do scores of different
sub-queries. Almost every keyframe in the corpus is unrelated to a given query, so the score
distribution over the whole corpus is a usable "null" distribution: a score is turned into a
robust z-score against it,

    z = (s - median(s)) / (1.4826 * MAD(s)),

which reads the same for every encoder and every sub-query ("how far above an ordinary frame").

Encoders are then fused per query, ``E = sum_m w_m * z_m``. With ``adaptive`` weights each
encoder is weighted by how sharply its best shots stand out: the z of its best shot minus the z
of its ``k``-th best shot (keyframes of one shot are near duplicates, so shots are counted, not
frames). With ``equal`` weights both count the same.

Hub correction (optional): news footage has keyframes that score high for almost any query
(studio, anchor desk, graphics). ``hub_m(f)`` is the mean z of keyframe f over a bank of generic
scene descriptions (``data/hub-query-bank.txt``), and ``z - hub_m`` removes that general
attraction. The offsets are tied to the bank, the index build and the encoder revisions, and
loading refuses statistics computed for anything else.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

MAD_TO_SIGMA = 1.4826
FUSION_WEIGHTS = ("equal", "adaptive")
HUB_BANK = Path(__file__).parent / "data" / "hub-query-bank.txt"


def robust_z(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    median = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median)))
    return (scores - median) / max(MAD_TO_SIGMA * mad, 1e-6)


def shot_starts(video_codes: np.ndarray, shot_ids: np.ndarray) -> np.ndarray:
    """First row of every run of rows with the same (video, shot); rows are ordered by time."""
    change = (np.diff(video_codes) != 0) | (np.diff(shot_ids) != 0)
    return np.concatenate([[0], np.flatnonzero(change) + 1])


def shot_peakedness(z: np.ndarray, starts: np.ndarray, k: int) -> float:
    """z of the best shot minus z of the k-th best shot (each shot scored by its best keyframe)."""
    best = np.maximum.reduceat(z, starts)
    k = min(k, len(best))
    kth = -np.partition(-best, k - 1)[k - 1]
    return float(best.max() - kth)


def fuse(
    zs: Mapping[str, np.ndarray], starts: np.ndarray, mode: str = "adaptive", k: int = 20
) -> tuple[np.ndarray, dict[str, float]]:
    """Fused evidence over the corpus and the weight given to each encoder."""
    if mode not in FUSION_WEIGHTS:
        raise ValueError(f"Unknown fusion weights {mode!r}; choose from {FUSION_WEIGHTS}")
    if mode == "equal":
        raw = {m: 1.0 for m in zs}
    else:
        raw = {m: max(shot_peakedness(z, starts, k), 1e-3) for m, z in zs.items()}
    total = sum(raw.values())
    weights = {m: w / total for m, w in raw.items()}
    fused = sum(weights[m] * zs[m] for m in zs)
    return np.asarray(fused, dtype=np.float32), weights


def load_hub_bank(path: Path = HUB_BANK) -> list[str]:
    """Generic scene descriptions of the bank, one per line (comments and blanks skipped)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def bank_sha256(texts: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def hub_offsets(z_by_query: Iterable[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Mean z of every keyframe over the bank queries (one {module: z} mapping per query)."""
    total: dict[str, np.ndarray] = {}
    count = 0
    for zs in z_by_query:
        for module, z in zs.items():
            total[module] = total.get(module, 0.0) + np.asarray(z, dtype=np.float64)
        count += 1
    if count == 0:
        raise ValueError("The hub bank is empty")
    return {m: (t / count).astype(np.float32) for m, t in total.items()}


def _hub_meta(manifest: Mapping[str, Any], texts: Sequence[str]) -> dict[str, Any]:
    return {
        "bank_sha256": bank_sha256(texts),
        "bank_size": len(texts),
        "index_created_at": str(manifest.get("created_at", "")),
        "frames": int(manifest["frame_count"]),
        "model_revisions": {m: e["model_revisions"] for m, e in manifest["faiss"].items()},
    }


def save_hub_stats(
    path: Path,
    offsets: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    texts: Sequence[str],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.npz")
    np.savez(partial, meta=json.dumps(_hub_meta(manifest, texts)), **offsets)
    partial.replace(path)


def load_hub_stats(
    path: Path, manifest: Mapping[str, Any], texts: Sequence[str]
) -> dict[str, np.ndarray]:
    """Hub offsets of ``path``; refuses statistics of another bank, index build or encoder."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        offsets = {m: data[m] for m in manifest["faiss"]}
    expected = _hub_meta(manifest, texts)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(
                f"{path}: hub statistics do not match ({key}: file {meta.get(key)!r}, "
                f"now {value!r}); rebuild with scripts/build_hub_stats.py"
            )
    return offsets
