"""Faithful re-implementations of the two seed papers' search components (experimental).

Every baseline turns one query (a vector per encoder) into ranked frame rows, on exact
full-corpus scores:

- ``siglip`` / ``beit3`` / ``rrf`` / ``max-norm``: ``system.dual_encoder_search``;
- ``paper-ensemble``: arXiv:2504.08384, Algorithm 3. Each encoder keeps its top ``M=50``
  frames, scores are divided by that encoder's top score, weighted and summed; a frame
  outside an encoder's top-M gets nothing from it. The union of the two lists is returned, as in
  the paper, so after shot collapsing it can hold fewer than ``limit`` frames;
- ``paper-ensemble+neighbor@r``: the same paper's Algorithm 2 before Algorithm 3 (its Fig. 1
  order). A frame's score becomes the sum of the scores of the keyframes within ``r`` positions of
  it in the same video, itself included. The paper gives no window; ``r`` = 1, 2, 3 keyframes
  (about +-1.5 / 3 / 4.5 s here) are offered, and ``paper-ensemble+neighbor`` uses
  ``neighbor_radius``;
- ``superglobal-paper`` / ``superglobal-code``: arXiv:2504.09298 (GRAB) reranks BEiT-3 results
  with SuperGlobal (Shao et al., ICCV 2023, arXiv:2308.06954). The paper and its official code
  (github.com/ShihaoShao-GH/SuperGlobal, ``MDescAug`` + ``RerankwMDA``) differ, so both are kept.
  Shared: the top ``M=400`` frames are reranked, the rest keep their first-stage order; a frame
  descriptor is refined with its ``K=9`` nearest neighbours,

      g_dr = (g_d + sum_i beta (g_d . g_i) g_i) / (1 + sum_i beta (g_d . g_i)),  beta = 0.15,

  and the final score is (S1 + S2) / 2 with S1 = q . g_dr.

  * ``-paper``: the query vector is also a neighbour candidate when refining frames (the paper
    says the query takes part); the expanded descriptor g_qe is the element-wise max of the
    refined descriptors of the top-K frames of the first stage; S2 = g_qe . g_d (original).
  * ``-code``: neighbours come only from the M x M candidate matrix (the frame itself is the first
    of its K + 1 neighbours, weight 1); frames are reordered by S1; g_qe is the element-wise max of
    the refined descriptors of the top K + 1 by S1; S2 = g_qe . g_dr (refined). No descriptor is
    re-normalised, as in the code.

  SuperGlobal was designed for image-to-image retrieval; with a text query S2 is an image-image
  score on another scale than S1. That mismatch is part of what is measured.

``collapse_shots`` (one keyframe per shot) is applied to every baseline alike.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import FUSIONS, DenseScorer, dual_encoder_search

NEIGHBOR_RADII = (1, 2, 3)
BASELINES = (
    *FUSIONS,
    "paper-ensemble",
    *(f"paper-ensemble+neighbor@{r}" for r in NEIGHBOR_RADII),
    "superglobal-paper",
    "superglobal-code",
)


@dataclass(frozen=True)
class BaselineConfig:
    weight_siglip: float = 0.5
    pool_k: int = 1000
    collapse_shots: bool = True
    limit: int = 100
    ensemble_m: int = 50
    neighbor_radius: int = 2  # for the name without "@r"
    superglobal_m: int = 400
    superglobal_k: int = 9
    superglobal_beta: float = 0.15


def top_rows(scores: np.ndarray, m: int) -> np.ndarray:
    """Rows of the ``m`` highest scores, best first (ties by row)."""
    m = min(m, len(scores))
    rows = np.argpartition(-scores, m - 1)[:m]
    return rows[np.lexsort((rows, -scores[rows]))]


def collapse(
    rows: np.ndarray, video_codes: np.ndarray, shot_ids: np.ndarray, limit: int, by_shot: bool
) -> list[int]:
    """First ``limit`` ranked rows, keeping only the best keyframe of each (video, shot)."""
    kept, seen = [], set()
    for row in rows:
        if by_shot:
            key = (int(video_codes[row]), int(shot_ids[row]))
            if key in seen:
                continue
            seen.add(key)
        kept.append(int(row))
        if len(kept) == limit:
            break
    return kept


def video_spans(video_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row, the first row and one past the last row of its video (rows are contiguous)."""
    n = len(video_codes)
    change = np.flatnonzero(np.diff(video_codes)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    video = np.repeat(np.arange(len(starts)), ends - starts)
    return starts[video], ends[video]


def neighbor_sum(scores: np.ndarray, video_codes: np.ndarray, radius: int) -> np.ndarray:
    """Sum of scores over keyframes within ``radius`` positions in the same video."""
    starts, ends = video_spans(video_codes)
    cumulative = np.concatenate([[0.0], np.cumsum(scores, dtype=np.float64)])
    rows = np.arange(len(scores))
    lo = np.maximum(rows - radius, starts)
    hi = np.minimum(rows + radius + 1, ends)
    return (cumulative[hi] - cumulative[lo]).astype(np.float32)


def paper_ensemble(
    scores: Mapping[str, np.ndarray], weights: Mapping[str, float], m: int
) -> tuple[np.ndarray, np.ndarray]:
    """arXiv:2504.08384 Algorithm 3: weighted sum of max-normalized top-M scores."""
    total = sum(weights.values())
    fused: dict[int, float] = {}
    for module, weight in weights.items():
        if weight <= 0:
            continue
        rows = top_rows(scores[module], m)
        values = scores[module][rows]
        top = max(float(values[0]), 1e-6)
        for row, value in zip(rows.tolist(), values.tolist(), strict=True):
            fused[row] = fused.get(row, 0.0) + value / top * weight / total
    rows = np.fromiter(fused, dtype=np.int64, count=len(fused))
    values = np.fromiter(fused.values(), dtype=np.float64, count=len(fused))
    order = np.lexsort((rows, -values))
    return rows[order], values[order]


def _refine(
    descriptors: np.ndarray, pool: np.ndarray, k: int, beta: float, exclude_self: bool
) -> np.ndarray:
    """g_dr = (g_d + sum_i beta (g_d.g_i) g_i) / (1 + sum_i beta (g_d.g_i)) over K neighbours."""
    similarity = descriptors @ pool.T
    if exclude_self:
        np.fill_diagonal(similarity[:, : len(descriptors)], -np.inf)
    k = min(k, similarity.shape[1] - (1 if exclude_self else 0))
    order = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    weights = beta * np.take_along_axis(similarity, order, axis=1)
    numerator = descriptors + np.einsum("mk,mkd->md", weights, pool[order])
    return numerator / (1.0 + weights.sum(axis=1))[:, None]


def superglobal_paper(
    query: np.ndarray, scores: np.ndarray, matrix: np.ndarray, m: int, k: int, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """SuperGlobal as written in the paper (see module docstring), on the top ``m`` frames."""
    rows = top_rows(scores, m)
    descriptors = matrix[rows].astype(np.float32)
    query = np.asarray(query, dtype=np.float32).reshape(-1)
    pool = np.vstack([descriptors, query[None, :]])
    refined = _refine(descriptors, pool, k, beta, exclude_self=True)
    expanded = refined[: min(k, len(rows))].max(axis=0)
    final = (refined @ query + descriptors @ expanded) / 2.0
    order = np.lexsort((rows, -final))
    return rows[order], final[order]


def superglobal_code(
    query: np.ndarray, scores: np.ndarray, matrix: np.ndarray, m: int, k: int, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """SuperGlobal as in the official MDescAug + RerankwMDA code, on the top ``m`` frames."""
    rows = top_rows(scores, m)
    descriptors = matrix[rows].astype(np.float32)
    query = np.asarray(query, dtype=np.float32).reshape(-1)
    k1 = min(k + 1, len(rows))  # "including oneself"
    similarity = descriptors @ descriptors.T
    order = np.argsort(-similarity, axis=1, kind="stable")[:, :k1]
    weights = np.take_along_axis(similarity, order, axis=1)
    weights[:, 1:] *= beta
    weights[:, 0] = 1.0
    refined = np.einsum("mk,mkd->md", weights, descriptors[order]) / weights.sum(axis=1)[:, None]
    s1 = refined @ query
    by_s1 = np.argsort(-s1, kind="stable")
    expanded = refined[by_s1[:k1]].max(axis=0)
    final = (s1 + refined @ expanded) / 2.0
    order = np.lexsort((rows, -final))
    return rows[order], final[order]


def _with_tail(reranked: np.ndarray, scores: np.ndarray, limit: int) -> np.ndarray:
    """Reranking reorders the pool only; the list continues in the first-stage order."""
    tail = top_rows(scores, len(reranked) + 20 * limit)[len(reranked) :]
    return np.concatenate([reranked, tail])


def run_baseline(
    name: str,
    index: RetrievalIndex,
    scorer: DenseScorer,
    vectors: Mapping[str, np.ndarray],
    config: BaselineConfig | None = None,
) -> list[int]:
    """Ranked frame rows (best first, at most ``config.limit``) of one baseline."""
    config = config or BaselineConfig()
    base, _, suffix = name.partition("@")
    if name not in BASELINES and base != "paper-ensemble+neighbor":
        raise ValueError(f"Unknown baseline {name!r}; choose from {BASELINES}")
    if name in FUSIONS:
        results = dual_encoder_search(
            index,
            vectors,
            fusion=name,
            weight_siglip=config.weight_siglip,
            pool_k=config.pool_k,
            collapse_shots=config.collapse_shots,
            limit=config.limit,
            scorer=scorer,
        )
        return [r.frame_row for r in results]

    scores = {m: scorer.scores(m, vectors[m]) for m in ("siglip", "beit3")}
    weights = {"siglip": config.weight_siglip, "beit3": 1.0 - config.weight_siglip}
    if name == "paper-ensemble":
        rows, _ = paper_ensemble(scores, weights, config.ensemble_m)
    elif base == "paper-ensemble+neighbor":
        radius = int(suffix) if suffix else config.neighbor_radius
        smoothed = {m: neighbor_sum(s, index.video_codes, radius) for m, s in scores.items()}
        rows, _ = paper_ensemble(smoothed, weights, config.ensemble_m)
    else:
        rerank = superglobal_paper if name == "superglobal-paper" else superglobal_code
        reranked, _ = rerank(
            vectors["beit3"],
            scores["beit3"],
            scorer.matrices["beit3"],
            config.superglobal_m,
            config.superglobal_k,
            config.superglobal_beta,
        )
        rows = _with_tail(reranked, scores["beit3"], config.limit)
    return collapse(rows, index.video_codes, index.shot_ids, config.limit, config.collapse_shots)
