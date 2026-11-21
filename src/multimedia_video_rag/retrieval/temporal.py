"""Faithful re-implementations of the seed papers' temporal search (experimental).

Both start from a pivot keyframe the user picked and look for the start and end of the moment
in the same video, with one sub-query for the start and one for the end.

- ``dual_query_search``: arXiv:2504.08384, Algorithm 4. Walk left from the pivot scoring frames
  with the start sub-query, and right with the end sub-query, for at most ``max_steps`` keyframes
  each (the paper's 20) or until a score falls below ``min_score``; then pick the pair (start in
  left + pivot, end in pivot + right) with the highest summed score whose distance is at most
  ``max_gap`` keyframes. The paper gives neither the threshold nor gap_C: ``None`` disables them.
- ``abts``: arXiv:2504.09298, Algorithms 1-2 (ABTS). For each window w in (10, 15, 20) s, the
  start is the frame in [t_p - w, t_p] and the end the frame in [t_p, t_p + w] with the highest
  confidence c_i = lam_s * s_i + lam_t * t_i, where s_i is the cosine to the sub-query and the
  stability t_i = 1 - min(1, 2 * std{e_j . e_i : j in N_i}) over the ``neighbors`` keyframes on
  each side of i in the same video. The best window wins. lam_s, lam_t and |N_i| are not given in
  the paper; defaults are 1, 1 and 2 per side. Because c_i does not depend on the window and the
  windows are nested, the result equals a single 20 s window.
- ``pivot_shot``: the pivot's shot as the moment (a reference, not from either paper).

All functions take frame rows of one index (rows of a video are contiguous and in time order)
and return a ``Span`` of rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from multimedia_video_rag.retrieval.baselines import video_spans


@dataclass(frozen=True)
class Span:
    start_row: int
    end_row: int


def dual_query_search(
    pivot: int,
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    video_codes: np.ndarray,
    *,
    max_steps: int = 20,
    min_score: float | None = None,
    max_gap: int | None = None,
) -> Span:
    first, last = (int(v[pivot]) for v in video_spans(video_codes))
    left, row = [pivot], pivot - 1
    while row >= first and pivot - row <= max_steps:
        if min_score is not None and start_scores[row] < min_score:
            break
        left.append(row)
        row -= 1
    right, row = [pivot], pivot + 1
    while row < last and row - pivot <= max_steps:
        if min_score is not None and end_scores[row] < min_score:
            break
        right.append(row)
        row += 1
    best, best_score = Span(pivot, pivot), -np.inf
    for s in left:
        for e in right:
            if max_gap is not None and e - s > max_gap:
                continue
            score = float(start_scores[s] + end_scores[e])
            if score > best_score:
                best, best_score = Span(s, e), score
    return best


def stability(
    rows: np.ndarray, matrix: np.ndarray, video_codes: np.ndarray, neighbors: int
) -> np.ndarray:
    """t_i = 1 - min(1, 2 std{e_j . e_i}) over ``neighbors`` keyframes on each side, same video."""
    starts, ends = video_spans(video_codes)
    out = np.empty(len(rows), dtype=np.float64)
    for n, i in enumerate(rows):
        lo, hi = max(int(starts[i]), i - neighbors), min(int(ends[i]), i + neighbors + 1)
        others = [j for j in range(lo, hi) if j != i]
        if len(others) < 2:
            out[n] = 1.0  # one neighbour or none: no spread to measure
            continue
        sims = matrix[others].astype(np.float32) @ matrix[i].astype(np.float32)
        out[n] = 1.0 - min(1.0, 2.0 * float(np.std(sims)))
    return out


def abts(
    pivot: int,
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    matrix: np.ndarray,
    times: np.ndarray,
    video_codes: np.ndarray,
    *,
    windows: Sequence[float] = (10.0, 15.0, 20.0),
    lam_s: float = 1.0,
    lam_t: float = 1.0,
    neighbors: int = 2,
) -> Span:
    first, last = (int(v[pivot]) for v in video_spans(video_codes))
    rows = np.arange(first, last)
    t_pivot = times[pivot]
    best_start, best_end = (pivot, -np.inf), (pivot, -np.inf)
    for w in windows:
        before = rows[(times[rows] >= t_pivot - w) & (rows <= pivot)]
        after = rows[(times[rows] <= t_pivot + w) & (rows >= pivot)]
        for side, candidates, scores in (
            ("start", before, start_scores),
            ("end", after, end_scores),
        ):
            confidence = lam_s * scores[candidates] + lam_t * stability(
                candidates, matrix, video_codes, neighbors
            )
            k = int(np.argmax(confidence))
            pick = (int(candidates[k]), float(confidence[k]))
            if side == "start" and pick[1] > best_start[1]:
                best_start = pick
            if side == "end" and pick[1] > best_end[1]:
                best_end = pick
    return Span(best_start[0], best_end[0])


def pivot_shot(pivot: int, video_codes: np.ndarray, shot_ids: np.ndarray) -> Span:
    """Rows of the pivot's shot."""
    first, last = (int(v[pivot]) for v in video_spans(video_codes))
    rows = np.arange(first, last)
    same = rows[shot_ids[rows] == shot_ids[pivot]]
    return Span(int(same.min()), int(same.max()))
