"""Ordered alignment of query events to keyframes, per video (experimental).

For events e_1..e_K with evidence E[i, t] on keyframe t, every video gets the best path that
gives each event one keyframe, in time order, or skips it:

    score = sum over assigned events of E[i, t_i]
            - lam * (seconds between consecutive assigned keyframes)
            + skip * (number of skipped events)

A skipped event scores ``skip``, so an event is assigned only where its evidence beats that
floor and an event the video shows nowhere neither helps nor hurts. With calibrated evidence,
unrelated keyframes sit near z = 0 and the best of a few hundred of them near z = 3, so
``skip`` reads as "evidence needed to count", the same for every query. ``skip = -inf``
disables skipping: every event must take a keyframe.

Order: by default consecutive assigned events may share a keyframe (several sentences can
describe one shot, as in KIS and QA). With ``strict=True`` they must take different keyframes in
increasing time (TRAKE events are distinct moments).

The recursion keeps, for every keyframe t, the best score of the events so far whose last
assigned keyframe is t, plus the score of skipping all of them. The best predecessor is a
running maximum of ``best[t'] + lam * time[t']`` within the video, so one event costs O(N) for
the whole corpus.

``window`` (seconds) limits the time between two consecutive assigned events: the predecessor
must lie within ``window`` before t. The maximum is then taken over a time window, answered
for every keyframe at once with a sparse table (O(N log N) per event).

``forward_scores`` is the same recursion with log-sum-exp in place of max (the forward algorithm
of the HMM reading): the log of the total weight exp(score) over all ordered paths of a video,
instead of the weight of its best path. It sums over every path, so a video with many mediocre
paths gains over one with a single sharp path, and long videos have more paths; it gives a
ranking of videos but no span.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

NEG = -1e18


@dataclass(frozen=True)
class Alignment:
    video_scores: np.ndarray  # (V,) best path score of every video
    end_rows: np.ndarray  # (V,) last assigned keyframe of that path, -1 when all are skipped
    assigned: list[np.ndarray]  # per event: whether the best state at t assigns the event to t
    previous: list[np.ndarray]  # per event: predecessor keyframe of t, -1 for "none assigned"

    def path(self, video: int) -> list[int]:
        """Keyframe of each event on the video's best path, -1 where the event is skipped."""
        rows = [-1] * len(self.assigned)
        t = int(self.end_rows[video])
        for i in range(len(self.assigned) - 1, -1, -1):
            if t < 0:
                break
            if self.assigned[i][t]:
                rows[i] = t
                t = int(self.previous[i][t])
        return rows


def _running_max(values: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Running maximum within each group (rows of a group are contiguous) and its position."""
    series = pd.Series(values)
    peak = series.groupby(groups).cummax().to_numpy()
    reached = np.where(values >= peak, np.arange(len(values)), -1)
    where = pd.Series(reached).groupby(groups).cummax().to_numpy()
    return peak, where


def _before(
    peak: np.ndarray, where: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Shift a running maximum by one keyframe so that it only sees strictly earlier rows."""
    same = np.concatenate([[False], groups[1:] == groups[:-1]])
    shifted_peak = np.concatenate([[NEG], peak[:-1]])
    shifted_where = np.concatenate([[-1], where[:-1]])
    return np.where(same, shifted_peak, NEG), np.where(same, shifted_where, -1)


def _group_starts(groups: np.ndarray) -> np.ndarray:
    """First index of the group of every element (groups are contiguous)."""
    new = np.concatenate([[True], groups[1:] != groups[:-1]])
    return np.maximum.accumulate(np.where(new, np.arange(len(groups)), 0))


def window_bounds(
    times: np.ndarray, groups: np.ndarray, window: float, strict: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive index range [left, right] of the predecessors of every element.

    A predecessor is in the same group, at most ``window`` seconds earlier, and not later than the
    element itself (strictly earlier in the order when ``strict``). ``right < left`` means none.
    """
    n = len(times)
    starts = _group_starts(groups)
    span = float(times.max() - times.min()) + 1.0
    key = groups.astype(np.float64) * span + (times - times.min())  # increasing over the array
    left = np.maximum(np.searchsorted(key, key - window, side="left"), starts)
    right = np.arange(n) - (1 if strict else 0)
    return left, right


def _window_max(
    values: np.ndarray, left: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Maximum of ``values[left:right + 1]`` for every element and the latest index reaching it."""
    n = len(values)
    peak, where = np.full(n, NEG), np.full(n, -1, dtype=np.int64)
    valid = right >= left
    if not valid.any():
        return peak, where
    table = [np.arange(n)]  # table[k][i]: latest argmax of values[i : i + 2**k]
    k = 1
    while (1 << k) <= n:
        low = table[-1][: n - (1 << k) + 1]
        high = table[-1][(1 << (k - 1)) : (1 << (k - 1)) + n - (1 << k) + 1]
        table.append(np.where(values[high] >= values[low], high, low))
        k += 1
    lo, hi = left[valid], right[valid]
    level = np.frexp(hi - lo + 1)[1] - 1  # floor(log2(length)), exact for integers
    pick = np.empty(len(lo), dtype=np.int64)
    for k in np.unique(level):
        rows = level == k
        a = table[k][lo[rows]]
        b = table[k][hi[rows] - (1 << k) + 1]
        pick[rows] = np.where(values[b] >= values[a], b, a)
    peak[valid], where[valid] = values[pick], pick
    return peak, where


def _group_shift(values: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group maximum of every element, and exp(values - that) (never above 1)."""
    top = pd.Series(values).groupby(groups).transform("max").to_numpy()
    return top, np.exp(values - top)


def _running_logsumexp(values: np.ndarray, groups: np.ndarray, strict: bool) -> np.ndarray:
    """log(sum of exp(values)) over the group's rows up to the element (before it if strict)."""
    top, weight = _group_shift(values, groups)
    total = pd.Series(weight).groupby(groups).cumsum().to_numpy()
    mass = top + np.log(np.maximum(total, 1e-300))
    if not strict:
        return mass
    same = np.concatenate([[False], groups[1:] == groups[:-1]])
    return np.where(same, np.concatenate([[NEG], mass[:-1]]), NEG)


def _window_logsumexp(
    values: np.ndarray, left: np.ndarray, right: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    """log(sum of exp(values[left:right + 1])) for every element (NEG for an empty range)."""
    top, weight = _group_shift(values, groups)
    prefix = pd.Series(weight).groupby(groups).cumsum().to_numpy()  # restarts in every group
    valid = right >= left
    upper = prefix[np.where(valid, right, 0)]
    lower = np.where(left > _group_starts(groups), prefix[np.maximum(left - 1, 0)], 0.0)
    mass = top + np.log(np.maximum(upper - lower, 1e-300))
    return np.where(valid, mass, NEG)


def forward_scores(
    evidence: np.ndarray,
    times: np.ndarray,
    video_codes: np.ndarray,
    *,
    skip: float = 3.0,
    lam: float = 0.02,
    strict: bool = False,
    window: float | None = None,
) -> np.ndarray:
    """Log total weight exp(score) of all ordered paths of every video (0..V-1).

    The arguments and the score of a path are those of ``align``; the best path is replaced by the
    sum over all paths, so the result is never below ``align``'s ``video_scores``.
    """
    evidence = np.atleast_2d(np.asarray(evidence, dtype=np.float64))
    times = np.asarray(times, dtype=np.float64)
    n = evidence.shape[1]
    can_skip = math.isfinite(skip)
    bounds = window_bounds(times, video_codes, window, strict) if window is not None else None
    best = np.full(n, NEG)
    none = 0.0  # log weight of "every event so far skipped"
    for i, row in enumerate(evidence):
        if i == 0:
            from_prev = np.full(n, none)
        else:
            shifted = best + lam * times
            if bounds is None:
                mass = _running_logsumexp(shifted, video_codes, strict)
            else:
                mass = _window_logsumexp(shifted, *bounds, video_codes)
            from_prev = np.logaddexp(none, mass - lam * times)
        take = row + from_prev
        kept = best + skip if can_skip else np.full(n, NEG)
        best = np.logaddexp(take, kept)
        none = none + skip if can_skip else NEG
    top, weight = _group_shift(best, video_codes)
    total = pd.Series(weight).groupby(video_codes).sum().to_numpy()
    first = pd.Series(top).groupby(video_codes).first().to_numpy()
    return np.logaddexp(none, first + np.log(np.maximum(total, 1e-300)))


def align(
    evidence: np.ndarray,
    times: np.ndarray,
    video_codes: np.ndarray,
    *,
    skip: float = 3.0,
    lam: float = 0.02,
    strict: bool = False,
    window: float | None = None,
) -> Alignment:
    """Best ordered path of ``evidence`` (K x N) in every video (``video_codes`` 0..V-1).

    ``window``: seconds allowed between two consecutive assigned events (None: unlimited).
    """
    evidence = np.atleast_2d(np.asarray(evidence, dtype=np.float64))
    times = np.asarray(times, dtype=np.float64)
    n = evidence.shape[1]
    can_skip = math.isfinite(skip)
    bounds = window_bounds(times, video_codes, window, strict) if window is not None else None
    best = np.full(n, NEG)
    none = 0.0  # every event so far skipped
    assigned, previous = [], []
    for i, row in enumerate(evidence):
        if i == 0:
            from_prev, prev = np.full(n, none), np.full(n, -1)
        else:
            if bounds is None:
                peak, where = _running_max(best + lam * times, video_codes)
                if strict:
                    peak, where = _before(peak, where, video_codes)
            else:
                peak, where = _window_max(best + lam * times, *bounds)
            from_assigned = peak - lam * times
            use_none = none >= from_assigned
            from_prev = np.where(use_none, none, from_assigned)
            prev = np.where(use_none, -1, where)
        take = row + from_prev
        kept = best + skip if can_skip else np.full(n, NEG)
        is_assigned = take >= kept
        best = np.where(is_assigned, take, kept)
        assigned.append(is_assigned)
        previous.append(prev)
        none = none + skip if can_skip else NEG

    frame = pd.Series(best).groupby(video_codes)
    scores, ends = frame.max().to_numpy(), frame.idxmax().to_numpy()
    all_skipped = none > scores
    scores = np.where(all_skipped, none, scores)
    ends = np.where(all_skipped, -1, ends)
    return Alignment(scores, ends.astype(np.int64), assigned, previous)
