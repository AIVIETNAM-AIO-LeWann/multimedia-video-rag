"""Corpus calibration, rule-based event split and ordered alignment."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from multimedia_video_rag.retrieval.alignment import align, forward_scores
from multimedia_video_rag.retrieval.calibration import (
    fuse,
    robust_z,
    shot_peakedness,
    shot_starts,
)
from multimedia_video_rag.retrieval.query_structure import split_events, structure_query

# ---- calibration -----------------------------------------------------------------------


def test_robust_z_is_standard_on_gaussian_noise_and_ignores_outliers():
    scores = np.random.default_rng(0).normal(0.1, 0.02, 100_000)
    scores[:10] = 0.5  # a few relevant frames do not move the null distribution
    z = robust_z(scores)
    assert np.median(z[10:]) == pytest.approx(0.0, abs=0.02)
    assert np.std(z[10:]) == pytest.approx(1.0, abs=0.02)
    assert z[0] == pytest.approx(20.0, rel=0.02)


def test_shot_starts_split_on_video_or_shot_change():
    videos = np.array([0, 0, 0, 1, 1, 1])
    shots = np.array([0, 0, 1, 1, 1, 2])
    assert shot_starts(videos, shots).tolist() == [0, 2, 3, 5]


def test_shot_peakedness_counts_shots_not_frames():
    starts = np.array([0, 3, 4, 5])
    z = np.array([9.0, 9.0, 9.0, 2.0, 1.0, 0.5])  # one shot of three near-duplicate frames
    assert shot_peakedness(z, starts, k=2) == pytest.approx(7.0)
    assert shot_peakedness(z, starts, k=10) == pytest.approx(8.5)


def test_fuse_weights():
    starts = np.arange(6)
    sharp = np.array([10.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    flat = np.array([3.0, 3.0, 3.0, 3.0, 2.9, 2.9])
    fused, weights = fuse({"siglip": sharp, "beit3": flat}, starts, "equal")
    assert weights == {"siglip": 0.5, "beit3": 0.5}
    np.testing.assert_allclose(fused, (sharp + flat) / 2)
    _, weights = fuse({"siglip": sharp, "beit3": flat}, starts, "adaptive", k=3)
    assert weights["siglip"] > 0.9
    with pytest.raises(ValueError, match="fusion weights"):
        fuse({"siglip": sharp}, starts, "learned")


# ---- event split -----------------------------------------------------------------------


def test_split_events_removes_discourse_and_keeps_order():
    events = split_events(
        "The clip starts with a person taking a photo of a rhinoceros mural. "
        "It ends with a person photographing graffiti of three monkeys on a bridge."
    )
    assert events == (
        "A person taking a photo of a rhinoceros mural",
        "A person photographing graffiti of three monkeys on a bridge",
    )


def test_split_events_moves_just_before_in_front():
    events = split_events(
        "Four drivers wait at a gas station. Just before, a person closes the fuel tank cap."
    )
    assert events == ("A person closes the fuel tank cap", "Four drivers wait at a gas station")


def test_split_events_splits_then_and_merges_short_fragments():
    assert split_events("A cook chops onions, then fries them in a pan. Then served.") == (
        "A cook chops onions",
        "Fries them in a pan, served",
    )
    assert split_events("Next comes an aerial view of a mine.") == ("An aerial view of a mine",)
    assert split_events("A red car") == ("A red car",)


def test_structure_query_uses_trake_events():
    structured = structure_query("trake", "A lion dance.", "Lion jumps || Lion bows")
    assert structured.events == ("Lion jumps", "Lion bows")
    assert structured.context == "A lion dance."
    assert structure_query("kis", "A red car.", "ignored || here").events == ("A red car",)


# ---- alignment -------------------------------------------------------------------------


def brute_force(
    evidence: np.ndarray, times: np.ndarray, skip: float, lam: float, strict: bool = False
) -> float:
    k, t = evidence.shape
    best = -math.inf
    for choice in itertools.product(range(-1, t), repeat=k):
        picked = [(i, r) for i, r in enumerate(choice) if r >= 0]
        rows = [r for _, r in picked]
        ordered = (
            all(a < b for a, b in itertools.pairwise(rows)) if strict else rows == sorted(rows)
        )
        if not ordered or (not math.isfinite(skip) and len(picked) < k):
            continue
        score = sum(evidence[i, r] for i, r in picked)
        score -= lam * sum(times[b] - times[a] for a, b in itertools.pairwise(rows))
        if math.isfinite(skip):
            score += skip * (k - len(picked))
        best = max(best, score)
    return best


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("skip", [1.0, float("-inf")])
@pytest.mark.parametrize("strict", [False, True])
def test_align_matches_brute_force(seed: int, skip: float, strict: bool):
    rng = np.random.default_rng(seed)
    sizes = [4, 3, 1]
    codes = np.repeat(np.arange(len(sizes)), sizes)
    times = np.concatenate([np.sort(rng.uniform(0, 30, n)) for n in sizes])
    k = int(rng.integers(1, 4))
    evidence = rng.normal(0, 2, (k, len(codes)))
    result = align(evidence, times, codes, skip=skip, lam=0.1, strict=strict)
    for video in range(len(sizes)):
        rows = np.flatnonzero(codes == video)
        expected = brute_force(evidence[:, rows], times[rows], skip, 0.1, strict)
        if not math.isfinite(expected):
            continue  # strict order and no skipping cannot fit more events than keyframes
        assert result.video_scores[video] == pytest.approx(expected)
        path = result.path(video)
        picked = [(i, r) for i, r in enumerate(path) if r >= 0]
        assert all(r in rows for _, r in picked)
        chosen = [r for _, r in picked]
        assert chosen == sorted(chosen)
        assert not strict or len(set(chosen)) == len(chosen)
        score = sum(evidence[i, r] for i, r in picked)
        score -= 0.1 * sum(times[b] - times[a] for a, b in itertools.pairwise(r for _, r in picked))
        if math.isfinite(skip):
            score += skip * (k - len(picked))
        assert score == pytest.approx(expected)


def test_align_skips_an_event_without_evidence():
    times = np.arange(5.0)
    codes = np.zeros(5, dtype=int)
    evidence = np.array([[8, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 9.0]])
    result = align(evidence, times, codes, skip=3.0, lam=0.0)
    assert result.path(0) == [0, -1, 4]
    assert result.video_scores[0] == pytest.approx(8 + 3 + 9)


def test_align_allows_two_events_on_one_keyframe():
    evidence = np.array([[0.0, 5.0], [0.0, 5.0]])
    result = align(evidence, np.array([0.0, 1.0]), np.zeros(2, dtype=int), skip=3.0, lam=1.0)
    assert result.path(0) == [1, 1]


def test_strict_order_never_shares_a_keyframe():
    evidence = np.array([[0.0, 5.0, 0.0], [0.0, 5.0, 4.0]])
    times, codes = np.array([0.0, 1.0, 2.0]), np.zeros(3, dtype=int)
    loose = align(evidence, times, codes, skip=3.0, lam=0.0)
    strict = align(evidence, times, codes, skip=3.0, lam=0.0, strict=True)
    assert loose.path(0) == [1, 1]
    assert strict.path(0) == [1, 2]
    assert strict.video_scores[0] == pytest.approx(9.0)


def test_strict_order_stays_inside_each_video():
    evidence = np.array([[0.0, 0.0, 6.0], [0.0, 0.0, 0.0]])
    codes = np.array([0, 0, 1])
    result = align(evidence, np.array([0.0, 1.0, 0.0]), codes, skip=3.0, lam=0.0, strict=True)
    assert result.path(1) == [2, -1]  # video 1 has one keyframe: the second event is skipped


# ---- time window and forward variant ---------------------------------------------------


def path_scores(evidence, times, skip, lam, strict=False, window=None):
    """Score of every valid ordered path of one video (by enumeration)."""
    k, t = evidence.shape
    for choice in itertools.product(range(-1, t), repeat=k):
        picked = [(i, r) for i, r in enumerate(choice) if r >= 0]
        rows = [r for _, r in picked]
        ordered = (
            all(a < b for a, b in itertools.pairwise(rows)) if strict else rows == sorted(rows)
        )
        if not ordered or (not math.isfinite(skip) and len(picked) < k):
            continue
        gaps = [times[b] - times[a] for a, b in itertools.pairwise(rows)]
        if window is not None and any(gap > window for gap in gaps):
            continue
        score = sum(evidence[i, r] for i, r in picked) - lam * sum(gaps)
        yield score + (skip * (k - len(picked)) if math.isfinite(skip) else 0.0)


def small_world(seed: int):
    rng = np.random.default_rng(seed)
    sizes = [4, 3, 1]
    codes = np.repeat(np.arange(len(sizes)), sizes)
    times = np.concatenate([np.sort(rng.uniform(0, 30, n)) for n in sizes])
    evidence = rng.normal(0, 2, (int(rng.integers(1, 4)), len(codes)))
    return sizes, codes, times, evidence


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("skip", [1.0, float("-inf")])
@pytest.mark.parametrize("strict", [False, True])
def test_windowed_align_matches_brute_force(seed: int, skip: float, strict: bool):
    sizes, codes, times, evidence = small_world(seed)
    result = align(evidence, times, codes, skip=skip, lam=0.1, strict=strict, window=9.0)
    for video in range(len(sizes)):
        rows = np.flatnonzero(codes == video)
        scores = list(path_scores(evidence[:, rows], times[rows], skip, 0.1, strict, 9.0))
        if not scores:
            continue
        assert result.video_scores[video] == pytest.approx(max(scores))
        picked = [(i, r) for i, r in enumerate(result.path(video)) if r >= 0]
        gaps = [times[b] - times[a] for a, b in itertools.pairwise(r for _, r in picked)]
        assert all(gap <= 9.0 + 1e-9 for gap in gaps)  # the returned path obeys the window


def test_an_unlimited_window_is_the_plain_alignment():
    rng = np.random.default_rng(5)
    sizes = [30, 20, 25, 1]
    codes = np.repeat(np.arange(len(sizes)), sizes)
    times = np.concatenate([np.sort(rng.uniform(0, 200, n)) for n in sizes])
    evidence = rng.normal(0, 2, (3, len(codes)))
    for strict in (False, True):
        plain = align(evidence, times, codes, skip=2.0, lam=0.02, strict=strict)
        wide = align(evidence, times, codes, skip=2.0, lam=0.02, strict=strict, window=1e9)
        np.testing.assert_allclose(wide.video_scores, plain.video_scores)
        assert [wide.path(v) for v in range(4)] == [plain.path(v) for v in range(4)]


def test_the_window_forbids_a_distant_second_event():
    times, codes = np.array([0.0, 10.0, 100.0]), np.zeros(3, dtype=int)
    evidence = np.array([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    far = align(evidence, times, codes, skip=0.0, lam=0.0)
    near = align(evidence, times, codes, skip=0.0, lam=0.0, window=50.0)
    assert far.path(0) == [0, 2] and far.video_scores[0] == pytest.approx(10.0)
    assert near.video_scores[0] == pytest.approx(5.0)  # one event has to be skipped


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("skip", [1.0, float("-inf")])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("window", [None, 9.0])
def test_forward_scores_match_the_sum_over_all_paths(seed, skip, strict, window):
    sizes, codes, times, evidence = small_world(seed)
    scores = forward_scores(
        evidence, times, codes, skip=skip, lam=0.1, strict=strict, window=window
    )
    viterbi = align(evidence, times, codes, skip=skip, lam=0.1, strict=strict, window=window)
    for video in range(len(sizes)):
        rows = np.flatnonzero(codes == video)
        every = list(path_scores(evidence[:, rows], times[rows], skip, 0.1, strict, window))
        if not every:
            continue
        assert scores[video] == pytest.approx(math.log(sum(math.exp(s) for s in every)))
        assert scores[video] >= viterbi.video_scores[video] - 1e-9  # sum of paths >= best path
