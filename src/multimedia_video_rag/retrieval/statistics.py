"""Paired significance tests for comparing search methods on few queries (experimental).

With 60-90 labeled queries only medium effects are detectable (n ~ 7.85 / d_z^2 at alpha 0.05,
power 0.8), so every comparison reports an effect size and a confidence interval, not only a
p-value (Smucker et al., CIKM 2007; Sakai 2014):

- ``mcnemar``: exact two-sided test for a paired binary outcome such as R@k; only discordant
  queries count, b ~ Bin(b + c, 1/2) under the null;
- ``sign_test``: the same exact test for blind A/B votes (wins of A vs wins of B, ties left out);
- ``randomization_test``: paired sign-flip test of the mean difference (MRR, AIC score);
- ``cluster_bootstrap_ci``: percentile interval of the mean difference, resampling whole videos,
  because queries that share a video are not independent;
- ``holm``: Holm step-down adjustment for several comparisons (strong family-wise control);
- ``effect_size``: d_z = mean / sd of the paired differences.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def mcnemar(first: Sequence[bool], second: Sequence[bool]) -> dict[str, float]:
    """Exact McNemar test; ``first`` and ``second`` are per-query successes of two methods."""
    a = np.asarray(first, dtype=bool)
    b = np.asarray(second, dtype=bool)
    only_first = int(np.sum(a & ~b))
    only_second = int(np.sum(~a & b))
    n = only_first + only_second
    if n == 0:
        return {"only_first": 0, "only_second": 0, "p": 1.0}
    tail = sum(math.comb(n, i) for i in range(min(only_first, only_second) + 1)) / 2**n
    return {"only_first": only_first, "only_second": only_second, "p": min(1.0, 2 * tail)}


def sign_test(wins_a: int, wins_b: int) -> float:
    """Exact two-sided sign test of a blind A/B comparison (ties already left out)."""
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins_a, wins_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def randomization_test(differences: Sequence[float], draws: int = 100_000, seed: int = 0) -> float:
    """Two-sided p-value of a paired sign-flip test of mean(differences) = 0."""
    d = np.asarray(differences, dtype=np.float64)
    if len(d) == 0 or not np.any(d):
        return 1.0
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(draws, len(d)))
    flipped = np.abs((signs * d).mean(axis=1))
    return float((np.sum(flipped >= observed - 1e-12) + 1) / (draws + 1))


def cluster_bootstrap_ci(
    differences: Sequence[float],
    clusters: Sequence[object],
    draws: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile CI of mean(differences), resampling clusters (videos) with replacement."""
    d = np.asarray(differences, dtype=np.float64)
    labels = np.asarray(clusters)
    groups = [d[labels == c] for c in dict.fromkeys(labels.tolist())]
    sums = np.array([g.sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(groups), size=(draws, len(groups)))
    means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def effect_size(differences: Sequence[float]) -> float:
    """d_z = mean / sd (sample sd) of paired differences; 0 when there is no spread."""
    d = np.asarray(differences, dtype=np.float64)
    if len(d) < 2:
        return 0.0
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else 0.0


def minimal_detectable_effect(
    n: int, alpha_z: float = 1.959964, power_z: float = 0.841621
) -> float:
    """Smallest d_z detectable with ``n`` paired queries (normal approximation)."""
    return (alpha_z + power_z) / math.sqrt(n) if n > 0 else math.inf
