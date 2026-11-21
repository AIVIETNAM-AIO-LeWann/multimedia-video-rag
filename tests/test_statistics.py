"""Paired tests: McNemar, randomization, cluster bootstrap, Holm, effect sizes."""

from __future__ import annotations

import numpy as np
import pytest

from multimedia_video_rag.retrieval.statistics import (
    cluster_bootstrap_ci,
    effect_size,
    holm,
    mcnemar,
    minimal_detectable_effect,
    randomization_test,
)


def test_mcnemar_counts_only_discordant_queries():
    first = [True] * 9 + [False] * 1 + [True] * 30
    second = [False] * 9 + [True] * 1 + [True] * 30
    result = mcnemar(first, second)
    assert (result["only_first"], result["only_second"]) == (9, 1)
    assert result["p"] == pytest.approx(0.02148, abs=1e-4)  # 2 * 11 / 1024
    assert mcnemar([True] * 8 + [False] * 2, [False] * 8 + [True] * 2)["p"] == pytest.approx(
        0.1094, abs=1e-4
    )
    assert mcnemar([True, False], [True, False]) == {"only_first": 0, "only_second": 0, "p": 1.0}


def test_randomization_test():
    assert randomization_test([0.0] * 10) == 1.0
    assert randomization_test([0.5] * 20, draws=20_000) < 0.001
    noise = np.random.default_rng(1).normal(0, 1, 40)
    assert randomization_test(noise - noise.mean(), draws=20_000) > 0.9


def test_cluster_bootstrap_ci_resamples_whole_clusters():
    d = np.array([1.0, 1.0, 1.0, -1.0])
    low, high = cluster_bootstrap_ci(d, ["v1", "v1", "v1", "v2"], draws=4_000)
    assert -1.0 <= low <= 0.5 <= high <= 1.0
    constant = cluster_bootstrap_ci([0.2] * 6, ["a", "b", "c", "a", "b", "c"], draws=1_000)
    assert constant == pytest.approx((0.2, 0.2))


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_effect_size_and_detectable_effect():
    assert effect_size([1.0, 2.0, 3.0]) == pytest.approx(2.0)
    assert effect_size([1.0, 1.0]) == 0.0
    assert minimal_detectable_effect(60) == pytest.approx(0.3617, abs=1e-3)
    assert minimal_detectable_effect(87) == pytest.approx(0.30, abs=0.01)
