"""Bayesian relevance feedback: the update, its validation and its use in the pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from test_pipeline import DIM, MODULES, unit, world  # noqa: F401  (fixture)

from multimedia_video_rag.retrieval.feedback import MAX_ROUNDS, bayes_feedback, check_rounds

N = 300


@pytest.fixture
def two_looks():
    """Keyframes 0-4 look like X, 5-9 like Y; all ten match the query equally well."""
    rng = np.random.default_rng(0)
    matrices = {m: unit(rng.normal(size=(N, 16))) for m in MODULES}
    for module in MODULES:
        x, y = unit(rng.normal(size=16)), unit(rng.normal(size=16))
        matrices[module][0:5] = unit(x + 0.05 * rng.normal(size=(5, 16)))
        matrices[module][5:10] = unit(y + 0.05 * rng.normal(size=(5, 16)))
    evidence = np.zeros(N, dtype=np.float32)
    evidence[:10] = 5.0
    return matrices, evidence


def test_feedback_favours_keyframes_that_look_like_the_liked_one(two_looks):
    matrices, evidence = two_looks
    rounds = [{"liked": [0], "shown": [0, 5]}]
    out = bayes_feedback(matrices, evidence, rounds, pool=50)
    assert out[1:5].min() > out[6:10].max()  # X-like keyframes now above Y-like ones
    assert out[0] > out[5]
    assert out[10:].max() <= 1e-6  # nothing outside the evidence is lifted above its start


def test_rounds_accumulate_and_unliked_rounds_change_nothing(two_looks):
    matrices, evidence = two_looks
    one = bayes_feedback(matrices, evidence, [{"liked": [0], "shown": [0, 5]}], pool=50)
    two = bayes_feedback(matrices, evidence, [{"liked": [0], "shown": [0, 5]}] * 2, pool=50)
    assert (two[1] - two[6]) == pytest.approx(2 * (one[1] - one[6]), rel=1e-4)
    none = bayes_feedback(matrices, evidence, [{"liked": [], "shown": [0, 5]}], pool=50)
    np.testing.assert_allclose(none[:10], evidence[:10])


def test_the_other_displayed_items_are_what_the_choice_is_against(two_looks):
    matrices, evidence = two_looks
    against_y = bayes_feedback(matrices, evidence, [{"liked": [0], "shown": [0, 5]}], pool=50)
    alone = bayes_feedback(matrices, evidence, [{"liked": [0], "shown": [0]}], pool=50)
    assert alone[6] == pytest.approx(alone[1], abs=1e-3)  # nothing to choose against: no preference
    assert against_y[1] - against_y[6] > 0.5


def test_the_encoder_weight_selects_whose_distances_count(two_looks):
    matrices, evidence = two_looks
    matrices = {m: matrices[m].copy() for m in MODULES}
    matrices["beit3"][0:10] = unit(
        np.random.default_rng(9).normal(size=(10, 16))
    )  # BEiT-3 sees noise
    rounds = [{"liked": [0], "shown": [0, 5]}]
    siglip = bayes_feedback(matrices, evidence, rounds, weight_siglip=1.0, pool=50)
    beit3 = bayes_feedback(matrices, evidence, rounds, weight_siglip=0.0, pool=50)
    assert siglip[1:5].min() > siglip[6:10].max()
    assert not beit3[1:5].min() > beit3[6:10].max()


def test_keyframes_outside_the_pool_stay_below_a_strongly_penalised_pool(two_looks):
    matrices, evidence = two_looks
    evidence = evidence.copy()
    evidence[10:] = -1.0 - 1e-3 * np.arange(N - 10)  # distinct, so the pool is well defined
    # Two liked items that look different: every pool keyframe is far from one of them, so the
    # log prior drags the whole pool below the corpus minimum. Before the fix the corpus then
    # tied at that minimum.
    rounds = [{"liked": [0, 5], "shown": [0, 5, 10, 11]}]
    out = bayes_feedback(matrices, evidence, rounds, pool=20, sigma=0.02)
    pool = np.argsort(-evidence)[:20]
    outside = np.setdiff1d(np.arange(N), pool)
    assert out[pool].min() < evidence.min()  # the case that broke
    assert out[outside].max() < out[pool].min()


def test_check_rounds_validates():
    assert check_rounds([{"liked": [3, 3, 1], "shown": [2]}], 10) == [([1, 3], [1, 2, 3])]
    with pytest.raises(ValueError, match="rows must be"):
        check_rounds([{"liked": [10], "shown": []}], 10)
    with pytest.raises(ValueError, match="rows must be"):
        check_rounds([{"liked": [], "shown": [-1]}], 10)
    with pytest.raises(ValueError, match="lists of rows"):
        check_rounds([{"liked": "ab", "shown": [None]}], 10)
    with pytest.raises(ValueError, match="at most"):
        check_rounds([{"liked": [], "shown": []}] * (MAX_ROUNDS + 1), 10)
    with pytest.raises(ValueError, match="displayed rows"):
        check_rounds([{"liked": [], "shown": list(range(501))}], 1000)


def test_bayes_feedback_validates_its_options(two_looks):
    matrices, evidence = two_looks
    with pytest.raises(ValueError, match="weight_siglip"):
        bayes_feedback(matrices, evidence, [], weight_siglip=1.5)
    with pytest.raises(ValueError, match="sigma"):
        bayes_feedback(matrices, evidence, [], sigma=0.0)
    out = bayes_feedback(matrices, evidence, [], pool=N * 2)  # a pool above the corpus is fine
    np.testing.assert_allclose(out, evidence)


def test_search_feedback_reranks_the_moments(world):  # noqa: F811
    make, index, scorer, source = world
    rng = np.random.default_rng(21)
    for module in MODULES:  # a second place that matches "scene a", looking a little different
        scorer.matrices[module][400:403] = unit(
            source.table["scene a"][module] + 0.4 * rng.normal(size=DIM)
        )
    searcher = make(limit=10)
    video = lambda result: [int(index.video_codes[r]) for r in result.frame_rows]  # noqa: E731
    assert video(searcher.search("scene a"))[:2] == [3, 6]
    shown = [195, 401, 30, 100]
    like_y = searcher.search_feedback("scene a", [{"liked": [401], "shown": shown}])
    like_x = searcher.search_feedback("scene a", [{"liked": [195], "shown": shown}])
    assert video(like_y)[0] == 6 and video(like_x)[0] == 3
    assert like_y.whole == "scene a" and like_y.parts == ()
    assert (
        like_y.spans[0][0] <= index.frames.timestamp_sec[like_y.frame_rows[0]] <= like_y.spans[0][1]
    )
    with pytest.raises(ValueError, match="rows must be"):
        searcher.search_feedback("scene a", [{"liked": [10**6], "shown": []}])
