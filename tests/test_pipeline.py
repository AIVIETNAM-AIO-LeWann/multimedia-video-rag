"""Architecture v2 pipeline: calibrated evidence, moments, ordered parts, feedback, boundaries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from multimedia_video_rag.retrieval.methods import METHODS, MethodRunner
from multimedia_video_rag.retrieval.pipeline import (
    V2_METHODS,
    MomentSearcher,
    V2Config,
    expected_noise_max,
    standardise,
)

MODULES = ("siglip", "beit3")
DIM = 64
BOTH = "A red car on the road. Then a dog jumps over a fence."


def unit(rows: np.ndarray) -> np.ndarray:
    return (rows / np.linalg.norm(rows, axis=-1, keepdims=True)).astype(np.float32)


class FakeIndex:
    """Videos of 60 keyframes, 2 s apart, 3 keyframes per shot."""

    def __init__(self, videos: Sequence[str], per_video: int = 60) -> None:
        self.frames = pd.DataFrame(
            {
                "video_id": np.repeat(list(videos), per_video),
                "timestamp_sec": np.tile(np.arange(per_video) * 2.0, len(videos)),
            }
        )
        self.video_codes = pd.factorize(self.frames["video_id"])[0]
        self.shot_ids = np.tile(np.arange(per_video) // 3, len(videos))


class FakeScorer:
    def __init__(self, matrices: dict[str, np.ndarray]) -> None:
        self.matrices = matrices

    def scores(self, module: str, query: np.ndarray) -> np.ndarray:
        return self.matrices[module] @ query


class FakeVectors:
    def __init__(self, table: dict[str, dict[str, np.ndarray]]) -> None:
        self.table = table
        self.requested: list[list[str]] = []

    def health(self) -> dict:
        return {}

    def vectors(self, texts):
        self.requested.append(list(texts))
        return {t: self.table[t] for t in texts}


@pytest.fixture
def world():
    videos = [f"V{i}" for i in range(10)]
    index = FakeIndex(videos)
    rng = np.random.default_rng(11)
    n = len(index.frames)
    matrices = {m: unit(rng.normal(size=(n, DIM))) for m in MODULES}
    target_a = {m: unit(rng.normal(size=DIM)) for m in MODULES}
    target_b = {m: unit(rng.normal(size=DIM)) for m in MODULES}
    # V3, shots 4-6 (rows 192-200): scene A spans three consecutive shots
    for m in MODULES:
        matrices[m][192:201] = target_a[m]
        matrices[m][210] = target_b[m]  # V3, shot 10: scene B, 20 s after A
        matrices[m][30] = target_b[m]  # V0, shot 10: scene B alone, earlier in another video
    table = {
        "scene a": target_a,
        "scene b": target_b,
        BOTH: {m: unit(target_a[m] + target_b[m]) for m in MODULES},
        "A red car on the road": target_a,
        "A dog jumps over a fence": target_b,
    }
    scorer, source = FakeScorer(matrices), FakeVectors(table)

    def make(**config) -> MomentSearcher:
        return MomentSearcher(index, scorer, source, V2Config(**config))

    return make, index, scorer, source


def test_expected_noise_max():
    assert expected_noise_max(1) == 0.0
    assert expected_noise_max(100) == pytest.approx(2.5, abs=0.1)
    assert expected_noise_max(300) == pytest.approx(2.85, abs=0.1)


def test_standardise():
    z = standardise(np.array([1.0, 2.0, 3.0, 4.0]))
    assert z.mean() == pytest.approx(0.0, abs=1e-6) and z.std() == pytest.approx(1.0, abs=1e-6)


def test_keyframe_unit_lists_one_keyframe_per_shot(world):
    make, index, *_ = world
    rows = make(unit="keyframe", limit=10).search("scene a").frame_rows
    assert rows[0] in range(192, 201)
    shots = [(index.video_codes[r], index.shot_ids[r]) for r in rows]
    assert len(shots) == len(set(shots))


def test_consecutive_above_noise_shots_merge_into_one_moment(world):
    make, index, *_ = world
    result = make(limit=10).search("scene a")
    top = result.moments[0]
    assert (top.video, top.last_shot - top.first_shot) == (3, 2)  # three shots, one moment
    assert result.frame_rows[0] in range(192, 201)
    assert result.spans[0] == (index.frames.timestamp_sec[192], index.frames.timestamp_sec[200])
    moments = [(m.video, m.first_shot, m.last_shot) for m in result.moments]
    assert len(moments) == len(set(moments))


def test_ordered_parts_find_the_video_with_both_scenes(world):
    make, *_ = world
    whole_only = make(limit=10).search(BOTH)
    parts = make(parts=True, limit=10).search(BOTH)
    assert parts.parts == ("A red car on the road", "A dog jumps over a fence")
    top = parts.moments[0]
    assert top.video == 3 and top.parts == (0, 1)
    assert top.first_shot <= 64 < 70 <= top.last_shot  # spans scene A (shot 64) to B (shot 70)
    assert whole_only.parts == ()


def test_a_single_part_alone_does_not_beat_both_parts(world):
    make, *_ = world
    result = make(parts=True, limit=10).search(BOTH)
    scores = {m.video: m.score for m in result.moments if m.parts}
    assert scores[3] > scores.get(0, -np.inf)


def test_feedback_is_gated_by_the_corpus_noise_maximum(world):
    make, *_ = world
    gated = make(prf=True, limit=10)
    assert gated.feedback(np.zeros(600, dtype=np.float32), []) is None
    weak = [m for m in gated.moments(np.random.default_rng(0).normal(size=600).astype(np.float32))]
    weak.sort(key=lambda m: -m.score)
    assert gated.feedback(np.zeros(600, dtype=np.float32), weak[:1]) is None or weak[0].score >= 3.5
    strong = gated.search("scene a")
    assert strong.prf_applied
    assert strong.frame_rows[0] in range(192, 201)


def test_hub_needs_statistics(world):
    make, *_ = world
    with pytest.raises(ValueError, match="hub"):
        make(hub=True)


def test_method_runner_dispatches_baselines_and_v2(world):
    _, index, scorer, source = world
    runner = MethodRunner(index, scorer, source)
    assert set(V2_METHODS) <= set(METHODS)
    assert runner.texts_for("v2-parts", BOTH) == [
        BOTH,
        "A red car on the road",
        "A dog jumps over a fence",
    ]
    assert runner.texts_for("rrf", "scene a") == ["scene a"]
    for name in V2_METHODS:
        rows = runner.run(name, "scene a", limit=5)
        assert rows[0] in range(192, 201), name
    with pytest.raises(ValueError, match="Unknown method"):
        runner.run("cea", "scene a")


class FakeStructurer:
    def __init__(self, known: dict) -> None:
        self.known = known

    def structure(self, text: str):
        from multimedia_video_rag.retrieval.llm_structure import Structure

        if text not in self.known:
            raise ValueError("not cached")
        whole, parts = self.known[text]
        return Structure(whole, parts)


def test_llm_structure_is_used_when_cached_and_rules_otherwise(world):
    _, index, scorer, source = world
    config = V2Config(parts=True, structure="llm", limit=10)
    cached = FakeStructurer({BOTH: ("scene a", ("scene a", "scene b"))})
    searcher = MomentSearcher(index, scorer, source, config, structurer=cached)
    result = searcher.search(BOTH)
    assert result.parts == ("scene a", "scene b")
    assert result.moments[0].video == 3 and result.moments[0].parts == (0, 1)
    missing = MomentSearcher(index, scorer, source, config, structurer=FakeStructurer({}))
    assert missing.search(BOTH).parts == ("A red car on the road", "A dog jumps over a fence")


# ---- contrast, window, forward variant, boundary refinement, anchor ---------------------------


def test_contrast_adds_the_inside_minus_outside_score(world):
    make, *_ = world
    plain, boosted = make(limit=10), make(limit=10, contrast=1.0, contrast_shots=2)
    evidence = plain.evidence(plain.vectors.vectors(["scene a"])["scene a"])
    base = {(m.first_shot, m.last_shot): m.score for m in plain.moments(evidence)}
    raised = {(m.first_shot, m.last_shot): m.score for m in boosted.moments(evidence)}
    shots = plain.shot_scores(evidence)
    inside, outside = shots[64:67].mean(), shots[[62, 63, 67, 68]].mean()  # scene a: shots 64-66
    assert raised[(64, 66)] == pytest.approx(base[(64, 66)] + (inside - outside))
    assert raised[(64, 66)] > base[(64, 66)]
    assert make(contrast=1.0).search("scene a").frame_rows[0] in range(192, 201)


def test_window_limits_the_gap_between_parts(world):
    make, *_ = world
    # scene a ends at 36 s of video 3 (shot 66), scene b is at 60 s (shot 70): a 24 s gap
    for window, together in ((None, True), (30.0, True), (10.0, False)):
        result = make(parts=True, window=window, limit=10).search(BOTH)
        pair = [m for m in result.moments if m.video == 3 and m.parts == (0, 1)]
        assert bool(pair) is together, window


def test_forward_ranking_keeps_the_span_of_the_best_path(world):
    make, *_ = world
    best = make(parts=True, limit=10).search(BOTH).moments[0]
    forward = make(parts=True, forward=True, limit=10).search(BOTH).moments[0]
    assert (forward.video, forward.first_shot, forward.last_shot, forward.parts) == (
        best.video,
        best.first_shot,
        best.last_shot,
        best.parts,
    )
    assert forward.score >= best.score  # the sum over all paths is not below the best path


def test_refine_moves_the_start_to_where_the_evidence_rises(world):
    make, index, scorer, _ = world
    for module in MODULES:  # the first keyframe of scene a's first shot no longer shows it
        scorer.matrices[module][192] = unit(np.random.default_rng(3).normal(size=DIM))
    t = index.frames.timestamp_sec
    plain = make(limit=5).search("scene a")
    refined = make(limit=5, refine=True).search("scene a")
    assert plain.spans[0] == (t[192], t[200])
    assert refined.spans[0] == (t[193], t[200])
    assert refined.spans[0][0] <= t[refined.frame_rows[0]] <= refined.spans[0][1]


def test_refine_keeps_a_flat_moment_as_it_is(world):
    make, index, *_ = world
    t = index.frames.timestamp_sec
    assert make(limit=5, refine=True).search("scene a").spans[0] == (t[192], t[200])


def test_anchored_search_stays_in_the_anchor_video(world):
    make, index, *_ = world
    searcher = make(parts=True, limit=5)
    both = searcher.search_anchored(BOTH, 196)  # a keyframe of scene a (shot 65 of video 3)
    (moment,) = both.moments
    assert moment.video == 3 and moment.first_shot <= 65 <= moment.last_shot
    assert moment.parts == (0, 1) and both.parts == (
        "A red car on the road",
        "A dog jumps over a fence",
    )
    assert index.video_codes[both.frame_rows[0]] == 3
    assert both.spans[0][0] <= index.frames.timestamp_sec[both.frame_rows[0]] <= both.spans[0][1]
    alone = searcher.search_anchored(BOTH, 30)  # scene b alone in video 0: part b pinned there
    assert alone.moments[0].video == 0 and 1 in alone.moments[0].parts


def test_anchored_search_without_parts_extends_around_the_anchor(world):
    make, *_ = world
    (moment,) = make(limit=5).search_anchored("scene a", 193).moments
    assert (moment.video, moment.first_shot, moment.last_shot) == (3, 64, 66)
    with pytest.raises(ValueError, match="row"):
        make().search_anchored("scene a", 10**6)
    with pytest.raises(ValueError, match="row"):
        make().search_anchored("scene a", -1)


def test_the_new_methods_are_registered():
    assert V2_METHODS["v2-full"].window == 300.0 and V2_METHODS["v2-full"].refine
    assert V2_METHODS["v2-forward"].forward and V2_METHODS["v2-forward"].contrast > 0
    full, with_prf = V2_METHODS["v2-full"], V2_METHODS["v2-full-prf"]
    assert with_prf.prf and not full.prf
    assert replace(with_prf, prf=False) == full  # PRF is the only difference
