"""Temporal search of the seed papers (dual-query, ABTS), the pivot-shot reference, span metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from multimedia_video_rag.retrieval.evaluation import load_queries, span_metrics
from multimedia_video_rag.retrieval.temporal import (
    Span,
    abts,
    dual_query_search,
    pivot_shot,
    stability,
)

CODES = np.array([0] * 10 + [1] * 5)


def test_dual_query_picks_the_best_pair_around_the_pivot():
    start = np.zeros(15)
    end = np.zeros(15)
    start[2], end[8] = 0.9, 0.8
    start[11] = 5.0  # another video: never reachable
    assert dual_query_search(5, start, end, CODES) == Span(2, 8)


def test_dual_query_respects_steps_threshold_and_gap():
    start = np.zeros(15)
    end = np.zeros(15)
    start[1], end[9] = 0.9, 0.8
    start[4] = 0.5
    span = dual_query_search(5, start, end, CODES, max_steps=3)
    assert span.start_row == 4  # frame 1 is 4 steps away
    blocked = start.copy()
    blocked[3] = -1.0  # walking stops at a score below the threshold
    assert dual_query_search(5, blocked, end, CODES, min_score=0.0).start_row == 4
    gap = dual_query_search(5, start, end, CODES, max_gap=5)
    assert gap.end_row - gap.start_row <= 5


def test_stability_is_one_on_constant_neighbourhoods():
    matrix = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (10, 1))
    codes = np.zeros(10, dtype=int)
    assert stability(np.arange(10), matrix, codes, neighbors=2).tolist() == [1.0] * 10


def test_abts_windows_reduce_to_the_widest_one():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(40, 8)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    times = np.arange(40) * 1.5
    codes = np.zeros(40, dtype=int)
    start, end = rng.normal(size=40), rng.normal(size=40)
    nested = abts(20, start, end, matrix, times, codes)
    single = abts(20, start, end, matrix, times, codes, windows=(20.0,))
    assert nested == single
    assert times[nested.start_row] >= times[20] - 20 and nested.start_row <= 20
    assert times[nested.end_row] <= times[20] + 20 and nested.end_row >= 20


def test_abts_stays_in_the_pivot_video():
    matrix = np.eye(15, dtype=np.float32)
    times = np.concatenate([np.arange(10) * 1.0, np.arange(5) * 1.0])
    start = np.zeros(15)
    end = np.zeros(15)
    end[12] = 10.0
    span = abts(5, start, end, matrix, times, CODES)
    assert span.end_row < 10


def test_pivot_shot():
    shots = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 0, 0, 1, 1, 1])
    assert pivot_shot(3, CODES, shots) == Span(2, 4)
    assert pivot_shot(13, CODES, shots) == Span(12, 14)


def test_span_metrics(tmp_path: Path):
    path = tmp_path / "q.csv"
    path.write_text(
        "query_id,split,task,query_en,question_en,tags,video_id,events\n"
        "k1,dev,kis,a car,,,V1,10-20\n",
        encoding="utf-8",
    )
    (query,) = load_queries(path)
    exact = span_metrics(query, "V1", 10, 20, tolerance_sec=0)
    assert exact == {"iou": 1.0, "overlaps": 1.0, "start_error": 0.0, "end_error": 0.0}
    half = span_metrics(query, "V1", 15, 25, tolerance_sec=0)
    assert half["iou"] == pytest.approx(5 / 15) and half["start_error"] == 5
    other = span_metrics(query, "V2", 10, 20)
    assert other["iou"] == 0.0 and np.isnan(other["start_error"])
