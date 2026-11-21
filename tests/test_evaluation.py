"""Labeled query loading and KIS/QA/TRAKE metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from multimedia_video_rag.retrieval.evaluation import (
    aic_score,
    first_relevant_rank,
    first_video_rank,
    load_queries,
    sequence_credit,
    summarize,
)

HEADER = "query_id,split,task,query_en,question_en,tags,video_id,events\n"


def write_queries(tmp_path: Path, *rows: str) -> Path:
    path = tmp_path / "queries.csv"
    path.write_text(HEADER + "".join(row + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def queries(tmp_path: Path):
    path = write_queries(
        tmp_path,
        "k1,dev,KIS,A  red   car,,color;single,L21_V001,10-12",
        'q1,test,qa,A man at a desk,"What colour is his tie?",color,L21_V001,30-31',
        "t1,dev,trake,Runner starts; runner finishes,,sequence,L22_V004,5-6;20-25",
    )
    return {q.query_id: q for q in load_queries(path)}


def test_load_queries_normalizes_fields(queries):
    kis = queries["k1"]
    assert kis.task == "kis"
    assert kis.query_en == "A red car"
    assert kis.tags == ("color", "single")
    assert [(e.start_sec, e.end_sec) for e in queries["t1"].events] == [(5, 6), (20, 25)]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("k1,dev,kis,x,,,L21_V001,10-12;20-21", "exactly one event"),
        ("t1,dev,trake,x,,,L21_V001,10-12", "at least two events"),
        ("q1,dev,qa,x,,,L21_V001,10-12", "question_en"),
        ("k1,train,kis,x,,,L21_V001,10-12", "split"),
        ("k1,dev,kis,x,,,L21_V001,12-10", "start <= end"),
        ("k1,dev,kis,x,,,L21_V001,12", "start-end"),
    ],
)
def test_load_queries_rejects_invalid_rows(tmp_path: Path, row: str, message: str):
    with pytest.raises(ValueError, match=message):
        load_queries(write_queries(tmp_path, row))


def test_load_queries_rejects_duplicate_ids(tmp_path: Path):
    row = "k1,dev,kis,x,,,L21_V001,10-12"
    with pytest.raises(ValueError, match="duplicate"):
        load_queries(write_queries(tmp_path, row, row))


def test_first_relevant_rank_uses_video_interval_and_tolerance(queries):
    frames = pd.DataFrame(
        {
            "video_id": ["L21_V001", "L22_V004", "L21_V001", "L21_V001"],
            "timestamp_sec": [3.0, 11.0, 13.5, 11.0],
        }
    )
    kis = queries["k1"]
    # Row 1 is in the wrong video; row 2 is 1.5 s after the interval.
    assert first_relevant_rank(kis, [0, 1, 2, 3], frames, tolerance_sec=2.0) == 3
    assert first_relevant_rank(kis, [0, 1, 2, 3], frames, tolerance_sec=0.0) == 4
    assert first_relevant_rank(kis, [0, 1], frames) is None
    assert first_relevant_rank(kis, [], frames) is None


def test_trake_frame_hit_matches_any_event(queries):
    frames = pd.DataFrame({"video_id": ["L22_V004"], "timestamp_sec": [22.0]})
    assert first_relevant_rank(queries["t1"], [0], frames) == 1


def test_sequence_credit(queries):
    trake = queries["t1"]
    assert sequence_credit(trake, "L22_V004", [5.5, 22.0]) == 1.0
    assert sequence_credit(trake, "L22_V004", [5.5, 40.0]) == 0.5
    assert sequence_credit(trake, "L22_V004", [22.0, 5.5]) == 0.0  # order matters
    assert sequence_credit(trake, "L21_V001", [5.5, 22.0]) == 0.0
    assert sequence_credit(trake, "L22_V004", [5.5]) == 0.0


@pytest.mark.parametrize(
    ("rank", "credit"),
    [(1, 1.0), (2, 0.8), (5, 0.8), (20, 0.6), (50, 0.4), (100, 0.2), (101, 0.0), (None, 0.0)],
)
def test_aic_score(rank, credit):
    assert aic_score(rank) == credit
    assert aic_score(np.nan) == 0.0


def test_summarize_per_task_and_overall():
    ranks = pd.DataFrame(
        {
            "config": ["rrf"] * 3,
            "task": ["kis", "kis", "qa"],
            "rank": [1, np.nan, 4],
        }
    )
    summary = summarize(ranks).set_index("task")
    assert summary.loc["kis", "n"] == 2
    assert summary.loc["kis", "R@1"] == 0.5
    assert summary.loc["kis", "MRR"] == 0.5
    assert summary.loc["qa", "R@1"] == 0.0
    assert summary.loc["qa", "R@5"] == 1.0
    assert summary.loc["all", "MRR"] == pytest.approx((1 + 0 + 0.25) / 3)
    assert summary.loc["all", "AIC"] == pytest.approx((1.0 + 0.0 + 0.8) / 3)


def test_first_video_rank_ignores_the_interval(queries):
    frames = pd.DataFrame(
        {"video_id": ["L22_V004", "L21_V001", "L21_V001"], "timestamp_sec": [11.0, 90.0, 11.0]}
    )
    kis = queries["k1"]  # L21_V001, 10-12 s
    assert first_video_rank(kis, [0, 1, 2], frames) == 2
    assert first_relevant_rank(kis, [0, 1, 2], frames) == 3
    assert first_video_rank(kis, [0], frames) is None


def test_summarize_reports_video_recall():
    ranks = pd.DataFrame(
        {"config": ["a", "a"], "task": ["kis", "kis"], "rank": [np.nan, 3], "video_rank": [2, 1]}
    )
    row = summarize(ranks).set_index("task").loc["kis"]
    assert row["V@1"] == 0.5 and row["V@5"] == 1.0
    assert row["R@1"] == 0.0 and row["R@5"] == 0.5
