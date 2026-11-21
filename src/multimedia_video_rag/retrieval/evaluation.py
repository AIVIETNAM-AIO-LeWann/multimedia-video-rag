"""Labeled queries and metrics for KIS, QA and TRAKE (experimental evaluation harness).

Query file: UTF-8 CSV with columns

    query_id, split, task, query_en, question_en, tags, video_id, events

- ``split``: ``dev`` (tuning) or ``test`` (reporting only);
- ``task``: ``kis``, ``qa`` or ``trake``;
- ``query_en``: the visual description that is searched (for QA, without the question);
- ``question_en``: the QA question, empty otherwise; ``tags``: ``;``-separated labels
  such as ``color;count;sequence``;
- ``events``: ground-truth intervals in seconds, ``start-end`` joined by ``;`` in event
  order. KIS and QA have one interval, TRAKE has one per event (at least two);
- optional ``events_en``: the TRAKE event descriptions, joined by ``||`` in event order.

A ranked frame hits when it is in the target video and inside an interval widened by
``tolerance_sec`` on both sides. A TRAKE answer ``(video, t_1..t_K)`` earns
(1/K) * #{j : t_j in event j}, and nothing in another video; ``S@k`` is the best credit
among the first k answers.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ("kis", "qa", "trake")
SPLITS = ("dev", "test")
RECALL_AT = (1, 5, 20, 100)
SEQUENCE_AT = (1, 5, 20, 100)
# Credit for the first hit at rank <= bound (AIC 2025 scoring as described by AI VIETNAM).
AIC_BANDS = ((1, 1.0), (5, 0.8), (20, 0.6), (50, 0.4), (100, 0.2))
COLUMNS = ("query_id", "split", "task", "query_en", "question_en", "tags", "video_id", "events")
OPTIONAL_COLUMNS = ("events_en",)


@dataclass(frozen=True)
class Interval:
    start_sec: float
    end_sec: float

    def contains(self, t: np.ndarray | float, tolerance_sec: float) -> np.ndarray | bool:
        return (t >= self.start_sec - tolerance_sec) & (t <= self.end_sec + tolerance_sec)


@dataclass(frozen=True)
class LabeledQuery:
    query_id: str
    split: str
    task: str
    query_en: str
    question_en: str
    tags: tuple[str, ...]
    video_id: str
    events: tuple[Interval, ...]
    events_en: str = ""


def parse_events(text: str) -> tuple[Interval, ...]:
    events = []
    for part in text.split(";"):
        start, sep, end = part.strip().partition("-")
        if not sep:
            raise ValueError(f"Event {part!r} is not 'start-end'")
        interval = Interval(float(start), float(end))
        if not 0 <= interval.start_sec <= interval.end_sec:
            raise ValueError(f"Event {part!r} must satisfy 0 <= start <= end")
        events.append(interval)
    return tuple(events)


def load_queries(path: Path) -> list[LabeledQuery]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        queries = []
        for line, row in enumerate(reader, start=2):
            try:
                query = LabeledQuery(
                    query_id=row["query_id"].strip(),
                    split=row["split"].strip(),
                    task=row["task"].strip().lower(),
                    query_en=" ".join(row["query_en"].split()),
                    question_en=" ".join((row["question_en"] or "").split()),
                    tags=tuple(t.strip() for t in (row["tags"] or "").split(";") if t.strip()),
                    video_id=row["video_id"].strip(),
                    events=parse_events(row["events"]),
                    events_en=" ".join((row.get("events_en") or "").split()),
                )
                _validate(query)
            except ValueError as error:
                raise ValueError(f"{path}:{line}: {error}") from error
            queries.append(query)
    ids = [q.query_id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate query_id")
    return queries


def _validate(query: LabeledQuery) -> None:
    if not query.query_id or not query.query_en or not query.video_id:
        raise ValueError("query_id, query_en and video_id are required")
    if query.split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if query.task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    if query.task == "trake":
        if len(query.events) < 2:
            raise ValueError("TRAKE needs at least two events")
    elif len(query.events) != 1:
        raise ValueError(f"{query.task.upper()} needs exactly one event")
    if query.task == "qa" and not query.question_en:
        raise ValueError("QA needs question_en")


def frame_hits(
    query: LabeledQuery, video_ids: Sequence[str], timestamps: np.ndarray, tolerance_sec: float
) -> np.ndarray:
    """Whether each ranked frame lies in the target video and inside any event."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    in_video = np.asarray(video_ids) == query.video_id
    inside = np.zeros(len(timestamps), dtype=bool)
    for event in query.events:
        inside |= event.contains(timestamps, tolerance_sec)
    return in_video & inside


def first_relevant_rank(
    query: LabeledQuery,
    frame_rows: Sequence[int],
    frames: pd.DataFrame,
    tolerance_sec: float = 2.0,
) -> int | None:
    """1-based rank of the first hit among ``frame_rows`` (rows of ``RetrievalIndex.frames``)."""
    if len(frame_rows) == 0:
        return None
    picked = frames.iloc[np.asarray(frame_rows, dtype=np.int64)]
    hits = frame_hits(query, picked["video_id"].to_numpy(), picked["timestamp_sec"], tolerance_sec)
    found = np.flatnonzero(hits)
    return int(found[0]) + 1 if len(found) else None


def first_video_rank(
    query: LabeledQuery, frame_rows: Sequence[int], frames: pd.DataFrame
) -> int | None:
    """1-based rank of the first keyframe of the labeled video, wherever it is in the video."""
    if len(frame_rows) == 0:
        return None
    videos = frames["video_id"].to_numpy()[np.asarray(frame_rows, dtype=np.int64)]
    found = np.flatnonzero(videos == query.video_id)
    return int(found[0]) + 1 if len(found) else None


def sequence_credit(
    query: LabeledQuery, video_id: str, timestamps: Sequence[float], tolerance_sec: float = 2.0
) -> float:
    """TRAKE partial credit of one answer: share of events whose frame is inside its event."""
    if len(timestamps) != len(query.events):
        return 0.0  # the answer format requires exactly one frame per event
    if video_id != query.video_id:
        return 0.0
    hits = sum(
        bool(event.contains(float(t), tolerance_sec))
        for event, t in zip(query.events, timestamps, strict=True)
    )
    return hits / len(query.events)


def span_metrics(
    query: LabeledQuery,
    video_id: str,
    start_sec: float,
    end_sec: float,
    tolerance_sec: float = 2.0,
) -> dict[str, float]:
    """How well a predicted moment [start, end] matches the labeled interval (first event).

    The labeled interval is widened by ``tolerance_sec`` on both sides (a label is often a single
    keyframe, which would make IoU degenerate). Another video gives IoU 0 and no errors.
    """
    event = query.events[0]
    if video_id != query.video_id:
        return {"iou": 0.0, "overlaps": 0.0, "start_error": np.nan, "end_error": np.nan}
    lo, hi = event.start_sec - tolerance_sec, event.end_sec + tolerance_sec
    inter = max(0.0, min(hi, end_sec) - max(lo, start_sec))
    union = max(hi, end_sec) - min(lo, start_sec)
    return {
        "iou": inter / union if union > 0 else 0.0,
        "overlaps": float(inter > 0 or (lo <= start_sec <= hi)),
        "start_error": abs(start_sec - event.start_sec),
        "end_error": abs(end_sec - event.end_sec),
    }


def aic_score(rank: float | None) -> float:
    if rank is None or (isinstance(rank, float) and math.isnan(rank)):
        return 0.0
    for bound, credit in AIC_BANDS:
        if rank <= bound:
            return credit
    return 0.0


def summarize(ranks: pd.DataFrame) -> pd.DataFrame:
    """Per (config, task) and per config over all tasks: R@K, MRR and AIC-style score.

    ``ranks`` needs columns ``config``, ``task`` and ``rank`` (NaN when nothing was hit);
    optional ``video_rank`` gives video-level ``V@k`` (the right video, anywhere in it); optional
    ``S@k`` columns (TRAKE sequence credit) are averaged over the rows that have them.
    """
    if ranks.empty:
        return pd.DataFrame()
    table = pd.concat([ranks, ranks.assign(task="all")], ignore_index=True)
    rows = []
    for (config, task), group in table.groupby(["config", "task"], sort=True):
        rank = group["rank"].to_numpy(dtype=np.float64)
        found = ~np.isnan(rank)
        row = {"config": config, "task": task, "n": len(rank)}
        for k in RECALL_AT:
            row[f"R@{k}"] = float(np.mean(found & (np.nan_to_num(rank, nan=np.inf) <= k)))
        row["MRR"] = float(np.mean(np.where(found, 1.0 / np.nan_to_num(rank, nan=1.0), 0.0)))
        row["AIC"] = float(np.mean([aic_score(r) for r in rank]))
        if "video_rank" in group:
            video = np.nan_to_num(group["video_rank"].to_numpy(dtype=np.float64), nan=np.inf)
            for k in RECALL_AT:
                row[f"V@{k}"] = float(np.mean(video <= k))
        for k in SEQUENCE_AT:
            column = group.get(f"S@{k}")
            if column is not None and column.notna().any():
                row[f"S@{k}"] = float(column.mean())
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class LabelReport:
    labeled: list[str]
    not_found: list[str]
    unlabeled: list[str]
    problems: dict[str, str]


def queries_from_labels(
    sheet: Sequence[dict[str, str]], labels: Sequence[dict[str, str]]
) -> tuple[list[dict[str, str]], LabelReport]:
    """Evaluation rows (``COLUMNS``) from the labeling sheet and the UI's label records.

    A query's interval spans every frame marked for it (per event for TRAKE, keyed E1, E2,
    ...); all marks of a query must be in one video. Labels without a query_id are matched
    to the sheet by their exact query text (non-TRAKE only).
    """
    by_text = {
        " ".join(r["query_en"].split()): r["query_id"] for r in sheet if r["task"] != "trake"
    }
    marks: dict[str, list[dict[str, str]]] = {}
    missing: set[str] = set()
    for label in labels:
        query_id = label.get("query_id") or by_text.get(" ".join(label["query_en"].split()), "")
        if not query_id:
            continue
        if label.get("status", "answer") == "not_found":
            missing.add(query_id)
        else:
            marks.setdefault(query_id, []).append(label)

    rows, report = [], LabelReport([], [], [], {})
    for item in sheet:
        query_id, found = item["query_id"], marks.get(item["query_id"], [])
        if not found:
            (report.not_found if query_id in missing else report.unlabeled).append(query_id)
            continue
        videos = {m["video_id"] for m in found}
        if len(videos) > 1:
            report.problems[query_id] = f"marks in several videos: {sorted(videos)}"
            continue
        if item["task"] == "trake":
            count = len([e for e in item.get("events_en", "").split("||") if e.strip()])
            keys = [f"E{i}" for i in range(1, count + 1)]
            per_event = {
                k: [float(m["timestamp_sec"]) for m in found if m.get("event") == k] for k in keys
            }
            empty = [k for k, times in per_event.items() if not times]
            if empty:
                report.problems[query_id] = f"no mark for {', '.join(empty)}"
                continue
            spans = [(min(t), max(t)) for t in per_event.values()]
        else:
            times = [float(m["timestamp_sec"]) for m in found]
            spans = [(min(times), max(times))]
        rows.append(
            {
                "query_id": query_id,
                "split": item["split"],
                "task": item["task"],
                "query_en": item["query_en"],
                "question_en": item.get("question_en", ""),
                "tags": item.get("tags", ""),
                "video_id": videos.pop(),
                "events": ";".join(f"{start:.2f}-{end:.2f}" for start, end in spans),
                "events_en": item.get("events_en", ""),
            }
        )
        report.labeled.append(query_id)
    return rows, report
