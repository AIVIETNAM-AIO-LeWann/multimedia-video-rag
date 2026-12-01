"""Build an optional OD/OCR sidecar from existing local ingestion artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from multimedia_video_rag.ingestion.schemas import SchemaError

MODULE_FILES = {
    "od": ("frames.parquet", "detections.parquet", "_OD_SUCCESS.json"),
    "ocr": ("ocr.parquet", "ocr_regions.parquet", "_OCR_SUCCESS.json"),
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fold_text(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d").replace("Đ", "D"))
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Mn").split())


def index_identity(index) -> str:
    """Bind row mapping and source provenance, not just the number of frames."""
    digest = hashlib.sha256(json.dumps(index.manifest, sort_keys=True).encode())
    for row in index.frames.itertuples():
        digest.update(json.dumps(list(row)[1:], ensure_ascii=False).encode())
    return digest.hexdigest()


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SchemaError(message)


def _read(path: Path, columns: set[str]) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    _check(columns <= set(frame), f"{path}: missing columns {sorted(columns - set(frame))}")
    _check(not frame[list(columns)].isna().any().any(), f"{path}: null required values")
    return frame


def _identity(frame: pd.DataFrame, canonical: pd.DataFrame, *, exact: bool) -> None:
    lookup = canonical.set_index("frame_uid")
    _check(set(frame.frame_uid) <= set(lookup.index), "Unknown frame_uid in artifact")
    if exact:
        _check(not frame.frame_uid.duplicated().any(), "Duplicate frame_uid in frame artifact")
        _check(set(frame.frame_uid) == set(lookup.index), "frame_uid set differs from visual index")
    for field in ("video_id", "frame_idx", "sample_n", "shot_id", "image_path", "timestamp_sec"):
        if field not in frame or field not in lookup:
            continue
        expected = lookup.loc[frame.frame_uid, field].to_numpy()
        if field == "timestamp_sec":
            _check(
                all(
                    abs(float(a) - float(b)) < 1e-5
                    for a, b in zip(frame[field], expected, strict=True)
                ),
                "Timestamp differs from canonical keyframe",
            )
        else:
            _check(
                all(str(a) == str(b) for a, b in zip(frame[field], expected, strict=True)),
                f"Identity mismatch: {field}",
            )


def _box(values) -> list[float]:
    box = [float(v) for v in values]
    _check(all(math.isfinite(v) and 0 <= v <= 1 for v in box), "Invalid normalized box")
    _check(box[0] < box[2] and box[1] < box[3], "Non-positive box")
    return box


SQL = """
CREATE TABLE coverage(frame_row INTEGER, module TEXT, status TEXT,
                      PRIMARY KEY(frame_row,module));
CREATE TABLE ocr(frame_row INTEGER PRIMARY KEY, text TEXT, status TEXT);
CREATE VIRTUAL TABLE ocr_fts USING fts5(text, folded, tokenize='unicode61 remove_diacritics 0');
CREATE TABLE regions(frame_row INTEGER, region_id INTEGER, text TEXT, box TEXT,
                     PRIMARY KEY(frame_row,region_id));
CREATE TABLE detections(frame_row INTEGER, label_en TEXT, label_vi TEXT, confidence REAL, box TEXT);
CREATE INDEX detections_label ON detections(label_en,confidence,frame_row);
CREATE INDEX detections_frame ON detections(frame_row);
CREATE TABLE labels(label_en TEXT PRIMARY KEY, label_vi TEXT);
"""


def build_evidence(index, output: Path, roots: dict[str, Path], *, allow_partial=False) -> dict:
    """Publish a separate directory only after every available video validates.

    Missing *whole* videos can be explicitly allowed. Incomplete/corrupt videos
    always fail. No visual index file, vector or ingested artifact is modified.
    """
    output = Path(output)
    _check(bool(roots) and set(roots) <= set(MODULE_FILES), "Choose od and/or ocr roots")
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new output directory")
    source = index.manifest.get("sources", {}).get("keyframe", {})
    revision = source.get("revision")
    _check(
        bool(re.fullmatch(r"[a-f0-9]{40}", revision or "")),
        "Visual manifest must record a pinned keyframe source revision",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="evidence-", dir=output.parent) as temporary:
        staging = Path(temporary) / "publish"
        staging.mkdir()
        db_path = staging / "evidence.sqlite"
        db = sqlite3.connect(db_path)
        db.executescript(SQL)
        inventory, coverage = [], {}
        try:
            for module, root in roots.items():
                covered, missing = [], []
                for video, canonical in index.frames.groupby("video_id", sort=True):
                    level = str(canonical.iloc[0].level)
                    directory = Path(root) / "data" / level / video
                    files = [directory / n for n in MODULE_FILES[module]]
                    if not any(p.exists() for p in files):
                        missing.append(video)
                        continue
                    _check(
                        all(p.is_file() for p in files), f"{module}/{video}: incomplete artifacts"
                    )
                    marker = json.loads(files[-1].read_text())
                    _check(
                        marker.get("status") in {"success", "complete"}, "Invalid success marker"
                    )
                    _check(marker.get("video_id") == video, "Marker video_id mismatch")
                    _check(
                        marker.get("source_revision") == revision,
                        "Keyframe source revision mismatch",
                    )
                    _check(
                        marker.get("source_repo") == source.get("repo_id"), "Source repo mismatch"
                    )
                    versions = {"od": {2}, "ocr": {1, 6}}
                    _check(
                        marker.get("schema_version") in versions[module],
                        "Unsupported artifact schema",
                    )
                    _check(bool(marker.get("model_id")), "Missing marker model_id")
                    hashes = {p.name: file_hash(p) for p in files}
                    # Some OD v2 markers predate hashes. Preserve computed digests in our manifest.
                    for name, key in (
                        (files[0].name, "parquet_sha256"),
                        (files[1].name, "regions_parquet_sha256"),
                    ):
                        if module == "ocr":
                            _check(marker.get(key) == hashes[name], f"{video}: {key} mismatch")
                    frame = _read(
                        files[0],
                        {"video_id", "frame_uid"}
                        | (
                            {"status", "detection_count"}
                            if module == "od"
                            else {"ocr_text", "ocr_status", "region_count", "has_text"}
                        ),
                    )
                    _identity(frame, canonical, exact=True)
                    row_lookup = dict(zip(canonical.frame_uid, canonical.frame_row, strict=True))
                    child = _read(
                        files[1],
                        {"video_id", "frame_uid"}
                        | (
                            {
                                "label_en",
                                "label_vi",
                                "confidence",
                                "x1_norm",
                                "y1_norm",
                                "x2_norm",
                                "y2_norm",
                            }
                            if module == "od"
                            else {
                                "region_id",
                                "reading_order",
                                "text",
                                "bbox_x1",
                                "bbox_y1",
                                "bbox_x2",
                                "bbox_y2",
                            }
                        ),
                    )
                    _identity(child, canonical, exact=False)
                    counts = Counter(child.frame_uid)
                    count_column = "detection_count" if module == "od" else "region_count"
                    _check(
                        all(
                            float(r[count_column]).is_integer()
                            and r[count_column] >= 0
                            and int(r[count_column]) == counts[r.frame_uid]
                            for _, r in frame.iterrows()
                        ),
                        "Declared region/detection counts differ",
                    )
                    if module == "od":
                        _check(
                            marker.get("frames") == len(frame)
                            and marker.get("detections") == len(child),
                            "OD marker counts mismatch",
                        )
                        _check(
                            bool(marker.get("vocabulary_hash")), "OD marker lacks vocabulary hash"
                        )
                        vocabulary = marker.get("vocabulary", [])
                        known = {v["label_en"]: v["label_vi"] for v in vocabulary}
                        _check(bool(known), "Missing OD vocabulary")
                        for label, translation in known.items():
                            old = db.execute(
                                "SELECT label_vi FROM labels WHERE label_en=?", (label,)
                            ).fetchone()
                            _check(not old or old[0] == translation, "Conflicting label vocabulary")
                            db.execute(
                                "INSERT OR IGNORE INTO labels VALUES (?,?)", (label, translation)
                            )
                        for r in child.itertuples():
                            _check(
                                r.label_en in known and known[r.label_en] == r.label_vi,
                                "Detection label not in marker vocabulary",
                            )
                            score = float(r.confidence)
                            _check(
                                math.isfinite(score) and 0 <= score <= 1,
                                "Invalid detection confidence",
                            )
                            box = _box((r.x1_norm, r.y1_norm, r.x2_norm, r.y2_norm))
                            db.execute(
                                "INSERT INTO detections VALUES (?,?,?,?,?)",
                                (
                                    row_lookup[r.frame_uid],
                                    r.label_en,
                                    r.label_vi,
                                    score,
                                    json.dumps(box),
                                ),
                            )
                        for r in frame.itertuples():
                            _check(
                                r.status in {"detected", "empty_valid"}, "Invalid OD frame status"
                            )
                            _check(
                                (r.detection_count == 0) == (r.status == "empty_valid"),
                                "OD empty status mismatch",
                            )
                            db.execute(
                                "INSERT INTO coverage VALUES (?,?,?)",
                                (row_lookup[r.frame_uid], module, r.status),
                            )
                    else:
                        _check(
                            marker.get("frame_count") == len(frame)
                            and marker.get("region_count") == len(child),
                            "OCR marker counts mismatch",
                        )
                        _check(
                            not child.duplicated(["frame_uid", "region_id"]).any(),
                            "Duplicate OCR region",
                        )
                        statuses = {"ok", "no_text", "truncated", "repetition", "parse_error"}
                        for r in frame.itertuples():
                            _check(
                                isinstance(r.ocr_text, str) and r.ocr_status in statuses,
                                "Invalid OCR status/text",
                            )
                            _check(
                                bool(r.has_text) == (r.region_count > 0), "OCR has_text mismatch"
                            )
                            _check(
                                r.ocr_status != "no_text"
                                or (not r.ocr_text.strip() and r.region_count == 0),
                                "Invalid no_text OCR",
                            )
                            _check(
                                r.ocr_status != "ok"
                                or (bool(r.ocr_text.strip()) and r.region_count > 0),
                                "Invalid ok OCR",
                            )
                            row = row_lookup[r.frame_uid]
                            db.execute(
                                "INSERT INTO coverage VALUES (?,?,?)", (row, module, r.ocr_status)
                            )
                            db.execute(
                                "INSERT INTO ocr VALUES (?,?,?)", (row, r.ocr_text, r.ocr_status)
                            )
                            # Failed/truncated outputs retained for inspection but never searchable.
                            if r.ocr_status == "ok":
                                db.execute(
                                    "INSERT INTO ocr_fts(rowid,text,folded) VALUES (?,?,?)",
                                    (
                                        row,
                                        unicodedata.normalize("NFC", r.ocr_text),
                                        fold_text(r.ocr_text),
                                    ),
                                )
                        for r in child.itertuples():
                            box = _box((r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2))
                            db.execute(
                                "INSERT INTO regions VALUES (?,?,?,?)",
                                (
                                    row_lookup[r.frame_uid],
                                    int(r.region_id),
                                    r.text,
                                    json.dumps(box),
                                ),
                            )
                    covered.append(video)
                    inventory.append(
                        {"module": module, "video_id": video, "marker": marker, "sha256": hashes}
                    )
                _check(bool(covered), f"{module}: no valid video artifacts")
                _check(
                    allow_partial or not missing,
                    f"{module}: {len(missing)} missing videos; use --allow-partial explicitly",
                )
                coverage[module] = {
                    "videos": len(covered),
                    "missing_videos": missing,
                    "frames": db.execute(
                        "SELECT count(*) FROM coverage WHERE module=?", (module,)
                    ).fetchone()[0],
                }
            db.commit()
        finally:
            db.close()
        manifest = {
            "schema_version": 1,
            "status": "experimental",
            "created_at": datetime.now(UTC).isoformat(),
            "index_identity": index_identity(index),
            "frame_count": len(index.frames),
            "source": source,
            "modules": coverage,
            "artifacts": inventory,
            "sqlite_sha256": file_hash(db_path),
            "partial_coverage_allowed": allow_partial,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        staging.rename(output)
    return manifest
