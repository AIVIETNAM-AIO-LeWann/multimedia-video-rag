"""Read existing OCR/OD evidence and combine ranks for the optional demo path."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import unicodedata
from pathlib import Path

from multimedia_video_rag.retrieval.evidence_build import file_hash, fold_text, index_identity


def evidence_options(body: dict) -> dict | None:
    value = body.get("evidence")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("evidence must be an object")
    for field in ("use_ocr", "use_od", "fold_accents", "required"):
        if field in value and type(value[field]) is not bool:
            raise ValueError(f"evidence.{field} must be a boolean")
    ocr, od = value.get("use_ocr", False), value.get("use_od", False)
    if not ocr and not od:
        return None
    mode = value.get("mode", "hybrid")
    if mode not in {"hybrid", "only"}:
        raise ValueError("Evidence mode must be hybrid or only")
    text = value.get("ocr_text", body.get("query", "")) if ocr else ""
    if not isinstance(text, str) or len(text) > 500:
        raise ValueError("OCR text must be a string up to 500 characters")
    if ocr and not re.search(r"\w", text):
        raise ValueError("Enter the text to find in OCR")
    objects = value.get("objects", "")
    if not isinstance(objects, str) or len(objects) > 500:
        raise ValueError("Objects must be comma-separated labels, e.g. person:2,bicycle:1")
    constraints = []
    if od:
        for part in objects.split(","):
            label, sep, count = part.strip().rpartition(":")
            if not sep:
                label, count = part.strip(), "1"
            if not label or not count.isdecimal() or not 1 <= int(count) <= 150:
                raise ValueError("Use object label:count, e.g. person:2,bicycle:1")
            if label.casefold() in {c[0] for c in constraints}:
                raise ValueError("Duplicate object constraint")
            constraints.append((unicodedata.normalize("NFC", label.casefold()), int(count)))
        if len(constraints) > 12:
            raise ValueError("Use at most 12 object constraints")
    confidence = value.get("confidence", 0.3)
    if (
        type(confidence) not in {int, float}
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("OD confidence must be in [0,1]")
    return dict(
        use_ocr=ocr,
        use_od=od,
        mode=mode,
        ocr_text=text.strip(),
        objects=constraints,
        confidence=float(confidence),
        fold_accents=value.get("fold_accents", False),
        required=value.get("required", False),
    )


class EvidenceIndex:
    def __init__(self, root: Path, index) -> None:
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("schema_version") != 1:
            raise ValueError("Unsupported evidence schema")
        if self.manifest.get("index_identity") != index_identity(index):
            raise ValueError(
                "Evidence index differs from visual index; rebuild the evidence sidecar"
            )
        path = self.root / "evidence.sqlite"
        if file_hash(path) != self.manifest["sqlite_sha256"]:
            raise ValueError("Evidence SQLite hash mismatch")
        self.db = sqlite3.connect(
            f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False
        )
        self.labels = dict(
            self.db.execute("SELECT label_en,label_vi FROM labels ORDER BY label_en")
        )

    def info(self) -> dict:
        return {
            "enabled": True,
            "modules": self.manifest["modules"],
            "labels": [{"en": en, "vi": vi} for en, vi in self.labels.items()],
        }

    def validate(self, options: dict) -> dict:
        options = dict(options)
        for module in ("ocr", "od"):
            if options[f"use_{module}"] and module not in self.manifest["modules"]:
                raise ValueError(f"{module.upper()} artifacts were not loaded")
        resolved = []
        for label, count in options["objects"]:
            matches = [
                en for en, vi in self.labels.items() if label in {en.casefold(), vi.casefold()}
            ]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous OD label: {label}; choose an indexed label")
            resolved.append((matches[0], count))
        if len({p[0] for p in resolved}) != len(resolved):
            raise ValueError("Two object labels refer to the same class")
        options["objects"] = resolved
        return options

    def matches(self, options: dict) -> dict[str, list[int]]:
        """All matching rows, so strict AND is applied before candidate truncation.

        OCR is AND of literal tokens, not semantic text embedding. OD constraints
        all refer to detections in the same frame at the requested confidence.
        """
        hits = {}
        if options["use_ocr"]:
            text = (
                fold_text(options["ocr_text"])
                if options["fold_accents"]
                else unicodedata.normalize("NFC", options["ocr_text"])
            )
            tokens = re.findall(r"\w+", text)
            column = "folded" if options["fold_accents"] else "text"
            expression = column + ":(" + " AND ".join('"' + token + '"' for token in tokens) + ")"
            hits["ocr"] = [
                r[0]
                for r in self.db.execute(
                    "SELECT rowid FROM ocr_fts WHERE ocr_fts MATCH ? ORDER BY bm25(ocr_fts),rowid",
                    (expression,),
                )
            ]
        if options["use_od"]:
            common, strength = None, {}
            for label, minimum in options["objects"]:
                rows = list(
                    self.db.execute(
                        "SELECT frame_row,AVG(confidence) FROM detections "
                        "WHERE label_en=? AND confidence>=? GROUP BY frame_row HAVING COUNT(*)>=?",
                        (label, options["confidence"], minimum),
                    )
                )
                scores = dict(rows)
                common = set(scores) if common is None else common & set(scores)
                for row, score in rows:
                    strength[row] = strength.get(row, 0.0) + score
            hits["od"] = sorted(common or (), key=lambda row: (-strength[row], row))
        return hits

    def describe(self, rows: list[int]) -> dict[int, dict]:
        result = {row: {"ocr": None, "od": None} for row in rows}
        for start in range(0, len(rows), 400):
            subset = rows[start : start + 400]
            placeholders = ",".join("?" for _ in subset)
            for row, module, status in self.db.execute(
                f"SELECT frame_row,module,status FROM coverage WHERE frame_row IN ({placeholders})",
                subset,
            ):
                result[row][module] = {"status": status}
            for row, text, status in self.db.execute(
                f"SELECT frame_row,text,status FROM ocr WHERE frame_row IN ({placeholders})", subset
            ):
                result[row]["ocr"] = {"text": text, "status": status}
            for row, en, vi, count, score in self.db.execute(
                f"SELECT frame_row,label_en,label_vi,COUNT(*),MAX(confidence) FROM detections "
                f"WHERE frame_row IN ({placeholders}) GROUP BY frame_row,label_en,label_vi "
                "ORDER BY frame_row,MAX(confidence) DESC,label_en",
                subset,
            ):
                result[row]["od"].setdefault("objects", []).append(
                    dict(label_en=en, label_vi=vi, count=count, confidence=round(score, 4))
                )
        return result


def fuse_evidence(
    visual: list[dict], hits: dict[str, list[int]], *, required: bool, limit: int
) -> list[dict]:
    """Equal-weight reciprocal rank fusion, k=60; scores are not probabilities."""
    ranks = {"visual": {item["row"]: i + 1 for i, item in enumerate(visual)}} if visual else {}
    ranks.update({name: {row: i + 1 for i, row in enumerate(rows)} for name, rows in hits.items()})
    candidates = set().union(*(set(r) for r in ranks.values()))
    if required:
        for rows in hits.values():
            candidates.intersection_update(rows)
    by_row = {item["row"]: item for item in visual}
    # A bounded contribution from each source; no raw cosine/BM25/confidence addition.
    scored = [
        (sum(1 / (60 + r[row]) for r in ranks.values() if row in r), row) for row in candidates
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [
        {
            **by_row.get(row, {"row": row, "moment": None}),
            "multimodal_score": score,
            "evidence_ranks": {name: r[row] for name, r in ranks.items() if row in r},
        }
        for score, row in scored[:limit]
    ]
