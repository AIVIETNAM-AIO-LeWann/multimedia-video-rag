"""Local web UI for the SigLIP 2 + BEiT-3 search baselines (experimental).

Query text is encoded by notebooks/retrieval/query-encoder-server.ipynb running on
Colab/Kaggle (``--encoder-url``; key in the ``ENCODER_KEY`` environment variable). Every vector
is saved in ``--query-cache``, so with ``--offline`` the UI searches any query it has seen
before without the server. Without a server and without ``--offline`` searches are refused.

Images are read from ``data/hf/keyframe`` (scripts/download_keyframes.py). Answers marked in
the UI are appended to ``--labels`` as CSV. With ``--queries`` (the labeling sheet, e.g.
artifacts/eval/aic2026-labeling-sheet.csv) the UI lists those queries, and each label records
the query_id, the TRAKE event (E1, E2, ...) or that the answer was not found; turn the labels
into an evaluation file with scripts/labels_to_queries.py. Each label also records the search
method (``config`` is reserved for a method configuration).

Blind comparison: pick two methods and press "So sánh"; the server runs both, puts them on the left
and right at random and does not tell the page which is which. The vote (left better, right better,
tie) is appended to ``--votes`` with the hidden assignment; scripts/analyze_votes.py counts them.

    $env:ENCODER_KEY = "..."
    uv run python scripts/serve_ui.py --encoder-url https://xxx.trycloudflare.com
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import csv
import json
import os
import secrets
import threading
import time
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from multimedia_video_rag.planner.integration import PlanController
from multimedia_video_rag.retrieval.evidence import EvidenceIndex, evidence_options, fuse_evidence
from multimedia_video_rag.retrieval.keyframe_images import KeyframeImages
from multimedia_video_rag.retrieval.llm_structure import GeminiStructurer
from multimedia_video_rag.retrieval.methods import METHODS, MethodRunner
from multimedia_video_rag.retrieval.pipeline import V2_METHODS, V2Result
from multimedia_video_rag.retrieval.query_vectors import QueryVectorStore, normalize_text
from multimedia_video_rag.retrieval.remote_encoder import RemoteEncoder, RemoteEncoderError
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import (
    FUSIONS,
    DenseScorer,
    dual_encoder_search,
    video_context,
)

PAGE = Path(__file__).resolve().parents[1] / "src/multimedia_video_rag/retrieval/ui.html"
LABEL_FIELDS = [
    "labeled_at",
    "query_id",
    "event",
    "status",
    "query_en",
    "video_id",
    "frame_uid",
    "timestamp_sec",
    "fusion",
    "weight_siglip",
    "rank",
    "note",
    "method",
    "config",
]
VOTE_FIELDS = [
    "voted_at",
    "query_id",
    "query_en",
    "method_a",
    "method_b",
    "left",
    "right",
    "choice",
    "winner",
    "limit",
]
CHOICES = ("left", "right", "tie")
MAX_BODY = 12_000_000  # an 8 MB image is about 10.7 MB as base64 in JSON
# The Demo view of the page offers these; Research lists every method.
DEMO_METHODS = ("v2-full", "v2-parts", "v2-moment", "v2-prf", "v2-full-prf", "rrf")
DEFAULT_METHOD = "v2-full"


DEFAULT_SHEET = Path("artifacts/eval/aic2026-labeling-sheet.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("indexes/dev"))
    parser.add_argument(
        "--preview",
        action="store_true",
        help="View and configure the UI before loading local indexes",
    )
    parser.add_argument(
        "--evidence-index", type=Path, help="Optional local OD/OCR sidecar directory"
    )
    parser.add_argument("--keyframes", type=Path, default=Path("data/hf/keyframe"))
    parser.add_argument("--encoder-url", help="URL printed by query-encoder-server.ipynb")
    parser.add_argument(
        "--query-cache",
        type=Path,
        default=Path("artifacts/cache/query-vectors.npz"),
        help="Query vectors saved here, so a query searched once works without the encoder server.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Search with the cached query vectors only (no --encoder-url needed).",
    )
    parser.add_argument(
        "--matrix-cache",
        type=Path,
        help="FP16 vector cache for full-corpus scoring (default: artifacts/cache/<index name>)",
    )
    parser.add_argument("--labels", type=Path, default=Path("artifacts/labels/labels.csv"))
    parser.add_argument(
        "--queries",
        type=Path,
        help=f"Labeling sheet CSV listed in the UI (default: {DEFAULT_SHEET} if it exists).",
    )
    parser.add_argument("--votes", type=Path, default=Path("artifacts/labels/ab-votes.csv"))
    parser.add_argument(
        "--structure-cache",
        type=Path,
        default=Path("artifacts/eval/query-structure-gemini.json"),
        help="Gemini structures for v2-llm; new queries go to Gemini if GEMINI_API_KEY is set.",
    )
    parser.add_argument("--planner-model", default="gemini-3.5-flash")
    parser.add_argument("--planner-logs", type=Path, default=Path("artifacts/planner"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8800)
    args = parser.parse_args()
    if args.queries is None and DEFAULT_SHEET.is_file():
        args.queries = DEFAULT_SHEET
    return args


def load_sheet(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fields = (
        *("query_id", "split", "task", "verdict"),
        *("query_en", "question_en", "events_en", "text_vi"),
    )
    return [{f: row.get(f, "") or "" for f in fields} for row in rows]


def check_label_header(path: Path) -> None:
    """Make an existing label file match ``LABEL_FIELDS``.

    A file written by an older version (a subset of the columns) is rewritten with the new
    columns left blank, after saving a copy next to it as ``.bak``; any other columns are
    refused rather than guessed.
    """
    if not path.is_file():
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    if header == LABEL_FIELDS:
        return
    if not header or not set(header) <= set(LABEL_FIELDS):
        raise SystemExit(f"{path} has columns {header}; use a new --labels file")
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        writer.writerows({f: row.get(f) or "" for f in LABEL_FIELDS} for row in rows)


def clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


class App:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.planner = PlanController(
            getattr(args, "planner_logs", Path("artifacts/planner")),
            getattr(args, "planner_model", "gemini-3.5-flash"),
            os.environ.get("GEMINI_API_KEY", ""),
        )
        self.index = RetrievalIndex(args.index)
        evidence_root = getattr(args, "evidence_index", None)
        self.evidence = EvidenceIndex(evidence_root, self.index) if evidence_root else None
        self.images = KeyframeImages(args.keyframes, self.index.frames)
        cache = args.matrix_cache or Path("artifacts/cache") / args.index.resolve().name
        self.scorer = DenseScorer(self.index, cache)
        self.lock = threading.Lock()  # sqlite connection and FAISS are shared by threads
        self.queries = load_sheet(args.queries) if args.queries else []
        check_label_header(args.labels)
        self.trials: dict[str, dict] = {}  # blind comparisons waiting for a vote
        self.encoder = None
        self.encoder_status = "off"
        key = os.environ.get("ENCODER_KEY", "")
        if args.encoder_url:
            if not key:
                raise SystemExit("Set the ENCODER_KEY environment variable")
            self.encoder = RemoteEncoder(args.encoder_url, key, self.index.manifest)
            try:
                meta = self.encoder.health()
                self.encoder_status = f"online ({meta['device']})"
            except RemoteEncoderError as error:
                self.encoder_status = f"error: {error}"
        # Every search reads query vectors here: the cache file first, the server for new texts.
        self.vectors = QueryVectorStore(args.query_cache, self.index.manifest, self.encoder)
        if self.encoder is None and args.offline:
            try:
                self.encoder_status = f"offline (cache: {self.vectors.cached_count()} queries)"
            except RemoteEncoderError as error:
                self.encoder_status = f"error: {error}"

    def info(self) -> dict:
        downloaded = sum(1 for _ in self.args.keyframes.glob("data/*/*/keyframes.tar"))
        return {
            "videos": self.index.manifest["video_count"],
            "frames": self.index.manifest["frame_count"],
            "images_downloaded": downloaded,
            "encoder": self.encoder_status,
            "fusions": list(FUSIONS),
            "methods": list(METHODS),
            "demo_methods": [m for m in DEMO_METHODS if m in METHODS],
            "default_method": DEFAULT_METHOD,
            "queries": self.queries,
            "planner": self.planner.info(),
            "evidence": self.evidence.info() if self.evidence else {"enabled": False},
        }

    def rows_payload(self, rows: list[int]) -> list[dict]:
        with self.lock:
            info = self.index.describe(rows)
        items = [
            {
                "row": int(row),
                "video_id": item.video_id,
                "frame_uid": item.frame_uid,
                "time": round(float(item.timestamp_sec), 2),
                "clock": clock(item.timestamp_sec),
                "shot": int(item.shot_id),
                "image": self.images.available(item.video_id, item.level),
            }
            for row, item in zip(rows, info.itertuples(), strict=True)
        ]
        if self.evidence and rows:
            with self.lock:
                evidence = self.evidence.describe(rows)
            for item in items:
                item["evidence"] = evidence[item["row"]]
        return items

    def methods(self) -> tuple[str, ...]:
        return METHODS

    def check_searchable(self) -> None:
        if self.encoder is None and not self.args.offline:
            raise RemoteEncoderError(
                "No encoder server: start with --encoder-url (or --offline for cached queries)"
            )

    def runner(self) -> MethodRunner:
        self.check_searchable()
        if not hasattr(self, "_runner"):
            structurer = GeminiStructurer(self.args.structure_cache)
            self._runner = MethodRunner(
                self.index, self.scorer, self.vectors, structurer=structurer
            )
        return self._runner

    def ranked(
        self, method: str, text: str, limit: int, collapse: bool, task: str = "kis"
    ) -> list[int]:
        if method not in self.methods():
            raise ValueError(f"Unknown method {method!r}")
        if not text.strip():
            raise ValueError("Empty query")
        # No lock: methods read in-memory arrays only, and encoding may wait on the server.
        return self.runner().run(method, text, task, limit=limit, collapse=collapse)

    def v2_payload(self, found: V2Result) -> tuple[list[dict], dict]:
        """Result items (each with its ``moment``) and the ``query`` description of a v2 result."""
        items = self.rows_payload(found.frame_rows)
        for item, moment, span in zip(items, found.moments, found.spans, strict=False):
            item["moment"] = {
                "start": round(span[0], 2),
                "end": round(span[1], 2),
                "start_clock": clock(span[0]),
                "end_clock": clock(span[1]),
                "score": round(moment.score, 3),
                "parts": list(moment.parts),
            }
        query = {"whole": found.whole, "parts": list(found.parts), "prf_applied": found.prf_applied}
        return items, query

    def vector_runner(self) -> MethodRunner:
        """A runner for searches that start from image vectors (needs no query encoding)."""
        if not hasattr(self, "_vector_runner"):
            self._vector_runner = MethodRunner(self.index, self.scorer, self.vectors)
        return self._vector_runner

    def search_image(self, body: dict) -> dict:
        """Moments that look like an uploaded image (base64 in ``image``); needs the encoder."""
        try:
            data = base64.b64decode(str(body.get("image", "")), validate=True)
        except ValueError as error:  # binascii.Error is a ValueError
            raise ValueError("image must be base64-encoded") from error
        if self.encoder is None:
            raise RemoteEncoderError("Searching by an uploaded image needs --encoder-url")
        limit = max(1, min(int(body.get("limit", 100)), 500))
        weight = float(body["weight_siglip"]) if "weight_siglip" in body else None
        started = time.perf_counter()
        vectors = self.encoder.encode_image(data)  # ValueError for an empty or oversized image
        encoded = time.perf_counter()
        found = self.vector_runner().search_image(vectors, limit, weight)
        items, query = self.v2_payload(found)
        query.update(
            method="image", bytes=len(data), weight_siglip=0.5 if weight is None else weight
        )
        return {
            "results": items,
            "query": query,
            "encode_ms": round((encoded - started) * 1000),
            "search_ms": round((time.perf_counter() - encoded) * 1000),
        }

    def similar(self, body: dict) -> dict:
        """Moments that look like one keyframe; uses stored vectors, so no encoder is needed."""
        row = int(body["row"])
        if not 0 <= row < len(self.index.frames):
            raise ValueError(f"row {row} is outside 0..{len(self.index.frames) - 1}")
        limit = max(1, min(int(body.get("limit", 100)), 500))
        weight = float(body["weight_siglip"]) if "weight_siglip" in body else None
        exclude = bool(body.get("exclude_shot", True))
        started = time.perf_counter()
        found = self.vector_runner().similar(row, limit, weight, exclude)
        items, query = self.v2_payload(found)
        source = self.rows_payload([row])[0]
        query.update(
            method="similar",
            row=row,
            video_id=source["video_id"],
            clock=source["clock"],
            exclude_shot=exclude,
            weight_siglip=0.5 if weight is None else weight,
        )
        return {
            "results": items,
            "query": query,
            "encode_ms": 0,
            "search_ms": round((time.perf_counter() - started) * 1000),
        }

    def v2_method(self, body: dict, default: str) -> str:
        method = str(body.get("method") or default)
        if method not in V2_METHODS:
            raise ValueError(f"{method!r} is not a v2 method; choose from {tuple(V2_METHODS)}")
        return method

    def interactive(self, body: dict, default: str) -> tuple[str, str, int, float | None, str]:
        """The checked (query, task, limit, weight, method) of an anchor or feedback request."""
        text = str(body.get("query", "")).strip()
        if not text:
            raise ValueError("Empty query")
        limit = max(1, min(int(body.get("limit", 100)), 500))
        weight = float(body["weight_siglip"]) if "weight_siglip" in body else None
        return text, str(body.get("task", "kis")), limit, weight, self.v2_method(body, default)

    def anchor(self, body: dict) -> dict:
        """The moment of the query around a keyframe the user picked, inside its video."""
        text, task, _, weight, method = self.interactive(body, "v2-full")
        row = int(body["row"])
        if not 0 <= row < len(self.index.frames):
            raise ValueError(f"row {row} is outside 0..{len(self.index.frames) - 1}")
        runner = self.runner()
        started = time.perf_counter()
        self.vectors.vectors(runner.texts_for(method, text, task))
        encoded = time.perf_counter()
        found = runner.anchored(text, row, task, weight, method)
        items, query = self.v2_payload(found)
        source = self.rows_payload([row])[0]
        shown = 0.5 if weight is None else weight
        query.update(
            method="anchor", base=method, row=row, video_id=source["video_id"], weight_siglip=shown
        )
        return {
            "results": items,
            "query": query,
            "encode_ms": round((encoded - started) * 1000),
            "search_ms": round((time.perf_counter() - encoded) * 1000),
        }

    def feedback(self, body: dict) -> dict:
        """The query's moments re-ranked by the keyframes the user marked as relevant."""
        text, task, limit, weight, method = self.interactive(body, "v2-moment")
        rounds = body.get("rounds")
        if not isinstance(rounds, list) or not rounds:
            raise ValueError("rounds must be a non-empty list of {liked, shown}")
        runner = self.runner()
        started = time.perf_counter()
        self.vectors.vectors(runner.texts_for(method, text, task))
        encoded = time.perf_counter()
        found = runner.feedback(text, rounds, task, limit, weight, method)
        items, query = self.v2_payload(found)
        liked = sum(len(r.get("liked", [])) for r in rounds if isinstance(r, dict))
        shown = 0.5 if weight is None else weight
        query.update(
            method="feedback", base=method, rounds=len(rounds), liked=liked, weight_siglip=shown
        )
        return {
            "results": items,
            "query": query,
            "encode_ms": round((encoded - started) * 1000),
            "search_ms": round((time.perf_counter() - encoded) * 1000),
        }

    def method_search(self, body: dict, method: str) -> dict:
        """Baselines other than the plain fusions, and the v2 methods (which report moments)."""
        if method not in self.methods():
            raise ValueError(f"Unknown method {method!r}")
        text = str(body.get("query", "")).strip()
        if not text:
            raise ValueError("Empty query")
        task = str(body.get("task", "kis"))
        limit = max(1, min(int(body.get("limit", 100)), 500))
        collapse = bool(body.get("collapse_shots", True))
        weight = float(body["weight_siglip"]) if "weight_siglip" in body else None
        runner = self.runner()
        started = time.perf_counter()
        # Encode first (the shared store asks the server only for texts it lacks), so the two
        # timings below are the encoder wait and the search itself.
        self.vectors.vectors(runner.texts_for(method, text, task))
        encoded = time.perf_counter()
        if method not in V2_METHODS:
            rows = runner.run(method, text, task, limit, collapse, weight)
            items = self.rows_payload(rows)
            query = {"whole": text, "parts": [], "prf_applied": False}
        else:
            items, query = self.v2_payload(
                runner.run_detail(method, text, task, limit, collapse, weight)
            )
        for item in items:
            item.setdefault("moment", None)
        searched = time.perf_counter()
        query.update(method=method, weight_siglip=0.5 if weight is None else weight)
        return {
            "results": items,
            "query": query,
            "encode_ms": round((encoded - started) * 1000),
            "search_ms": round((searched - encoded) * 1000),
        }

    def visual_search(self, body: dict) -> dict:
        method = str(body.get("method") or body.get("fusion") or "rrf")
        if method not in FUSIONS:
            return self.method_search(body, method)
        text = str(body.get("query", "")).strip()
        fusion = method
        weight = float(body.get("weight_siglip", 0.5))
        limit = max(1, min(int(body.get("limit", 100)), 500))
        started = time.perf_counter()
        self.check_searchable()
        if not text:
            raise ValueError("Empty query")
        vectors = self.vectors.vectors([text])[normalize_text(text)]
        encoded = time.perf_counter()
        with self.lock:
            results = dual_encoder_search(
                self.index,
                vectors,
                fusion=fusion,
                weight_siglip=weight,
                collapse_shots=bool(body.get("collapse_shots", True)),
                limit=limit,
                scorer=self.scorer,
            )
        searched = time.perf_counter()
        items = self.rows_payload([r.frame_row for r in results])
        for item, result in zip(items, results, strict=True):
            item.update(score=result.score, similarity=result.similarity, rank=result.rank)
        return {
            "results": items,
            "encode_ms": round((encoded - started) * 1000),
            "search_ms": round((searched - encoded) * 1000),
        }

    def search(self, body: dict) -> dict:
        reference = body.get("planner_ref")
        if reference is not None:
            if not isinstance(reference, dict):
                raise ValueError("planner_ref phải là object")
            record, plan = self.planner.load(reference)
            step = reference.get("step")
            from multimedia_video_rag.planner.integration import project_plan

            modules, labels = self.planner_capabilities()
            projected = project_plan(plan, modules=modules, labels=labels)
            if type(step) is not int or not 0 <= step < len(projected["steps"]):
                raise ValueError("Cảnh của planner_ref không hợp lệ")
        result = self._search(body)
        if reference is not None:
            result.setdefault("query", {}).update(
                planner_ref=reference,
                planner_scope=projected["steps"][step]["scope"],
                original_query=record["query"],
                applied_visual_query=body.get("query", ""),
            )
        return result

    def planner_capabilities(self):
        if not self.evidence:
            return set(), set()
        return set(self.evidence.manifest["modules"]), set(self.evidence.labels)

    def _search(self, body: dict) -> dict:
        options = evidence_options(body)
        if options is None:
            return self.visual_search(body)
        if self.evidence is None:
            raise ValueError("OD/OCR chưa nạp; khởi động với --evidence-index")
        options = self.evidence.validate(options)
        limit = max(1, min(int(body.get("limit", 100)), 500))
        started = time.perf_counter()
        visual = {"results": [], "encode_ms": 0, "query": {}}
        if options["mode"] == "hybrid":
            # Retrieve a wider visual pool, then combine with corpus-wide OCR/OD matches.
            visual = self.visual_search({**body, "limit": 500})
        with self.lock:
            hits = self.evidence.matches(options)
        items = fuse_evidence(
            visual["results"],
            hits,
            required=options["required"] or options["mode"] == "only",
            limit=min(len(self.index.frames), max(500, limit * 20)),
        )
        # Collapse only after evidence ranking, so a matching frame can win its shot.
        selected, seen = [], set()
        for item in items:
            row = item["row"]
            frame = self.index.frames.iloc[row]
            key = (frame.video_id, int(frame.shot_id))
            if body.get("collapse_shots", True) and key in seen:
                continue
            seen.add(key)
            selected.append(item)
            if len(selected) == limit:
                break
        payload = self.rows_payload([item["row"] for item in selected])
        for item, evidence in zip(payload, selected, strict=True):
            item.update(evidence)
        query = {
            **visual.get("query", {}),
            "whole": body.get("query", ""),
            "method": "visual-od-ocr" if options["mode"] == "hybrid" else "od-ocr",
            "visual_method": body.get("method", "rrf"),
            "evidence": options,
            "evidence_matches": {name: len(rows) for name, rows in hits.items()},
            "fusion": "RRF k=60; equal source weights; representative-frame evidence",
        }
        return {
            "results": payload,
            "query": query,
            "encode_ms": visual["encode_ms"],
            "search_ms": max(
                0, round((time.perf_counter() - started) * 1000) - visual["encode_ms"]
            ),
        }

    def compare(self, body: dict) -> dict:
        """Run two methods and return them as left/right in random order, names hidden."""
        a, b = str(body.get("a", "")), str(body.get("b", ""))
        if a == b or a not in self.methods() or b not in self.methods():
            raise ValueError("Choose two different methods")
        limit = max(1, min(int(body.get("limit", 20)), 100))
        text = str(body.get("query", ""))
        collapse = bool(body.get("collapse_shots", True))
        results = {m: self.ranked(m, text, limit, collapse) for m in (a, b)}
        left, right = (a, b) if secrets.randbelow(2) == 0 else (b, a)
        trial = secrets.token_hex(8)
        self.trials[trial] = {
            "query_id": str(body.get("query_id", "")),
            "query_en": text,
            "method_a": a,
            "method_b": b,
            "left": left,
            "right": right,
            "limit": limit,
        }
        return {
            "trial": trial,
            "left": self.rows_payload(results[left]),
            "right": self.rows_payload(results[right]),
        }

    def vote(self, body: dict) -> dict:
        choice = str(body.get("choice", ""))
        if choice not in CHOICES:
            raise ValueError(f"choice must be one of {CHOICES}")
        trial = self.trials.pop(str(body.get("trial", "")), None)
        if trial is None:
            raise ValueError("Unknown or already voted comparison")
        winner = "tie" if choice == "tie" else trial[choice]
        record = {
            "voted_at": datetime.now(UTC).isoformat(timespec="seconds"),
            **trial,
            "choice": choice,
            "winner": winner,
        }
        path = self.args.votes
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            new = not path.exists()
            with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=VOTE_FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(record)
        return {"saved": str(path), "query_id": trial["query_id"]}

    def context(self, row: int, radius: int) -> dict:
        rows = [int(r) for r in video_context(self.index, row, radius=radius)]
        return {"center": row, "frames": self.rows_payload(rows)}

    def label(self, body: dict) -> dict:
        status = str(body.get("status", "answer"))
        if status not in ("answer", "not_found"):
            raise ValueError(f"Unknown label status {status!r}")
        frame = {"video_id": "", "frame_uid": "", "timestamp_sec": ""}
        if status == "answer":
            info = self.index.frames.iloc[int(body["row"])]
            frame = {
                "video_id": info.video_id,
                "frame_uid": info.frame_uid,
                "timestamp_sec": round(float(info.timestamp_sec), 2),
            }
        record = {
            "labeled_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "query_id": str(body.get("query_id", "")),
            "event": str(body.get("event", "")),
            "status": status,
            "query_en": str(body.get("query", "")),
            **frame,
            "fusion": str(body.get("fusion", "")),
            "weight_siglip": body.get("weight_siglip", ""),
            "rank": body.get("rank", ""),
            "note": str(body.get("note", "")),
            "method": str(body.get("method", "")),
            "config": str(body.get("config", "")),
        }
        path = self.args.labels
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            new = not path.exists()
            with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=LABEL_FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(record)
        return {"saved": str(path), **record}


def make_handler(
    app: App | None, planner: PlanController | None = None
) -> type[BaseHTTPRequestHandler]:
    planner = planner or (app.planner if app else PlanController(Path("artifacts/planner")))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def send_body(self, status: int, body: bytes, content_type: str, cache: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if cache:
                self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_body(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            params = parse_qs(url.query)
            try:
                if url.path == "/":
                    body = PAGE.read_bytes()
                    self.send_body(HTTPStatus.OK, body, "text/html; charset=utf-8")
                elif url.path == "/api/info":
                    self.send_json(
                        app.info()
                        if app
                        else {
                            "preview": True,
                            "planner": planner.info(),
                            "videos": 0,
                            "frames": 0,
                            "images_downloaded": 0,
                            "encoder": "not loaded",
                            "methods": list(METHODS),
                            "fusions": list(FUSIONS),
                            "demo_methods": list(DEMO_METHODS),
                            "default_method": DEFAULT_METHOD,
                            "queries": [],
                            "evidence": {"enabled": False, "modules": {}, "labels": []},
                        }
                    )
                elif app is None:
                    self.send_json(
                        {"error": "Local indexes are not loaded"}, HTTPStatus.SERVICE_UNAVAILABLE
                    )
                elif url.path == "/api/context":
                    row = int(params["row"][0])
                    radius = min(int(params.get("radius", ["8"])[0]), 50)
                    self.send_json(app.context(row, radius))
                elif url.path.startswith("/img/"):
                    row = int(url.path.removeprefix("/img/"))
                    data = app.images.read(row)
                    content_type = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"
                    self.send_body(HTTPStatus.OK, data, content_type, cache=True)
                else:
                    self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (FileNotFoundError, KeyError, ValueError, IndexError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY:
                # Drain the body (not kept) before answering, or the client sees a reset.
                left = length
                while left > 0 and (chunk := self.rfile.read(min(left, 1 << 20))):
                    left -= len(chunk)
                self.send_json(
                    {"error": "request body too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                )
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object")
                if self.path.startswith("/api/plan/"):
                    origin = self.headers.get("Origin")
                    if origin and (
                        urlparse(origin).scheme not in {"http", "https"}
                        or urlparse(origin).netloc != self.headers.get("Host")
                    ):
                        self.send_json(
                            {"error": "Cross-origin planner request refused"}, HTTPStatus.FORBIDDEN
                        )
                        return
                    if app:
                        modules, labels = app.planner_capabilities()
                    else:
                        modules, labels = {"ocr", "od"}, None  # configurable without loaded data
                    if self.path == "/api/plan/prompt":
                        result = planner.prompt(body)
                    elif self.path == "/api/plan/import":
                        result = planner.describe(
                            planner.import_plan(body), modules=modules, labels=labels
                        )
                    elif self.path == "/api/plan/analyze":
                        result = planner.describe(
                            planner.analyze(body), modules=modules, labels=labels
                        )
                    elif self.path == "/api/plan/apply":
                        result = planner.apply(body, modules=modules, labels=labels)
                    else:
                        self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                        return
                    self.send_json(result)
                elif app is None:
                    self.send_json(
                        {
                            "error": "Local indexes are not loaded. "
                            "Start without --preview after preparing the indexes."
                        },
                        HTTPStatus.SERVICE_UNAVAILABLE,
                    )
                elif self.path == "/api/search":
                    self.send_json(app.search(body))
                elif self.path == "/api/similar":
                    self.send_json(app.similar(body))
                elif self.path == "/api/search_image":
                    self.send_json(app.search_image(body))
                elif self.path == "/api/anchor":
                    self.send_json(app.anchor(body))
                elif self.path == "/api/feedback":
                    self.send_json(app.feedback(body))
                elif self.path == "/api/label":
                    self.send_json(app.label(body))
                elif self.path == "/api/compare":
                    self.send_json(app.compare(body))
                elif self.path == "/api/vote":
                    self.send_json(app.vote(body))
                else:
                    self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except ImportError:
                self.send_json(
                    {"error": "Cài dependencies planner: uv sync --extra planner"},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            except OSError:
                self.send_json(
                    {"error": "Không đọc/ghi được dữ liệu cục bộ; kiểm tra log/backend"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            except RemoteEncoderError as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_GATEWAY)
            except (KeyError, ValueError, IndexError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:
                from multimedia_video_rag.planner.service import PlannerBusy, PlannerError

                if isinstance(error, PlannerError):
                    status = (
                        HTTPStatus.TOO_MANY_REQUESTS
                        if isinstance(error, PlannerBusy)
                        else HTTPStatus.BAD_GATEWAY
                    )
                    self.send_json({"error": str(error)}, status)
                else:
                    raise

    return Handler


def main() -> int:
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    args = parse_args()
    app = None
    if args.preview:
        print("UI ready for configuration; local indexes are not loaded.", flush=True)
    else:
        print("Loading index ...", flush=True)
        app = App(args)
        info = app.info()
        print(
            f"Index: {info['videos']} videos, {info['frames']} keyframes | images for "
            f"{info['images_downloaded']} videos | encoder: {info['encoder']}",
            flush=True,
        )
    planner = (
        app.planner
        if app
        else PlanController(
            args.planner_logs, args.planner_model, os.environ.get("GEMINI_API_KEY", "")
        )
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app, planner))
    print(f"Open http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
