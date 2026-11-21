"""Smoke check of the demo: every query x method answers, fast, with coherent moments.

This checks that the system *runs* (answers exist, boundaries make sense, searches are quick,
image-to-image works); it says nothing about whether the answers are good.

Queries come from a text file, one per line (``#`` starts a comment). Query vectors are read from
``--query-cache``; run once with ``--encode`` (needs the encoder server: ``--encoder-url`` and the
``ENCODER_KEY`` environment variable) to fill the cache, then check offline:

    uv run python scripts/smoke_demo.py --queries Q.txt --encode --encoder-url <url>
    uv run python scripts/smoke_demo.py --queries Q.txt

Exit status is 1 if any check failed.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from pathlib import Path

from multimedia_video_rag.retrieval.methods import MethodRunner
from multimedia_video_rag.retrieval.pipeline import V2_METHODS
from multimedia_video_rag.retrieval.query_vectors import QueryVectorStore
from multimedia_video_rag.retrieval.remote_encoder import RemoteEncoder
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import DenseScorer

DEFAULT_METHODS = ("v2-parts", "v2-full", "v2-moment", "rrf")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--index", type=Path, default=Path("indexes/dev"))
    parser.add_argument(
        "--queries", type=Path, required=True, help="Text file, one query per line."
    )
    parser.add_argument(
        "--query-cache", type=Path, default=Path("artifacts/cache/query-vectors.npz")
    )
    parser.add_argument(
        "--matrix-cache",
        type=Path,
        help="FP16 vector cache (default: artifacts/cache/<index name>)",
    )
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--max-ms", type=float, default=3000.0, help="A search slower than this fails the check."
    )
    parser.add_argument(
        "--encode", action="store_true", help="Encode missing queries on the server and cache them."
    )
    parser.add_argument("--encoder-url", help="URL printed by query-encoder-server.ipynb")
    return parser.parse_args(argv)


def load_queries(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    queries = [line for line in lines if line and not line.startswith("#")]
    if not queries:
        raise SystemExit(f"{path} has no queries")
    return queries


def check_rows(rows: list[int]) -> list[str]:
    problems = []
    if not rows:
        problems.append("no results")
    if len(set(rows)) != len(rows):
        problems.append("duplicate rows")
    return problems


def check_moments(index: RetrievalIndex, found) -> list[str]:
    """Each listed moment: start <= end, inside one video, holding its representative keyframe."""
    problems = check_rows(found.frame_rows)
    if not len(found.moments) == len(found.spans) == len(found.frame_rows):
        return [*problems, "moments, spans and rows differ in length"]
    times = index.frames["timestamp_sec"].to_numpy()
    for row, moment, (start, end) in zip(found.frame_rows, found.moments, found.spans, strict=True):
        if not start <= end:
            problems.append(f"row {row}: start {start} > end {end}")
        elif not start <= times[row] <= end:
            problems.append(f"row {row}: time {times[row]} outside {start}-{end}")
        if index.video_codes[row] != moment.video:
            problems.append(f"row {row}: representative outside the moment's video")
        if len(problems) >= 3:
            break
    return problems


def check_similar(runner: MethodRunner, index: RetrievalIndex, row: int, limit: int) -> list[str]:
    found = runner.similar(row, limit=min(limit, 20))
    problems = check_rows(found.frame_rows)
    source = (index.video_codes[row], index.shot_ids[row])
    for other in found.frame_rows:
        if (index.video_codes[other], index.shot_ids[other]) == source:
            problems.append("similar results include the source shot")
            break
    return problems


def check_interactive(runner: MethodRunner, index: RetrievalIndex, text: str, rows: list[int]):
    """Anchored search around a result and Bayesian feedback on the displayed list."""
    problems = []
    found = runner.anchored(text, rows[0])
    if len(found.moments) != 1:
        problems.append(f"anchored search returned {len(found.moments)} moments")
    elif found.moments[0].video != index.video_codes[rows[0]]:
        problems.append("anchored moment is outside the anchor's video")
    shown = rows[:20]
    refined = runner.feedback(text, [{"liked": shown[:2], "shown": shown}], limit=20)
    return problems + [f"feedback: {p}" for p in check_rows(refined.frame_rows)]


def run_query(runner, index, store, text: str, method: str, limit: int, max_ms: float):
    """(result rows, search ms, problems) of one query with one method."""
    try:
        store.vectors(runner.texts_for(method, text))  # encoding is not part of the search time
    except (ValueError, RuntimeError) as error:
        return [], 0.0, [str(error)]
    started = time.perf_counter()
    if method in V2_METHODS:
        found = runner.run_detail(method, text, limit=limit)
        rows = found.frame_rows
        elapsed = (time.perf_counter() - started) * 1000
        problems = check_moments(index, found) if found.moments else check_rows(rows)
    else:
        rows = runner.run(method, text, limit=limit)
        elapsed = (time.perf_counter() - started) * 1000
        problems = check_rows(rows)
    if elapsed > max_ms:
        problems.append(f"slow: {elapsed:.0f} ms > {max_ms:.0f} ms")
    return rows, elapsed, problems


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    queries = load_queries(args.queries)
    unknown = [m for m in args.methods if m not in V2_METHODS and m not in ("rrf", "max-norm")]
    if unknown:
        raise SystemExit(f"Unknown methods {unknown}; use v2-* methods, rrf or max-norm")

    index = RetrievalIndex(args.index)
    cache = args.matrix_cache or Path("artifacts/cache") / args.index.resolve().name
    scorer = DenseScorer(index, cache)
    encoder = None
    if args.encode:
        key = os.environ.get("ENCODER_KEY", "")
        if not args.encoder_url or not key:
            raise SystemExit(
                "--encode needs --encoder-url and the ENCODER_KEY environment variable"
            )
        encoder = RemoteEncoder(args.encoder_url, key, index.manifest)
    store = QueryVectorStore(args.query_cache, index.manifest, encoder)
    runner = MethodRunner(index, scorer, store)

    # One throwaway search so the first timed one does not pay for warming up.
    run_query(runner, index, store, queries[0], args.methods[0], args.limit, float("inf"))

    failed, times, first = 0, [], None  # first: (text, rows) of the first query that answered
    print(f"{'query':<52} {'method':<10} {'n':>4} {'ms':>6}  status")
    for text in queries:
        for method in args.methods:
            rows, elapsed, problems = run_query(
                runner, index, store, text, method, args.limit, args.max_ms
            )
            first = (text, rows) if rows and first is None else first
            failed += bool(problems)
            times += [] if problems else [elapsed]
            label = text if len(text) <= 50 else text[:47] + "..."
            status = "ok" if not problems else "FAIL: " + "; ".join(problems)
            print(f"{label:<52} {method:<10} {len(rows):>4} {elapsed:>6.0f}  {status}")

    similar, interactive = ["no query returned results"], ["no query returned results"]
    if first is not None:
        similar = check_similar(runner, index, first[1][0], args.limit)
        interactive = check_interactive(runner, index, *first)
    for name, problems in (("similar", similar), ("anchor + feedback", interactive)):
        print(f"{name}: " + ("ok" if not problems else "FAIL: " + "; ".join(problems)))

    total = len(queries) * len(args.methods)
    if times:
        print(f"search ms: median {statistics.median(times):.0f}, max {max(times):.0f}")
    extras = "ok" if not similar and not interactive else "failed"
    print(f"{total - failed}/{total} searches ok, similar/anchor/feedback {extras}")
    return 1 if failed or similar or interactive else 0


if __name__ == "__main__":
    raise SystemExit(main())
