"""Local artifact joining, optional search controls, and regression coverage."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from evidence_fixtures import create_demo

from multimedia_video_rag.ingestion.schemas import SchemaError
from multimedia_video_rag.retrieval.evidence import EvidenceIndex, evidence_options
from multimedia_video_rag.retrieval.evidence_build import build_evidence, file_hash
from multimedia_video_rag.retrieval.search import RetrievalIndex

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def demo(tmp_path):
    root = tmp_path / "demo"
    create_demo(root)
    return root


@pytest.fixture
def index(demo):
    index = RetrievalIndex(demo / "index")
    yield index
    index.db.close()


@pytest.fixture
def evidence(demo, index):
    evidence = EvidenceIndex(demo / "evidence", index)
    yield evidence
    evidence.db.close()


def options(**kwargs):
    return evidence_options({"query": "a person rides a bicycle", "evidence": kwargs})


def test_ocr_od_matches_and_counts(evidence):
    exact = evidence.validate(options(use_ocr=True, ocr_text="Hà Nội"))
    assert evidence.matches(exact) == {"ocr": [4]}
    assert evidence.matches(evidence.validate(options(use_ocr=True, ocr_text="Ha Noi"))) == {
        "ocr": []
    }
    folded = evidence.validate(options(use_ocr=True, ocr_text="Ha Noi", fold_accents=True))
    assert evidence.matches(folded) == {"ocr": [4]}
    od = evidence.validate(options(use_od=True, objects="người:2,xe đạp:1"))
    assert evidence.matches(od) == {"od": [4]}
    assert evidence.matches(evidence.validate(options(use_od=True, objects="person:3"))) == {
        "od": []
    }
    assert evidence.matches(
        evidence.validate(options(use_od=True, objects="bicycle", confidence=0.99))
    ) == {"od": []}
    assert evidence.describe([2])[2]["ocr"] == {"text": "", "status": "no_text"}
    assert evidence.describe([2])[2]["od"]["status"] == "empty_valid"


@pytest.mark.parametrize(
    "body",
    [
        dict(use_od="false"),
        dict(use_od=True, objects="person:0"),
        dict(use_od=True, objects="person:-2"),
        dict(use_od=True, objects="person", confidence=float("nan")),
        dict(use_ocr=True, ocr_text=""),
        dict(use_ocr=True, mode="unknown"),
    ],
)
def test_invalid_controls_rejected(body):
    with pytest.raises(ValueError):
        options(**body)


def test_unknown_labels_and_fts_operators_are_not_executed(evidence):
    with pytest.raises(ValueError, match="Unknown"):
        evidence.validate(options(use_od=True, objects="invented object"))
    opts = evidence.validate(options(use_ocr=True, ocr_text='Hà OR "Nội" - *'))
    assert evidence.matches(opts) == {"ocr": []}  # literal OR token, never a query operator
    assert evidence_options({}) is None
    assert options(use_ocr=False, use_od=False) is None


def roots(demo):
    return {m: demo / "hf" / m for m in ("od", "ocr")}


def test_successful_build_leaves_visual_index_unchanged(demo, index):
    hashes = {p.name: file_hash(p) for p in (demo / "index").iterdir()}
    build_evidence(index, demo / "again", roots(demo))
    assert hashes == {p.name: file_hash(p) for p in (demo / "index").iterdir()}
    with pytest.raises(FileExistsError):
        build_evidence(index, demo / "again", roots(demo))


def test_missing_videos_are_explicit_and_different_from_empty(demo, index):
    shutil.rmtree(demo / "hf/ocr/data/L21/L21_V002")
    with pytest.raises(SchemaError, match="missing videos"):
        build_evidence(index, demo / "strict", roots(demo))
    assert not (demo / "strict").exists()
    manifest = build_evidence(index, demo / "partial", roots(demo), allow_partial=True)
    assert manifest["modules"]["ocr"]["missing_videos"] == ["L21_V002"]
    partial = EvidenceIndex(demo / "partial", index)
    assert partial.describe([4])[4]["ocr"] is None
    partial.db.close()


@pytest.mark.parametrize("mutation", ["revision", "frames", "count", "hash", "schema", "marker"])
def test_corrupt_artifacts_never_publish(demo, index, mutation):
    directory = demo / "hf/ocr/data/L21/L21_V001"
    marker_path = directory / "_OCR_SUCCESS.json"
    marker = json.loads(marker_path.read_text())
    if mutation == "revision":
        marker["source_revision"] = "b" * 40
    elif mutation == "schema":
        marker["schema_version"] = 999
    elif mutation == "marker":
        marker_path.unlink()
    else:
        path = directory / "ocr.parquet"
        frame = pd.read_parquet(path)
        if mutation == "frames":
            frame.loc[0, "frame_uid"] = "L21_V001:999"
        elif mutation == "count":
            frame.loc[0, "region_count"] = 8
        else:
            frame.loc[0, "ocr_text"] = "changed"
        frame.to_parquet(path, index=False)
        if mutation != "hash":
            marker["parquet_sha256"] = file_hash(path)
    if mutation != "marker":
        marker_path.write_text(json.dumps(marker))
    with pytest.raises(SchemaError):
        build_evidence(index, demo / "bad", roots(demo), allow_partial=True)
    assert not (demo / "bad").exists()


def test_stale_sidecar_is_rejected(demo, index):
    index.frames.loc[0, "frame_uid"] = "L21_V001:999"
    with pytest.raises(ValueError, match="differs"):
        EvidenceIndex(demo / "evidence", index)


def test_error_ocr_text_kept_but_not_searched(demo, index):
    directory = demo / "hf/ocr/data/L21/L21_V002"
    path = directory / "ocr.parquet"
    frame = pd.read_parquet(path)
    frame.loc[1, "ocr_status"] = "truncated"
    frame.to_parquet(path, index=False)
    marker_path = directory / "_OCR_SUCCESS.json"
    marker = json.loads(marker_path.read_text())
    marker["parquet_sha256"] = file_hash(path)
    marker_path.write_text(json.dumps(marker))
    build_evidence(index, demo / "errors", roots(demo))
    e = EvidenceIndex(demo / "errors", index)
    assert e.matches(e.validate(options(use_ocr=True, ocr_text="Hà Nội"))) == {"ocr": []}
    assert e.describe([4])[4]["ocr"]["status"] == "truncated"
    e.db.close()


@pytest.fixture
def app(demo):
    module = load_script("serve_ui")
    args = argparse.Namespace(
        index=demo / "index",
        keyframes=demo / "hf/keyframe",
        evidence_index=demo / "evidence",
        matrix_cache=demo / "matrices",
        labels=demo / "labels.csv",
        votes=demo / "votes.csv",
        structure_cache=demo / "structure.json",
        planner_logs=demo / "plans",
        encoder_url=None,
        query_cache=demo / "queries.npz",
        offline=True,
        queries=None,
        host="127.0.0.1",
        port=0,
    )
    app = module.App(args)
    yield app
    app.index.db.close()
    if app.evidence:
        app.evidence.db.close()


def test_web_controls_off_hybrid_and_only(app):
    body = dict(query="a person rides a bicycle", method="rrf", limit=6, collapse_shots=False)
    visual = app.search(body)
    assert visual["results"][0]["row"] == 0
    off = app.search({**body, "evidence": dict(use_od=False, use_ocr=False)})
    assert visual == off or [r["row"] for r in visual["results"]] == [
        r["row"] for r in off["results"]
    ]
    enriched = app.search(
        {
            **body,
            "evidence": dict(
                use_ocr=True, ocr_text="Hà Nội", use_od=True, objects="person:2,bicycle:1"
            ),
        }
    )
    first = enriched["results"][0]
    assert first["row"] == 4
    assert set(first["evidence_ranks"]) == {"visual", "ocr", "od"}
    assert first["evidence"]["ocr"]["text"] == "Đường phố Hà Nội"
    assert len(enriched["results"]) == 6
    only = app.search(
        {
            "evidence": dict(
                mode="only",
                use_ocr=True,
                ocr_text="Hà Nội",
                use_od=True,
                objects="person:2,bicycle:1",
            )
        }
    )
    assert [r["row"] for r in only["results"]] == [4]
    assert only["encode_ms"] == 0
    no_match = app.search(
        {**body, "evidence": dict(use_ocr=True, ocr_text="missing", required=True)}
    )
    assert no_match["results"] == []
    soft = app.search({**body, "evidence": dict(use_ocr=True, ocr_text="missing")})
    assert [r["row"] for r in soft["results"]] == [r["row"] for r in visual["results"]]
    assert app.context(4, 1)["frames"]


def test_visual_methods_still_work_with_sidecar(app):
    for method in ("v2-moment", "v2-full", "rrf"):
        body = dict(query="a person rides a bicycle", method=method)
        baseline = app.search(body)
        assert baseline["results"]
        hybrid = app.search({**body, "evidence": dict(use_ocr=True, ocr_text="Hà Nội")})
        assert hybrid["results"]
        for item in hybrid["results"]:
            if item.get("moment"):
                assert item["moment"]["start"] <= item["time"] <= item["moment"]["end"]


def test_missing_sidecar_does_not_silently_ignore_requested_modules(app):
    app.evidence.db.close()
    app.evidence = None
    with pytest.raises(ValueError, match="chưa nạp"):
        app.search({"evidence": dict(use_ocr=True, ocr_text="Hà Nội")})


def test_http_search_and_ui_controls(app):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    module = load_script("serve_ui")
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(base + "/") as response:
            page = response.read().decode()
            assert 'id="useOcr"' in page and 'id="useOd"' in page
        with urllib.request.urlopen(base + "/api/info") as response:
            assert json.load(response)["evidence"]["modules"]["od"]["frames"] == 6
        with urllib.request.urlopen(base + "/img/0") as response:
            assert response.headers["Content-Type"] == "image/png"
            assert response.read().startswith(b"\x89PNG")
        body = {
            "query": "new query with no encoder",
            "evidence": dict(
                mode="only",
                use_ocr=True,
                ocr_text="Hà Nội",
                use_od=True,
                objects="person:2,bicycle:1",
            ),
        }
        request = urllib.request.Request(
            base + "/api/search",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            payload = json.load(response)
            assert payload["results"][0]["frame_uid"] == "L21_V002:50"
            assert payload["results"][0]["evidence_ranks"] == {"ocr": 1, "od": 1}
        bad = urllib.request.Request(base + "/api/search", data=b"[]")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(bad)
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_ui_can_be_viewed_before_loading_local_indexes():
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    module = load_script("serve_ui")
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.make_handler(None))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(base + "/") as response:
            assert 'id="evidenceControls"' in response.read().decode()
        with urllib.request.urlopen(base + "/api/info") as response:
            info = json.load(response)
            assert info["preview"] and info["frames"] == 0
            assert info["evidence"]["enabled"] is False
        request = urllib.request.Request(base + "/api/search", data=b'{"query":"test"}')
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 503
        assert "not loaded" in json.load(error.value)["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
