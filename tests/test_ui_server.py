"""scripts/serve_ui.py: search payloads, labels and the label-file upgrade."""

from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("faiss")
pytest.importorskip("safetensors.numpy")

from test_system import StubEncoder, index, stub_server  # noqa: F401  (fixtures)

from multimedia_video_rag.retrieval.pipeline import MomentSearcher, V2Config
from multimedia_video_rag.retrieval.query_vectors import load_query_vectors

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "serve_ui.py"


def load_module():
    spec = importlib.util.spec_from_file_location("serve_ui", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_app(tmp_path: Path, stub_server: str, monkeypatch, **overrides):  # noqa: F811
    monkeypatch.setenv("ENCODER_KEY", "secret")
    module = load_module()
    args = argparse.Namespace(
        index=tmp_path / "index",
        keyframes=tmp_path / "keyframes",
        encoder_url=stub_server,
        matrix_cache=tmp_path / "matrices",
        labels=tmp_path / "labels" / "labels.csv",
        votes=tmp_path / "labels" / "ab-votes.csv",
        structure_cache=tmp_path / "structure.json",
        query_cache=tmp_path / "query-vectors.npz",
        offline=False,
        queries=None,
        host="127.0.0.1",
        port=0,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return module, module.App(args)


def test_info_lists_the_fusions(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    info = app.info()
    assert set(info["fusions"]) <= set(info["methods"]) and "superglobal-code" in info["methods"]
    assert info["encoder"].startswith("online")
    assert info["default_method"] in info["demo_methods"]
    assert set(info["demo_methods"]) <= set(info["methods"])


def test_fusion_search_payload(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    data = app.search({"query": "a red car", "method": "rrf", "limit": 3})
    assert 1 <= len(data["results"]) <= 3
    first = data["results"][0]
    assert {"row", "video_id", "frame_uid", "clock", "score", "rank"} <= set(first)
    assert {"siglip", "beit3"} == set(first["rank"])
    with pytest.raises(ValueError, match="Unknown method"):
        app.search({"query": "a red car", "method": "cea"})


def test_v2_search_returns_moments(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    data = app.search({"query": "a red car", "method": "v2-moment", "limit": 3})
    assert data["results"] and data["query"]["method"] == "v2-moment"
    assert data["query"]["whole"] == "a red car" and data["query"]["parts"] == []
    for item in data["results"]:
        moment = item["moment"]
        assert moment["start"] <= item["time"] <= moment["end"]
        assert {"start_clock", "end_clock", "score", "parts"} <= set(moment)
    keyframes = app.search({"query": "a red car", "method": "v2-z", "limit": 3})
    assert all(item["moment"] is None for item in keyframes["results"])


def test_v2_parts_reports_the_parts(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    text = "a man in a red shirt runs along the road, then a dog jumps over a small fence"
    data = app.search({"query": text, "method": "v2-parts", "limit": 3})
    assert [p.lower() for p in data["query"]["parts"]] == [
        "a man in a red shirt runs along the road",
        "a dog jumps over a small fence",
    ]
    assert data["query"]["prf_applied"] is False
    assert all(0 <= p < 2 for item in data["results"] for p in item["moment"]["parts"])


def test_weight_reaches_v2_methods(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    body = {"query": "a red car", "method": "v2-moment", "limit": 3, "weight_siglip": 1.0}
    data = app.search(body)
    assert data["query"]["weight_siglip"] == 1.0
    alone = MomentSearcher(
        app.index, app.scorer, app.vectors, V2Config(weight_siglip=1.0, limit=3)
    ).search("a red car")
    assert [r["row"] for r in data["results"]] == alone.frame_rows
    with pytest.raises(ValueError, match="weight_siglip"):
        app.search({**body, "weight_siglip": 1.5})


def test_encode_time_is_reported_for_methods(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    first = app.search({"query": "a red car", "method": "v2-moment", "limit": 3})
    again = app.search({"query": "a red car", "method": "v2-moment", "limit": 3})
    assert first["search_ms"] >= 0 and again["encode_ms"] <= first["encode_ms"]
    assert (
        "moment"
        in app.search({"query": "a dog", "method": "paper-ensemble", "limit": 3})["results"][0]
    )


def test_search_image_returns_moments(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    image = base64.b64encode(b"fake image bytes").decode()
    data = app.search_image({"image": image, "limit": 5, "weight_siglip": 1.0})
    assert data["results"] and data["query"]["method"] == "image"
    assert (
        data["query"]["bytes"] == len(b"fake image bytes") and data["query"]["weight_siglip"] == 1.0
    )
    assert data["encode_ms"] >= 0 and data["search_ms"] >= 0
    for item in data["results"]:
        assert item["moment"]["start"] <= item["time"] <= item["moment"]["end"]
    assert StubEncoder.image_batches == [1]


def test_search_image_checks_its_input(tmp_path, stub_server, monkeypatch):  # noqa: F811
    module, app = make_app(tmp_path, stub_server, monkeypatch)
    with pytest.raises(ValueError, match="base64"):
        app.search_image({"image": "not base64 !!"})
    with pytest.raises(ValueError, match="Empty image"):
        app.search_image({"image": ""})
    too_big = base64.b64encode(b"x" * 8_000_001).decode()
    with pytest.raises(ValueError, match="server takes"):
        app.search_image({"image": too_big})
    assert StubEncoder.image_batches == []
    _, offline = make_app(tmp_path, stub_server, monkeypatch, encoder_url=None, offline=True)
    with pytest.raises(module.RemoteEncoderError, match="--encoder-url"):
        offline.search_image({"image": base64.b64encode(b"x").decode()})


def test_image_search_equals_frame_search_without_exclusion(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    runner = app.vector_runner()
    vectors = {m: app.scorer.matrices[m][4].astype("float32") for m in ("siglip", "beit3")}
    by_image = runner.search_image(vectors, limit=5)
    by_frame = runner.similar(4, limit=5, exclude_shot=False)
    assert by_image.frame_rows == by_frame.frame_rows and by_image.whole == "image"


def test_anchor_returns_the_moment_around_a_picked_keyframe(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    source = app.index.frames.iloc[3]
    data = app.anchor({"query": "a red car", "row": 3, "method": "v2-full"})
    (item,) = data["results"]
    assert item["video_id"] == source.video_id
    assert item["moment"]["start"] <= item["time"] <= item["moment"]["end"]
    assert data["query"]["method"] == "anchor" and data["query"]["base"] == "v2-full"
    assert data["query"]["row"] == 3 and data["query"]["video_id"] == source.video_id
    two = app.anchor(
        {"query": "a man runs along the road, then a dog jumps over a fence", "row": 3}
    )
    assert len(two["query"]["parts"]) == 2 and len(two["results"]) == 1


def test_anchor_checks_its_input(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    with pytest.raises(ValueError, match="Empty query"):
        app.anchor({"query": " ", "row": 0})
    with pytest.raises(ValueError, match="row"):
        app.anchor({"query": "a red car", "row": 99})
    with pytest.raises(ValueError, match="v2 method"):
        app.anchor({"query": "a red car", "row": 0, "method": "rrf"})
    with pytest.raises(KeyError):
        app.anchor({"query": "a red car"})


def test_feedback_returns_reranked_moments(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    rounds = [{"liked": [3], "shown": [3, 4, 0]}, {"liked": [4], "shown": [4, 3]}]
    data = app.feedback({"query": "a red car", "rounds": rounds, "limit": 5})
    assert data["results"] and all(item["moment"] for item in data["results"])
    query = data["query"]
    assert (query["method"], query["rounds"], query["liked"]) == ("feedback", 2, 2)
    assert query["whole"] == "a red car" and query["parts"] == []


def test_feedback_checks_its_input(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    for rounds in (None, [], "x"):
        with pytest.raises(ValueError, match="non-empty list"):
            app.feedback({"query": "a red car", "rounds": rounds})
    with pytest.raises(ValueError, match="rows must be"):
        app.feedback({"query": "a red car", "rounds": [{"liked": [99], "shown": []}]})
    with pytest.raises(ValueError, match="Empty query"):
        app.feedback({"query": "", "rounds": [{"liked": [0], "shown": [0]}]})


def test_the_full_method_is_offered_in_demo(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    info = app.info()
    assert info["default_method"] == "v2-full" and info["demo_methods"][0] == "v2-full"
    assert {"v2-parts", "v2-full-prf"} <= set(info["demo_methods"])
    data = app.search({"query": "a red car", "method": "v2-full", "limit": 3})
    assert data["results"] and data["query"]["method"] == "v2-full"


def test_similar_without_exclusion_ranks_the_source_first(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    data = app.similar({"row": 4, "exclude_shot": False, "limit": 5})
    assert data["results"][0]["row"] == 4
    assert data["query"]["method"] == "similar" and data["query"]["row"] == 4
    assert data["query"]["video_id"] == app.index.frames.iloc[4].video_id
    first = data["results"][0]
    assert (
        data["encode_ms"] == 0
        and first["moment"]["start"] <= first["time"] <= first["moment"]["end"]
    )


def test_similar_excludes_the_source_shot(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    source = app.index.frames.iloc[4]
    data = app.similar({"row": 4, "limit": 5})
    assert data["results"] and data["query"]["exclude_shot"] is True
    for item in data["results"]:
        assert (item["video_id"], item["shot"]) != (source.video_id, int(source.shot_id))
        moment = item["moment"]
        assert moment["start"] <= item["time"] <= moment["end"]


def test_similar_works_offline(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch, encoder_url=None, offline=True)
    assert app.similar({"row": 0, "limit": 3, "weight_siglip": 1.0})["results"]
    with pytest.raises(ValueError, match="weight_siglip"):
        app.similar({"row": 0, "weight_siglip": 2.0})


def test_similar_rejects_a_bad_row(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    for row in (-1, 5, 10**6):
        with pytest.raises(ValueError, match="row"):
            app.similar({"row": row})
    with pytest.raises(KeyError):
        app.similar({})


def test_offline_search_reads_the_query_cache(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, online = make_app(tmp_path, stub_server, monkeypatch)
    for method in ("rrf", "v2-moment"):  # fusion path and method-runner path share the cache
        online.search({"query": "a red car", "method": method, "limit": 3})
    expected = online.search({"query": "a red car", "method": "rrf", "limit": 3})
    _, offline = make_app(tmp_path, stub_server, monkeypatch, encoder_url=None, offline=True)
    assert offline.encoder is None and offline.encoder_status == "offline (cache: 1 queries)"
    for method in ("rrf", "v2-moment"):
        data = offline.search({"query": "a red car", "method": method, "limit": 3})
        assert data["results"]
    again = offline.search({"query": "a red car", "method": "rrf", "limit": 3})
    assert [r["row"] for r in again["results"]] == [r["row"] for r in expected["results"]]


def test_offline_refuses_an_uncached_query(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch, encoder_url=None, offline=True)
    assert app.encoder_status == "offline (cache: 0 queries)"
    for method in ("rrf", "v2-moment"):
        with pytest.raises(ValueError, match="query cache"):
            app.search({"query": "a new query", "method": method})


def test_without_server_or_offline_search_is_refused(tmp_path, stub_server, monkeypatch):  # noqa: F811
    module, app = make_app(tmp_path, stub_server, monkeypatch, encoder_url=None)
    with pytest.raises(module.RemoteEncoderError, match="--offline"):
        app.search({"query": "a red car", "method": "rrf"})


def test_cache_file_survives_a_restart(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    app.search({"query": "a  red car", "method": "rrf", "limit": 3})
    path = app.args.query_cache
    assert path.is_file() and not path.with_name(path.name + ".partial.npz").exists()
    vectors, _ = load_query_vectors(path, app.index.manifest)  # also checks the model revisions
    assert list(vectors) == ["a red car"]


def test_label_records_the_method(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    app.label({"row": 1, "query": "a red car", "query_id": "k1", "method": "rrf", "fusion": "rrf"})
    app.label({"status": "not_found", "query": "a dog", "query_id": "k2", "method": "max-norm"})
    with app.args.labels.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["method"] for r in rows] == ["rrf", "max-norm"]
    assert [r["config"] for r in rows] == ["", ""]
    assert rows[0]["query_id"] == "k1" and rows[1]["status"] == "not_found"


OLD_FIELDS = [
    "labeled_at", "query_id", "event", "status", "query_en", "video_id", "frame_uid",
    "timestamp_sec", "fusion", "weight_siglip", "rank", "note",
]  # fmt: skip


def test_an_older_label_file_is_upgraded_without_losing_rows(tmp_path, stub_server, monkeypatch):  # noqa: F811
    labels = tmp_path / "labels" / "labels.csv"
    labels.parent.mkdir()
    with labels.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OLD_FIELDS)
        writer.writeheader()
        writer.writerow({"labeled_at": "t0", "query_id": "p1-1", "status": "answer", "note": "n"})
    module, app = make_app(tmp_path, stub_server, monkeypatch, labels=labels)
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == module.LABEL_FIELDS
        rows = list(reader)
    assert len(rows) == 1 and rows[0]["query_id"] == "p1-1" and rows[0]["method"] == ""
    assert (labels.parent / "labels.csv.bak").is_file()
    app.label({"row": 0, "query": "x", "query_id": "p1-2", "method": "rrf"})
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_a_label_file_with_unknown_columns_is_refused(tmp_path, stub_server, monkeypatch):  # noqa: F811
    labels = tmp_path / "labels.csv"
    labels.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        make_app(tmp_path, stub_server, monkeypatch, labels=labels)


def test_non_fusion_baselines_search(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    data = app.search({"query": "a red car", "method": "paper-ensemble", "limit": 3})
    assert data["results"] and "rank" not in data["results"][0]


def test_blind_comparison_hides_and_records_the_methods(tmp_path, stub_server, monkeypatch):  # noqa: F811
    _, app = make_app(tmp_path, stub_server, monkeypatch)
    body = {"query": "a red car", "query_id": "k1", "a": "siglip", "b": "beit3", "limit": 3}
    shown = app.compare(body)
    assert set(shown) == {"trial", "left", "right"}  # no method names reach the page
    assert shown["left"] and shown["right"]
    hidden = app.trials[shown["trial"]]
    saved = app.vote({"trial": shown["trial"], "choice": "left"})
    assert saved["query_id"] == "k1" and "winner" not in saved
    with app.args.votes.open(encoding="utf-8-sig", newline="") as stream:
        (row,) = list(csv.DictReader(stream))
    assert row["winner"] == hidden["left"] and {row["left"], row["right"]} == {"siglip", "beit3"}
    with pytest.raises(ValueError, match="already"):
        app.vote({"trial": shown["trial"], "choice": "tie"})
    with pytest.raises(ValueError, match="different"):
        app.compare({**body, "b": "siglip"})
    with pytest.raises(ValueError, match="choice"):
        app.vote({"trial": app.compare(body)["trial"], "choice": "both"})
