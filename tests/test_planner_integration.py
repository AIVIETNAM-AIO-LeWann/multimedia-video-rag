"""The reused planner fills supported controls without merging scope/OR semantics."""

from __future__ import annotations

import copy
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import httpx
import pytest
from test_evidence import app, demo, load_script  # noqa: F401

from multimedia_video_rag.planner.contract import KNOWN_OD_LABELS, QueryPlan, validate_plan
from multimedia_video_rag.planner.integration import PlanController, minimum_count, project_plan
from multimedia_video_rag.planner.service import Planner, PlannerError

QUERY = "người đi xe đạp, ít nhất 2 xe đạp và biển ghi Hà Nội"


def criterion(cid, quote, kind="object", scope="cảnh 1", number_kind="none", expression=""):
    return dict(
        id=cid,
        source_quote=quote,
        kind=kind,
        description_vi=quote,
        target=quote,
        scope=scope,
        number_kind=number_kind,
        number_expression=expression,
    )


def route(cid, modality, text="", labels=None, purpose="retrieval", basis="direct"):
    mode = {"visual": "visual", "ocr": "keyword", "od": "object", "asr": "keyword"}[modality]
    return dict(
        criterion_id=cid,
        modality=modality,
        purpose=purpose,
        basis=basis,
        query_text=text,
        match_mode=mode if purpose == "retrieval" else "evidence_check",
        od_labels=labels or [],
        reason_vi="Dựa trên câu truy vấn",
    )


def example():
    return dict(
        visual_queries_en=["a person rides a bicycle"],
        criteria=[
            criterion("action", "người đi xe đạp", "action"),
            criterion(
                "count", "ít nhất 2 xe đạp", "count", number_kind="object_count", expression=">=2"
            ),
            criterion("text", "Hà Nội", "visible_text"),
        ],
        routes=[
            route("action", "visual", "a person rides a bicycle"),
            route("count", "od", labels=["bicycle"]),
            route("text", "ocr", "Hà Nội"),
        ],
        temporal_relations=[],
        ambiguities_vi=[],
    )


def plan(data=None, query=QUERY):
    value = QueryPlan.model_validate(data or example())
    validate_plan(value, query, KNOWN_OD_LABELS)
    return value


@pytest.fixture
def controller(tmp_path):
    return PlanController(tmp_path / "plans", "test-model")


def save_plan(controller, data=None, query=QUERY):
    return controller.import_plan(
        dict(query=query, task="kis", plan_json=json.dumps(data or example()))
    )


def test_projection_to_controls_and_saved_provenance(controller):
    record = save_plan(controller)
    projected = controller.describe(record, modules={"ocr", "od"}, labels={"bicycle"})
    assert projected["integration"]["steps"][0]["visual_query"] == "a person rides a bicycle"
    body = dict(
        query=QUERY,
        task="kis",
        plan_id=record["request_id"],
        step=0,
        ocr_route=2,
        od_choices=[dict(route_index=1, label="bicycle")],
    )
    applied = controller.apply(body, modules={"ocr", "od"}, labels={"bicycle"})
    assert applied["evidence"]["ocr_text"] == "Hà Nội"
    assert applied["evidence"]["objects"] == "bicycle:2"
    assert applied["evidence"]["required"] is False
    assert applied["planner_ref"]["query"] == QUERY
    assert (
        json.loads(next(controller.log_dir.glob("*.json")).read_text())["source"] == "manual_paste"
    )
    for changes in (
        dict(query="đã đổi"),
        dict(task="qa"),
        dict(step=5),
        dict(plan_id="../escape"),
        dict(ocr_route=True),
        dict(od_choices=[dict(route_index=True, label="bicycle")]),
    ):
        with pytest.raises(ValueError):
            controller.apply({**body, **changes}, modules={"ocr", "od"}, labels={"bicycle"})


def test_two_scopes_are_not_forced_into_one_frame():
    data = example()
    data["visual_queries_en"].append("a car in Da Nang")
    data["criteria"] += [
        criterion("car", "ô tô", scope="cảnh 2"),
        criterion("sign2", "Đà Nẵng", "visible_text", scope="cảnh 2"),
    ]
    data["routes"] += [route("car", "visual", "a car in Da Nang"), route("sign2", "ocr", "Đà Nẵng")]
    data["temporal_relations"] = [
        dict(
            source_quote="rồi",
            relation="before",
            criterion_ids=["action", "car"],
            description_vi="hai cảnh",
        )
    ]
    result = project_plan(plan(data, QUERY + " rồi ô tô ở Đà Nẵng"), modules={"ocr", "od"})
    assert len(result["steps"]) == 2
    assert [r["query_text"] for r in result["steps"][0]["ocr_options"]] == ["Hà Nội"]
    assert [r["query_text"] for r in result["steps"][1]["ocr_options"]] == ["Đà Nẵng"]
    assert "Da Nang" not in result["steps"][0]["visual_query"]
    assert result["temporal_relations"]


def test_or_labels_and_ocr_alternatives_remain_choices(controller):
    data = example()
    data["routes"][1]["od_labels"] = ["bicycle", "motorcycle"]
    data["routes"].append(route("text", "ocr", "Ha Noi", basis="hypothesis"))
    record = save_plan(controller, data)
    projection = controller.describe(record, modules={"ocr", "od"}, labels=None)["integration"]
    step = projection["steps"][0]
    assert step["od_groups"][0]["labels"] == ["bicycle", "motorcycle"]
    assert len(step["ocr_options"]) == 2
    applied = controller.apply(
        dict(
            query=QUERY,
            plan_id=record["request_id"],
            ocr_route=3,
            od_choices=[dict(route_index=1, label="motorcycle")],
        ),
        modules={"ocr", "od"},
        labels=None,
    )
    assert applied["evidence"]["objects"] == "motorcycle:2"
    assert applied["evidence"]["ocr_text"] == "Ha Noi"


@pytest.mark.parametrize(
    "kind,expression,expected",
    [
        ("object_count", "2", 2),
        ("object_count", "hai", 2),
        ("object_count", ">=2", 2),
        ("object_count", "<2", None),
        ("object_count", "0", None),
        ("attributed_object_count", "3", None),
        ("event_count", "2", None),
    ],
)
def test_only_simple_minimum_counts_auto_apply(kind, expression, expected):
    c = QueryPlan.model_validate(
        {
            **example(),
            "criteria": [criterion("c", "xe đạp", number_kind=kind, expression=expression)],
        }
    ).criteria[0]
    assert minimum_count(c)[0] == expected


def test_unavailable_routes_and_verification_are_explicit(controller):
    data = example()
    data["routes"] += [
        route("text", "asr", "Hà Nội", basis="context"),
        route("count", "visual", purpose="verify"),
    ]
    p = plan(data)
    projected = project_plan(p, modules=set(), labels=set())
    step = projected["steps"][0]
    assert not step["ocr_options"][0]["available"]
    assert not step["od_groups"][0]["available"]
    assert {r["status"] for r in step["deferred_routes"]} >= {
        "not_supported_in_this_search",
        "requires_verification",
    }
    record = save_plan(controller, data)
    with pytest.raises(ValueError, match="OCR"):
        controller.apply(
            dict(query=QUERY, plan_id=record["request_id"], ocr_route=2),
            modules=set(),
            labels=set(),
        )


@pytest.mark.parametrize("status", [200, 503])
def test_api_success_or_failure_keeps_manual_fallback(controller, status):
    class Client:
        def post(self, url, **kwargs):
            return httpx.Response(
                status,
                request=httpx.Request("POST", url),
                json={
                    "candidates": [
                        dict(
                            finishReason="STOP",
                            content={"parts": [{"text": json.dumps(example())}]},
                        )
                    ]
                },
            )

    controller.service = Planner(
        "do-not-log-secret", "test-model", controller.log_dir, client=Client()
    )
    if status == 200:
        record = controller.analyze({"query": QUERY})
        assert record["status"] == "valid"
    else:
        with pytest.raises(PlannerError, match="503"):
            controller.analyze({"query": QUERY})
    prompt = controller.prompt({"query": QUERY})["prompt"]
    assert QUERY in prompt and "source_quote" in prompt
    assert save_plan(controller)["status"] == "valid"
    assert all("do-not-log-secret" not in p.read_text() for p in controller.log_dir.glob("*.json"))


def test_planner_controls_drive_real_search_api(app):  # noqa: F811
    controller = app.planner
    record = save_plan(controller)
    config = controller.apply(
        dict(
            query=QUERY,
            plan_id=record["request_id"],
            ocr_route=2,
            od_choices=[dict(route_index=1, label="bicycle")],
        ),
        modules={"ocr", "od"},
        labels={"bicycle"},
    )
    result = app.search({**config, "method": "rrf"})
    assert result["results"][0]["frame_uid"] == "L21_V002:50"
    assert result["query"]["planner_ref"]["plan_id"] == record["request_id"]
    assert result["query"]["original_query"] == QUERY
    # The fixture contains ONE bicycle: a minimum of two must not report an OD match.
    assert set(result["results"][0]["evidence_ranks"]) == {"visual", "ocr"}
    assert result["query"]["evidence_matches"]["od"] == 0
    adjusted = copy.deepcopy(config)
    adjusted["evidence"]["objects"] = "bicycle:1"
    assert set(app.search({**adjusted, "method": "rrf"})["results"][0]["evidence_ranks"]) == {
        "visual",
        "ocr",
        "od",
    }
    tampered = copy.deepcopy(config)
    tampered["planner_ref"]["query"] = "changed"
    with pytest.raises(ValueError, match="thay đổi"):
        app.search(tampered)


def test_manual_planner_http_works_without_index_or_api(controller):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), load_script("serve_ui").make_handler(None, controller)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(path, body, origin=None):
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = origin
        request = urllib.request.Request(
            base + path, data=json.dumps(body).encode(), headers=headers
        )
        with urllib.request.urlopen(request) as response:
            return json.load(response)

    try:
        with urllib.request.urlopen(base + "/api/info") as response:
            info = json.load(response)
            assert info["planner"]["manual"] and not info["planner"]["api"]
        assert QUERY in post("/api/plan/prompt", {"query": QUERY})["prompt"]
        record = post("/api/plan/import", dict(query=QUERY, plan_json=json.dumps(example())))
        applied = post(
            "/api/plan/apply",
            dict(
                query=QUERY,
                plan_id=record["request_id"],
                ocr_route=2,
                od_choices=[dict(route_index=1, label="bicycle")],
            ),
        )
        assert applied["evidence"]["objects"] == "bicycle:2"
        with pytest.raises(urllib.error.HTTPError) as cross:
            post("/api/plan/prompt", {"query": QUERY}, "https://unrelated.example")
        assert cross.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as no_key:
            post("/api/plan/analyze", {"query": QUERY})
        assert no_key.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
