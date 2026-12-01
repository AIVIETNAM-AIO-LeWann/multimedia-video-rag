# ruff: noqa: E501
"""Planner contract mirrored from the standalone notebook; parity tested."""

import json
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 2
POLICY_VERSION = "query-routing-pilot-v1"
SYSTEM_PROMPT = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")
OD_VOCAB = json.loads(Path(__file__).with_name("vocabulary.json").read_text(encoding="utf-8"))
KNOWN_OD_LABELS = {item["en"] for item in OD_VOCAB}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Criterion(StrictModel):
    id: str
    source_quote: str = Field(description="Exact nonempty substring of the original query.")
    kind: Literal[
        "object",
        "attribute",
        "count",
        "spatial",
        "action",
        "temporal",
        "topic",
        "entity",
        "visible_text",
        "speech",
        "unknown_answer",
        "sound",
        "other",
    ]
    description_vi: str
    target: str = Field(description="What the attribute/count/relation applies to.")
    scope: str = Field(description="Scene/event or context scope; never invent timestamps.")
    number_kind: Literal[
        "none",
        "object_count",
        "attributed_object_count",
        "event_count",
        "ordinal",
        "quantity",
        "displayed_number",
        "time_window",
        "distinct_attribute_count",
    ]
    number_expression: str = Field(description="Preserve operator/range/unit; empty if none.")


class Route(StrictModel):
    criterion_id: str
    modality: Literal["visual", "caption", "ocr", "asr", "od", "audio_event"]
    purpose: Literal["retrieval", "answer", "verify"]
    basis: Literal["direct", "context", "hypothesis"]
    query_text: str = Field(
        description="Search text required for non-OD retrieval; may be empty for OD using od_labels. Empty for answer/verify."
    )
    match_mode: Literal["visual", "keyword", "semantic", "object", "evidence_check"]
    od_labels: list[str] = Field(description="Canonical English OD labels, OR alternatives.")
    reason_vi: str = Field(description="Brief routing justification, not a chain of thought.")


class TemporalRelation(StrictModel):
    source_quote: str
    relation: Literal["before", "after", "overlap", "first", "last", "within", "sequence"]
    criterion_ids: list[str]
    description_vi: str


class QueryPlan(StrictModel):
    visual_queries_en: list[str] = Field(description="At least one faithful visual search query.")
    criteria: list[Criterion]
    routes: list[Route]
    temporal_relations: list[TemporalRelation]
    ambiguities_vi: list[str]


def normalize_space(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def normalize_plan(data):
    """Repair only the redundant mode field; preserve all semantic content."""
    normalized = json.loads(json.dumps(data, ensure_ascii=False))
    changes = []
    if not isinstance(normalized, dict):
        return normalized, changes
    routes = normalized.get("routes")
    if not isinstance(routes, list):
        return normalized, changes
    for index, route in enumerate(routes):
        if not isinstance(route, dict):
            continue
        if (
            route.get("purpose") in {"answer", "verify"}
            and route.get("query_text") == ""
            and route.get("match_mode") in {"visual", "keyword", "semantic", "object"}
        ):
            changes.append(
                {
                    "path": f"routes[{index}].match_mode",
                    "old": route["match_mode"],
                    "new": "evidence_check",
                    "reason": "answer/verify with empty query_text uses evidence_check",
                }
            )
            route["match_mode"] = "evidence_check"
    return normalized, changes


def validate_plan(plan, query_text, known_labels):
    source = normalize_space(query_text)
    ids = [c.id for c in plan.criteria]
    if not ids or any(not cid.strip() for cid in ids) or len(ids) != len(set(ids)):
        raise ValueError("Criteria phải có ID duy nhất và không rỗng")
    if not plan.visual_queries_en or any(not q.strip() for q in plan.visual_queries_en):
        raise ValueError("Phải giữ đường tìm visual độc lập")
    by_id = {c.id: c for c in plan.criteria}
    for item in [*plan.criteria, *plan.temporal_relations]:
        if (
            not normalize_space(item.source_quote)
            or normalize_space(item.source_quote) not in source
        ):
            raise ValueError(
                f"source_quote không nằm trong query gốc: {getattr(item, 'id', 'temporal_relation')} = {item.source_quote!r}"
            )
    for c in plan.criteria:
        if (c.number_kind == "none") != (not c.number_expression.strip()):
            raise ValueError(
                f"{c.id}: number_kind và number_expression không nhất quán ({c.number_kind!r}, {c.number_expression!r})"
            )
    for route in plan.routes:
        if route.criterion_id not in by_id:
            raise ValueError("Route tham chiếu criterion không tồn tại")
        if route.purpose == "retrieval" and route.modality != "od" and not route.query_text.strip():
            raise ValueError("Retrieval route thiếu câu tìm kiếm")
        if route.purpose != "retrieval" and route.query_text:
            raise ValueError(
                f"{route.criterion_id}/{route.modality}: Answer/verify route không được tự điền câu trả lời; query_text phải rỗng"
            )
        if route.purpose != "retrieval" and route.match_mode != "evidence_check":
            raise ValueError("Answer/verify route cần match_mode=evidence_check")
        if route.purpose == "retrieval" and route.match_mode == "evidence_check":
            raise ValueError("Retrieval route cần phương pháp tìm kiếm")
        if by_id[route.criterion_id].kind == "unknown_answer" and route.purpose == "retrieval":
            raise ValueError("Không dùng đáp án chưa biết làm query retrieval")
        if route.modality == "od":
            if not route.od_labels or not set(route.od_labels) <= known_labels:
                raise ValueError("OD cần nhãn hợp lệ từ vocabulary")
            if route.purpose == "retrieval" and route.match_mode != "object":
                raise ValueError("OD retrieval chỉ tìm vật thể; thuộc tính cần verify riêng")
        elif route.od_labels:
            raise ValueError("od_labels chỉ dành cho nhánh OD")
    for route in plan.routes:
        allowed_modes = {
            "visual": {"visual"},
            "caption": {"keyword", "semantic"},
            "ocr": {"keyword", "semantic"},
            "asr": {"keyword", "semantic"},
            "od": {"object"},
            "audio_event": {"keyword", "semantic"},
        }
        if route.purpose == "retrieval" and route.match_mode not in allowed_modes[route.modality]:
            raise ValueError(
                f"Route {route.criterion_id}: match_mode không phù hợp modality {route.modality}"
            )
    for relation in plan.temporal_relations:
        if not relation.criterion_ids or not set(relation.criterion_ids) <= set(ids):
            raise ValueError("Temporal relation tham chiếu criterion không hợp lệ")
    if not set(ids) <= {r.criterion_id for r in plan.routes}:
        raise ValueError("Mọi criterion phải có ít nhất một route retrieval/answer/verify")
    return plan


def route_policy(plan):
    # Heuristic routing priorities, NOT model confidence or calibrated retrieval quality.
    weights = {"direct": 1.0, "context": 0.5, "hypothesis": 0.2}
    availability = {
        "visual": "existing_retriever",
        "caption": "not_available_in_this_ui",
        "asr": "not_available_in_this_ui",
        "od": "existing_label_min_count_retriever",
        "ocr": "existing_keyword_retriever",
        "audio_event": "not_implemented",
    }
    priorities = dict.fromkeys(availability, 0.0)
    priorities["visual"] = 0.5  # retain an independent visual path
    routes = []
    for r in plan.routes:
        score = weights[r.basis] if r.purpose == "retrieval" else 0.0
        priorities[r.modality] = max(priorities[r.modality], score)
        status = availability[r.modality]
        if r.purpose != "retrieval":
            status = "requires_evidence_verification"
        elif r.match_mode == "semantic" and r.modality in {"asr", "caption", "ocr"}:
            status += ";semantic_search_not_implemented"
        routes.append({**r.model_dump(), "priority_weight": score, "capability_status": status})
    return {
        "policy_version": POLICY_VERSION,
        "filter_mode": "soft",
        "branch_weights": priorities,
        "routes": routes,
        "note": "Planning only; not an executable retrieval pipeline or a probability score.",
    }


def make_system_instruction():
    return (
        SYSTEM_PROMPT
        + "\nReturn a JSON object matching this schema:\n"
        + json.dumps(QueryPlan.model_json_schema(), ensure_ascii=False)
    )


def review_plan_warnings(plan):
    """Structural review hints only; no semantic correction or guarantee of correctness."""
    warnings = []
    for criterion in plan.criteria:
        routes = [r for r in plan.routes if r.criterion_id == criterion.id]
        if criterion.kind == "action" and not any(
            r.modality == "visual" and r.purpose == "retrieval" for r in routes
        ):
            warnings.append(
                {
                    "criterion_id": criterion.id,
                    "code": "action_without_visual_route",
                    "message": "Kiểm tra hành động nhìn thấy: thiếu route visual retrieval riêng; caption chỉ hỗ trợ.",
                }
            )
        if criterion.number_kind == "attributed_object_count" and not any(
            r.modality == "visual" and r.purpose == "verify" for r in routes
        ):
            warnings.append(
                {
                    "criterion_id": criterion.id,
                    "code": "count_without_visual_verify",
                    "message": "Thiếu bước kiểm tra ảnh/video để gắn thuộc tính với đúng người/vật rồi đếm; OD/caption chưa đủ.",
                }
            )
    return warnings


def parse_plan_json(text):
    """Accept only a complete object followed by <=8 redundant closing delimiters.

    Preserve the original response and log every removed character. Do not select
    one plan from multiple objects or discard prose, commas, fences or other data.
    """

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("JSON có key trùng: " + key)
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("JSON có hằng không chuẩn: " + value)

    decoder = json.JSONDecoder(object_pairs_hook=unique_object, parse_constant=invalid_constant)
    try:
        return decoder.decode(text), []
    except json.JSONDecodeError as exc:
        if exc.msg != "Extra data":
            raise
        original_error = exc
    start = len(text) - len(text.lstrip())
    data, end = decoder.raw_decode(text, start)
    trailing = text[end:]
    closers = "".join(trailing.split())
    if (
        not isinstance(data, dict)
        or not 1 <= len(closers) <= 8
        or any(char not in "]}" for char in closers)
    ):
        raise original_error
    return data, [
        {"kind": "redundant_trailing_closers_v1", "offset": end, "removed_text": trailing}
    ]
