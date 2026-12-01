"""Prepare copy/paste prompts and validate externally generated plans; no API calls."""

import json
import re
import uuid
from datetime import UTC, datetime

from multimedia_video_rag.planner.contract import (
    KNOWN_OD_LABELS,
    OD_VOCAB,
    SCHEMA_VERSION,
    QueryPlan,
    make_system_instruction,
    normalize_plan,
    parse_plan_json,
    review_plan_warnings,
    route_policy,
    validate_plan,
)
from multimedia_video_rag.planner.service import validate_input


def prepare_prompt(body):
    query, task = validate_input(body)
    payload = {"query_vi": query, "task": task, "od_vocabulary": OD_VOCAB}
    return {
        "prompt": make_system_instruction()
        + "\nINPUT DATA:\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    }


def import_plan(body, log_dir):
    query, task = validate_input(body)
    raw = body.get("plan_json")
    if not isinstance(raw, str) or not raw.strip() or len(raw.encode()) > 48000:
        raise ValueError("Dán JSON plan, tối đa 48 KB")
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n([\s\S]*?)\n```", text)
    if fenced:
        text = fenced[1]
    try:
        data, repairs = parse_plan_json(text)
        data, normalizations = normalize_plan(data)
        plan = QueryPlan.model_validate(data)
        validate_plan(plan, query, KNOWN_OD_LABELS)
    except ValueError as exc:
        # Avoid returning the full model output embedded in Pydantic diagnostics.
        if hasattr(exc, "errors"):
            issues = exc.errors(include_input=False, include_url=False)
            detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in issues[:8])
        else:
            detail = str(exc)[:1200]
        raise ValueError("Plan chưa hợp lệ: " + detail) from None
    record = {
        "request_id": uuid.uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "source": "manual_paste",
        "model_requested": None,
        "model_returned": None,
        "query": query,
        "task": task,
        "schema_version": SCHEMA_VERSION,
        "status": "valid",
        "review_status": "pending",
        "elapsed_ms": 0,
        "plan": plan.model_dump(),
        "routing": route_policy(plan),
        "warnings": review_plan_warnings(plan),
        "format_repairs": repairs,
        "normalizations": normalizations,
        "markdown_fence_removed": bool(fenced),
        "summary": [
            {"text": c.description_vi, "quote": c.source_quote, "scope": c.scope}
            for c in plan.criteria
        ],
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / (record["request_id"] + ".json")
    path.write_text(
        json.dumps({**record, "raw_model_output": raw}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return record
