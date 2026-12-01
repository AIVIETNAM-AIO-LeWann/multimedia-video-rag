"""Project validated routing plans into the basic Kairos search controls.

Each step belongs to one explicit scope. OCR alternatives and OD label OR sets
remain choices; they are never silently converted to an AND across scenes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

COUNTS = {
    "một": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "năm": 5,
    "sáu": 6,
    "bảy": 7,
    "tám": 8,
    "chín": 9,
    "mười": 10,
}


def minimum_count(criterion) -> tuple[int | None, str]:
    if criterion.number_kind == "none":
        return 1, ""
    if criterion.number_kind != "object_count":
        return (
            None,
            "Số lượng gắn thuộc tính/sự kiện cần kiểm tra ảnh; chưa tự chuyển thành bộ lọc OD.",
        )
    expression = criterion.number_expression.strip().casefold()
    match = re.fullmatch(r"(?:(?:>=|≥|ít nhất|tối thiểu|at least)\s*)?(\d+)", expression)
    number = int(match[1]) if match else COUNTS.get(expression)
    if number is None or not 1 <= number <= 150:
        return (
            None,
            "Số lượng chưa chuyển được thành điều kiện tối thiểu; cần chỉnh thủ công.",
        )
    return (
        number,
        "OD chỉ kiểm tra số lượng tối thiểu; chưa xác minh số lượng chính xác hay thuộc tính.",
    )


def project_plan(plan, *, modules: set[str], labels: set[str] | None = None) -> dict:
    groups = {}
    for criterion in plan.criteria:
        groups.setdefault(criterion.scope, []).append(criterion)
    steps = []
    for scope, criteria in groups.items():
        ids = {c.id for c in criteria}
        routes = [(i, r) for i, r in enumerate(plan.routes) if r.criterion_id in ids]
        by_id = {c.id: c for c in criteria}
        visuals = list(
            dict.fromkeys(
                r.query_text
                for _, r in routes
                if r.modality == "visual" and r.purpose == "retrieval"
            )
        )
        # Use the planner's faithful whole-scene query if there is only one scene.
        visual = (
            plan.visual_queries_en[0]
            if len(groups) == len(plan.visual_queries_en) == 1
            else " ".join(visuals)
        )
        warnings, ocr, od, deferred, seen = [], [], [], [], set()
        if not visual:
            warnings.append(
                "Cảnh này chưa có câu visual riêng; cần điền mô tả trước khi tìm hybrid."
            )
        for i, route in routes:
            base = {"route_index": i, **route.model_dump()}
            if route.purpose != "retrieval":
                deferred.append({**base, "status": "requires_verification"})
            elif route.modality == "visual":
                continue
            elif route.modality == "ocr" and route.match_mode == "keyword":
                ocr.append({**base, "available": "ocr" in modules})
            elif route.modality == "od":
                count, warning = minimum_count(by_id[route.criterion_id])
                available = [
                    label for label in route.od_labels if labels is None or label in labels
                ]
                enabled = count is not None and bool(available) and "od" in modules
                od.append(
                    {
                        **base,
                        "labels": available,
                        "minimum_count": count,
                        "available": enabled,
                        "default_selected": enabled and route.criterion_id not in seen,
                    }
                )
                seen.add(route.criterion_id)
                if warning:
                    warnings.append(warning)
                if not enabled:
                    deferred.append({**base, "status": "od_needs_manual_review_or_data"})
            else:
                deferred.append({**base, "status": "not_supported_in_this_search"})
        if len(ocr) > 1:
            warnings.append(
                "Có nhiều câu OCR: chọn một câu để tìm; chưa gộp các câu thành điều kiện AND."
            )
        if any(r.basis != "direct" for _, r in routes):
            warnings.append(
                "Route context/hypothesis là gợi ý; chưa phải bằng chứng xuất hiện trong video."
            )
        steps.append(
            dict(
                scope=scope,
                criterion_ids=[c.id for c in criteria],
                summary=[c.description_vi for c in criteria],
                visual_query=visual,
                ocr_options=ocr,
                od_groups=od,
                deferred_routes=deferred,
                warnings=list(dict.fromkeys(warnings)),
            )
        )
    if len(steps) > 12:
        raise ValueError("Plan có quá nhiều cảnh; chia thành các query nhỏ hơn")
    return {
        "steps": steps,
        "temporal_relations": [r.model_dump() for r in plan.temporal_relations],
        "ambiguities": plan.ambiguities_vi,
        "note": "Áp dụng một cảnh mỗi lượt; verify/answer và thứ tự thời gian cần kiểm tra riêng.",
    }


class PlanController:
    """Reuse the existing manual/API planner; never call a provider during startup."""

    def __init__(self, log_dir: Path, model: str = "gemini-3.5-flash", api_key: str = ""):
        self.log_dir, self.model = Path(log_dir), model
        self.service = None
        try:
            from multimedia_video_rag.planner import manual
            from multimedia_video_rag.planner.service import Planner
        except ImportError:
            self.available = False
        else:
            self.available = True
            self.manual = manual
            if api_key:
                self.service = Planner(api_key, model, self.log_dir)

    def info(self):
        return {
            "manual": self.available,
            "api": self.service is not None,
            "model": self.model if self.service else None,
            "message": "" if self.available else "Cài thêm dependencies: uv sync --extra planner",
        }

    def require_available(self):
        if not self.available:
            raise ValueError(self.info()["message"])

    def prompt(self, body):
        self.require_available()
        return self.manual.prepare_prompt(body)

    def import_plan(self, body):
        self.require_available()
        return self.manual.import_plan(body, self.log_dir)

    def analyze(self, body):
        self.require_available()
        if not self.service:
            raise ValueError(
                "Chưa cấu hình GEMINI_API_KEY ở backend; dùng Gemini web hoặc thêm key vào .env"
            )
        return self.service.analyze(body)

    def load(self, body):
        self.require_available()
        from multimedia_video_rag.planner.contract import KNOWN_OD_LABELS, QueryPlan, validate_plan

        identifier = body.get("plan_id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-f]{32}", identifier):
            raise ValueError("Plan ID không hợp lệ")
        path = self.log_dir / f"{identifier}.json"
        if not path.is_file():
            raise ValueError("Plan đã lưu không tồn tại")
        record = json.loads(path.read_text())
        if record.get("status") != "valid":
            raise ValueError("Plan chưa hợp lệ")
        if body.get("query") != record.get("query") or body.get("task", "kis") != record.get(
            "task"
        ):
            raise ValueError("Query hoặc tác vụ đã thay đổi; phân tích/kiểm tra plan lại")
        plan = QueryPlan.model_validate(record["plan"])
        validate_plan(plan, record["query"], KNOWN_OD_LABELS)
        return record, plan

    def describe(self, record, *, modules, labels):
        # A saved plan is validated again at the boundary, including when returned by API.
        from multimedia_video_rag.planner.contract import KNOWN_OD_LABELS, QueryPlan, validate_plan

        plan = QueryPlan.model_validate(record["plan"])
        validate_plan(plan, record["query"], KNOWN_OD_LABELS)
        return {**record, "integration": project_plan(plan, modules=modules, labels=labels)}

    def apply(self, body, *, modules, labels):
        record, plan = self.load(body)
        projection = project_plan(plan, modules=modules, labels=labels)
        step_index = body.get("step", 0)
        if type(step_index) is not int or not 0 <= step_index < len(projection["steps"]):
            raise ValueError("Chọn cảnh hợp lệ")
        step = projection["steps"][step_index]
        selected_ocr = body.get("ocr_route")
        text = ""
        if selected_ocr is not None and type(selected_ocr) is not int:
            raise ValueError("Route OCR phải là số nguyên")
        if selected_ocr is not None:
            option = next(
                (r for r in step["ocr_options"] if r["route_index"] == selected_ocr), None
            )
            if option is None or not option["available"]:
                raise ValueError("Route OCR không thuộc cảnh đã chọn hoặc dữ liệu chưa nạp")
            text = option["query_text"]
        selections = body.get("od_choices", [])
        if not isinstance(selections, list) or len(selections) > 12:
            raise ValueError("Danh sách OD không hợp lệ")
        objects, seen, seen_labels = [], set(), set()
        for selected in selections:
            if not isinstance(selected, dict):
                raise ValueError("Lựa chọn OD phải là object")
            group = next(
                (r for r in step["od_groups"] if r["route_index"] == selected.get("route_index")),
                None,
            )
            if type(selected.get("route_index")) is not int:
                raise ValueError("Route OD phải là số nguyên")
            label = selected.get("label")
            if not group or not group["available"] or label not in group["labels"]:
                raise ValueError(
                    "Nhãn OD không thuộc lựa chọn OR trong cảnh này hoặc dữ liệu chưa nạp"
                )
            if group["criterion_id"] in seen:
                raise ValueError("Chỉ chọn một route thay thế cho cùng một tiêu chí OD")
            seen.add(group["criterion_id"])
            if label in seen_labels:
                raise ValueError(
                    "Nhãn OD trùng giữa các tiêu chí; cần chỉnh thủ công để giữ ý nghĩa"
                )
            seen_labels.add(label)
            objects.append(f"{label}:{group['minimum_count']}")
        query = step["visual_query"]
        if len(query) > 2000 or len(text) > 500 or len(",".join(objects)) > 500:
            raise ValueError("Câu tìm vượt giới hạn UI; chia nhỏ hoặc chỉnh plan trước khi áp dụng")
        return {
            "query": query,
            "task": record["task"],
            "evidence": {
                "use_ocr": bool(text),
                "ocr_text": text,
                "use_od": bool(objects),
                "objects": ",".join(objects),
                "fold_accents": False,
                "confidence": 0.3,
                "mode": "hybrid",
                "required": False,
            },
            "planner_ref": {
                "plan_id": record["request_id"],
                "query": record["query"],
                "task": record["task"],
                "step": step_index,
            },
            "warnings": step["warnings"],
            "scope": step["scope"],
        }
