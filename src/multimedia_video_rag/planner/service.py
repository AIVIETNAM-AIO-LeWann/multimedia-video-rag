"""One bounded Gemini call per plan, with validated output and local diagnostics."""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import httpx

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


class PlannerError(Exception):
    """Safe user-facing error; never includes provider exception text or credentials."""


class PlannerBusy(PlannerError):
    pass


def validate_input(body):
    if not isinstance(body, dict):
        raise ValueError("Yêu cầu phải là JSON object")
    query = body.get("query")
    task = body.get("task", "kis")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Nhập câu truy vấn trước khi phân tích")
    if len(query.encode("utf-8")) > 16384:
        raise ValueError("Query vượt giới hạn 16 KiB")
    if task not in ("kis", "qa", "trake"):
        raise ValueError("Tác vụ phải là kis, qa hoặc trake")
    return query, task


class Planner:
    def __init__(self, key: str, model: str, log_dir: Path, *, client=None):
        # No SDK import, network request or HTTP client initialization during startup.
        self.client = client
        self._key = key
        self.model = model
        self.log_dir = log_dir
        self.lock = threading.Lock()

    def analyze(self, body):
        query, task = validate_input(body)
        if not self.lock.acquire(blocking=False):
            raise PlannerBusy("Đang phân tích một query khác. Vui lòng thử lại sau.")
        try:
            return self._analyze(query, task)
        finally:
            self.lock.release()

    def _analyze(self, query, task):
        started = time.perf_counter()
        request_id = uuid.uuid4().hex
        record = {
            "request_id": request_id,
            "query": query,
            "task": task,
            "model_requested": self.model,
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
        }
        # Ensure logs can be written before spending an API request.
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{request_id}.json"
        path.write_text(
            json.dumps({**record, "status": "pending"}, ensure_ascii=False), encoding="utf-8"
        )
        error = None
        try:
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": json.dumps(
                                    {"query_vi": query, "task": task, "od_vocabulary": OD_VOCAB},
                                    ensure_ascii=False,
                                )
                            }
                        ],
                    }
                ],
                "systemInstruction": {"parts": [{"text": make_system_instruction()}]},
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "temperature": 1.0,
                    "maxOutputTokens": 16384,
                },
            }
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                + quote(self.model.removeprefix("models/"), safe="")
                + ":generateContent"
            )
            # HTTPX performs no automatic retries. Never send the key in a URL.
            if self.client is not None:
                response = self.client.post(
                    url, json=payload, headers={"x-goog-api-key": self._key}, timeout=60
                )
            else:
                with httpx.Client(timeout=60, follow_redirects=False) as client:
                    response = client.post(url, json=payload, headers={"x-goog-api-key": self._key})
            record["http_status"] = response.status_code
            response.raise_for_status()
            result = response.json()
            candidates = result.get("candidates") or []
            candidate = candidates[0] if candidates else {}
            finish = candidate.get("finishReason", "NO_CANDIDATE")
            parts = (candidate.get("content") or {}).get("parts") or []
            raw = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            record.update(
                raw_model_output=raw,
                finish_reason=finish,
                model_returned=result.get("modelVersion"),
                usage=result.get("usageMetadata") or {},
            )
            if finish.split(".")[-1] != "STOP" or not raw:
                raise ValueError("Phản hồi chưa hoàn tất hoặc bị chặn")
            data, repairs = parse_plan_json(raw)
            data, normalizations = normalize_plan(data)
            plan = QueryPlan.model_validate(data)
            validate_plan(plan, query, KNOWN_OD_LABELS)
            record.update(
                status="valid",
                plan=plan.model_dump(),
                routing=route_policy(plan),
                warnings=review_plan_warnings(plan),
                format_repairs=repairs,
                normalizations=normalizations,
                summary=[
                    {"text": c.description_vi, "quote": c.source_quote, "scope": c.scope}
                    for c in plan.criteria
                ],
            )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            messages = {
                400: "Gemini báo HTTP 400: yêu cầu không hợp lệ; cần kiểm tra cấu hình request.",
                401: "Gemini báo HTTP 401: không xác thực được API key.",
                403: "Gemini báo HTTP 403: không có quyền truy cập; kiểm tra key/project/model.",
                404: "Gemini báo HTTP 404: không tìm thấy tài nguyên; kiểm tra model ID.",
                429: "Gemini báo HTTP 429: vượt hạn mức/tốc độ gọi; kiểm tra quota của project.",
                503: (
                    "Gemini báo HTTP 503: dịch vụ tạm thời không sẵn sàng. "
                    "Chờ một lúc rồi bấm Phân tích query để thử lại."
                ),
            }
            record.update(
                status="provider_error",
                error=messages.get(status, f"Gemini trả lỗi HTTP {status}; chưa tạo được plan."),
            )
            error = record["error"]
        except httpx.TimeoutException:
            record.update(
                status="provider_error",
                error="Hết thời gian chờ Gemini; chưa tạo được plan. Có thể thử lại sau.",
            )
            error = record["error"]
        except httpx.RequestError:
            record.update(
                status="provider_error",
                error="Không kết nối được Gemini; kiểm tra mạng, DNS hoặc proxy của backend.",
            )
            error = record["error"]
        except ValueError:
            record.update(
                status="invalid",
                error="Model trả về kế hoạch chưa hợp lệ. Xem log backend để rà soát.",
            )
            error = record["error"]
        except Exception:
            record.update(
                status="provider_error",
                error="Không gọi được LLM. Kiểm tra model, API key, quota hoặc kết nối ở backend.",
            )
            error = record["error"]
        record["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        if error:
            raise PlannerError(f"{error} Mã: {request_id}")
        return {k: v for k, v in record.items() if k != "raw_model_output"}
