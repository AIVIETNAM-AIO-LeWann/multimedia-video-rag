"""Query structuring with an LLM (Gemini), block [0] of architecture v2 (experimental).

An English description (KIS, or the scene part of a QA query) becomes

    {"whole": "<the query as one caption>", "parts": ["<scene 1>", "<scene 2>", ...]}

- ``whole``: at most ``MAX_WORDS`` words (about 60 tokens; both text encoders keep 64), keeping the
  most distinctive visual details;
- ``parts``: the scenes in time order, each a self-contained sentence (pronouns such as "the same
  step" replaced by what they refer to), each at most ``MAX_WORDS`` words; one part when the query
  describes a single scene.

The rules are those of the v3 translation: nothing is added or guessed, ambiguity stays ambiguous,
details that cannot be seen are kept only in ``whole`` if they fit. The LLM sees only the text,
never videos or labels.

Results are cached in a JSON file keyed by model, prompt version and normalised text, so an
evaluation reads the same structure every time even if the API model changes later
(``scripts/structure_queries.py``). Gemini is called over its REST API with the standard library;
the key comes from ``GEMINI_API_KEY`` and is never written anywhere.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from multimedia_video_rag.retrieval.query_vectors import normalize_text

PROMPT_VERSION = "structure-v1"
MAX_WORDS = 45
DEFAULT_MODEL = "gemini-3.5-flash"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

PROMPT = """You prepare English video search queries for two image-text retrieval models whose
text input is limited to about 60 words. Each query describes a moment of a news or lifestyle
video; it may describe one scene or several consecutive scenes.

Return JSON with two fields:
- "whole": the whole query rewritten as one caption of at most {max_words} words. Keep the most
  distinctive visual details (objects, people, clothing, colours, counts, positions, actions).
- "parts": the scenes in the order they happen, one string per scene, each at most {max_words}
  words. Each part must be understandable on its own: replace pronouns and phrases such as "the
  same step" or "this person" with what they refer to. If the query describes a single scene,
  return exactly one part.

Strict rules:
- Do not add any detail that is not in the query. Do not guess what an object or person is.
- Keep vague wording vague (for example "a red object" stays "a red object").
- Keep every visual detail of a scene in that scene's part; drop only words that carry no visual
  content, such as "the clip starts with" or "then".
- Write plain descriptive English, present tense.

Query:
{query}"""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "whole": {"type": "STRING"},
        "parts": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["whole", "parts"],
}

Post = Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]]


@dataclass(frozen=True)
class Structure:
    whole: str
    parts: tuple[str, ...]


def cache_key(model: str, text: str) -> str:
    raw = json.dumps([model, PROMPT_VERSION, normalize_text(text)], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def validate(payload: Any) -> Structure:
    """Check the LLM's JSON; raises ValueError with the reason when it is unusable."""
    if not isinstance(payload, dict):
        raise ValueError("LLM output is not a JSON object")
    whole = normalize_text(str(payload.get("whole", "")))
    parts = tuple(normalize_text(str(p)) for p in payload.get("parts") or [] if str(p).strip())
    if not whole or not parts:
        raise ValueError("LLM output needs a non-empty 'whole' and at least one part")
    too_long = [t for t in (whole, *parts) if len(t.split()) > MAX_WORDS + 10]
    if too_long:
        raise ValueError(f"LLM output has {len(too_long)} text(s) far over {MAX_WORDS} words")
    return Structure(whole, parts)


def _post(url: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Gemini HTTP {error.code}: {detail}") from error


class GeminiStructurer:
    """Structure queries with Gemini, reading and filling a JSON cache file."""

    def __init__(
        self,
        cache_path: Path,
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        api_key: str | None = None,
        post: Post = _post,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.model = model
        self.temperature = temperature
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.post = post
        self.cache: dict[str, Any] = {"entries": {}}
        if self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def cached(self, text: str) -> Structure | None:
        entry = self.cache["entries"].get(cache_key(self.model, text))
        return validate(entry["output"]) if entry else None

    def structure(self, text: str) -> Structure:
        found = self.cached(text)
        if found is not None:
            return found
        if not self.api_key:
            raise ValueError("Not in the cache and no GEMINI_API_KEY to ask Gemini")
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": PROMPT.format(max_words=MAX_WORDS, query=normalize_text(text))}
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": SCHEMA,
                "temperature": self.temperature,
            },
        }
        reply = self.post(
            API.format(model=self.model),
            body,
            {"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        try:
            output = json.loads(reply["candidates"][0]["content"]["parts"][0]["text"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Unexpected Gemini reply: {str(reply)[:200]}") from error
        result = validate(output)
        self.cache["entries"][cache_key(self.model, text)] = {
            "text": normalize_text(text),
            "output": {"whole": result.whole, "parts": list(result.parts)},
            "model": self.model,
            "model_version": reply.get("modelVersion", ""),
            "prompt_version": PROMPT_VERSION,
            "temperature": self.temperature,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self.save()
        return result

    def save(self) -> None:
        self.cache["prompt"] = PROMPT
        self.cache["prompt_version"] = PROMPT_VERSION
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.cache_path.with_name(self.cache_path.name + ".partial")
        partial.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8")
        partial.replace(self.cache_path)
