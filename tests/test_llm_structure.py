"""Gemini query structuring: request shape, validation, cache, and the pipeline fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multimedia_video_rag.retrieval.llm_structure import (
    MAX_WORDS,
    PROMPT_VERSION,
    GeminiStructurer,
    cache_key,
    validate,
)


class FakeGemini:
    def __init__(self, output: dict) -> None:
        self.output = output
        self.calls: list[tuple[str, dict, dict]] = []

    def __call__(self, url: str, body: dict, headers: dict) -> dict:
        self.calls.append((url, body, headers))
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps(self.output)}]}}],
            "modelVersion": "gemini-test-001",
        }


OUTPUT = {"whole": "A man cuts grapes", "parts": ["A man cuts grapes", "A dog sleeps on a mat"]}


def test_structure_calls_gemini_once_and_caches(tmp_path: Path):
    fake = FakeGemini(OUTPUT)
    path = tmp_path / "cache.json"
    structurer = GeminiStructurer(path, model="gemini-test", api_key="k", post=fake)
    first = structurer.structure("A man cuts grapes.  Then a dog sleeps.")
    assert first.parts == ("A man cuts grapes", "A dog sleeps on a mat")
    url, body, headers = fake.calls[0]
    assert "gemini-test:generateContent" in url and headers["x-goog-api-key"] == "k"
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "A man cuts grapes. Then a dog sleeps." in body["contents"][0]["parts"][0]["text"]
    again = GeminiStructurer(path, model="gemini-test", api_key="", post=fake)
    assert again.structure("A man cuts grapes. Then a dog sleeps.") == first
    assert len(fake.calls) == 1  # served from the cache, no key needed
    stored = json.loads(path.read_text(encoding="utf-8"))
    entry = stored["entries"][cache_key("gemini-test", "A man cuts grapes. Then a dog sleeps.")]
    assert entry["model_version"] == "gemini-test-001" and entry["prompt_version"] == PROMPT_VERSION
    assert stored["prompt_version"] == PROMPT_VERSION and "k" not in json.dumps(entry)


def test_other_model_is_another_cache_entry(tmp_path: Path):
    fake = FakeGemini(OUTPUT)
    path = tmp_path / "cache.json"
    GeminiStructurer(path, model="a", api_key="k", post=fake).structure("text")
    assert GeminiStructurer(path, model="b", api_key="", post=fake).cached("text") is None


def test_no_key_and_no_cache_is_an_error(tmp_path: Path):
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiStructurer(tmp_path / "c.json", api_key="", post=FakeGemini(OUTPUT)).structure("x")


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "JSON object"),
        ({"whole": "", "parts": ["a"]}, "non-empty"),
        ({"whole": "a", "parts": []}, "non-empty"),
        ({"whole": "w " * (MAX_WORDS + 20), "parts": ["a"]}, "words"),
    ],
)
def test_validate_rejects_bad_output(payload, message):
    with pytest.raises(ValueError, match=message):
        validate(payload)


def test_invalid_reply_is_not_cached(tmp_path: Path):
    path = tmp_path / "cache.json"
    structurer = GeminiStructurer(path, api_key="k", post=FakeGemini({"whole": "", "parts": []}))
    with pytest.raises(ValueError):
        structurer.structure("text")
    assert not path.exists()
