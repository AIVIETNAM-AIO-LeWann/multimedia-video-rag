"""Client for notebooks/retrieval/query-encoder-server.ipynb (query text -> vectors).

The server runs the SigLIP 2 / BEiT-3 text encoders on Colab or Kaggle; every response
carries the model revisions, which must match the index manifest.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np

from multimedia_video_rag.retrieval.system import MODULES as VISUAL_MODULES

SERVER_VERSION = 1
MAX_TEXTS = 64  # per request; the notebook server refuses more
MAX_CHARS = 2000  # per text; the notebook server refuses longer texts
MAX_IMAGE_BYTES = 8_000_000  # per image; the notebook server refuses larger files


class RemoteEncoderError(RuntimeError):
    pass


def check_models(meta: dict[str, Any], manifest: dict[str, Any]) -> None:
    """Refuse a server whose encoders differ from the ones used to embed the index images."""
    if meta.get("server_version") != SERVER_VERSION:
        raise RemoteEncoderError(f"Unsupported server_version {meta.get('server_version')}")
    for module in VISUAL_MODULES:
        entry = manifest["faiss"][module]
        served = meta["models"][module]
        if served["model_revision"] not in entry["model_revisions"]:
            raise RemoteEncoderError(
                f"{module}: server uses revision {served['model_revision']}, "
                f"index images use {entry['model_revisions']}"
            )
        if served["dimension"] != entry["dimension"]:
            raise RemoteEncoderError(f"{module}: dimension {served['dimension']}")


def parse_vectors(
    payload: dict[str, Any], manifest: dict[str, Any], count: int
) -> dict[str, np.ndarray]:
    check_models(payload, manifest)
    vectors = {}
    for module in VISUAL_MODULES:
        matrix = np.asarray(payload[module], dtype=np.float32)
        if matrix.shape != (count, manifest["faiss"][module]["dimension"]):
            raise RemoteEncoderError(f"{module}: unexpected shape {matrix.shape}")
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-3):
            raise RemoteEncoderError(f"{module}: vectors are not L2-normalized")
        vectors[module] = matrix
    return vectors


class RemoteEncoder:
    def __init__(
        self,
        url: str,
        key: str,
        manifest: dict[str, Any],
        *,
        timeout: float = 60.0,
        cache_size: int = 512,
    ) -> None:
        self.url = url.rstrip("/")
        self.key = key
        self.manifest = manifest
        self.timeout = timeout
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._cache_size = cache_size

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        request = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"X-API-Key": self.key, "Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            raise RemoteEncoderError(f"Encoder server HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise RemoteEncoderError(f"Encoder server unreachable: {error}") from error

    def health(self) -> dict[str, Any]:
        meta = self._request("/health")
        check_models(meta, self.manifest)
        return meta

    def encode_many(self, texts: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
        """Vectors of several texts (whitespace-normalized), keyed by text, then module.

        Texts not in the cache go to the server together, ``MAX_TEXTS`` per request.
        """
        wanted = list(dict.fromkeys(" ".join(t.split()) for t in texts))
        for text in wanted:
            if not text:
                raise ValueError("Empty query")
            if len(text) > MAX_CHARS:
                raise ValueError(f"Text of {len(text)} characters; the server takes {MAX_CHARS}")
        missing = [t for t in wanted if t not in self._cache]
        for start in range(0, len(missing), MAX_TEXTS):
            batch = missing[start : start + MAX_TEXTS]
            payload = self._request("/encode", {"texts": batch})
            matrices = parse_vectors(payload, self.manifest, len(batch))
            for i, text in enumerate(batch):
                self._cache[text] = {module: matrices[module][i] for module in matrices}
        result = {}
        for text in wanted:
            self._cache.move_to_end(text)
            result[text] = self._cache[text]
        while len(self._cache) > max(self._cache_size, len(wanted)):
            self._cache.popitem(last=False)
        return result

    # ``VectorSource`` (query_vectors.py)
    vectors = encode_many

    def encode_image(self, data: bytes) -> dict[str, np.ndarray]:
        """Vectors of one image file (JPEG/PNG/WebP bytes), keyed by module (1-D, L2-normalized).

        The server prepares the image like the ingest notebooks did for keyframes, so the vectors
        live in the same space as the index.
        """
        if not data:
            raise ValueError("Empty image")
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(f"Image of {len(data)} bytes; the server takes {MAX_IMAGE_BYTES}")
        body = {"images": [base64.b64encode(data).decode("ascii")]}
        try:
            payload = self._request("/encode_image", body)
        except RemoteEncoderError as error:
            if "HTTP 404" in str(error) or "HTTP 405" in str(error):
                raise RemoteEncoderError(
                    "This encoder server cannot encode images; rerun the current "
                    "notebooks/retrieval/query-encoder-server.ipynb"
                ) from error
            raise
        return {
            module: matrix[0] for module, matrix in parse_vectors(payload, self.manifest, 1).items()
        }

    def encode(self, text: str) -> dict[str, np.ndarray]:
        """Vectors of one query, keyed by module (1-D, L2-normalized)."""
        return self.encode_many([text])[" ".join(text.split())]
