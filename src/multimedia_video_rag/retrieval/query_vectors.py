"""Query vectors: a common interface over the encoder server and a stored file.

``VectorSource`` is anything that turns texts into one vector per encoder, with the server's
``/health`` metadata: ``RemoteEncoder`` (the encoder notebook on Colab/Kaggle) and
``QueryVectorStore`` (a ``.npz`` file, filled from a server for texts it lacks).

The ``.npz`` file holds the query texts, one L2-normalized matrix per encoder and the server's
metadata. Loading checks that metadata against the index manifest, so vectors from another
model revision are refused.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from multimedia_video_rag.retrieval.remote_encoder import check_models
from multimedia_video_rag.retrieval.system import MODULES

QueryVectors = dict[str, dict[str, np.ndarray]]


class VectorSource(Protocol):
    def health(self) -> dict[str, Any]: ...

    def vectors(self, texts: Sequence[str]) -> QueryVectors: ...


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def save_query_vectors(path: Path, vectors: QueryVectors, meta: dict[str, Any]) -> None:
    texts = list(vectors)
    arrays = {
        module: np.stack([vectors[t][module] for t in texts]).astype(np.float32)
        for module in MODULES
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.npz")
    np.savez(partial, texts=np.array(texts, dtype=str), meta=json.dumps(meta), **arrays)
    partial.replace(path)


def load_query_vectors(path: Path, manifest: dict[str, Any]) -> tuple[QueryVectors, dict]:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        check_models(meta, manifest)
        texts = [str(t) for t in data["texts"]]
        matrices = {module: data[module] for module in MODULES}
    vectors = {t: {m: matrices[m][i] for m in MODULES} for i, t in enumerate(texts)}
    return vectors, meta


class QueryVectorStore:
    """Vectors read from ``path``; texts it lacks come from ``source`` and are saved there."""

    def __init__(
        self, path: Path, manifest: dict[str, Any], source: VectorSource | None = None
    ) -> None:
        self.path = Path(path)
        self.manifest = manifest
        self.source = source
        self._stored: QueryVectors | None = None
        self._meta: dict[str, Any] = {}
        # The UI server is threaded; the lock is held while a missing text waits for the server.
        self._lock = threading.RLock()

    def cached_count(self) -> int:
        with self._lock:
            return len(self._load())

    def _load(self) -> QueryVectors:
        if self._stored is None:
            self._stored = {}
            if self.path.is_file():
                self._stored, self._meta = load_query_vectors(self.path, self.manifest)
        return self._stored

    def health(self) -> dict[str, Any]:
        self._load()
        if self._meta:
            return self._meta
        if self.source is None:
            raise ValueError(f"{self.path} does not exist and there is no encoder server")
        return self.source.health()

    def vectors(self, texts: Sequence[str]) -> QueryVectors:
        with self._lock:
            stored = self._load()
            wanted = list(dict.fromkeys(normalize_text(t) for t in texts))
            missing = [t for t in wanted if t not in stored]
            if missing:
                if self.source is None:
                    raise ValueError(
                        f"{len(missing)} queries are not in the query cache {self.path}; "
                        "pass --encoder-url to encode them"
                    )
                self._meta = self.source.health()
                stored.update(self.source.vectors(missing))
                save_query_vectors(self.path, stored, self._meta)
            return {t: stored[t] for t in wanted}


def encode_queries(
    texts: Sequence[str],
    path: Path,
    manifest: dict[str, Any],
    encoder: VectorSource | None = None,
) -> QueryVectors:
    """Vectors for ``texts``, reading ``path`` and encoding only what it lacks."""
    return QueryVectorStore(path, manifest, encoder).vectors(texts)
