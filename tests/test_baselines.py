"""Baselines from prior work, query vector cache and label conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from multimedia_video_rag.retrieval.baselines import (
    collapse,
    neighbor_sum,
    paper_ensemble,
    superglobal_code,
    superglobal_paper,
    top_rows,
    video_spans,
)
from multimedia_video_rag.retrieval.evaluation import queries_from_labels
from multimedia_video_rag.retrieval.query_vectors import (
    QueryVectorStore,
    encode_queries,
    load_query_vectors,
    save_query_vectors,
)
from multimedia_video_rag.retrieval.remote_encoder import SERVER_VERSION, RemoteEncoderError

VIDEO_CODES = np.array([0, 0, 0, 1, 1])


def test_top_rows_orders_best_first_and_breaks_ties_by_row():
    scores = np.array([0.1, 0.5, 0.5, 0.9, 0.2])
    assert top_rows(scores, 3).tolist() == [3, 1, 2]
    assert top_rows(scores, 10).tolist() == [3, 1, 2, 4, 0]


def test_neighbor_sum_stays_inside_each_video():
    starts, ends = video_spans(VIDEO_CODES)
    assert starts.tolist() == [0, 0, 0, 3, 3]
    assert ends.tolist() == [3, 3, 3, 5, 5]
    scores = np.array([1.0, 2.0, 3.0, 10.0, 20.0])
    assert neighbor_sum(scores, VIDEO_CODES, radius=1).tolist() == [3, 6, 5, 30, 30]
    assert neighbor_sum(scores, VIDEO_CODES, radius=0).tolist() == scores.tolist()


def test_paper_ensemble_max_normalizes_top_m_and_gives_zero_outside():
    scores = {
        "siglip": np.array([0.2, 0.1, 0.05, 0.0]),
        "beit3": np.array([0.0, 0.4, 0.8, 0.1]),
    }
    rows, values = paper_ensemble(scores, {"siglip": 0.5, "beit3": 0.5}, m=2)
    fused = dict(zip(rows.tolist(), values.tolist(), strict=True))
    # siglip top-2: rows 0 (1.0), 1 (0.5); beit3 top-2: rows 2 (1.0), 1 (0.5)
    assert fused == pytest.approx({0: 0.5, 1: 0.5, 2: 0.5})
    assert rows.tolist() == [0, 1, 2]  # equal scores keep row order
    rows, _ = paper_ensemble(scores, {"siglip": 1.0, "beit3": 0.0}, m=2)
    assert rows.tolist() == [0, 1]


def unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def official_superglobal(query, matrix, ranks, m, k, beta):
    """Line-by-line numpy transcription of the official MDescAug + RerankwMDA (one query)."""
    k1 = k + 1  # "including oneself"
    top = ranks[:m]
    x = matrix[top].astype(np.float64)  # X[ranks_trans_1000]
    res_ie = x @ x.T
    res_ie_ranks = np.argsort(-res_ie, axis=-1, kind="stable")[:, :k1]
    values = -np.sort(-res_ie, axis=-1)[:, :k1]
    values[:, 1:] *= beta
    values[:, 0:1] = 1.0
    x_dba = np.stack([x[i] for i in res_ie_ranks])  # m x k1 x d
    x_dba = (x_dba * values[:, :, None]).sum(1) / values.sum(1)[:, None]
    res_top_dba = x_dba @ query
    pre = np.argsort(-res_top_dba, kind="stable")
    reranked = top[pre]
    sorted_values = -np.sort(-res_top_dba)
    x1 = x_dba[pre[:k1]].max(axis=0)
    x2 = x_dba[pre]
    res_rerank = (sorted_values + x2 @ x1) / 2.0
    return reranked[np.argsort(-res_rerank, kind="stable")]


def test_superglobal_code_matches_the_official_code():
    rng = np.random.default_rng(3)
    matrix = unit(rng.normal(size=(60, 12)))
    query = unit(rng.normal(size=(1, 12)))[0]
    scores = matrix @ query
    rows, final = superglobal_code(query, scores, matrix, m=25, k=4, beta=0.15)
    expected = official_superglobal(query, matrix, top_rows(scores, 60), m=25, k=4, beta=0.15)
    assert rows.tolist() == expected.tolist()
    assert np.all(np.diff(final) <= 1e-9)


@pytest.mark.parametrize("rerank", [superglobal_paper, superglobal_code])
def test_superglobal_reranks_only_the_pool(rerank):
    rng = np.random.default_rng(0)
    matrix = unit(rng.normal(size=(50, 16))).astype(np.float16)
    query = matrix[7].astype(np.float32)
    scores = matrix.astype(np.float32) @ query
    rows, final = rerank(query, scores, matrix, m=20, k=5, beta=0.15)
    assert sorted(rows.tolist()) == sorted(top_rows(scores, 20).tolist())
    assert rows[0] == 7
    assert np.all(np.diff(final) <= 1e-6)


def test_superglobal_paper_lets_the_query_refine_frames():
    # Frame 0 is far from the query; with beta = 0 nothing moves, with beta > 0 the query (a
    # neighbour candidate in the paper's version) pulls the refined frame towards itself.
    matrix = unit(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.9, 0.1]]))
    query = unit(np.array([[0.6, 0.8, 0.0]]))[0]
    scores = matrix @ query
    rows0, final0 = superglobal_paper(query, scores, matrix, m=3, k=1, beta=0.0)
    rows1, final1 = superglobal_paper(query, scores, matrix, m=3, k=1, beta=1.0)
    still = dict(zip(rows0.tolist(), final0.tolist(), strict=True))
    moved = dict(zip(rows1.tolist(), final1.tolist(), strict=True))
    assert set(still) == set(moved) == {0, 1, 2}
    # frame 0's nearest candidate is the query itself (cos 0.6 > 0), so its score rises
    assert moved[0] > still[0]


def test_collapse_keeps_best_keyframe_per_shot():
    shots = np.array([0, 0, 1, 0, 0])
    rows = np.array([1, 0, 2, 4, 3])
    assert collapse(rows, VIDEO_CODES, shots, limit=10, by_shot=True) == [1, 2, 4]
    assert collapse(rows, VIDEO_CODES, shots, limit=2, by_shot=False) == [1, 0]


# ---- query vector cache ----------------------------------------------------------------

MANIFEST = {
    "faiss": {
        "siglip": {"model_revisions": ["s1"], "dimension": 3},
        "beit3": {"model_revisions": ["b1"], "dimension": 2},
    }
}


def health(siglip_revision: str = "s1") -> dict:
    return {
        "server_version": SERVER_VERSION,
        "models": {
            "siglip": {"model_revision": siglip_revision, "dimension": 3},
            "beit3": {"model_revision": "b1", "dimension": 2},
        },
    }


class FakeEncoder:
    def __init__(self) -> None:
        self.encoded: list[str] = []

    def health(self) -> dict:
        return health()

    def vectors(self, texts):
        return {t: self.encode(t) for t in texts}

    def encode(self, text: str) -> dict[str, np.ndarray]:
        self.encoded.append(text)
        seed = len(self.encoded)
        return {
            "siglip": unit(np.full((1, 3), seed, dtype=np.float32))[0],
            "beit3": unit(np.array([[seed, 1.0]], dtype=np.float32))[0],
        }


def test_encode_queries_encodes_only_missing_texts(tmp_path: Path):
    path = tmp_path / "vectors.npz"
    encoder = FakeEncoder()
    first = encode_queries(["a  red car", "a dog"], path, MANIFEST, encoder)
    assert encoder.encoded == ["a red car", "a dog"]
    again = encode_queries(["a dog", "a red car", "a cat"], path, MANIFEST, encoder)
    assert encoder.encoded == ["a red car", "a dog", "a cat"]
    np.testing.assert_allclose(again["a dog"]["beit3"], first["a dog"]["beit3"])
    stored, _ = load_query_vectors(path, MANIFEST)
    assert set(stored) == {"a red car", "a dog", "a cat"}


def test_encode_queries_needs_a_server_for_new_texts(tmp_path: Path):
    with pytest.raises(ValueError, match="encoder-url"):
        encode_queries(["a dog"], tmp_path / "vectors.npz", MANIFEST)


def test_vector_store_reads_file_first_and_fills_from_the_source(tmp_path: Path):
    path = tmp_path / "vectors.npz"
    encoder = FakeEncoder()
    store = QueryVectorStore(path, MANIFEST, encoder)
    assert store.health()["server_version"] == SERVER_VERSION
    store.vectors(["a dog"])
    reopened = QueryVectorStore(path, MANIFEST)  # no server: file only
    assert reopened.vectors(["a  dog"]).keys() == {"a dog"}
    assert reopened.health()["server_version"] == SERVER_VERSION
    with pytest.raises(ValueError, match="encoder-url"):
        reopened.vectors(["a cat"])
    assert encoder.encoded == ["a dog"]


def test_vector_store_without_file_or_server_has_no_health(tmp_path: Path):
    with pytest.raises(ValueError, match="no encoder server"):
        QueryVectorStore(tmp_path / "missing.npz", MANIFEST).health()


def test_load_query_vectors_refuses_other_model_revisions(tmp_path: Path):
    path = tmp_path / "vectors.npz"
    vectors = {"a dog": FakeEncoder().encode("a dog")}
    save_query_vectors(path, vectors, health(siglip_revision="other"))
    with pytest.raises(RemoteEncoderError, match="revision"):
        load_query_vectors(path, MANIFEST)


# ---- labels -> evaluation queries ------------------------------------------------------

SHEET = [
    {"query_id": "k1", "split": "dev", "task": "kis", "query_en": "A red car", "tags": "color"},
    {"query_id": "k2", "split": "test", "task": "kis", "query_en": "A dog", "tags": ""},
    {"query_id": "k3", "split": "test", "task": "kis", "query_en": "A cat", "tags": ""},
    {"query_id": "k4", "split": "test", "task": "kis", "query_en": "A bird", "tags": ""},
    {
        "query_id": "t1",
        "split": "dev",
        "task": "trake",
        "query_en": "Race",
        "events_en": "start || finish",
        "tags": "",
    },
]


def mark(query_id: str, video: str, t: float, event: str = "", query_en: str = "") -> dict:
    return {
        "query_id": query_id,
        "event": event,
        "status": "answer",
        "query_en": query_en,
        "video_id": video,
        "timestamp_sec": str(t),
    }


def test_queries_from_labels():
    labels = [
        mark("k1", "L21_V001", 12.0),
        mark("", "L21_V001", 15.5, query_en=" A  red car"),  # matched by text
        mark("k2", "L21_V001", 3.0),
        mark("k2", "L22_V004", 4.0),  # conflict
        {**mark("k3", "", 0), "status": "not_found", "timestamp_sec": ""},
        mark("t1", "L23_V010", 5.0, "E1"),
        mark("t1", "L23_V010", 21.0, "E2"),
        mark("t1", "L23_V010", 24.0, "E2"),
    ]
    rows, report = queries_from_labels(SHEET, labels)
    by_id = {r["query_id"]: r for r in rows}
    assert by_id["k1"]["events"] == "12.00-15.50"
    assert by_id["t1"]["events"] == "5.00-5.00;21.00-24.00"
    assert report.labeled == ["k1", "t1"]
    assert report.not_found == ["k3"]
    assert report.unlabeled == ["k4"]
    assert "several videos" in report.problems["k2"]


def test_trake_needs_every_event():
    rows, report = queries_from_labels(SHEET, [mark("t1", "L23_V010", 5.0, "E1")])
    assert rows == []
    assert report.problems["t1"] == "no mark for E2"
