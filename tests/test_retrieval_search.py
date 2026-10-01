"""Visual search and helpers on the synthetic index (see conftest)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("faiss")
pytest.importorskip("safetensors.numpy")

from conftest import VIDEOS

from multimedia_video_rag.retrieval.build import build_index
from multimedia_video_rag.retrieval.search import RetrievalIndex


@pytest.fixture
def index(cache: Path, tmp_path: Path) -> RetrievalIndex:
    build_index(cache, tmp_path / "index")
    return RetrievalIndex(tmp_path / "index")


def test_visual_search_finds_the_encoded_frame(index: RetrievalIndex, cache: Path):
    level, _ = VIDEOS["L22_V004"]
    query = np.load(cache / "beit3" / "data" / level / "L22_V004" / "expected.npy")[1]
    hits = index.visual("beit3", query.astype(np.float32), k=3)
    assert hits[0].frame_row == 4
    assert hits[0].score == pytest.approx(1.0, abs=1e-2)
    batch = index.visual_batch("beit3", np.stack([query, query]).astype(np.float32), k=2)
    assert [h.frame_row for h in batch[1]] == [h.frame_row for h in hits[:2]]
    with pytest.raises(ValueError):
        index.visual("beit3", np.ones(5, dtype=np.float32))


def test_describe_keeps_row_order(index: RetrievalIndex):
    info = index.describe([4, 0])
    assert info["frame_uid"].tolist() == ["L22_V004:60", "L21_V001:0"]
    assert index.describe([]).empty
