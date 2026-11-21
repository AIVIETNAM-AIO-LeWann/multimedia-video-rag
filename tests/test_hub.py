"""Hub statistics: offsets, storage and the checks that tie them to a bank, index and encoders."""

from __future__ import annotations

import numpy as np
import pytest

from multimedia_video_rag.retrieval.calibration import (
    bank_sha256,
    hub_offsets,
    load_hub_bank,
    load_hub_stats,
    robust_z,
    save_hub_stats,
)

MANIFEST = {
    "created_at": "2026-10-04T00:00:00Z",
    "frame_count": 4,
    "faiss": {
        "siglip": {"model_revisions": ["s1"], "dimension": 3},
        "beit3": {"model_revisions": ["b1"], "dimension": 2},
    },
}
BANK = ["a dog runs", "a cat sleeps", "a man talks"]


def test_hub_offsets_are_the_mean_z_over_the_bank():
    queries = [
        {"siglip": np.array([1.0, 0.0, 0.0, 2.0]), "beit3": np.array([0.0, 1.0, 1.0, 1.0])},
        {"siglip": np.array([3.0, 0.0, 0.0, 0.0]), "beit3": np.array([2.0, 1.0, 1.0, 1.0])},
    ]
    offsets = hub_offsets(iter(queries))
    np.testing.assert_allclose(offsets["siglip"], [2.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(offsets["beit3"], [1.0, 1.0, 1.0, 1.0])
    assert offsets["siglip"].dtype == np.float32
    with pytest.raises(ValueError, match="empty"):
        hub_offsets(iter(()))


def test_a_keyframe_that_matches_every_query_gets_a_high_offset():
    rng = np.random.default_rng(1)
    zs = []
    for _ in range(40):
        scores = rng.normal(0.1, 0.03, 500)
        scores[7] = 0.3  # the hub: moderately high for every query
        zs.append({"siglip": robust_z(scores)})
    offsets = hub_offsets(iter(zs))["siglip"]
    assert offsets.argmax() == 7
    assert offsets[7] > 5 and abs(np.median(offsets)) < 0.2


def test_stats_round_trip_and_checks(tmp_path):
    path = tmp_path / "hub.npz"
    offsets = {"siglip": np.arange(4, dtype=np.float32), "beit3": np.ones(4, np.float32)}
    save_hub_stats(path, offsets, MANIFEST, BANK)
    loaded = load_hub_stats(path, MANIFEST, BANK)
    np.testing.assert_array_equal(loaded["siglip"], offsets["siglip"])

    with pytest.raises(ValueError, match="bank_sha256"):
        load_hub_stats(path, MANIFEST, [*BANK, "a bird flies"])
    with pytest.raises(ValueError, match="index_created_at"):
        load_hub_stats(path, {**MANIFEST, "created_at": "2026-11-01"}, BANK)
    other = {**MANIFEST, "faiss": {**MANIFEST["faiss"], "beit3": {"model_revisions": ["b2"]}}}
    with pytest.raises(ValueError, match="model_revisions"):
        load_hub_stats(path, other, BANK)
    with pytest.raises(ValueError, match="frames"):
        load_hub_stats(path, {**MANIFEST, "frame_count": 5}, BANK)


def test_the_bundled_bank_is_usable():
    bank = load_hub_bank()
    assert len(bank) >= 150
    assert len(set(bank)) == len(bank)
    assert all(3 <= len(line.split()) <= 25 for line in bank)
    assert bank_sha256(bank) == bank_sha256(load_hub_bank())
