"""Evaluation scripts end to end on the synthetic index with stored query vectors."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("faiss")
pytest.importorskip("safetensors.numpy")

from conftest import VIDEOS

from multimedia_video_rag.retrieval.build import build_index
from multimedia_video_rag.retrieval.query_vectors import save_query_vectors
from multimedia_video_rag.retrieval.search import RetrievalIndex

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
HEADER = "query_id,split,task,query_en,question_en,tags,video_id,events,events_en\n"


def frame(cache: Path, video: str, position: int) -> dict[str, np.ndarray]:
    level, _ = VIDEOS[video]
    return {
        m: np.load(cache / m / "data" / level / video / "expected.npy")[position].astype(np.float32)
        for m in ("siglip", "beit3")
    }


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(name: str, monkeypatch, capsys, *args: str) -> None:
    module = load(name)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *args])
    assert module.main() == 0
    capsys.readouterr()


@pytest.fixture
def setup(cache: Path, tmp_path: Path) -> dict[str, str]:
    build_index(cache, tmp_path / "index")
    manifest = RetrievalIndex(tmp_path / "index").manifest
    meta = {
        "server_version": 1,
        "models": {
            m: {"model_revision": e["model_revisions"][0], "dimension": e["dimension"]}
            for m, e in manifest["faiss"].items()
        },
    }
    vectors = {
        "A red car": frame(cache, "L21_V001", 1),
        "A man speaks": frame(cache, "L22_V004", 1),
        "A race": frame(cache, "L22_V004", 0),
    }
    save_query_vectors(tmp_path / "vectors.npz", vectors, meta)
    # times of the synthetic frames: L21_V001 0, 1.2, 3.6 s; L22_V004 0.2, 2.4 s
    (tmp_path / "queries.csv").write_text(
        HEADER
        + "k1,dev,kis,A red car,,color;single,L21_V001,1.2-1.2,\n"
        + "q1,dev,qa,A man speaks,What colour?,single,L22_V004,2.4-2.4,\n",
        encoding="utf-8",
    )
    return {
        "--index": str(tmp_path / "index"),
        "--queries": str(tmp_path / "queries.csv"),
        "--vectors": str(tmp_path / "vectors.npz"),
        "--matrix-cache": str(tmp_path / "matrices"),
        "out": str(tmp_path / "out"),
    }


def common(setup: dict[str, str]) -> list[str]:
    return [
        x
        for key in ("--index", "--queries", "--vectors", "--matrix-cache")
        for x in (key, setup[key])
    ]


def test_evaluate_retrieval_runs_the_baselines(setup, monkeypatch, capsys):
    configs = (
        "rrf,paper-ensemble,paper-ensemble+neighbor@1,siglip,superglobal-paper,superglobal-code"
    )
    run(
        "evaluate_retrieval", monkeypatch, capsys, *common(setup),
        "--output-dir", setup["out"], "--configs", configs, "--no-collapse-shots",
    )  # fmt: skip
    out = Path(setup["out"])
    ranks = pd.read_csv(out / "per-query-ranks.csv")
    assert set(ranks["config"]) == set(configs.split(","))
    assert (ranks.query("config == 'siglip'")["rank"] == 1).all()
    assert (ranks["video_rank"] <= ranks["rank"].fillna(np.inf)).all()
    summary = pd.read_csv(out / "summary.csv")
    assert {"R@1", "MRR", "AIC", "V@1"} <= set(summary.columns)
    run_info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run_info["configs"] == configs.split(",")

    run("analyze_results", monkeypatch, capsys, "--ranks", str(out / "per-query-ranks.csv"),
        "--reference", "siglip")  # fmt: skip
    analysis = (out / "analysis.md").read_text(encoding="utf-8")
    assert "## Against `siglip`" in analysis and "superglobal-code" in analysis
    assert "| color | siglip |" in analysis  # per-tag table


def test_evaluate_temporal(setup, monkeypatch, capsys):
    run("evaluate_temporal", monkeypatch, capsys, *common(setup), "--output-dir", setup["out"],
        "--pivot-baseline", "siglip")  # fmt: skip
    spans = pd.read_csv(Path(setup["out"]) / "per-query-spans.csv")
    assert set(spans["method"]) == {"dual-query", "abts", "pivot-shot"}
    assert set(spans["pivot"]) == {"oracle", "system"}
    oracle = spans[spans["pivot"] == "oracle"]
    assert oracle["pivot_in_video"].all() and (oracle["overlaps"] == 1.0).all()


def test_analyze_encoders(setup, monkeypatch, capsys):
    run("analyze_encoders", monkeypatch, capsys, *common(setup), "--output-dir", setup["out"])
    summary = json.loads((Path(setup["out"]) / "summary.json").read_text(encoding="utf-8"))
    assert summary["queries"] == 2
    assert summary["siglip"]["R@1"] == 1.0  # queries are the frames' own SigLIP vectors
    assert summary["oracle"]["MRR"] >= max(summary["siglip"]["MRR"], summary["beit3"]["MRR"])
    assert -1.0 <= summary["rho"] <= 1.0
