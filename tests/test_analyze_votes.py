"""scripts/analyze_votes.py: latest vote per query and pair, sign test, per-tag counts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from multimedia_video_rag.retrieval.statistics import sign_test

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_votes.py"
FIELDS = "voted_at,query_id,query_en,method_a,method_b,left,right,choice,winner,limit\n"


def test_sign_test():
    assert sign_test(9, 1) == pytest.approx(0.02148, abs=1e-4)
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0


def test_analyze_votes(tmp_path: Path, monkeypatch, capsys):
    votes = tmp_path / "ab-votes.csv"
    rows = [
        "t1,k1,q,v2,rrf,v2,rrf,left,v2,20",
        "t2,k2,q,rrf,v2,v2,rrf,left,v2,20",
        "t3,k3,q,v2,rrf,rrf,v2,tie,tie,20",
        "t0,k4,q,v2,rrf,v2,rrf,right,rrf,20",
        "t9,k4,q,v2,rrf,v2,rrf,left,v2,20",  # later vote for k4 replaces the earlier one
        "t5,k1,q,siglip,beit3,siglip,beit3,left,siglip,20",
    ]
    votes.write_text(FIELDS + "\n".join(rows) + "\n", encoding="utf-8")
    sheet = tmp_path / "sheet.csv"
    sheet.write_text("query_id,tags\nk1,color\nk2,color\nk3,\nk4,count\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("analyze_votes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        sys, "argv", ["analyze_votes.py", "--votes", str(votes), "--sheet", str(sheet)]
    )
    assert module.main() == 0
    capsys.readouterr()
    text = (tmp_path / "votes-analysis.md").read_text(encoding="utf-8")
    assert "| rrf | v2 | 4 | 0 | 3 | 1 |" in text  # rrf vs v2: 4 queries, v2 wins 3, one tie
    assert "| beit3 | siglip | 1 | 0 | 1 | 0 |" in text
    assert "## Per tag" in text and "color" in text
