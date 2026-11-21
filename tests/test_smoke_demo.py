"""scripts/smoke_demo.py: fills the query cache, checks offline, and fails when it should."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("faiss")
pytest.importorskip("safetensors.numpy")

from test_system import index, stub_server  # noqa: F401  (fixtures)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_demo.py"
TWO_SCENES = "a man in a red shirt runs along the road, then a dog jumps over a small fence"


def load_module():
    spec = importlib.util.spec_from_file_location("smoke_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def queries(tmp_path: Path) -> Path:
    path = tmp_path / "queries.txt"
    path.write_text(f"# demo queries\n\na red car\n{TWO_SCENES}\n", encoding="utf-8")
    return path


def argv(tmp_path: Path, queries: Path, *extra: str) -> list[str]:
    return [
        *("--index", str(tmp_path / "index")),
        *("--queries", str(queries)),
        *("--query-cache", str(tmp_path / "query-vectors.npz")),
        *("--matrix-cache", str(tmp_path / "matrices")),
        *extra,
    ]


def test_encode_then_check_offline(tmp_path, queries, stub_server, monkeypatch, capsys):  # noqa: F811
    module = load_module()
    monkeypatch.setenv("ENCODER_KEY", "secret")
    encode = argv(tmp_path, queries, "--encode", "--encoder-url", stub_server)
    assert module.main(encode) == 0
    assert (tmp_path / "query-vectors.npz").is_file()
    capsys.readouterr()
    assert module.main(argv(tmp_path, queries)) == 0  # no server: the cache is enough
    out = capsys.readouterr().out
    assert "8/8 searches ok, similar/anchor/feedback ok" in out  # 2 queries x 4 methods
    assert out.count(" ok") >= 7 and "FAIL" not in out


def test_an_uncached_query_fails_offline(tmp_path, queries, monkeypatch, capsys, index):  # noqa: F811
    module = load_module()
    assert module.main(argv(tmp_path, queries)) == 1
    assert "query cache" in capsys.readouterr().out


def test_a_slow_search_fails(tmp_path, queries, stub_server, monkeypatch, capsys):  # noqa: F811
    module = load_module()
    monkeypatch.setenv("ENCODER_KEY", "secret")
    encode = argv(tmp_path, queries, "--encode", "--encoder-url", stub_server)
    assert module.main(encode) == 0
    capsys.readouterr()
    assert module.main(argv(tmp_path, queries, "--max-ms", "-1")) == 1
    assert "slow" in capsys.readouterr().out


def test_encode_needs_a_server(tmp_path, queries, monkeypatch, index):  # noqa: F811
    module = load_module()
    monkeypatch.delenv("ENCODER_KEY", raising=False)
    with pytest.raises(SystemExit, match="--encoder-url"):
        module.main(argv(tmp_path, queries, "--encode"))


def test_queries_file_and_methods_are_validated(tmp_path, queries, index):  # noqa: F811
    module = load_module()
    empty = tmp_path / "empty.txt"
    empty.write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no queries"):
        module.main(argv(tmp_path, empty))
    with pytest.raises(SystemExit, match="Unknown methods"):
        module.main(argv(tmp_path, queries, "--methods", "cea"))
