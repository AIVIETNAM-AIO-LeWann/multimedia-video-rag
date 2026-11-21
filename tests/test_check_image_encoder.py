"""scripts/check_image_encoder.py: passes for matching vectors, fails for a different image path."""

from __future__ import annotations

import importlib.util
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("faiss")
pytest.importorskip("safetensors.numpy")

from test_system import StubEncoder, index, stub_server  # noqa: F401  (fixtures)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_image_encoder.py"
IMAGES = {"L22_V004/0001.jpg": b"first-image", "L22_V004/0002.jpg": b"second"}  # rows 3 and 4


def load_module():
    spec = importlib.util.spec_from_file_location("check_image_encoder", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def keyframes(tmp_path: Path) -> Path:
    directory = tmp_path / "keyframe" / "data" / "L22" / "L22_V004"
    directory.mkdir(parents=True)
    with tarfile.open(directory / "keyframes.tar", "w") as archive:
        for name, data in IMAGES.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return tmp_path / "keyframe"


def run(module, tmp_path, keyframes, stub_server, *extra):  # noqa: F811
    argv = ["--index", str(tmp_path / "index"), "--keyframes", str(keyframes)]
    return module.main([*argv, "--encoder-url", stub_server, *extra])


def stored(index, row):  # noqa: F811
    return {m: index.reconstruct(m, np.array([row]))[0] for m in ("siglip", "beit3")}


def test_matching_vectors_pass(tmp_path, keyframes, stub_server, index, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("ENCODER_KEY", "secret")
    StubEncoder.image_vectors = {b"first-image": stored(index, 3), b"second": stored(index, 4)}
    assert run(load_module(), tmp_path, keyframes, stub_server) == 0
    out = capsys.readouterr().out
    assert "ok: every cosine" in out and "1.0000" in out
    assert StubEncoder.image_batches == [1, 1]  # only the two downloaded keyframes were sent


def test_a_different_image_path_fails(tmp_path, keyframes, stub_server, index, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("ENCODER_KEY", "secret")
    # The stub answers every image with the same axis vector: not what ingestion would give.
    assert run(load_module(), tmp_path, keyframes, stub_server) == 1
    assert "FAIL" in capsys.readouterr().out


def test_needs_a_key_and_downloaded_images(tmp_path, keyframes, stub_server, index, monkeypatch):  # noqa: F811
    module = load_module()
    monkeypatch.delenv("ENCODER_KEY", raising=False)
    with pytest.raises(SystemExit, match="ENCODER_KEY"):
        run(module, tmp_path, keyframes, stub_server)
    monkeypatch.setenv("ENCODER_KEY", "secret")
    with pytest.raises(SystemExit, match="No keyframe images"):
        run(module, tmp_path, tmp_path / "empty", stub_server)
