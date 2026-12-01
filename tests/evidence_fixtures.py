"""Generate six explicitly synthetic frames to demonstrate OD/OCR wiring offline.

No model, dataset or video is downloaded. This is a functional demo, not an
accuracy evaluation. Use existing ingestion artifacts with build_evidence_index.py
for real searches.
"""

from __future__ import annotations

import io
import json
import struct
import tarfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import save_file

from multimedia_video_rag.retrieval.build import VISUAL_MODULES, build_index
from multimedia_video_rag.retrieval.evidence_build import build_evidence, file_hash
from multimedia_video_rag.retrieval.query_vectors import save_query_vectors
from multimedia_video_rag.retrieval.search import RetrievalIndex

QUERY = "a person rides a bicycle"
SOURCE = {"repo_id": "fixture/keyframes", "revision": "a" * 40}


def _png(color):
    def chunk(name, data):
        return (
            struct.pack("!I", len(data)) + name + data + struct.pack("!I", zlib.crc32(name + data))
        )

    width, height = 640, 360
    scanlines = b"".join(b"\0" + bytes(color) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!2I5B", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines))
        + chunk(b"IEND", b"")
    )


def create_demo(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    cache = root / "hf"
    for v in range(2):
        video = f"L21_V00{v + 1}"
        ids = pd.DataFrame(
            dict(
                video_id=[video] * 3,
                frame_uid=[f"{video}:{i * 50}" for i in range(3)],
                sample_n=[1, 2, 3],
                frame_idx=[0, 50, 100],
                shot_id=[0, 1, 2],
                timestamp_sec=[0.0, 2.0, 4.0],
                image_path=[f"{video}/{i}.png" for i in range(3)],
            )
        )
        keyframe = cache / "keyframe" / "data" / "L21" / video
        keyframe.mkdir(parents=True)
        ids.drop(columns="frame_uid").to_parquet(keyframe / "frames.parquet", index=False)
        (keyframe / "_SUCCESS.json").write_text(json.dumps({"status": "success"}))
        with tarfile.open(keyframe / "keyframes.tar", "w") as tar:
            for i in range(3):
                image = _png((40 + 40 * i, 70 + v * 50, 130))
                member = tarfile.TarInfo(ids.iloc[i].image_path)
                member.size = len(image)
                tar.addfile(member, io.BytesIO(image))
        for module, dimension in VISUAL_MODULES.items():
            directory = cache / module / "data" / "L21" / video
            directory.mkdir(parents=True)
            vectors = np.zeros((3, dimension), dtype=np.float32)
            for i in range(3):
                score = 0.95 - 0.1 * (v * 3 + i)
                vectors[i, 0], vectors[i, 1] = score, np.sqrt(1 - score**2)
            save_file(
                {"embeddings": vectors.astype(np.float16)},
                str(directory / "embeddings.safetensors"),
            )
            ids.assign(embedding_row=[0, 1, 2]).to_parquet(
                directory / "frames.parquet", index=False
            )
            (directory / "_VISUAL_SUCCESS.json").write_text(
                json.dumps(
                    dict(
                        status="success", model_id=f"fixture/{module}", model_revision="fixture-v1"
                    )
                )
            )
        for module in ("od", "ocr"):
            (cache / module / "data" / "L21" / video).mkdir(parents=True)
        od = cache / "od" / "data" / "L21" / video
        objects = []
        counts = []
        for i, row in ids.iterrows():
            labels = (
                ["person", "person", "bicycle"]
                if v == 1 and i == 1
                else ["person"]
                if i == 0
                else []
            )
            counts.append(len(labels))
            for n, label in enumerate(labels):
                objects.append(
                    dict(
                        video_id=video,
                        frame_uid=row.frame_uid,
                        label_en=label,
                        label_vi={"person": "người", "bicycle": "xe đạp"}[label],
                        confidence=0.8 + n * 0.02,
                        x1_norm=0.1,
                        y1_norm=0.1,
                        x2_norm=0.5,
                        y2_norm=0.8,
                    )
                )
        ids.assign(
            detection_count=counts, status=["detected" if n else "empty_valid" for n in counts]
        ).to_parquet(od / "frames.parquet", index=False)
        pd.DataFrame(objects).to_parquet(od / "detections.parquet", index=False)
        marker = dict(
            status="success",
            video_id=video,
            source_repo=SOURCE["repo_id"],
            source_revision=SOURCE["revision"],
            model_id="fixture/od",
            schema_version=2,
            frames=3,
            detections=len(objects),
            vocabulary_hash="fixture-only",
            vocabulary=[
                dict(label_en="person", label_vi="người"),
                dict(label_en="bicycle", label_vi="xe đạp"),
            ],
        )
        (od / "_OD_SUCCESS.json").write_text(json.dumps(marker))
        ocr = cache / "ocr" / "data" / "L21" / video
        texts = ["HTV", "Đường phố Hà Nội" if v else "Đà Nẵng", ""]
        ids.assign(
            ocr_text=texts,
            ocr_status=["ok", "ok", "no_text"],
            region_count=[1, 1, 0],
            has_text=[True, True, False],
        ).to_parquet(ocr / "ocr.parquet", index=False)
        regions = [
            dict(
                video_id=video,
                frame_uid=ids.iloc[i].frame_uid,
                region_id=0,
                reading_order=0,
                text=texts[i],
                bbox_x1=0.1,
                bbox_y1=0.1,
                bbox_x2=0.8,
                bbox_y2=0.3,
            )
            for i in range(2)
        ]
        pd.DataFrame(regions).to_parquet(ocr / "ocr_regions.parquet", index=False)
        marker.update(
            model_id="fixture/ocr",
            schema_version=1,
            frame_count=3,
            region_count=2,
            parquet_sha256=file_hash(ocr / "ocr.parquet"),
            regions_parquet_sha256=file_hash(ocr / "ocr_regions.parquet"),
        )
        (ocr / "_OCR_SUCCESS.json").write_text(json.dumps(marker))
    manifest = build_index(cache, root / "index", sources={"keyframe": SOURCE})
    manifest["data_scope"] = "synthetic_functional_demo"
    (root / "index" / "manifest.json").write_text(json.dumps(manifest))
    index = RetrievalIndex(root / "index")
    try:
        build_evidence(index, root / "evidence", {m: cache / m for m in ("od", "ocr")})
    finally:
        index.db.close()
    vectors = {}
    for m, d in VISUAL_MODULES.items():
        vectors[m] = np.zeros(d, dtype=np.float32)
        vectors[m][0] = 1
    meta = dict(
        server_version=1,
        models={
            m: dict(model_revision="fixture-v1", dimension=d) for m, d in VISUAL_MODULES.items()
        },
    )
    save_query_vectors(root / "queries.npz", {QUERY: vectors}, meta)
    (root / "README.txt").write_text(
        "SYNTHETIC FUNCTIONAL DEMO. Solid-color placeholders, artificial vectors/text/detections. "
        "No model inference or accuracy evidence.\n"
    )
    return {"query": QUERY, "root": str(root), "scope": manifest["data_scope"]}
