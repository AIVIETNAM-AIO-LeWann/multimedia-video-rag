"""Artifact schemas and validation helpers for the ingested keyframes and embeddings."""

from multimedia_video_rag.ingestion.schemas import (
    KEYFRAME_COLUMNS,
    VISUAL_IDENTITY_COLUMNS,
    SchemaError,
    make_frame_uid,
)

__all__ = [
    "KEYFRAME_COLUMNS",
    "VISUAL_IDENTITY_COLUMNS",
    "SchemaError",
    "make_frame_uid",
]
