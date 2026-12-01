"""Attach existing local OD/OCR artifacts to a visual index without re-encoding."""

import argparse
import json
from pathlib import Path

from multimedia_video_rag.retrieval.evidence_build import build_evidence
from multimedia_video_rag.retrieval.search import RetrievalIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("indexes/dev"))
    parser.add_argument(
        "--od-root", type=Path, help="Local OD dataset root containing data/Lxx/..."
    )
    parser.add_argument(
        "--ocr-root", type=Path, help="Local OCR dataset root containing data/Lxx/..."
    )
    parser.add_argument("--output", type=Path, default=Path("indexes/evidence"))
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow wholly missing videos, reported explicitly",
    )
    args = parser.parse_args()
    roots = {
        name: root for name, root in {"od": args.od_root, "ocr": args.ocr_root}.items() if root
    }
    index = RetrievalIndex(args.index)
    try:
        manifest = build_evidence(index, args.output, roots, allow_partial=args.allow_partial)
    finally:
        index.db.close()
    print(json.dumps({"output": str(args.output), "modules": manifest["modules"]}, indent=2))


if __name__ == "__main__":
    main()
