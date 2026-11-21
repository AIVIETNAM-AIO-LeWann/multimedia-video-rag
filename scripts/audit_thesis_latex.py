"""Check structural parity between the thesis Markdown and generated LaTeX."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/reports/do-an-co-so.md"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts/reports/do-an-co-so-latex"


def count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text, re.M))


def main() -> None:
    md = SOURCE.read_text(encoding="utf-8")
    chapter_dir = DEST / "chapters/main" if (DEST / "chapters/main").exists() else DEST / "chapters"
    chapters = "\n".join((chapter_dir / f"chapter-{n}.tex").read_text(encoding="utf-8") for n in range(1, 7))
    refs = (DEST / "refs/references.tex").read_text(encoding="utf-8")
    categories = {
        "Chương": (r"^# Chương \d+\.", r"^\\chapter\{"),
        "Hình": (r"^\*\*Hình \d+\.\d+\.\*\*", r"^\\begin\{figure\}"),
        "Bảng": (r"^\*\*Bảng \d+\.\d+\.\*\*", r"^\\begin\{table\}"),
        "Thuật toán": (r"^\*\*Thuật toán \d+\.\d+\.\*\*", r"^\\begin\{algorithm\}"),
        "Mệnh đề": (r"^\*\*Mệnh đề \d+\.\d+", r"^\\begin\{menhde\}"),
        "Định nghĩa": (r"^\*\*Định nghĩa\.", r"^\\begin\{dinhnghia\}"),
        "Nhận xét": (r"^\*\*Nhận xét \d+\.\d+", r"^\\begin\{nhanxet\}"),
        "Công thức có nhãn": (r"\\tag\{eq:[^}]+\}", r"\\label\{eq:[^}]+\}"),
    }
    for name, (left, right) in categories.items():
        a, b = count(left, md), count(right, chapters)
        print(f"{name}: Markdown {a}, LaTeX {b}, {'OK' if a == b else 'MISMATCH'}")
        assert a == b
    a, b = count(r"^\[\d+\] ", md), count(r"^\\item ", refs)
    print(f"Tài liệu tham khảo: Markdown {a}, LaTeX {b}, {'OK' if a == b else 'MISMATCH'}")
    assert a == b
    pdfs = re.findall(r"!\[[^]]+\]\((figures/[^)]+\.pdf)\)", md)
    missing = [path for path in pdfs if not (DEST / path).exists()]
    print(f"Ảnh PDF: {len(pdfs)} đường dẫn; thiếu {len(missing)}")
    assert not missing, missing
    labels = re.findall(r"\\label\{(eq:[^}]+)\}", chapters)
    references = re.findall(r"\\eqref\{(eq:[^}]+)\}", chapters)
    undefined = sorted(set(references) - set(labels))
    duplicate = sorted({label for label in labels if labels.count(label) > 1})
    print(f"Tham chiếu công thức: {len(references)}; không có nhãn {undefined}; nhãn trùng {duplicate}")
    assert not undefined and not duplicate


if __name__ == "__main__":
    main()
