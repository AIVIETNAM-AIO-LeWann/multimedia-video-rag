"""Typeset the supplied do-an-co-so.md in the supplied HCMUT thesis template.

This is a format-only converter: the Markdown remains the source of truth.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/reports/do-an-co-so.md"
FIGURES = ROOT / "artifacts/reports/figures"
TEMPLATE = Path(r"C:\Users\aqdev\Downloads\HCMUT_Thesis_Template.zip")
DEST = ROOT / "artifacts/reports/do-an-co-so-latex"


def escape_plain(value: str) -> str:
    mapping = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(mapping.get(char, char) for char in value)


def inline(value: str) -> str:
    """Convert only Markdown formatting; keep math and TeX references intact."""
    tokens: list[str] = []

    def stash(match: re.Match[str]) -> str:
        tokens.append(match.group())
        return f"QZTOKEN{len(tokens) - 1}QZ"

    value = re.sub(r"\$[^$\n]+\$|\\(?:eqref|ref|cref)\{[^}]+\}", stash, value)
    value = escape_plain(value)
    value = re.sub(r"\*\*(.+?)\*\*", lambda m: r"\textbf{" + m.group(1) + "}", value)
    value = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", lambda m: r"\emph{" + m.group(1) + "}", value)
    for n, token in enumerate(tokens):
        value = value.replace(f"QZTOKEN{n}QZ", token)
    return value


def table_rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        cells = []
        cell = []
        in_math = False
        for char in line.strip()[1:-1]:
            if char == "$":
                in_math = not in_math
            if char == "|" and not in_math:
                cells.append("".join(cell).strip())
                cell = []
            else:
                cell.append(char)
        cells.append("".join(cell).strip())
        rows.append(cells)
    return rows


def convert_chapter(number: int, lines: list[str]) -> str:
    output: list[str] = []
    list_kind: str | None = None
    theorem_open = False
    definition_open = False

    def close_list() -> None:
        nonlocal list_kind
        if list_kind:
            output.append(r"\end{" + list_kind + "}")
            list_kind = None

    def close_theorem() -> None:
        nonlocal theorem_open
        if theorem_open:
            output.append(r"\end{menhde}")
            theorem_open = False

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            output.append("")
            i += 1
            continue
        if stripped == "---":
            i += 1
            continue

        match = re.match(r"^# Chương (\d+)\. (.+)$", line)
        if match:
            output.extend([r"\chapter{" + inline(match.group(2)) + "}", ""])
            i += 1
            continue
        match = re.match(r"^(##|###) \d+(?:\.\d+)+\. (.+)$", line)
        if match:
            close_list()
            output.extend([("\\section{" if match.group(1) == "##" else "\\subsection{") + inline(match.group(2)) + "}", ""])
            i += 1
            continue

        if stripped == "$$":
            equation: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "$$":
                equation.append(lines[i])
                i += 1
            body = "\n".join(equation)
            body = re.sub(r"\\tag\{(eq:[^}]+)\}", r"\\label{\1}", body)
            output.extend([r"\begin{equation}", body, r"\end{equation}", ""])
            if definition_open:
                output.extend([r"\end{dinhnghia}", ""])
                definition_open = False
            i += 1
            continue

        figure = re.match(r"^\*\*Hình (\d+)\.(\d+)\.\*\* (.+)$", line)
        if figure:
            close_list()
            caption = inline(figure.group(3))
            images: list[str] = []
            j = i + 1
            while j < len(lines) and re.match(r"^!\[[^]]+\]\(([^)]+)\)$", lines[j]):
                images.append(re.match(r"^!\[[^]]+\]\(([^)]+)\)$", lines[j]).group(1))
                j += 1
            assert len(images) in (1, 4), (number, i, images)
            output.extend([r"\begin{figure}[htbp]", r"\centering"])
            if len(images) == 4:
                for image in images:
                    output.extend([r"\begin{subfigure}{\linewidth}", r"\centering", r"\includegraphics[width=\linewidth,height=.17\textheight,keepaspectratio]{" + image + "}", r"\caption{}", r"\end{subfigure}"])
            else:
                output.append(r"\includegraphics[width=\linewidth,height=.72\textheight,keepaspectratio]{" + images[0] + "}")
            output.extend([r"\caption{" + caption + "}", r"\label{fig:" + figure.group(1) + "-" + figure.group(2) + "}", r"\end{figure}", ""])
            i = j
            continue

        table = re.match(r"^\*\*Bảng (\d+)\.(\d+)\.\*\* (.+)$", line)
        if table:
            close_list()
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            raw: list[str] = []
            while j < len(lines) and lines[j].startswith("|"):
                raw.append(lines[j])
                j += 1
            rows = table_rows(raw)
            assert rows and len(rows) >= 3 and all(len(row) == len(rows[0]) for row in rows), (number, i)
            cols = len(rows[0])
            spec = "@{}" + " ".join(r">{\raggedright\arraybackslash}X" for _ in range(cols)) + "@{}"
            output.extend([r"\begin{table}[htbp]", r"\centering", r"\caption{" + inline(table.group(3)) + "}", r"\label{tab:" + table.group(1) + "-" + table.group(2) + "}", r"\footnotesize", r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule", " & ".join(inline(c) for c in rows[0]) + " \\\\", r"\midrule"])
            for row in rows[2:]:
                output.append(" & ".join(inline(c) for c in row) + " \\\\")
            output.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""])
            i = j
            continue

        algo = re.match(r"^\*\*Thuật toán (\d+)\.(\d+)\.\*\* (.+)$", line)
        if algo:
            close_list()
            assert lines[i + 1].strip() == "```", (number, i)
            output.extend([r"\begin{algorithm}[htbp]", r"\caption{" + inline(algo.group(3)) + "}", r"\label{alg:" + algo.group(1) + "-" + algo.group(2) + "}", r"\begin{algorithmic}"])
            j = i + 2
            while j < len(lines) and lines[j].strip() != "```":
                code = lines[j]
                indentation = len(code) - len(code.lstrip(" "))
                code_text = code.strip()
                numbered = re.match(r"^(\d+)( +)(.*)$", code_text)
                if numbered:
                    indent_em = 0.5 + max(len(numbered.group(2)) - 2, 0) * 0.5
                    code_text = numbered.group(1) + rf"\hspace*{{{indent_em:g}em}}" + escape_plain(numbered.group(3))
                else:
                    code_text = escape_plain(code_text)
                for symbol, latex in {"∅": r"$\varnothing$", "∈": r"$\in$", "⟨": r"$\langle$", "⟩": r"$\rangle$", "∪": r"$\cup$"}.items():
                    code_text = code_text.replace(symbol, latex)
                output.append(r"\State \hspace*{" + f"{indentation * 0.5:g}" + r"em}{\ttfamily\scriptsize " + code_text + "}")
                j += 1
            output.extend([r"\end{algorithmic}", r"\end{algorithm}", ""])
            i = j + 1
            continue

        proposition = re.match(r"^\*\*Mệnh đề (\d+)\.(\d+) \((.+?)\)\.\*\* (.*)$", line)
        if proposition:
            close_list()
            close_theorem()
            output.extend([r"\begin{menhde}[" + inline(proposition.group(3)) + "]", inline(proposition.group(4))])
            theorem_open = True
            i += 1
            continue
        definition = re.match(r"^\*\*Định nghĩa\.\*\* (.*)$", line)
        if definition:
            output.extend([r"\begin{dinhnghia}", inline(definition.group(1))])
            definition_open = True
            i += 1
            continue
        remark = re.match(r"^\*\*Nhận xét (\d+)\.(\d+) \((.+?)\)\.\*\* (.*)$", line)
        if remark:
            output.extend([r"\begin{nhanxet}[" + inline(remark.group(3)) + "]", inline(remark.group(4)), r"\end{nhanxet}"])
            i += 1
            continue
        proof = re.match(r"^\*Chứng minh\.\* (.*) \$\\square\$$", line)
        if proof:
            close_list()
            close_theorem()
            output.extend([r"\begin{proof}", inline(proof.group(1)), r"\end{proof}"])
            i += 1
            continue

        if stripped.startswith(">"):
            close_list()
            output.append(r"\begin{quote}")
            while i < len(lines) and lines[i].startswith(">"):
                quote = lines[i][1:].lstrip()
                output.append(inline(quote) if quote else r"\par")
                i += 1
            output.append(r"\end{quote}")
            continue

        item = re.match(r"^(\d+\. |- )(.*)$", line)
        if item:
            kind = "enumerate" if item.group(1)[0].isdigit() else "itemize"
            if list_kind != kind:
                close_list()
                output.append(r"\begin{" + kind + "}")
                list_kind = kind
            output.append(r"\item " + inline(item.group(2)))
            i += 1
            continue
        close_list()
        output.append(inline(line))
        i += 1

    close_list()
    close_theorem()
    if definition_open:
        output.append(r"\end{dinhnghia}")
    return "\n".join(output).rstrip() + "\n"


def convert_references(lines: list[str]) -> str:
    output = [r"\chapter*{TÀI LIỆU THAM KHẢO}", r"\addcontentsline{toc}{chapter}{TÀI LIỆU THAM KHẢO}", r"\section*{Tiếng Anh}", r"\sloppy", r"\begin{enumerate}[label={[\arabic*]},leftmargin=*]"]
    for line in lines:
        match = re.match(r"^\[(\d+)\] (.+)$", line)
        if match:
            output.append(r"\item " + inline(match.group(2)))
    output.append(r"\end{enumerate}")
    return "\n".join(output) + "\n"


def main() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    source = re.sub(r"\A<!--.*?-->\s*", "", source, flags=re.S)
    assert source.startswith("# Chương 1.")
    segments = re.split(r"(?=^# (?:Chương \d+\.|TÀI LIỆU THAM KHẢO))", source, flags=re.M)
    segments = [part for part in segments if part.strip()]
    assert len(segments) == 7
    DEST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TEMPLATE) as archive:
        for name in archive.namelist():
            if name.startswith(("chapters/main/", "chapters/back/", "refs/")):
                continue
            target = DEST / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(archive.read(name))
    for pdf in FIGURES.glob("*.pdf"):
        shutil.copy2(pdf, DEST / "figures" / pdf.name) if (DEST / "figures").exists() else ((DEST / "figures").mkdir(), shutil.copy2(pdf, DEST / "figures" / pdf.name))
    main_dir = DEST / "chapters/main"
    for number, segment in enumerate(segments[:6], 1):
        (main_dir / f"chapter-{number}.tex").write_text(convert_chapter(number, segment.splitlines()), encoding="utf-8")
    (DEST / "refs/references.tex").write_text(convert_references(segments[6].splitlines()), encoding="utf-8")
    print(DEST)


if __name__ == "__main__":
    main()
