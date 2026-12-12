#!/usr/bin/env python3
"""Check the public CFEM link in the integrated reference manuscript."""
from __future__ import annotations

from pathlib import Path
import re
import sys

REPOSITORY = "https://github.com/zhe4gsu13-jpg/CFEM_SEC27_Artifact"
DEFINITION = rf"\newcommand{{\ArtifactURL}}{{\url{{{REPOSITORY}}}}}"
MACRO = re.compile(r"\\ArtifactURL\b")
OPEN_SCIENCE = re.compile(r"(?m)^[ \t]*\\section\{Open Science Appendix[^}]*\}")


def check_text(text: str) -> list[str]:
    """Check the layout used here, without trying to expand arbitrary TeX."""
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)
    text = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", text, flags=re.S)
    text = re.sub(r"\\verb\*?([^a-zA-Z\s]).*?\1", "", text)
    text = re.sub(r"\\iffalse\b.*?\\fi\b", "", text, flags=re.S)
    preamble, start, body = text.partition(r"\begin{document}")
    body, end, _ = body.partition(r"\end{document}")
    if not start or not end:
        return ["Missing document boundaries."]

    errors = []
    if len(MACRO.findall(preamble)) != 1 or DEFINITION not in preamble.splitlines():
        errors.append(f"Expected this single preamble definition: {DEFINITION}")
    section = OPEN_SCIENCE.search(body)
    if not section:
        errors.append("Missing Open Science appendix.")
    else:
        appendix = body[section.end():].split(r"\section{", 1)[0]
        if len(MACRO.findall(body)) != 1 or not MACRO.search(appendix):
            errors.append(r"Use \ArtifactURL once in the Open Science appendix.")
    return errors


def main(argv: list[str]) -> int:
    path = Path(argv[1] if len(argv) > 1 else "CFEM_USENIX27_R28.tex")
    errors = check_text(path.read_text(encoding="utf-8"))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2
    print(f"PASS: Open Science appendix references {REPOSITORY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
