#!/usr/bin/env python3
"""Fail closed unless the active preamble enables an anonymous HTTPS artifact URL."""
from __future__ import annotations

from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

STATE_RE = re.compile(
    r"(?m)^[ \t]*\\artifacturlset(true|false)[ \t]*(?:%.*)?$"
)
URL_RE = re.compile(
    r"(?m)^[ \t]*\\(?:newcommand|renewcommand)"
    r"\{\\ArtifactURL\}\{([^{}]*)\}[ \t]*(?:%.*)?$"
)
SENTINELS = ("example.org", "to-be-inserted", "unset", "placeholder", "localhost")


def check_text(text: str) -> list[str]:
    """Return blocking errors after parsing only active preamble assignments."""
    if r"\begin{document}" not in text:
        return [r"source does not contain \begin{document}"]
    preamble = text.split(r"\begin{document}", 1)[0]
    errors: list[str] = []

    states = STATE_RE.findall(preamble)
    if len(states) != 1:
        errors.append(
            "preamble must contain exactly one active "
            r"\artifacturlsettrue or \artifacturlsetfalse assignment"
        )
    elif states[0] != "true":
        errors.append("artifact URL flag is not explicitly enabled")

    urls = URL_RE.findall(preamble)
    if len(urls) != 1:
        errors.append(
            "preamble must contain exactly one active ArtifactURL command"
        )
        return errors

    url = urls[0].strip()
    try:
        parsed = urlsplit(url)
    except ValueError:
        parsed = None
    if (
        not url
        or parsed is None
        or parsed.scheme.lower() != "https"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
    ):
        errors.append("ArtifactURL is not a nonempty anonymous HTTPS URL")
    else:
        if parsed.query or parsed.fragment:
            errors.append("ArtifactURL must not contain a query string or fragment")
        lower = url.lower()
        for marker in SENTINELS:
            if marker in lower:
                errors.append(f"ArtifactURL still contains sentinel text: {marker}")
    return errors


def main(argv: list[str]) -> int:
    path = Path(argv[1] if len(argv) > 1 else "CFEM_USENIX27_R28.tex")
    text = path.read_text(encoding="utf-8")
    errors = check_text(text)
    if errors:
        print("SUBMISSION BUILD BLOCKED:")
        for error in errors:
            print(f" - {error}")
        print(
            "Edit the active artifact-URL assignments in the integrated "
            "LaTeX preamble, use an anonymous tracking-free HTTPS URL, and rebuild."
        )
        return 2
    print("PASS: active preamble explicitly enables one anonymous HTTPS artifact URL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
