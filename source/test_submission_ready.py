#!/usr/bin/env python3
from __future__ import annotations

import unittest

from check_submission_ready import check_text


def source(flag: str, url: str, *, decoy: str = "") -> str:
    return rf"""\documentclass{{article}}
% \artifacturlsettrue must never count from a comment.
\newif\ifartifacturlset
\artifacturlset{flag}
\newcommand{{\ArtifactURL}}{{{url}}}
\begin{{document}}
{decoy}
\verb|\artifacturlsettrue|
\end{{document}}
"""


class SubmissionReadyTests(unittest.TestCase):
    def test_false_with_nonempty_url_fails(self) -> None:
        errors = check_text(source("false", "https://anonymous.example.net/artifact"))
        self.assertTrue(any("not explicitly enabled" in error for error in errors))

    def test_true_with_empty_url_fails(self) -> None:
        errors = check_text(source("true", ""))
        self.assertTrue(any("nonempty anonymous HTTPS" in error for error in errors))

    def test_true_with_https_url_passes(self) -> None:
        self.assertEqual(
            check_text(source("true", "https://anonymous.example.net/artifact")),
            [],
        )

    def test_comments_verb_and_prose_do_not_affect_state(self) -> None:
        errors = check_text(
            source(
                "false",
                "https://anonymous.example.net/artifact",
                decoy=r"Prose says \artifacturlsettrue, but it is not an assignment.",
            )
        )
        self.assertTrue(any("not explicitly enabled" in error for error in errors))

    def test_tracking_query_is_rejected(self) -> None:
        errors = check_text(source("true", "https://anonymous.example.net/a?utm_source=x"))
        self.assertTrue(any("query string" in error for error in errors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
