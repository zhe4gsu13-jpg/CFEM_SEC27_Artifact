#!/usr/bin/env python3
import unittest

from check_submission_ready import check_text


URL = "https://github.com/zhe4gsu13-jpg/CFEM_SEC27_Artifact"
DEFINITION = rf"\newcommand{{\ArtifactURL}}{{\url{{{URL}}}}}"
USE = r"Source and evidence are available at \ArtifactURL."


def source(definition: str = DEFINITION, use: str = USE) -> str:
    return rf"""\documentclass{{article}}
{definition}
\begin{{document}}
\section{{Open Science Appendix: Reproduction and Artifact Inventory}}
{use}
\end{{document}}
"""


class ReferenceLinkTests(unittest.TestCase):
    def test_cfem_url(self):
        self.assertEqual(check_text(source()), [])

    def test_missing_or_wrong_url(self):
        for url in ("", "https://example.org", URL + "?tracking=1",
                    URL.replace("CFEM_", "Other_"), URL.replace("https:", "http:")):
            with self.subTest(url=url):
                self.assertTrue(check_text(source().replace(URL, url)))

    def test_duplicate_or_overridden_definition(self):
        for extra in (DEFINITION, r"\renewcommand{\ArtifactURL}{}"):
            self.assertTrue(check_text(source(DEFINITION + "\n" + extra)))

    def test_inactive_definition(self):
        for decoy in ("", "% " + DEFINITION, "\\iffalse\n" + DEFINITION + "\n\\fi"):
            self.assertTrue(check_text(source(decoy)))

    def test_inactive_or_missing_use(self):
        for decoy in ("", "% " + USE, r"\verb|\ArtifactURL|",
                      r"\begin{verbatim}\ArtifactURL\end{verbatim}",
                      r"\iffalse \ArtifactURL \fi"):
            with self.subTest(decoy=decoy):
                self.assertTrue(check_text(source(use=decoy)))

    def test_wrong_section(self):
        self.assertTrue(check_text(source(use=r"\section{Unrelated}" + USE)))
        self.assertTrue(check_text(source().replace("Open Science", "Other")))


if __name__ == "__main__":
    unittest.main()
