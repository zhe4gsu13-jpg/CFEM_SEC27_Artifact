# CFEM R28: Near-Final Abstract Revision

The manuscript source is fully integrated and contains no active `\input` or
`\include` commands. R28 revises only the Abstract while preserving the title,
Introduction, theory, system, evaluation, appendices, and retained numerical
evidence.

The revised Abstract defines P1 on first use, adopts the paper's exact
occupation-measure terminology, separates unconditional optimum convergence
from conditional finite-resolution rates, preserves all `-port` evidence
qualifiers, states the declared prior-weighted repair contract, and ends with
the exact-versus-statistical defect result.

The main body remains within 13 pages; references and appendices follow.

## Draft build

```bash
make clean && make draft
```

## Submission-guard tests

```bash
make submission-check-test
```

## Submission build

The integrated source deliberately contains an unset artifact-URL block. Edit
the active block in `CFEM_USENIX27_R28.tex`, replace
`\artifacturlsetfalse` with `\artifacturlsettrue`, insert the final anonymous
nontracking HTTPS URL, and run `make submission`.
