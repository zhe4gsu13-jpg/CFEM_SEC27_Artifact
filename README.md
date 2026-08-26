# CFEM anonymous review artifact — SEC27 / paper R28

This self-contained anonymous bundle supports:

**CFEM: Quantitative Finite-Element Certificates for Metric Differential Privacy on Intrinsic Domains**

The retained experimental records, certificates, mechanism files, independent
verifiers, and signed-runtime tests are unchanged from the fully verified R26
artifact.  The bundled manuscript and integrated source are synchronized to
R28, which contains the final Introduction and Abstract revisions.

## Contents

- `CFEM_USENIX27_R28.pdf` — current 30-page manuscript; the self-contained main
  body ends on page 13, followed by references and appendices.
- `source/` — integrated LaTeX source, bibliography, figures, generated
  claim-bearing assets, and fail-closed artifact-URL guard.
- `artifact/` — retained mechanisms, exact certificates, external-baseline
  records, optimizer-independent verifiers, signed-runtime tests, and complete
  reproduction instructions.
- `REVISION_NOTES_R28.md` — final Abstract revision and claim boundary.
- `SOURCE_BUILD_VERIFICATION_R28.log` — clean paper build and layout checks.
- `SHA256SUMS.txt` and `artifact/MANIFEST.sha256` — complete SHA-256 manifests.

## Authoritative artifact verification

```bash
cd artifact
make verify
```

The comprehensive gate runs 25 optimizer-free components in an isolated copy,
checks both manifests, regenerates claim-bearing assets, and confirms that the
authenticated source tree remains unchanged.  A shorter development check is:

```bash
make verify-quick
```

Optional source-level reconstruction of the public city geometries is separate:

```bash
make verify-source-geometry
```

Candidate-generation commands are indexed in `artifact/ARTIFACT_COMMANDS.md`
and are deliberately excluded from the verification gate.

## Rebuild the paper

```bash
cd source
make clean && make draft
```

A successful draft build prints `CFEM-MAIN-BODY-END-PAGE: 13`.

## After uploading to anonymous.4open.science

Copy the anonymous, nontracking HTTPS project URL into the active artifact-URL
block near the beginning of `source/CFEM_USENIX27_R28.tex`, change
`\artifacturlsetfalse` to `\artifacturlsettrue`, and run:

```bash
cd source
make submission
```

The submission target fails closed while the URL remains unset.  Deterministic
private keys included under `artifact/test_keys/` exist only for reproduction
and are explicitly unsafe for deployment.
