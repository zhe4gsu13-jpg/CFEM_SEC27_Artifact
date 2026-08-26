# Artifact refresh verification

This SEC27 upload bundle reuses the retained evidence objects and checkers from
the comprehensively verified R26 artifact.  R27 and R28 changed only the
Introduction and Abstract; no experiment, certificate, mechanism, or numeric
record changed.

For this refreshed wrapper:

- R28 source build: PASS (30 pages; main-body sentinel page 13)
- submission-guard unit tests: 5/5 PASS
- direct population certificate replay: PASS
- expanded external-baseline replay: PASS
- claim-bearing asset regeneration: 53/53 byte-identical
- transparency-policy tests: 12/12 PASS
- exact release-runtime tests: 18/18 PASS
- reviewer-facing `-port` labels regenerated in all R21 comparison figures
- complete SHA-256 manifests regenerated after packaging

The authoritative comprehensive command remains `cd artifact && make verify`.
The retained evidence set itself is unchanged from the prior 25/25
comprehensive verification.
