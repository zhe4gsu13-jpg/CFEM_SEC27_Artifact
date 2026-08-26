# CFEM reproducibility artifact

This artifact supports **CFEM: Quantitative Finite-Element Certificates for Metric Differential Privacy on Intrinsic Domains**.

## Authoritative verification

From the extracted submission bundle:

```bash
cd artifact
make verify
```

`make verify` is the authoritative optimizer-free gate. It checks both SHA-256 manifests, copies the authenticated bundle to a temporary directory, executes every retained checker there, regenerates all claim-bearing manuscript assets, and confirms that the original tree remains byte-identical. A shorter development check is available as `make verify-quick`; it omits explicitly marked slow replays and is not the comprehensive paper gate.


## R22 reviewer-facing baseline labels

All external methods in generated tables and figures use the form
`Method (Venue'YY)`.  The generators retain `-port`, `+P1`, source-only, and
guarantee-separation qualifiers, and `verify_paper_assets.py` checks the labeled
assets byte-for-byte.  R22 changes presentation only; all measured records and
R21 numerical conclusions are unchanged.

## R21 expanded external evaluation

R21 adds two measured external families while keeping internal CFEM variants out
of all external rankings.  `run_r21_lp_grid_deployment.py` produces nine
canonical finite-grid LP deployment ladders; `run_r21_vlp_cr_deployment.py`
produces three constraint-reduced VLP ladders.  All twelve minimum-change P1
repairs pass the exact semantic verifier.  Together with the retained LP+BD
repairs, CFEM has 1.2--20.3% lower loss across 15 exact continuously private
rows.  `verify_r21_external_baselines.py` invokes no optimizer and reconstructs
every new field, audit, objective, gain, table, and figure.

Native AIPO, PAnDA, and LR-Geo executions remain unavailable and contribute no
locally measured result.  The internal support/refinement, dual-space, adaptive,
and runtime comparisons are reported only as ablations.

## R17 continuous-deployment and city evidence

R17 retains three complete LP+BD deployment ladders and nine
orthotope-controlled city-derived comparisons.  `verify_r17_claims.py` invokes no optimizer.  It reloads the
LP+BD node tables, reconstructs direct P1 cone violations and nearest-cell jump
witnesses, runs the strict semantic verifier on both exact repairs, and checks
that CFEM has 4.1--5.2% lower loss than the declared P1 minimum-change repair.

For the city campaign it reloads all floating CFEM and AIPO fields,
reconstructs the shared 20-by-20 axis-aligned enclosing orthotope and the
polygon-derived task objective, verifies floating privacy, checks exact
shared-denominator count normalization and integer P1 cones, and recomputes the
nine utility comparisons.  Exact quantized CFEM has 0.1--25.6% lower loss
(median 14.7%) than the best retained three-start candidate from the independent
AIPO port in all 9/9 rows.  A fixed IPM-then-dual-simplex solver policy is
recorded; the Washington, DC, epsilon=1.6 IPM attempt is retained as a genuine
15-second timeout before the dual-simplex fallback.

The independently implemented AIPO optimizer is not represented as the
official MATLAB artifact, a nonconvex-polygon deployment, or a global nonlinear
optimum.  Candidate generation
is separate from the authoritative verifier.

## R16 performance, alternative-definition, and auditing evidence

R16 retains the nine two-level refined CFEM mechanisms, matched node/continuous
mechanism records, five valid/defective fields with 13,500 pair-oracle trials,
random pair-discovery records, and definition-separated concentrated
geo-privacy context.  `verify_r16_expanded_baselines.py` continues to replay
those records independently.

## AIPO evidence boundary

The floor/start campaign contains 108 feasible scalar summaries. Complete tables are retained for the 12 selected mechanisms; only those are replayed end-to-end. R14 additionally retains 48 complete support-policy mechanisms. The official AIPO MATLAB package, native Rome/London/New York preprocessing, and original entry points were not executed. `OFFICIAL_AIPO_REPRODUCTION.md` records the official protocol and conditions for an official-code claim.

## Guarantee-separated external methods

`RECENT_BASELINES.md` records the exact treatment of AIPO, PAnDA, LR-Geo, concentrated geo-privacy, LP+BD, ConstOPTMech, Eureka, General-Purpose f-DP Auditing, and Privacy Audit as Bits Transmission. Source-pinned, independently ported, paper-specialized, and locally executed evidence are never conflated.

## Exact finite-node certificate convention

Finite-node privacy factors contain transcendental exponentials. Serialized coordinates are exact binary64 dyadics and epsilon is an exact rational. The verifier proves an outward rational enclosure for each exponential using a positive Taylor sum and geometric tail and stores the smallest proved binary64 dyadic upper factor. The result is an **exact rational certificate for a rigorously outward-relaxed dyadic LP**, not an exact symbolic representation of the transcendental LP.

## Principal checkers

| Claim family | Independent checker | Retained evidence |
|---|---|---|
| R17 LP+BD continuous-deployment ladder and 20x20 city comparison | `verify_r17_claims.py` | `mechanisms/r17_deployment/`, `mechanisms/r17_city20/`, `results/r17_*` |
| R16 refined utility and exact continuous privacy | `verify_r16_expanded_baselines.py` | `mechanisms/r16_refined/`, `results/r16_*` |
| Recent auditor detection boundary | `verify_r16_expanded_baselines.py` | `mechanisms/r16_audit/`, auditor CSV/provenance records |
| Definition-separated CGP context | `verify_r16_expanded_baselines.py` | `mechanisms/r16_cgp/`, `results/r16_cgp_*` |
| R15 matched ports and source pins | `verify_r15_recent_baselines.py` | 36 ConstOPT candidates, LP+BD histories, 12 selected tables |
| Controlled P1/RT0, BDM1, RT1 hierarchy | `verify_r11_rate.py` | `certificates/r11_rate/` |
| City BDM1 lower bounds | `verify_r11_bdm1.py` | `certificates/r11_bdm1/` |
| Berlin population chain | Berlin/R10/R11 population checkers | retained Berlin and population certificates |
| AIPO floor/start and support sensitivity | R11/R14 AIPO checkers | 108 summaries, 12 selected mechanisms, 48 support mechanisms |
| Euclidean and infinity-norm certificates | `verify_r11_l2.py`, `verify_r10_norm_breadth.py` | exact retained certificates |
| Rotation, transparency, recovery, and runtime | policy/unit-test checkers invoked by `verify_submission.py` | signed fixtures and retained benchmarks |
| Displayed manuscript assets | `verify_paper_assets.py` | generated TeX/PNG assets under `source/` |

Candidate generators are separate from verification and may invoke numerical optimizers. The authoritative gate never invokes them.

## Docker

Build from the bundle root:

```bash
docker build -f artifact/Dockerfile -t cfem-r21 .
docker run --rm cfem-r21
```

## Runtime scope

The Python/Fraction runtime is an executable reference contract. It is not constant-time, side-channel hardened, a denial-of-service defense beyond declared caps, or a production consensus service. Fork detection requires eventual checkpoint comparison through gossip, logging, or an auditor.
