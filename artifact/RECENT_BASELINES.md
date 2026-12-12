# R21 external-baseline and auditing protocol

This file defines which R16/R17/R21 comparisons were executed, which algorithms were independently ported or specialized, and which official artifacts were only source-pinned. It is part of the authenticated bundle.

## Comparison policy

Results are separated by guarantee and access model:

1. **Matched pure-mDP mechanisms.** All rows use the same 169 secrets, 16 reports, prior, loss matrix, p=1 metric, and privacy budget. Finite-node methods are identified as node-only; continuous fields are re-audited after serialization.
2. **Alternative privacy definitions.** PAnDA, LR-Geo, and concentrated geo-privacy are not silently relabeled as pure continuous mDP. Their failure probability, divergence, or output-space differences remain visible.
3. **White-box versus black-box auditing.** CFEM receives the serialized field; recent auditors receive samples. Pair-oracle and pair-discovery results are reported separately.

No published plot or table was digitized into a locally measured result.


## Finite-node comparisons

The LP-Grid port (CCS 2014) uses numerical solutions of an all-pairs LP on a 7-by-7 representative grid. Its nearest-cell extension has jumps on 146–156 neighboring edges per case. The VLP-CR port (IEEE TMC 2022) reuses the numerical node-LP tables for the reduced constraint graph. No native Dantzig–Wolfe runs or exact optimum proofs are supplied. VLP-CR and LP+BD have 302–312 nonconstant edges per case.

The nine LP-Grid, three VLP-CR and three LP+BD minimum-change repairs pass the numerical semantic verifier. CFEM has 1.21–20.34% lower loss than LP-Grid repairs and 4.17–4.97% lower loss than VLP-CR repairs. The separate `make verify-controls` check verifies the P1 inequalities before and after exact row normalization.

Some archived metadata and plots use the original labels “exact P1” and “exact repair”. For these controls, the privacy cone inequalities can be checked exactly, while the stored binary64 row sums satisfy a tolerance. The exact normalized fields are constructed in memory. The archived numerical losses are preserved. The updated table generator uses “checked P1” and “repaired P1” to distinguish these fields from integer-count releases.

## Executed matched pure-mDP track

The deterministic workloads are `grid`, `corridor`, and `bridges`, each with a 13-by-13 secret grid and 16 fixed reports. Budgets are 0.2, 0.8, and 1.6.

### CFEM-Refine

`run_r16_refined_cfem.py` implements one policy selected after the R15 pilot and then frozen across all nine R16 rows:

1. solve all 16 reports on a 12-by-12 P1 mesh;
2. retain every report whose maximum serialized coefficient exceeds `1e-9`;
3. solve the restricted support on a 24-by-24 mesh;
4. restore omitted reports as exact zero columns;
5. independently replay the complete serialized field.

The `1e-10` lexicographic term only breaks LP degeneracy and is excluded from reported utility. The same mesh sizes and threshold are used for every workload and budget; there is no per-row baseline tuning.

Across the nine rows, refined CFEM has 3.91% median and 12.56% maximum excess over the full node LP. Relative to the earlier mesh, median utility improves by 6.1% (range 1.0–17.7%). It has lower loss than the independent AIPO and ConstOPT ports, EM, and EM+Bayesian remapping in all nine rows. LP+BD-port remains lower on all three epsilon=0.8 node-only rows; refined CFEM is 4.0% higher on average there.

### Other executed mechanisms

- **AIPO, USENIX Security 2026:** independent paper-faithful normalized-projective implementation, with numerical deployed-objective and continuous-slope replay. The official MATLAB package is not represented as executed.
- **LP+BD-port, based on IJCAI 2024:** deterministic 2-by-2 partition, retained master/subproblem cuts, repaired feasible upper and lower bounds, and exact node privacy replay.
- **ConstOPT-port, based on UAI 2022:** independent Algorithm-1 construction under the matched expected-loss objective. All 36 fixed candidates and nine selected tables are retained.
- **Full node LP:** finite-node lower benchmark on all 169 secrets.
- **EM and EM+Bayesian remapping:** canonical pure-mDP controls evaluated on the same objective points.

`verify_r16_expanded_baselines.py` invokes no optimizer. It replays all nine refined CFEM mechanisms with the strict semantic verifier and recomputes every aggregate from retained records.

## Definition-separated concentrated geo-privacy context

`run_r16_cgp_context.py` instantiates the CCS 2023 concentrated-geo-privacy Gaussian identity mechanism on the same bounded two-dimensional prior. The parameter rho solves the standard unit-distance conversion

```text
rho + 2*sqrt(rho*log(1/delta)) = epsilon, delta = 1e-6.
```

Projection to the bounded domain is post-processing. CFEM uses a finite-report pure p=2 field, so the reported error comparison is explicitly context under different privacy definitions and output spaces, not a same-guarantee dominance claim.

## Recent black-box auditor specializations

`run_r16_audit_baselines.py` compares a deterministic numerical scan of each serialized field with finite-alphabet specializations of:

- **Eureka**, IEEE Symposium on Security and Privacy 2024: Bayes-risk-to-delta reduction using a categorical histogram classifier and held-out Clopper–Pearson bound.
- **General-Purpose f-DP Estimation and Auditing**, USENIX Security 2025: the official critical-point decision rule and Hoeffding radius, with a categorical likelihood-ratio classifier. Source pin: `stoneboat/fdp-estimation@8da5d501f2504c692c682f0c21f56808b2aa2ff1`.
- **Privacy Audit as Bits Transmission**, USENIX Security 2025: no-interference multiple-run bit-channel specialization with a held-out categorical classifier and one-sided binomial bound.

These are controlled paper-derived categorical stress tests, not native-package or end-to-end benchmarks and not claims that the original systems accept continuous P1 fields. Each of five fields is tested at 1,000, 10,000, and 100,000 total samples, over 300 frozen trials per method/budget/case, giving 13,500 pair-oracle trials. Random cell discovery is reported separately.

## Official/source-pinned boundary

The following source identities are authenticated but their native MATLAB executions are not claimed:

- **AIPO, USENIX Security 2026:** official DOI and entry-point protocol in `OFFICIAL_AIPO_REPRODUCTION.md`.
- **PAnDA-e/p/l, ACM CCS 2025:** `paopao128/CCS-2025-PAnDA@a3dbf85686153550249e75af486038654c763af3`.
- **LR-Geo/LR-Geo-F, PoPETs 2025:** `chenxiunt/LocalRelevant_Geo-Obfuscation@d0a1f295db85889f91b6b6b08955c3bc2be8bf96`.

These artifacts require MATLAB and proprietary toolboxes unavailable in the build environment. PAnDA's probabilistic mDP and LR-Geo's high-probability cross-user protection must be reported with their failure/violation parameters in a separate guarantee-labeled table after native execution.

An official reproduction may be added only after the source archive is hashed, its native entry point runs without semantic modification, original checks reproduce within a declared tolerance, the complete mechanism is exported, and the independent checker recomputes utility and privacy from that export.


## R17 continuous-deployment comparison

`run_r17_continuous_deployment.py` starts from the three retained
`LP+BD-port` node tables at epsilon 0.8 and constructs four deployment views:
nearest cell, direct P1 interpolation, analytic uniform repair, and a
prior-weighted nodewise L1 projection into the exact P1 cone.  Nearest-cell
serving is rejected by an explicit neighboring-row jump witness.  Direct P1
interpolation preserves node utility but needs 1.831 times the declared
continuous privacy budget.  Both repaired fields are serialized and checked by
the strict semantic verifier.  The P1-TV field is a declared minimum-change
baseline, not the globally utility-optimal continuous descendant of LP+BD.
CFEM has 4.1--5.2% lower expected loss on the three retained rows.

## R17 resource-matched city comparison

`run_r17_city_refinement.py` defines CFEM and AIPO on the same 20-by-20 grid
over each city point set's axis-aligned enclosing orthotope: 441 anchors and the
same eight reports, prior, intrinsic task loss, metric, and privacy budget.  The
public polygon supplies the workload but is not the privacy domain; intrinsic
nonconvex-polygon certification is evaluated separately.  CFEM applies one solver portfolio to every
row: HiGHS-IPM receives a 15-second external wall-clock budget and dual simplex
is used only after failure or timeout.  The sole observed fallback is
Washington, DC at epsilon 1.6; the timeout and successful fallback are retained.
AIPO uses a fixed 1e-6 positivity floor and the surrogate, midpoint, and uniform
starts.  The minimum retained deployed objective is reported, without claiming
global nonlinear optimality or official MATLAB execution.  Exact quantized
CFEM has lower loss than the selected candidate from the retained three-start independent AIPO-port run in all nine rows by 0.08–25.56% (median 14.65%).

`verify_r17_claims.py` is optimizer-free and recomputes all deployment and city
claims, exact count cones, and source/paper asset identity.
