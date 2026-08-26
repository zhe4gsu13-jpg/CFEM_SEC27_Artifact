# Provenance and integrity — R21


## R21 expanded external-baseline lineage

`run_r21_lp_grid_deployment.py` solves the canonical all-pair finite-grid node
LP on the frozen 7-by-7 representatives, then applies the same nearest, direct
P1, and prior-weighted minimum-change P1 deployment ladder used for other
finite-node comparators.  `run_r21_vlp_cr_deployment.py` solves the
constraint-reduced finite-node VLP formulation exactly on the 169-secret
matched graphs; this is not represented as the native Dantzig--Wolfe runtime.

`verify_r21_external_baselines.py` imports no optimizer.  It reloads all nine
LP-Grid and three VLP-CR records, invokes the strict semantic verifier on every
repair, recomputes losses and privacy ratios, checks the 1.2--20.3% gain range,
and verifies the generated R21 assets.  Native MATLAB methods remain
source-pinned only and no published number is inserted as a local measurement.

## R11 certificate lineage

The R11 upper and lower endpoints are produced by candidate generators and accepted only by separate exact verifiers. Floating solver objectives, termination messages, and reported optimality gaps are diagnostic. A paper endpoint is claimed only after reconstruction from archived geometry, coefficients, and exact arithmetic.

`run_r11_rate_study.py` produces the controlled P1, RT0, BDM1, and RT1/Bernstein candidates. `verify_r11_rate.py` reconstructs every primal cone, normal trace, polynomial residual condition, exact repair, and objective. The declared controlled cost is P1 on the base mesh, so its subdivisions have zero cost-interpolation correction.

`run_r11_bdm1_hierarchy.py` proposes six city BDM1 candidates. `verify_r11_bdm1.py` reconstructs edge moments, cell fields, P1 multipliers, every affine residual vertex, exact objective, and comparison with separately signed P1 uppers and retained RT0 records. The archived claim is exact feasibility, not global solution of the floating BDM1 LP.

## Direct deployment-prior lower bound

`run_r11_direct_population_certificate.py` builds the Berlin 26-node target-prior relaxation. Its certificate stores the node table, metric-privacy inequalities, and the repaired LP dual. `verify_r11_population.py` recomputes the exact deployment objective, exact dual reduced costs, node lower bound, and comparisons with the earlier transfer and Wasserstein routes. The lower is valid for the unrestricted continuous class because restrictions of continuous mechanisms are node-feasible; no converse extension claim is made.

## AIPO comparison lineage and official-artifact boundary

`run_r11_aipo_sensitivity.py` starts from the independently implemented published construction and performs feasible direct optimization of the normalized-projective deployed objective. It crosses three probability floors and three starts for every one of twelve matched 8-by-8 workload/budget rows. The archive retains scalar objective, privacy-audit, and final Frank-Wolfe-gap summaries for all 108 runs, plus a complete anchor table for the selected mechanism in each of the 12 rows. `verify_r11_aipo_sensitivity.py` imports no optimizer: it validates all 108 summary vectors and independently recomputes feasibility, continuous privacy slopes, deployed objective, and active support only for the 12 complete selected mechanisms. Winner signs are inferred from the retained scalar objective summaries.

The base campaign's implemented support rule is `max_a z[a,k] > 1e-7`. The selected-table verifier reconstructs the exact nonzero stored columns rather than using an unrelated replay threshold. `run_r14_aipo_support_sensitivity.py` separately evaluates thresholds `1e-12`, `1e-9`, and `1e-7` plus an all-output policy at the fixed `1e-6` positivity floor and surrogate start. It stores 12 archives containing 48 complete mechanisms. `verify_r14_aipo_support_sensitivity.py` imports no optimizer and reconstructs support membership, normalization, anchor privacy, deployed objective, continuous slope, and winner sign for every mechanism.

The official AIPO MATLAB package, its native Rome/London/New York preprocessing, and its original experiment entry points were not executed in this build environment. They are neither redistributed nor silently represented by the Python implementation. `OFFICIAL_AIPO_REPRODUCTION.md` records the artifact DOI, official MATLAB/toolbox requirements and script names, a clean-room protocol, and the conditions under which an official-code comparison may be claimed.

## Exact Euclidean lineage

`run_r11_l2_certificates.py` proposes `p = 2` city mechanisms and dual fluxes. `verify_r11_l2.py` checks P1 privacy using exact squared inequalities, reconstructs RT0 fields and normal continuity, rounds each square root upward to a dyadic enclosure, repairs each cell multiplier downward, and recomputes the exact lower and upper objectives. The source polyhedral LP is only a candidate generator.

## Rotation, transparency, and recovery lineage

`r11_transparency_policy.py` defines canonical policy-rotation, checkpoint, fork-evidence, and recovery objects. The test policy uses deterministic Ed25519 keys marked unsafe for deployment. `test_r11_transparency_policy.py` verifies old-policy and new-policy quorums, epoch monotonicity, predecessor binding, checkpoint chains, conflicting-successor evidence, and rollback-safe recovery. `run_r11_transparency_benchmark.py` records cryptographic verification costs separately from the retained exact semantic audit.

The threat model assumes honest nonconflicting signatures from the required quorum, trusted verifier code and durable local state, and uniform operating-system randomness. It does not assume a public log exists automatically; publication and monitor gossip are deployment obligations.

## Retained lineage

The R10 strong-duality hierarchy, `p = infinity` certificates, transfer modulus, AIPO records, quorum release policy, and the retained R9/R8 controlled regressions are all reached through the single authoritative `make verify` gate. Earlier manuscript drafts and internal review material are not distributed in this submission bundle.

## Data provenance

The city studies use transformed public administrative boundaries and deterministic geometry-derived priors/tasks. Berlin uses the retained Berlin-Tiergarten TNTP network, aggregate origin-destination table, and zone coordinates. These data exercise geometry and certification; the U.S. city workloads are not described as human mobility traces.

## Environment and timing

Archived environment records include Python version, kernel, architecture, visible CPU and memory. All retained times are observed engineering measurements, not machine-independent complexity claims. The authoritative verifier reports pass/fail status and deliberately avoids authenticating a machine-specific aggregate wall-clock claim.


## R15 recent-baseline lineage

`run_r15_recent_baselines.py` is optimizer-bearing candidate generation.  It
reuses the deterministic 169-secret matched workloads and writes all raw
candidate summaries, selected complete probability tables, LP+BD cut histories,
and provenance records before manuscript assets are generated.

`ConstOPT-port` is an independent implementation of the cited Algorithm-1
construction under the matched expected task-loss objective.  Four declared
replacement/penalty configurations are run for every workload/budget row; the
archive retains all 36 candidates and the nine minimum-loss candidates.  It is
not represented as the authors' native implementation or objective.

`LP+BD-port` is an independent two-stage Benders implementation with a
deterministic 2-by-2 partition.  The retained master lower and feasible upper
bounds, cuts, reconstruction delta, and `1e-6` input-independent uniform repair
are recorded.  It is not represented as the official MATLAB k-medoids/k-DV
implementation.

`verify_r15_recent_baselines.py` invokes no optimizer.  It reloads the 12 new
probability tables, reconstructs every expected loss, verifies all ordered
adjacent-edge inequalities using exact binary64 dyadics and rational lower
bounds for exponentials, checks ConstOPT selection from all 36 candidates,
checks each Benders history and final gap, and recomputes the aggregate
win/tie/loss rows used by the paper.

The PAnDA and LR-Geo repositories are source-pinned in
`results/r15_recent_baseline_provenance.json` and `RECENT_BASELINES.md`.  Their
MATLAB/toolbox executions were unavailable and no native output is claimed.
Their probabilistic/high-probability guarantees are kept outside the pure-mDP
performance table.

## Integrity manifests

- `artifact/MANIFEST.sha256` covers artifact files except the manifest itself.
- root `SHA256SUMS.txt` covers the finalized distributable tree except itself.
- certificate and mechanism records carry or are checked against SHA-256 identifiers.

## R16 refined-mechanism lineage

`run_r16_refined_cfem.py` is optimizer-bearing candidate generation. The policy was selected after the R15 pilot, then frozen uniformly across all three workloads and three budgets: a 12-by-12 all-report screen, `1e-9` maximum-coefficient support threshold, and 24-by-24 restricted-support solve. The same policy is used in every row and no workload-specific or budget-specific baseline tuning is performed. A `1e-10` lexicographic term removes HiGHS degeneracy but is excluded from the archived utility. Omitted reports are restored as exact zero columns before final serialization.

Each retained mechanism is passed to `semantic_verifier.verify_file`, which reconstructs exact binary64 dyadics, mesh geometry, row normalization, global P1 privacy cones, active support, and deployed expected loss. `verify_r16_expanded_baselines.py` recomputes the full-node-LP excess and all win/tie/loss summaries from retained records.

## R16 recent-auditor lineage

`run_r16_audit_baselines.py` creates one valid field and four explicit defective P1 fields, then runs frozen categorical specializations of Eureka, General-Purpose f-DP Estimation and Auditing, and Privacy Audit as Bits Transmission. The artifact records the access boundary: these are paper-defined finite-alphabet specializations, not claims that the original end-to-end packages accept CFEM files. Pair-oracle and random-cell discovery are distinct experiments. Every seed, sample budget, trial count, confidence calculation, exact field, and aggregate is retained.

The BayBox critical-point rule and confidence radius are pinned to `stoneboat/fdp-estimation@8da5d501f2504c692c682f0c21f56808b2aa2ff1`. Exact CFEM replay scans the serialized field deterministically and does not sample.

## R16 concentrated-geo-privacy context

`run_r16_cgp_context.py` instantiates a canonical Gaussian identity mechanism under the CCS 2023 concentrated-geo-privacy definition and projects outputs onto the bounded domain. It solves the declared rho-to-(epsilon,delta) conversion with `delta=1e-6`. The corresponding CFEM rows use pure p=2 finite-report mDP. `verify_r16_expanded_baselines.py` checks the conversion, projection bound, CFEM utility, and exact Euclidean privacy. The provenance record explicitly marks this as a definition-separated context study rather than a same-guarantee dominance claim.


## R17 deployment and city lineage

`run_r17_continuous_deployment.py` is optimizer-bearing candidate generation.
It retains the source LP+BD tables, explicit nearest-cell witnesses, direct P1
audits, analytic uniform mixtures, and exact serialized P1-TV repairs.
`verify_r17_claims.py` reconstructs those quantities without invoking an
optimizer and checks each repair with `semantic_verifier.py`.

`run_r17_city_refinement.py` separates CFEM and AIPO components into fresh
processes.  CFEM uses the same IPM-then-dual-simplex fallback rule in every row;
the archived Washington, DC epsilon=1.6 record includes the observed 15-second
IPM timeout and the successful dual-simplex fallback.  The archive retains
floating CFEM fields, shared-denominator exact count files, all AIPO anchor
tables, three-start summaries, solver records, and complete merged rows.
`verify_r17_claims.py` reconstructs the common geometry, utilities, continuous
audits, exact integer cones, and all manuscript aggregates.
