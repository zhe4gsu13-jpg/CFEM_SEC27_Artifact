# CFEM data, computation and verification

## Reading the archive

The numbered prefixes in scripts, results and mechanism paths identify the study that produced each record. [ARTIFACT_COMMANDS.md](ARTIFACT_COMMANDS.md) lists commands for fresh solves and describes which scripts reuse existing results. [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) gives numerical comparisons.

The archive contains three different kinds of evidence.

| Evidence | What the verifier establishes |
|---|---|
| Rational certificates and integer probability counts | Exact feasibility or bounds for the represented geometry, coefficients and privacy budget |
| Floating-point fields and measured losses | Agreement with numerical tolerances for the archived arrays and objectives |
| Solver logs, search summaries and timings | Recorded runs, selected settings and diagnostic values. Successful termination alone gives no exact optimality proof. |

## Controlled workloads and deployment policies

### Finite-node inputs

The primary stage of `run_evaluation.py` produces the numerical `Grid-LP` and `Node-LP-LB` tables. The former uses a 7-by-7 grid of representatives. The latter uses adjacent-edge privacy constraints on 169 secrets. These tables are the starting points for the LP-Grid and VLP-CR deployment studies. The name `Node-LP-LB` identifies the finite-node relaxation. Its numerical objective serves as a comparison value, distinct from the repaired rational dual bound in the Berlin study.

`run_r15_recent_baselines.py` builds independent ports on Grid, Corridor and Bridges.

- ConstOPT-port applies the cited Algorithm 1 with the matched task-loss objective. Four replacement and penalty settings per case produce 36 candidate summaries. Nine selected probability tables are retained.
- LP+BD-port uses two-stage Benders decomposition with a deterministic 2-by-2 partition. Its three records include master and feasible bounds, cut histories, reconstruction changes and an input-independent uniform mixture of weight `1e-6`. The native MATLAB clustering procedure was outside the experiment.

`verify_r15_recent_baselines.py` reconstructs the losses of these 12 tables. It checks ordered adjacent-edge privacy inequalities using exact binary64 dyadics and rational lower bounds for exponentials. It also checks candidate selection, Benders histories, summary counts and source references. These edge checks apply to finite nodes. Continuous deployments require a separate audit.

### Refined CFEM fields and baseline repairs

After the R15 pilot, `run_r16_refined_cfem.py` uses one policy for the nine workload and budget combinations. It screens all reports at 12 by 12, keeps reports whose maximum coefficient exceeds `1e-9` and solves the restricted problem at 24 by 24. A `1e-10` tie-breaking term is excluded from measured utility. Omitted reports are restored as zero columns.

Each deployment script measures nearest-cell assignment and direct P1 interpolation, then constructs a uniform mixture and a prior-weighted minimum-change P1 repair. The repair objective minimizes the weighted ℓ₁ distance to the source probabilities. CFEM minimizes task loss.

| Script | Existing source | Minimum-change repairs |
|---|---|---:|
| `run_r17_continuous_deployment.py` | R15 LP+BD node tables | 3 |
| `run_r21_lp_grid_deployment.py` | Grid-LP tables on 49 representatives | 9 |
| `run_r21_vlp_cr_deployment.py` | Node-LP-LB tables on 169 secrets | 3 |

The two R21 scripts load their source arrays and solve the repair problems. VLP-CR uses the reduced constraint graph and reuses the primary numerical solution. The study includes no native Dantzig–Wolfe execution or proof of exact node optimality.

The R16, R17 and R21 replay scripts call `semantic_verifier.py` for the archived floating-point P1 fields. It checks the mesh, support, normalization, privacy cones and deployed loss with numerical tolerances. The nine refined CFEM fields and 15 ranked minimum-change repairs contain binary64 values. Treating the stored coefficients as exact dyadic rationals reveals row sums that differ slightly from one.

`make verify-controls` runs `verify_control_p1.py`. It checks every P1 cone both before and after dividing each vertex row by its exact rational sum. The normalized fields exist only in memory. This audit excludes the separate uniform mixtures.

| Fields | Stored rows with exact sum different from one | Maximum absolute row-sum error | Cones checked per pass |
|---|---:|---:|---:|
| 9 refined CFEM fields | 5,261 of 5,625 | 8.30 × 10⁻¹³ | 165,888 |
| 15 minimum-change repairs | 1,455 of 1,455 | 3.14 × 10⁻¹⁶ | 38,016 |

For a nonnegative loss `C` and maximum row-sum error `d`, the normalized loss lies between `C/(1+d)` and `C/(1−d)`. Applying these bounds to the archived decimal losses preserves all 15 pairwise rankings. The bound isolates the effect of normalization. It does not certify the rounding error in the numerical loss computation.

### Auditor experiments and concentrated geo-privacy

`run_r16_audit_baselines.py` creates one valid and four deliberately defective fields. It runs categorical versions of Eureka, General-Purpose f-DP Estimation and Auditing, and Privacy Audit as Bits Transmission. The stored pair-oracle records cover five fields, three methods, three sample budgets and 300 trials per combination. Random-cell discovery is a separate experiment. The BayBox critical-point rule and confidence radius follow `stoneboat/fdp-estimation@8da5d501f2504c692c682f0c21f56808b2aa2ff1`.

`verify_r16_expanded_baselines.py` scans the fields deterministically using floating-point arithmetic and checks trial aggregates. It also checks the conversion, projected Gaussian error bound, CFEM utility and numerical Euclidean audit in `run_r16_cgp_context.py`. The latter pairs a Gaussian identity mechanism with a unit-distance conversion at `delta = 1e-6` and a pure `p = 2` finite-report CFEM mechanism. The definitions and output spaces differ, so this comparison provides context only.

## AIPO studies

The AIPO port implements the published interpolation in Python. Its search uses the normalized projective deployed objective. The official MATLAB package, native Rome/London/New York preprocessing and original experiment entry points were never run in these studies. [OFFICIAL_AIPO_REPRODUCTION.md](OFFICIAL_AIPO_REPRODUCTION.md) describes the separate official protocol. PAnDA and LR-Geo likewise have source references only in [RECENT_BASELINES.md](RECENT_BASELINES.md) and `results/r15_recent_baseline_provenance.json`.

### 8-by-8 floor, start and support studies

`run_r11_aipo_sensitivity.py` tests three floors and three starts for four workloads at three budgets. Each start allows up to 20 iterations. `verify_r11_aipo_sensitivity.py` checks 108 scalar summaries and recomputes the objective, support and privacy bounds for the 12 selected tables. The other 96 runs retain summaries only.

The base support rule is `max_a z[a,k] > 1e-7`. `run_r14_aipo_support_sensitivity.py` fixes the floor at `1e-6` and uses the surrogate start. It tests thresholds of `1e-12`, `1e-9` and `1e-7` plus an all-output policy. `verify_r14_aipo_support_sensitivity.py` checks all 48 complete tables, including their support, normalization, privacy slopes, losses and rankings.

### 20-by-20 U.S. city comparisons

`run_r17_city_refinement.py` runs CFEM and AIPO in separate processes. The AIPO search uses one floor of `1e-6`, three starts and a 12-iteration cap per start. CFEM uses HiGHS-IPM first, then dual simplex on failure or timeout. The Washington, DC run at `epsilon = 1.6` records a 15-second IPM timeout and a successful fallback. Different search settings across resolutions limit attribution of the ranking changes to the mesh alone.

The archive includes the floating-point CFEM fields, quantized count files, selected AIPO tables, three-start summaries and solver records. `verify_r17_claims.py` reconstructs the enclosing rectangles and checks the shared-denominator CFEM counts and P1 cones exactly. It evaluates loss and the selected AIPO privacy bounds numerically. The selected candidate has the lowest stored objective among the three starts. Global optimality and equivalence to native MATLAB outputs remain unestablished.

## Certificate studies

| Generator | Checker | Quantities checked |
|---|---|---|
| `run_r11_rate_study.py` | `verify_r11_rate.py` | Controlled P1, RT0, BDM1 and RT1/Bernstein bounds, including primal cones, normal traces, polynomial residuals and objectives |
| `run_r11_bdm1_hierarchy.py` | `verify_r11_bdm1.py` | Six city BDM1 candidates, edge moments, affine residuals, lower objectives and comparisons to signed P1 upper and retained RT0 lower bounds |
| `run_r11_l2_certificates.py` | `verify_r11_l2.py` | Squared P1 inequalities, RT0 normal continuity, upward dyadic square-root bounds, repaired multipliers and objectives |
| `run_r11_direct_population_certificate.py` | `verify_r11_population.py` | Berlin source data, outward privacy factors, dual reduced costs, lower bound, deployed loss and prior-transfer comparisons |

The controlled cost is P1 on the base mesh. Its subdivisions incur zero cost-interpolation correction. For Berlin, each admissible continuous mechanism restricts to a feasible table for the relaxed node LP. The verifier proves outward enclosures of exponential factors using a positive Taylor sum and a geometric tail bound. The rational dual then gives a lower bound for the continuous class. This argument only requires the restriction from continuous to finite-node mechanisms.

## Data sources and runtime

The U.S. studies use transformed administrative boundaries and deterministic geometry-derived tasks and priors. These data contain no measured individual mobility traces. The city utility comparisons use enclosing rectangles. The polygonal certificate studies use single exterior boundaries without holes. Berlin uses the archived Berlin–Tiergarten TNTP network, aggregate origin–destination table and zone coordinates.

`r11_transparency_policy.py` defines key rotation, transparency checkpoints, fork evidence and recovery objects. `test_r11_transparency_policy.py` exercises old and new quorums, epoch monotonicity, predecessor links, conflicting successors and recovery. The deterministic Ed25519 keys are public test fixtures. Deployment requires trusted verification code, durable local state, the assumed signing quorum and uniform operating-system randomness. Monitors must exchange checkpoints to detect forks.

`run_r11_transparency_benchmark.py` records cryptographic verification costs separately from semantic release checks. All timings describe the recorded machines and runs. They can vary with hardware, numerical libraries and solver behavior.

## Integrity and coverage

`artifact/MANIFEST.sha256` lists artifact files except itself. The root `SHA256SUMS.txt` lists the repository files, including the artifact manifest, except itself. Both exclude version-control metadata and the caches and temporary suffixes listed in `generate_manifests.py`.

`make verify` checks the manifests and runs the 25 components in `verify_submission.py` inside a temporary copy. Some components import common routines from generation modules. The checks do not rerun numerical optimizers. The asset component byte-compares the 58 selected TeX and PNG files matched by `verify_paper_assets.py`. The component does not compare generated PDFs or rebuild the manuscript. The separate normalized control audit and optional source-geometry replay are described in the [README](README.md).
