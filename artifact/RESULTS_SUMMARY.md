# CFEM retained results summary — R21

## Expanded external evaluation

R21 separates external methods from internal ablations.  CFEM has lower loss
than AIPO-port, ConstOPT-port, EM, and EM+BR in all nine matched controls.  Nine
LP-Grid, three LP+BD, and three VLP-CR minimum-change P1 repairs all pass exact
semantic replay; CFEM has 1.2--20.3% lower loss across those 15 rows.  The
selected AIPO-port field remains lower-utility than CFEM in all nine common
20-by-20 city rows.  Native MATLAB AIPO, PAnDA, and LR-Geo were not executed.

The internal 12-to-24 refinement policy, RT0/BDM1/RT1 spaces, adaptive mesh
choice, and K-scaling are reported only as ablations.


## Quantitative and higher-order continuous certificates

R11 retains the exact occupation-measure formulation, strong zero-normal-flux duality, and convergent P1/P0-RT0 hierarchy, and adds explicit conditional rates. Under stated near-optimal primal and dual regularity, the corrected P1/RT0 bracket is `O(h)`; a strict-slack primal interpolant has `O(h^2)` upper error. Under the additional branch-separation and mesh-alignment assumptions stated in the paper, an RT1/P1 Bernstein lower construction is also `O(h^2)`. These are conditional analytical rates, not universal smoothness claims.

The controlled exact hierarchy uses one fixed P1 cost, so the cost-interpolation correction is zero. Every endpoint is independently repaired and replayed:

| Triangles | Exact P1 upper | Exact RT0 lower | Exact BDM1 lower | Exact RT1/Bernstein lower | RT0 width | BDM1 width | RT1 width |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.749423 | 0.377943 | 0.516207 | 0.702512 | 0.371479 | 0.233215 | 0.046911 |
| 32 | 0.740939 | 0.555656 | 0.653984 | 0.722618 | 0.185283 | 0.086955 | 0.018321 |
| 128 | 0.735310 | 0.642694 | 0.705943 | 0.727219 | 0.092616 | 0.029367 | 0.008091 |

The observed RT0 orders are 1.004 and 1.000. BDM1 and RT1/Bernstein shrink faster on this instance, but the paper treats the measured orders as descriptive rather than as proofs of their conditional asymptotic rates. At 128 triangles, recorded candidate-generation times are 0.104 s for P1, 0.744 s for RT0, 0.650 s for BDM1, and 23.06 s for RT1/Bernstein.

## Higher-order city lower bounds

Exact BDM1/P1 lower certificates on the first red level give:

| Domain | BDM1 triangles | Exact BDM1 lower | Best signed upper | Width / upper | Deep RT0 triangles | Triangle saving |
|---|---:|---:|---:|---:|---:|---:|
| Manhattan | 228 | 3.418448 | 4.549605 | 24.86% | 3,648 | 93.75% |
| San Francisco | 92 | 4.623526 | 6.670797 | 30.69% | 5,888 | 98.44% |
| Washington, DC | 168 | 3.874360 | 4.928911 | 21.40% | 10,752 | 98.44% |

The Manhattan and Washington BDM1 certificates are stronger than the deepest retained RT0 values despite using far fewer elements. San Francisco is 0.030734 below its deepest RT0 lower while using 98.44% fewer triangles. These are exact feasible lower endpoints; floating discrete-optimality status remains diagnostic and is not part of the certificate.

## Direct deployment-prior population certificate

For the public Berlin 26-zone deployment prior at `epsilon = 0.8`, R11 solves the target-prior finite-node relaxation directly and repairs its maximization dual exactly:

- exact deployment-prior node lower: 27.9683145448;
- exact deployed objective: 29.1219337767;
- direct certified excess: 1.1536192319;
- preceding transferred-modulus certificate: 9.6105011615;
- preceding global Lipschitz-Wasserstein certificate: 72.6309600386.

The direct certificate is 87.98% smaller than the transferred-modulus result and 98.41% smaller than the original Wasserstein fallback. It is exact for the finite-node relaxation and valid for the continuous class because every continuous mechanism restricts to a feasible node table. It does not certify extension of every node table back to the continuous domain.

## Robust deployed-objective AIPO comparison

The independent AIPO-Direct implementation is stress-tested over four matched 8-by-8 workloads, three privacy budgets, probability floors `1e-6`, `1e-4`, and `1e-3`, and three starts (`surrogate`, `midpoint`, and `uniform`). Scalar objective, privacy-audit, and final Frank-Wolfe-gap summaries are retained for all 108 feasible runs. Complete anchor tables are retained and independently replayed for the 12 selected workload-budget mechanisms; the artifact makes no mechanism-level replay claim for the other 96 runs. Winner signs inferred from the nine scalar objective summaries per row are stable; the maximum stored final Frank-Wolfe gap is approximately `4.04e-6` and the largest stored feasible-objective spread is 3.14%.

Best-candidate CFEM reductions in deployed loss are:

| Workload | epsilon 0.2 | epsilon 0.8 | epsilon 1.6 |
|---|---:|---:|---:|
| Berlin-Tiergarten | +0.28% | +2.17% | +7.89% |
| Manhattan | +8.70% | -7.33% | -30.88% |
| San Francisco | +17.92% | +6.80% | -8.58% |
| Washington, DC | +7.70% | -4.69% | -29.90% |

Including the retained Berlin 4-by-4 rows gives ten CFEM wins and five losses. The result supports representation complementarity, not dominance.

### R14 support-policy sensitivity

The base floor/start campaign selected output `k` by the implemented rule `max_a z[a,k] > 1e-7`. R14 tests that design choice at the fixed `1e-6` positivity floor and surrogate start using maximum-anchor thresholds `1e-12`, `1e-9`, and `1e-7`, plus an all-output policy. All 48 complete mechanisms are retained and independently replayed.

| Workload | Threshold support range | All-output support | Maximum objective spread | Stable signs |
|---|---:|---:|---:|---:|
| Berlin–Tiergarten | 1–4 | 26 | 0.0014% | 3/3 |
| Manhattan | 3–8 | 8 | 0.0004% | 3/3 |
| San Francisco | 4–7 | 8 | 0.0004% | 3/3 |
| Washington, DC | 2–8 | 8 | 0.0006% | 3/3 |

All 12 matched winner signs are stable. The all-output policy still imposes the `1e-6` positivity floor, and the experiment does not prove global optimality of the nonlinear deployed objective.

The official AIPO MATLAB package was not executed. `OFFICIAL_AIPO_REPRODUCTION.md` records the DOI, official software requirements and entry points, and fail-closed acceptance criteria; the manuscript does not call the independent implementation an official reproduction.

## Exact Euclidean privacy and scale

R11 adds exact `p = 2` audits. P1 upper privacy is checked by exact squared-norm inequalities; RT0 lower norms use upward dyadic square-root enclosures. Red-1 intervals are:

| Domain | Exact lower | Exact upper | Width / upper |
|---|---:|---:|---:|
| Manhattan | 1.911285 | 4.933935 | 61.26% |
| San Francisco | 1.827646 | 7.035670 | 74.02% |
| Washington, DC | 1.724338 | 5.192803 | 66.79% |

All upper audits use 98.985% of the declared budget. The maximum archived squared-norm enclosure overestimate is below `2e-25`. These broad intervals establish implementation breadth, not near-optimality.

The retained output-alphabet study reaches `K = 128` on a 110-vertex, 159-triangle Manhattan mesh: 14,080 probability variables, 244,224 exact privacy rows, and a 66.53 s observed solve. R11 does not extrapolate this to high-dimensional production deployments.

## Rotation, transparency, fork evidence, and recovery

R11 extends the local quorum/anti-rollback policy with:

- dual-quorum key-epoch rotation binding old and new policies;
- signed, hash-chained transparency checkpoints;
- compact fork evidence from conflicting checkpoint successors; and
- quorum-signed recovery snapshots that cannot roll state backward.

Six new tests cover valid rotation, wrong-old/wrong-new quorum, rollback, checkpoint chaining, fork evidence, and stale recovery. A 1,040-byte rotation object verifies in 0.442 ms median and 0.804 ms p99; a 704-byte checkpoint verifies in 0.226 ms median and 0.348 ms p99. These are cryptographic control-plane microbenchmarks and exclude the exact semantic release audit.


## R15 matched recent baselines

The common pure-`p=1` track uses three deterministic 169-secret workloads,
16 reports, and `epsilon` in `{0.2,0.8,1.6}`.  Excess is relative to the full
finite-node LP on the same secrets and reports.

| Method | Rows | Median node-LP excess | Maximum excess | W/T/L vs CFEM | Median selected construction |
|---|---:|---:|---:|---:|---:|
| LP+BD-port | 3 | 0.4808% | 0.6899% | 3/0/0 | 4.7701 s |
| CFEM | 9 | 10.7064% | 36.7128% | 0/9/0 | 0.1924 s |
| AIPO | 9 | 17.6594% | 37.6561% | 0/0/9 | 0.0407 s |
| ConstOPT-port | 9 | 17.5965% | 38.7190% | 0/0/9 | 1.0216 s |
| EM | 9 | 40.3152% | 48.6352% | 0/0/9 | 0.0001 s |
| EM+BR | 9 | 19.4793% | 36.9023% | 0/0/9 | 0.0002 s |

At `epsilon=0.8`, complete losses are:

| Workload | Node LP | LP+BD | CFEM | AIPO | ConstOPT | EM | EM+BR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grid | 1.369932 | 1.376440 | 1.589217 | 1.640822 | 1.644136 | 1.922223 | 1.706883 |
| Corridor | 0.887505 | 0.893628 | 0.982525 | 1.044233 | 1.043675 | 1.319145 | 1.060385 |
| Bridges | 1.374846 | 1.381456 | 1.512116 | 1.612761 | 1.610789 | 1.952740 | 1.624259 |

All 12 newly retained mechanisms pass the optimizer-free exact dyadic privacy
replay.  The largest retained repaired LP+BD gap is 0.009466.  The result is
reported as mixed: LP+BD is closer to the finite-node optimum, whereas CFEM
provides a continuous, exactly audited deployed field and continuous
mechanism-specific certificate.

PAnDA and LR-Geo are source-pinned but not executed natively; no published
number is inserted as a local measurement and their different guarantee types
are not merged into the pure-mDP table.

## Negative findings retained

- City intervals remain 21.4-30.7% of the signed upper and are not near-optimality certificates.
- The quantitative rates require explicit regularity; no universal rate is claimed.
- RT1/Bernstein candidate generation is substantially more expensive than RT0 or BDM1 in the controlled study.
- AIPO-Direct is feasible and first-order checked but is not a global nonlinear optimum proof; the support audit fixes one floor/start, and the official package was not run.
- Euclidean intervals remain broad.
- The implementation remains two-dimensional, and the Python/Fraction runtime is not constant time.
- Transparency checkpoints provide publicly checkable evidence only when monitors exchange or publish checkpoints; the paper does not claim distributed consensus.


## R17 continuous-deployment and orthotope-controlled city-derived results

At epsilon 0.8, direct P1 interpolation of each LP+BD node table audits at
1.831332 times the declared budget and nearest-cell deployment is discontinuous.
After exact prior-weighted minimum-change P1 repair, CFEM has 5.19%, 4.06%, and
4.63% lower loss on Grid, Corridor, and Bridges.

Both fields are defined on the same 20-by-20 axis-aligned enclosing
orthotope for each city-derived workload; the polygon supplies the objective
points, prior, reports, and intrinsic task loss, not the privacy domain.  Exact
quantized CFEM has lower loss than the selected candidate from the retained three-start independent AIPO-port run in all nine rows.  Reductions range from 0.08% to
25.56%, with a 14.71% median and 13.78% mean.  Relative to the earlier 8-by-8
CFEM fields, the new fields improve loss by 4.2--23.5% (median 19.8%).  These
are independent-code candidate comparisons, not official AIPO MATLAB results,
nonconvex-domain AIPO executions, or claims of global nonlinear optimality.
