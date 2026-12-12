# CFEM results and evidence

Lower loss indicates better utility. Each relative reduction below uses `100 × (1 − CFEM loss / comparator loss)`. Exact certificate endpoints are rounded for display. [PROVENANCE.md](PROVENANCE.md) describes the checks behind each result.

## Continuous deployment on controlled workloads

On Grid, Corridor and Bridges, the refined CFEM field has lower loss than AIPO-port, ConstOPT-port, EM and EM+BR in each of the nine matched cases. Its median excess above the numerical finite-node LP reference is 3.91%. The refinement uses a 12-by-12 support screen and a 24-by-24 solve. The [external summary](results/r21_external_summary.csv) reports wins, ties and losses from CFEM’s perspective.

The 15 finite-node comparisons use a separate deployment policy. Direct P1 interpolation exceeds the privacy budget in each case. The repair LP minimizes prior-weighted absolute probability changes, while CFEM optimizes task loss. The resulting rankings depend on this choice of repair.

| Comparator after minimum-change P1 repair | Cases with lower CFEM loss | Reduction in loss | Evidence |
|---|---:|---:|---|
| LP-Grid | 9/9 | 1.21–20.34% | [Deployment records](results/r21_lp_grid_deployment.csv) |
| LP+BD | 3/3 | 4.06–5.19% | [Deployment records](results/r17_continuous_deployment.csv) |
| VLP-CR | 3/3 | 4.17–4.97% | [Deployment records](results/r21_vlp_cr_deployment.csv) |

At `epsilon = 0.8`, direct P1 interpolation of each LP+BD table uses approximately 1.831332 times the declared budget. Nearest-cell deployment is discontinuous. Against the minimum-change repairs, CFEM reduces loss by 5.19% on Grid, 4.06% on Corridor and 4.63% on Bridges. The records also include input-independent uniform mixing.

The nine refined CFEM fields and 15 minimum-change repairs store binary64 coefficients. These losses come from numerical evaluation. The standard replay uses tolerances for row sums, privacy and loss. The separate `make verify-controls` check verifies P1 cones exactly before and after rational row normalization. The resulting bounds on the change in loss preserve all 15 rankings using the archived loss values. None of these checks proves that the numerical solver found an exact LP optimum.

## City and Berlin comparisons with the AIPO port

The independent implementation uses the published interpolation and searches over the deployed objective. Within each U.S. city comparison both methods share the same enclosing rectangle, grid, reports, privacy budget, prior and task loss. The polygon supplies the task data. The separate polygonal city certificates below address a different problem.

Positive percentages favor CFEM. Negative percentages favor AIPO. Each row compares CFEM to the best retained AIPO candidate for that workload and budget.

| Workload | Grid | epsilon 0.2 | epsilon 0.8 | epsilon 1.6 |
|---|---:|---:|---:|---:|
| Manhattan | 8 × 8 | +8.70% | −7.33% | −30.88% |
| Manhattan | 20 × 20 | +14.71% | +14.65% | +0.08% |
| San Francisco | 8 × 8 | +17.92% | +6.80% | −8.58% |
| San Francisco | 20 × 20 | +25.30% | +25.56% | +10.17% |
| Washington, DC | 8 × 8 | +7.70% | −4.69% | −29.90% |
| Washington, DC | 20 × 20 | +11.59% | +18.49% | +3.49% |
| Berlin–Tiergarten | 8 × 8 | +0.28% | +2.17% | +7.89% |

- **[8-by-8 study](results/r11_aipo_sensitivity.csv).** AIPO has lower loss in five of the nine U.S. city cases. The search uses three floors (`1e-6`, `1e-4`, `1e-3`), three starts (surrogate, midpoint and uniform) and up to 20 iterations per start. Including Berlin, the archive contains 108 scalar summaries and the 12 selected tables. Only the selected tables support end-to-end replay. The winning method stays the same across the nine summaries per case. The largest stored final Frank–Wolfe gap is about `4.04e-6`. The largest feasible objective spread is 3.14%.
- **[20-by-20 study](results/r17_city20.csv).** CFEM has lower loss in all nine cases. The reduction ranges from 0.08% to 25.56%, with a **14.65% median** and 13.78% mean. The AIPO search uses one floor (`1e-6`), the same three starts and up to 12 iterations per start. The verifier checks the integer CFEM counts, shared denominator and P1 cones exactly. It evaluates losses and the selected AIPO table numerically. CFEM loss falls by 4.2–23.5% relative to its own 8-by-8 results, with a median reduction of 19.8%.

The differing search settings prevent attributing the change in rankings solely to mesh resolution. The official AIPO MATLAB package was never executed in these studies. The results compare feasible candidates and leave global nonlinear optimality open.

### Support selection at 8 by 8

The original support rule keeps report `k` when `max_a z[a,k] > 1e-7`. A separate study holds the floor at `1e-6` and uses the surrogate start. It checks maximum-anchor thresholds of `1e-12`, `1e-9` and `1e-7`, plus all outputs. All 48 complete tables are archived and checked. The winning method stays the same across the four policies in all 12 cases.

| Workload | Threshold support range | All-output support | Maximum objective spread | Stable signs |
|---|---:|---:|---:|---:|
| Berlin–Tiergarten | 1–4 | 26 | 0.0014% | 3/3 |
| Manhattan | 3–8 | 8 | 0.0004% | 3/3 |
| San Francisco | 4–7 | 8 | 0.0004% | 3/3 |
| Washington, DC | 2–8 | 8 | 0.0006% | 3/3 |

## Controlled continuous certificates

The controlled hierarchy uses one fixed P1 cost, so its cost-interpolation correction is zero. Independent checks establish feasibility of each endpoint.

| Triangles | Exact P1 upper | Exact RT0 lower | Exact BDM1 lower | Exact RT1/Bernstein lower | RT0 width | BDM1 width | RT1 width |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.749423 | 0.377943 | 0.516207 | 0.702512 | 0.371479 | 0.233215 | 0.046911 |
| 32 | 0.740939 | 0.555656 | 0.653984 | 0.722618 | 0.185283 | 0.086955 | 0.018321 |
| 128 | 0.735310 | 0.642694 | 0.705943 | 0.727219 | 0.092616 | 0.029367 | 0.008091 |

At 128 triangles, the BDM1 and RT1 gaps are 4.0% and 1.1% of the upper bound. Candidate generation took 0.104 s for P1, 0.744 s for RT0, 0.650 s for BDM1 and 23.06 s for RT1/Bernstein. The observed RT0 orders are 1.004 and 1.000.

For a verified interval `[L,U]`, the remaining possible improvement is at most `U − L`, or `(U − L)/U` relative to a positive upper bound. The analytical `O(h)` width requires the paper’s near-optimal primal and dual regularity conditions. The `O(h²)` upper result uses a strict-slack primal interpolant. The RT1/Bernstein lower result needs further branch separation and mesh alignment. Observed orders alone cannot verify those assumptions or predict the runtime needed for a target width.

## City lower bounds on polygonal domains

The first red refinement gives the following BDM1/P1 lower certificates.

| Domain | BDM1 triangles | Exact BDM1 lower | Best signed upper | Width / upper | Deep RT0 triangles | Triangle saving |
|---|---:|---:|---:|---:|---:|---:|
| Manhattan | 228 | 3.418448 | 4.549605 | 24.86% | 3,648 | 93.75% |
| San Francisco | 92 | 4.623526 | 6.670797 | 30.69% | 5,888 | 98.44% |
| Washington, DC | 168 | 3.874360 | 4.928911 | 21.40% | 10,752 | 98.44% |

Manhattan and Washington improve on the deepest retained RT0 lower bound. San Francisco falls 0.030734 below that bound while using 98.44% fewer triangles. These counts quantify mesh savings. The total cost of reaching a tight city interval remains unknown. Interval width limits the optimality claim without affecting the verified privacy of the released field.

## Direct deployment-prior population certificate

For the public Berlin 26-zone prior at `epsilon = 0.8`, the [direct certificate](results/r11_direct_population_certificate.csv) uses a repaired rational dual of a finite-node relaxation with outward-rounded privacy factors.

| Quantity | Value |
|---|---:|
| Certified node lower bound | 27.9683145448 |
| Deployed objective | 29.1219337767 |
| Certified excess | 1.1536192319 |
| Transferred-modulus excess bound | 9.6105011615 |
| Global Lipschitz–Wasserstein excess bound | 72.6309600386 |

The direct excess bound is **88.00% smaller** than the transferred-modulus bound and 98.41% smaller than the Wasserstein bound. It limits improvement to about 4.0% of deployed loss. Every admissible continuous mechanism restricts to a feasible node table, which makes this lower bound valid for the continuous class. A feasible node table can still lack a private continuous extension.

## Euclidean privacy and scale

For `p = 2`, the P1 verifier checks squared norms exactly. The RT0 verifier bounds square roots from above using dyadic rationals. The first red refinement gives these intervals.

| Domain | Exact lower | Exact upper | Width / upper |
|---|---:|---:|---:|
| Manhattan | 1.911285 | 4.933935 | 61.26% |
| San Francisco | 1.827646 | 7.035670 | 74.02% |
| Washington, DC | 1.724338 | 5.192803 | 66.79% |

All upper audits use about 98.985% of the budget. The maximum archived squared-norm enclosure overestimate is below `2e-25`. The broad intervals leave substantial uncertainty about optimality.

The output-alphabet study reaches `K = 128` on a Manhattan mesh with 110 vertices and 159 triangles. The solve involved 14,080 probability variables and 244,224 privacy rows and took 66.53 s. The runtime implementation is two-dimensional. The study does not establish scalability to higher dimensions or domains with holes.

## Earlier finite-node comparison

The [R15 pilot](results/r15_matched_summary.csv) uses the earlier CFEM field, before support refinement, on three 169-secret workloads with 16 reports and `p = 1`. The budgets are 0.2, 0.8 and 1.6. Excess is measured against the numerical node LP on the same secrets and reports. In this table W/T/L counts each method’s wins, ties and losses against that earlier CFEM field.

| Method | Rows | Median node-LP excess | Maximum excess | W/T/L vs CFEM | Median selected construction |
|---|---:|---:|---:|---:|---:|
| LP+BD-port | 3 | 0.4808% | 0.6899% | 3/0/0 | 4.7701 s |
| CFEM | 9 | 10.7064% | 36.7128% | 0/9/0 | 0.1924 s |
| AIPO | 9 | 17.6594% | 37.6561% | 0/0/9 | 0.0407 s |
| ConstOPT-port | 9 | 17.5965% | 38.7190% | 0/0/9 | 1.0216 s |
| EM | 9 | 40.3152% | 48.6352% | 0/0/9 | 0.0001 s |
| EM+BR | 9 | 19.4793% | 36.9023% | 0/0/9 | 0.0002 s |

The pilot recorded the following losses at `epsilon = 0.8`.

| Workload | Node LP | LP+BD | CFEM | AIPO | ConstOPT | EM | EM+BR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grid | 1.369932 | 1.376440 | 1.589217 | 1.640822 | 1.644136 | 1.922223 | 1.706883 |
| Corridor | 0.887505 | 0.893628 | 0.982525 | 1.044233 | 1.043675 | 1.319145 | 1.060385 |
| Bridges | 1.374846 | 1.381456 | 1.512116 | 1.612761 | 1.610789 | 1.952740 | 1.624259 |

The nine selected ConstOPT and three LP+BD tables pass exact dyadic checks of adjacent-edge privacy inequalities. The largest retained repaired LP+BD gap is 0.009466. LP+BD achieves lower node loss than the earlier CFEM field in its three cases. Deployment after continuous P1 repair is a separate comparison. PAnDA and LR-Geo have source references only and use different privacy guarantees.

## Rotation, transparency and recovery

Six tests cover dual-quorum key rotation, incorrect old and new quorums, rollback, checkpoint chaining, fork evidence and stale recovery. The median verification time for a 1,040-byte rotation is 0.442 ms (p99 0.804 ms). For a 704-byte checkpoint the median is 0.226 ms (p99 0.348 ms). These measurements exclude the semantic release audit. Monitors must exchange or publish checkpoints to detect forks. The reference runtime offers no constant-time or distributed consensus guarantee.
