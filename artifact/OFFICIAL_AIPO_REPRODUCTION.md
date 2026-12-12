# Official AIPO reproduction protocol

## Scope

The CFEM comparison uses an independent AIPO implementation with normalized log-convex interpolation and feasible direct optimization on the matched workloads. The official MATLAB package was not run.

The AIPO paper identifies the official artifact by DOI `10.5281/zenodo.17851733`. For a native run, retain the downloaded archive, its exact version and every locally modified wrapper, along with their hashes.

The authors specify MATLAB R2024b with the Optimization Toolbox and Statistics and Machine Learning Toolbox. The table lists their estimated runtimes.

| Official entry point | Output scope | Paper estimate |
|---|---|---:|
| `main_2norm.m` | Main Tables 2–4 and Appendix Figures 8–10 | 37.0 h |
| `main_1norm.m` | Appendix Tables 8–10 | 36.0 h |
| `main_granularity.m` | Appendix Figure 14 | 15.0 h |
| `main_ablation_privacybudget.m` | Appendix Table 7 and Figures 11–13 | 7.5 h |

## Independent cross-check

1. Download the publisher-linked artifact and record the archive SHA-256, DOI metadata, MATLAB release, toolbox versions, operating system, and machine information.
2. Execute an unmodified official entry point on its native Rome, London, and New York inputs and reproduce at least one published table row within a declared numerical tolerance.
3. Retain the complete generated anchor tables, per-dimension privacy budgets, preprocessing outputs, convergence histories, utility-loss records, privacy diagnostics, and runtimes.
4. Export the official anchor mechanism without changing its support, normalization, cell geometry, prior, report set, or objective.
5. Independently recompute normalized deployed probabilities, continuous privacy slopes, and utility from the exported table.
6. Run CFEM on the same declared map, prior, task loss, report alphabet, privacy budget, and accounting, or state precisely why the workloads cannot be matched.
7. Label official-package results separately from the included independent matched comparison, including every preprocessing or objective mismatch.

## Reproduction checks

- The original output agrees with the published row within the predeclared tolerance.
- The official exported mechanism passes the independent normalization and privacy checker.
- All intermediate and final files are integrity-bound.
- The run records include utility, optimization time, verification time, memory, and failures under consistent accounting.
