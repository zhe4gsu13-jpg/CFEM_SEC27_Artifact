# Official AIPO reproduction protocol

## Status and evidence boundary

The included CFEM comparison is an independent implementation of AIPO's normalized log-convex deployed representation followed by feasible direct optimization on matched CFEM workloads. It does **not** claim that the official AIPO MATLAB package was executed.

The official paper identifies artifact DOI `10.5281/zenodo.17851733`. Before any official-package result is reported, the downloaded archive, exact version, and every locally modified wrapper must be hashed and retained.

The official paper states that its experiments use MATLAB R2024b with the Optimization Toolbox and Statistics and Machine Learning Toolbox. Its named entry points and estimated runtimes are:

| Official entry point | Claimed output scope | Paper estimate |
|---|---|---:|
| `main_2norm.m` | Main Tables 2–4 and Appendix Figures 8–10 | 37.0 h |
| `main_1norm.m` | Appendix Tables 8–10 | 36.0 h |
| `main_granularity.m` | Appendix Figure 14 | 15.0 h |
| `main_ablation_privacybudget.m` | Appendix Table 7 and Figures 11–13 | 7.5 h |

This bundle was built without MATLAB or a compatible official execution path. No official utility value, runtime, privacy-violation statistic, or exported mechanism is inferred from unexecuted code.

## Required clean-room cross-check

An official-code claim may be added only after all of the following are completed:

1. download the publisher-linked artifact and record the archive SHA-256, DOI metadata, MATLAB release, toolbox versions, operating system, and machine information;
2. execute an unmodified official entry point on its native Rome, London, and New York inputs and reproduce at least one published table row within a declared numerical tolerance;
3. retain the complete generated anchor tables, per-dimension privacy budgets, preprocessing outputs, convergence histories, utility-loss records, privacy diagnostics, and runtimes;
4. export the official anchor mechanism without changing its support, normalization, cell geometry, prior, report set, or objective;
5. independently recompute normalized deployed probabilities, continuous privacy slopes, and utility from the exported table;
6. run CFEM on the same declared map, prior, task loss, report alphabet, privacy budget, and accounting, or state precisely why an apples-to-apples conversion is impossible; and
7. label official-package results separately from the included independent matched comparison, including every preprocessing or objective mismatch.

## Acceptance criteria

The official reproduction is accepted only when:

- the original output agrees with the published row within the predeclared tolerance;
- the official exported mechanism passes the independent normalization and privacy checker;
- all intermediate and final files are integrity-bound; and
- the manuscript reports utility, optimization time, verification time, memory, and failures under consistent accounting.

No current manuscript claim depends on an unexecuted official-code result.
