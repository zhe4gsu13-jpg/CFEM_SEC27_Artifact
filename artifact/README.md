# CFEM reproducibility artifact

**CFEM: Quantitative Finite-Element Certificates for Metric Differential Privacy on Intrinsic Domains**

## Verify the archive

Keep the repository together. The checks read both `artifact/` and `source/` and verify the file list at the repository root. Start in a clean checkout and create the Python environment **outside** it. These commands use Python 3.13 and Make in a POSIX shell. The recorded interpreter is Python 3.13.5.

```bash
python3.13 -m venv ../cfem-venv
. ../cfem-venv/bin/activate
cd artifact
python -m pip install -r requirements.txt
make verify
make verify-controls
```

| Command | Coverage |
|---|---|
| `make verify` | Checks both SHA-256 manifests, runs 25 checks in a temporary copy, then checks the original tree again. Look for `"overall_status": "PASS"`. |
| `make verify-controls` | Separate exact rational check of the nine refined CFEM controls and 15 minimum-change P1 repairs before and after row normalization. |
| `make verify-quick` | Runs 22 checks. Skips the R10 RT0 hierarchy, R9 full replay and main-body scaling, control and runtime checks. |
| `make verify-source-geometry` | Optional reconstruction of the archived city polygons. Install `requirements-source-geometry.txt` first. |

The 25 checks evaluate archived mechanisms, certificates, measurements and runtime tests without rerunning optimizers. Some checkers import shared routines from generation modules. The asset check regenerates and byte-compares 58 selected TeX and PNG files listed by the patterns in `verify_paper_assets.py`. Its scope excludes PDFs and the full manuscript build.

For a container run of the 25 checks, start at the repository root.

```bash
docker build -f artifact/Dockerfile -t cfem .
docker run --rm cfem
```

See [ARTIFACT_COMMANDS.md](ARTIFACT_COMMANDS.md) for fresh solves, cached results and optional PyTorch dependencies. Generators write into the working tree. Run them in a separate copy.

## What the checks establish

**Refined controls and repaired baselines.** The nine CFEM controls use a 12-by-12 support screen followed by a 24-by-24 solve. Their archived binary64 probability fields and the repaired baselines pass `semantic_verifier.py` with declared numerical tolerances. Some stored row sums differ from one in exact arithmetic. The separate `make verify-controls` check interprets the coefficients as rationals, checks the P1 privacy cones before and after exact row normalization, then bounds the change in loss using the archived values. This leaves the archived files unchanged. Solver termination and feasibility checks alone do not establish exact LP optimality.

CFEM has 1.21–20.34% lower loss than the 15 prior-weighted minimum-change repairs across nine LP-Grid, three LP+BD and three VLP-CR comparisons. The repair minimizes changes to probabilities while CFEM minimizes task loss. These rankings apply to this deployment policy. The uniform mixtures are separate alternatives.

**City comparisons.** The nine 20-by-20 CFEM releases use integer counts with a shared denominator. `verify_r17_claims.py` checks normalization and P1 privacy cones exactly. It recomputes the losses and checks the independent AIPO port numerically. Each comparison uses a common enclosing rectangle with polygon-derived tasks. The separate city lower-bound studies use polygonal domains.

| Three cities × three privacy budgets | AIPO search per workload and budget | Lower deployed loss |
|---|---|---|
| 8-by-8 | Three floors, three starts per floor, up to 20 iterations per start | CFEM in 4 cases, AIPO in 5 |
| 20-by-20 | Floor `1e-6`, three starts, up to 12 iterations per start | CFEM in 9 cases, with a median loss reduction of 14.65% |

The search settings also vary across resolutions. The comparison cannot isolate the effect of mesh size. The 8-by-8 study includes Berlin as a fourth workload, giving 108 run summaries and 12 selected mechanisms for end-to-end checks. A separate support study retains 48 complete mechanisms. The official AIPO MATLAB package was never run in these studies. Global optimality of the nonlinear search remains open.

**Certificates.** For the Berlin population lower bound, the verifier encloses each exponential outward using a rational Taylor sum and a geometric tail bound. It checks a rational dual certificate for the resulting relaxed finite-node LP. This gives a valid lower bound for the continuous class. The exact P1 upper and RT0, BDM1 and RT1 lower checks use archived coefficients and geometry. The interval width measures the remaining uncertainty about optimality.

## Evidence and checkers

| Evidence | Main checker or entry point |
|---|---|
| Refined CFEM, five auditor test fields, 13,500 pair-oracle trials and concentrated geo-privacy context | `verify_r16_expanded_baselines.py` |
| LP+BD deployment and city count releases | `verify_r17_claims.py` |
| LP-Grid and VLP-CR repairs | `verify_r21_external_baselines.py` |
| ConstOPT and LP+BD finite-node ports | `verify_r15_recent_baselines.py` |
| AIPO starts, floors and support policies | `verify_r11_aipo_sensitivity.py`, `verify_r14_aipo_support_sensitivity.py` |
| Controlled hierarchy and city BDM1 bounds | `verify_r11_rate.py`, `verify_r11_bdm1.py` |
| Berlin population certificate | `verify_r11_population.py` |
| Euclidean and infinity-norm certificates | `verify_r11_l2.py`, `verify_r10_norm_breadth.py` |
| Rotation, transparency, recovery and runtime tests | `CHECKS` in `verify_submission.py` |

[RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) reports the numerical results. [PROVENANCE.md](PROVENANCE.md) traces data and solver outputs to the checks. [RECENT_BASELINES.md](RECENT_BASELINES.md) and [OFFICIAL_AIPO_REPRODUCTION.md](OFFICIAL_AIPO_REPRODUCTION.md) describe the independent ports and source references. Native AIPO, PAnDA and LR-Geo runs contribute no local measurements.

## Runtime scope

The Python/Fraction runtime is a reference implementation. It provides no constant-time or side-channel protection. Resource limits cover only the declared caps. Fork detection requires monitors to compare checkpoints through gossip, logging or an auditor. The bundled deterministic test keys are public and unsafe for deployment.
