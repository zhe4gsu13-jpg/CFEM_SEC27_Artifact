# Verifying and generating CFEM results

Run these commands from `artifact/` with the [environment in the README](README.md). Use a clean checkout for verification. Use a separate working copy for generation because scripts overwrite evidence, timing records and manuscript assets. A modified copy will generally fail the original SHA-256 manifests. Regenerating a manifest cannot establish agreement with the published files.

## Replay archived evidence

```bash
make verify
make verify-controls
```

The first command runs 25 checks in an isolated copy. The second independently checks P1 cones exactly before and after rational normalization of the ranked control fields and minimum-change repairs. Neither command runs the optimization studies. For optional source-level replay of the largest exterior component of each city polygon, run the following.

```bash
python -m pip install -r requirements-source-geometry.txt
make verify-source-geometry
```

## Fresh solves and cached results

The following commands run fresh solves even when the corresponding results are present. They are separate entry points. Choose the study you want to regenerate.

| Command | What the command reuses without `--force` |
|---|---|
| `python run_evaluation.py primary --force` | Existing mechanism and record pairs, including the Grid-LP and Node-LP-LB sources for the R21 repairs |
| `python run_r16_refined_cfem.py --force` | Per-workload and budget records in `results/r16_refined_parts/` |
| `python run_r17_city_refinement.py --force` | Per-city and budget records in `results/r17_city20_parts/` |

Without `--force`, a completed run can simply rebuild an aggregate from archived parts. The concentrated geo-privacy study uses its own cache in `results/r16_cgp_parts/`. To refresh its CFEM fields, run each worker before rebuilding the comparison.

```bash
for epsilon in 0.2 0.8 1.6
do
    python run_r16_cgp_context.py --worker "$epsilon"
done
python run_r16_cgp_context.py
```

## Candidate generation by study

These commands may read retained inputs from other studies. Numerical solvers, runtimes and timing-dependent fallback choices can vary by host. Check newly generated candidates with the corresponding checker in the [evidence table](README.md#evidence-and-checkers).

| Study | Command |
|---|---|
| Controlled P1, RT0, BDM1 and RT1 hierarchy | `python run_r11_rate_study.py` |
| City BDM1 lower bounds | `python run_r11_bdm1_hierarchy.py` |
| Berlin population certificate | `python run_r11_direct_population_certificate.py` |
| AIPO floor and start sensitivity | `python run_r11_aipo_sensitivity.py` |
| AIPO support selection | `python run_r14_aipo_support_sensitivity.py` |
| ConstOPT and LP+BD ports | `python run_r15_recent_baselines.py` |
| Auditor comparisons | `python run_r16_audit_baselines.py` |
| LP+BD deployments using the R15 node tables | `python run_r17_continuous_deployment.py` |
| LP-Grid deployments using Grid-LP tables | `python run_r21_lp_grid_deployment.py` |
| VLP-CR deployments using Node-LP-LB tables | `python run_r21_vlp_cr_deployment.py` |
| External comparison assets | `python generate_r21_external_assets.py` |
| Transparency benchmark | `python run_r11_transparency_benchmark.py` |

The three deployment scripts use `results/r16_refined_cfem.csv` as their CFEM comparison. The two R21 scripts use existing numerical node tables and solve for repairs. To regenerate those source tables too, run the primary study above first.

### Optional PyTorch solvers

The smooth RT0 and Euclidean candidate solvers use PyTorch 2.8.0. Install the extra dependency in the generation environment before running either study. The archived checks only need the core environment.

```bash
python -m pip install -r requirements-generation.txt
python run_r10_smooth_dual_enrichment.py
python run_r11_l2_certificates.py
```
