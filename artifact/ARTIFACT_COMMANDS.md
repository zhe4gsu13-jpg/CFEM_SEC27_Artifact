# Candidate-generation command index

`make verify` is the authoritative optimizer-free, read-only verification gate.
The commands below generate candidates or paper assets and are intentionally
separate from that gate.

## Continuous and higher-order certificates

- `python run_r11_rate_study.py`
- `python run_r11_bdm1_hierarchy.py`
- `python run_r11_l2_certificates.py`

## Population and AIPO studies

- `python run_r11_direct_population_certificate.py`
- `python run_r11_aipo_sensitivity.py`
- `python run_r14_aipo_support_sensitivity.py`

## Mechanisms, external baselines, and deployment

- `python run_r15_recent_baselines.py`
- `python run_r16_refined_cfem.py`
- `python run_r16_audit_baselines.py`
- `python run_r16_cgp_context.py`
- `python run_r17_continuous_deployment.py`
- `python run_r17_city_refinement.py`
- `python run_r21_lp_grid_deployment.py`
- `python run_r21_vlp_cr_deployment.py`

## Paper assets and control plane

- `python generate_r21_external_assets.py`
- `python run_r11_transparency_benchmark.py`

## Optional source-geometry replay

- `python verify_city_boundary_source.py`

This optional checker requires `requirements-source-geometry.txt`; it reloads
the source-pinned Basemap county shapefile and verifies the archived largest-
component, exterior-only city polygons without rewriting them.

All candidate outputs must subsequently pass the corresponding optimizer-free
checker before they can support a manuscript claim.
