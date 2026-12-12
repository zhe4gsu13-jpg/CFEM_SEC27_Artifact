# Official AIPO metropolitan evaluation protocol

This protocol describes how to compare CFEM with the official AIPO implementation on Rome, London and New York. The archived experiments use an independent implementation of AIPO.

## Official source artifact

- Zenodo record: `10.5281/zenodo.18626383`
- Version: `v11`, published 2026-02-12
- File: `AIPO_artifact.zip`
- Published size: `52.8 MB`
- Published MD5: `36406e15bd1c9b8c02c2e39a5a7fdd5d`
- Contents reported by the record: MATLAB drivers, implementation functions, processed OpenStreetMap road networks for Rome, London, and New York City, intermediate caches, and result directories.

The archive is not redistributed in this bundle. `prepare_city_evaluation.py` may be used to stage an independently obtained copy of the referenced archive.

## Required controls

1. Run the released `main_2norm.m` pipeline unchanged and record MATLAB/toolbox versions, logs, source digest, and every generated result.
2. Export a lossless neutral representation of each processed graph, coordinate system, secret locations, anchors, outputs, prior, task distribution, and service-loss matrix.
3. Before adding CFEM, reproduce the official artifact's AIPO and baseline values from the neutral export within a declared tolerance.
4. Evaluate CFEM on the identical processed domain, budget, output set, prior, metric units, and shortest-path loss. Do not substitute a separately downloaded road graph or independently chosen reports.
5. Evaluate the **deployed** probability field for each method, not an anchor-space surrogate.
6. Keep official AIPO results distinct from independently implemented AIPO-family controls.
7. Archive failures, timeouts, and memory exhaustion instead of silently omitting them.

## Minimum report

For each city and budget, report deployed expected loss, continuous-field privacy audit, construction and solve time, peak memory, formulation size, serialized size, online evaluation latency, solver residuals/certificates, and raw mechanism records. Apply the same preprocessing and loss-reproduction checks to both pipelines before comparing their results.

## Scope of the archived experiments

The archive includes a small projective benchmark solved to global optimality and a matched Berlin comparison using an independent implementation of the published AIPO construction. In Berlin, both methods use the same grid, reports, origin–destination prior, task matrix, metric and privacy budget. The records include the deployed normalized-projective objective. The official MATLAB experiments for Rome, London and New York were not run.
