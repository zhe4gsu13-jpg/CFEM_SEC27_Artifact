# Official AIPO metropolitan evaluation protocol

This document specifies what must be done before making a Rome, London, or New York comparison against the official AIPO implementation. It is a protocol, not a reported result.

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

For each city and budget, report deployed expected loss, continuous-field privacy audit, construction and solve time, peak memory, formulation size, serialized size, online evaluation latency, solver residuals/certificates, and raw mechanism records. A cross-system superiority statement is permitted only after both pipelines pass the same preprocessing and loss-reproduction checks.

## Relationship to R9

R9 retains the globally solved small projective benchmark and adds a realistic matched Berlin comparison using an independent paper-faithful implementation of the published AIPO construction. The matched archives fix the same grid, report set, OD prior, task matrix, metric, and privacy budget for both methods and expose the actually deployed normalized-projective objective. This is materially stronger than R8's tiny comparison, but it is still not labeled as an execution of the official Rome/London/New York MATLAB artifact. A metropolitan superiority claim remains conditional on the controls above.
