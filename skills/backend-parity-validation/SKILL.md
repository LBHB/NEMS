---
name: backend-parity-validation
description: Compare TensorFlow and PyTorch backend fit behavior on the same ferret dataset loaded from a nems_db-compatible recording URI. Use when users ask for backend parity checks, regression gating, or metric-delta validation between tf and torch.
---

# Backend Parity Validation

## Overview
Run a parity gate that fits equivalent models on TensorFlow and PyTorch and checks metric deltas.

## Workflow
1. Resolve recording URI.
Use `NEMS_DB_RECORDING_URI` unless the user provides `--recording-uri`.
2. Run parity validation.
Use wrapper for generic parity:
`scripts/run_backend_parity.sh [extra args]`
Or use the popLN/STRF preset wrapper:
`scripts/run_backend_parity_popln.sh [extra args]`
3. Check gates.
Use `overall_status`, `gate_reasons`, and `correlation_delta`.
4. Report.
State both backend metrics and whether parity gate passed. If the run produced STRF artifacts, include the PNG path and note whether the TF/Torch difference panel indicates close agreement.

## Commands
Default parity gate:
```bash
skills/backend-parity-validation/scripts/run_backend_parity.sh --max-timebins 3000
```

PopLN parity gate with STRF plots and two-stage fit (recommended for current backend parity checks):
```bash
skills/backend-parity-validation/scripts/run_backend_parity_popln.sh \
  --output-json scripts/validation/backend_validation_popln_skill_run.json
```
This wrapper defaults to `--seed 123` for more reproducible parity debugging.

Faster popLN sanity check (keep STRF plots but reduce runtime):
```bash
skills/backend-parity-validation/scripts/run_backend_parity_popln.sh \
  --max-timebins 800 \
  --max-cells 8 \
  --rank 6 \
  --fir-taps 12 \
  --tf-fitter-options-json '{"epochs": 20, "early_stopping_delay": 5, "early_stopping_patience": 5, "early_stopping_tolerance": 1e-3, "learning_rate": 1e-3, "validation_split": 0.0}' \
  --torch-fitter-options-json '{"epochs": 20, "early_stopping_delay": 5, "early_stopping_patience": 5, "early_stopping_tolerance": 1e-3, "learning_rate": 1e-3}'
```

Custom thresholds:
```bash
skills/backend-parity-validation/scripts/run_backend_parity.sh \
  --min-correlation 0.10 \
  --max-correlation-delta 0.08
```

Phase-in mode before torch backend is ready:
```bash
skills/backend-parity-validation/scripts/run_backend_parity.sh --allow-missing-backends
```

## Reporting
Follow `references/parity-reporting.md` to produce a consistent summary.
For popLN runs, also report:
1. `artifacts.strf_plot.path`
2. whether `artifacts.strf_plot.difference_panel` is `true`
3. `artifacts.strf_plot.difference_vmax` (when present)
4. `backend_fit_details` (especially stage-wise metrics when `--two-stage-fit` is enabled)
