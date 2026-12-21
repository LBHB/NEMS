---
name: backend-fit-smoke
description: Run a quick single-backend fit validation on ferret data loaded from a nems_db-compatible recording URI. Use when users ask to verify that one backend (typically TensorFlow first, then PyTorch) can fit a canonical NEMS model and meet a minimum holdout correlation gate.
---

# Backend Fit Smoke

## Overview
Run a fast backend smoke check against real ferret data and return machine-readable pass/fail output.

## Workflow
1. Resolve recording URI.
Use `NEMS_DB_RECORDING_URI` unless the user provides `--recording-uri`.
2. Choose backend.
Default to `tf` for first-pass validation.
3. Run validator.
Use the wrapper:
`scripts/run_backend_fit_smoke.sh <backend> [extra args]`
4. Parse report.
Read `overall_status`, `gate_reasons`, and backend metrics.
5. Report result.
Summarize holdout correlation, train error, and runtime.

## Commands
TensorFlow smoke check:
```bash
skills/backend-fit-smoke/scripts/run_backend_fit_smoke.sh tf --max-timebins 3000
```

PyTorch smoke check:
```bash
skills/backend-fit-smoke/scripts/run_backend_fit_smoke.sh torch --max-timebins 3000
```

Allow missing backend during phased implementation:
```bash
skills/backend-fit-smoke/scripts/run_backend_fit_smoke.sh torch --allow-missing-backends
```

## Metrics
Use default smoke gate from `references/metric-gates.md` unless the user specifies stricter thresholds.
