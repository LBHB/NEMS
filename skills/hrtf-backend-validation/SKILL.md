---
name: hrtf-backend-validation
description: Run synthetic and real-data HRTF backend validation/parity checks for TensorFlow and PyTorch, including fidelity-mode fits and learned-HRTF plot artifacts.
---

# HRTF Backend Validation

## Overview
Use this skill when validating HRTF model behavior across TensorFlow and PyTorch backends.

It covers two classes of checks:
1. Synthetic HRTF backend gate (`hrtf_backend_gate.py`) for quick structural/backend sanity.
2. Real-data HRTF parity/fidelity (`hrtf_real_data_parity.py`) for actual convergence, neural prediction accuracy, and HRTF plot artifacts.

## Workflow
1. Choose the validation level.
Use synthetic gate first for quick backend sanity, then real-data parity/fidelity for convergence/parity checks.
2. Run a wrapper.
Use one of the scripts in `scripts/`.
3. Inspect the JSON report.
Read `overall_status`, `results`, `correlation_delta`, and HRTF plot artifact paths.
4. For fidelity runs, inspect stage behavior.
Check selected stage, train loss drop, test corr gain, and HRTF plot artifacts.

## Commands
Quick synthetic HRTF parity gate:
```bash
skills/hrtf-backend-validation/scripts/run_hrtf_backend_gate.sh \
  --output-json scripts/validation/hrtf_backend_gate_skill.json
```

Real-data condensed parity (faster):
```bash
skills/hrtf-backend-validation/scripts/run_hrtf_real_data_parity.sh \
  --mode condensed \
  --output-json scripts/validation/hrtf_real_data_parity_condensed_skill.json
```

Real-data fidelity parity (multisite, one init; slower, includes HRTF plots):
```bash
skills/hrtf-backend-validation/scripts/run_hrtf_real_data_parity.sh \
  --mode fidelity \
  --fit-scope multisite \
  --n-inits 1 \
  --output-json scripts/validation/hrtf_real_data_parity_fidelity_skill.json
```

## Reporting
Report:
1. `overall_status` and `gate_reasons`
2. backend metrics (`test_correlation`, train error, runtime)
3. parity delta (`correlation_delta`)
4. HRTF artifact paths:
`artifacts.hrtf_plots`
and (when enabled) `artifacts.hrtf_prefit_plots`

For fidelity runs, also note:
1. whether generic-HRTF prefit was enabled
2. selected stage (`5a`/`5b`/`5c`) for each backend/site or multisite fit
3. whether HRTF parameters moved (`hrtf_param_delta_from_init`)

See also:
- `references/reporting.md` for a compact checklist/template when summarizing HRTF parity runs.
