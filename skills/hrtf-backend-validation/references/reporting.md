# HRTF Parity Reporting Checklist

Use this when summarizing `scripts/validation/hrtf_backend_gate.py` or
`scripts/validation/hrtf_real_data_parity.py` runs.

## Always report
1. Command (or mode + key overrides)
2. Output JSON path
3. `overall_status`
4. Backend metrics (`tf`, `torch`) and parity delta
5. Artifact paths written (plots / JSON)

## For synthetic gate (`hrtf_backend_gate.py`)
1. Which layers/backends passed construction
2. Fit/eval status for each backend
3. Any shape/batch-dimension warnings or failures

## For real-data parity / fidelity
1. Dataset/site IDs and `fit_scope` (`per_site` vs `multisite`)
2. Number of inits and whether generic-HRTF prefit was enabled
3. Stage behavior:
   - selected stage (`5a`, `5b`, `5c`)
   - train loss change
   - eval/test correlation change
   - `hrtf_param_delta_from_init`
4. Learned HRTF plots:
   - final learned HRTF PNGs (`artifacts.hrtf_plots`)
   - prefit HRTF PNGs (`artifacts.hrtf_prefit_plots`) if present
5. Any parity concerns:
   - backend divergence in selected stage
   - low neural accuracy despite HRTF parameter movement
   - flat/random-looking learned HRTF despite loss drop

## Quick interpretation hints
1. Non-zero `hrtf_param_delta_from_init` with poor neural metrics can indicate
   optimization instability or stage-selection issues, not just a frozen layer.
2. Stage `5b` beating `5c` is not necessarily a bug; output-NL reintroduction can
   degrade neural correlation.
3. For fidelity-mode parity, compare selected-stage metrics first, not just final
   stage metrics.
