---
name: nems-subspace
description: Subspace analysis of a fitted NEMS model - dSTRFs (the model's locally linear filter at each time point, Model.dstrf), dSTRF principal components (dPCs, compute_dpcs, with their variance fractions pc_var), projecting a stimulus onto the dPC subspace (dpc_project, dpc_sign_by_resp), 1-D tuning along each dPC with a tuning symmetry index (dpc_marginals, nl_marginal), and subspace receptive fields (SSRFs, compute_ssrf), all in nems.tools.dstrf. Use when computing or interpreting dSTRFs / dPCs / SSRFs of a CNN, LN+STP or other nonlinear model, choosing dSTRF time points, D or warm-up, or debugging dPC array shapes, lag order and signs. Plotting these is in the nems-visualization skill.
---
<!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: new subspace-analysis skill | date: 2026-12-20] -->

# Subspace analysis: dSTRF, dPCs, projection, SSRF

A nonlinear model (CNN, LN+STP, ...) has no single STRF. At each time point t its output is
locally linear in the recent stimulus. The gradient of output unit r with respect to the
input window is the **dSTRF** (chan x lag). PCA of one unit's dSTRFs across many time points
gives its **dPCs**: a small set of spectro-temporal filters that span how the unit's local
filter varies. Projecting the stimulus onto the dPCs gives the unit's **subspace** coordinates.
The **SSRF** is the mean response (or prediction) binned in 2-D over two of those coordinates,
which is a nonparametric picture of the unit's nonlinear tuning in the subspace.

Worked examples: `tutorials/12_auditory_dstrf.py` (CNN) and `tutorials/18_ln_stp_population_fit.py`
(LN vs LN+STP, warm-up, sign flips, SSRFs). Array conventions and option details are in
`references/conventions.md`.

## Workflow

```python
import numpy as np
from nems.tools.dstrf import (compute_dpcs, dpc_project, dpc_sign_by_resp,
                              dpc_marginals, compute_ssrf)

# X: (T, chans) stimulus the model was fit on; Y: (T, R) response; model: fitted nems.Model
D = 15                                     # dSTRF memory, bins; use about the model's FIR length
units = [0, 5, 10]                         # output channels to analyze
t_idx = np.arange(D, X.shape[0], 20)       # time points: every 20 bins...
t_idx = t_idx[(X[t_idx].sum(1) > 0) & (X[t_idx - D + 1].sum(1) > 0)]   # ...with sound in the window

# 1. dSTRFs: dict {input_name: (unit, t_index, chan, lag)}; lag axis oldest first (last index = lag 0)
dstrf = model.dstrf(X, D=D, out_channels=units, t_indexes=t_idx, reset_backend=True)
d = dstrf['input']

# 2. dPCs: pcs (unit, pc, chan, lag), same lag order; pc_var (pc, unit) = fraction of each unit's
#    dSTRF variance along each dPC; pc_mag (pc, unit) = sqrt(explained variance)
pcs, pc_mag, pc_var = compute_dpcs(d, pc_count=3, return_var=True)

# 3. Fix PCA's arbitrary signs: stimulus projected on each dPC correlates positively with the response
pcs, corr = dpc_sign_by_resp(pcs, X, Y[:, units])      # corr (unit, pc), after the flip

# 4. Project the stimulus into each unit's subspace: (unit, pc, T)
proj = dpc_project(pcs, X)

pred = model.predict(X)
pred = pred['output'] if isinstance(pred, dict) else pred

# 5. 1-D tuning along each dPC: binned mean prediction (and response) vs projection, + tuning symmetry index
M = dpc_marginals(pcs, X, [pred[:, units], Y[:, units]], flip_sign=False)   # resp columns match pcs axis 0
# M['x'], M['y']: lists (one per resp array) of (unit, pc, bins); M['tsi']: list of (unit, pc)
# TSI ~0 monotonic, > 0 U-shaped (both signs of the pattern excite), < 0 inverted U

# 6. SSRF of one unit: prediction (or response) binned over dPC pairs
ssrf = compute_ssrf(X, pred[:, units[0]], pcs[0], pairs=[(0, 1), (0, 2)])
# keys: pairs, ac / bc (bin centers, x / y), Z (bins x bins per pair, rows = y-axis dPC, minus spont),
#       N (counts), proj (pc, T), y, spont
```

Check on an LN model: every dSTRF is the STRF scaled by the output nonlinearity's slope, so dPC1 is
the STRF (corr 1.0 on the demo data) and the other dPCs carry almost no variance.

## Choices that matter

- **Backend.** `Model.dstrf` uses the TF backend (jacobian), so it needs TensorFlow. Pass
  `reset_backend=True` after refitting the model or changing `D` / `warmup`. Otherwise it reuses
  a stale backend.
- **D** (window length). D should cover the model's memory: the FIR length, or longer for STP
  or stacked FIRs. dSTRF lags beyond the real memory are ~0.
- **warmup** (bins of history evaluated before the window, default 0). This is needed for layers
  whose state outlasts D, such as `stp`. Without it, the oldest lag stands in for all earlier
  history. Every t_index must be >= D + warmup - 1. Tutorial 18 uses D=25, warmup=100.
- **Time points.** Use a few hundred to a few thousand, spaced so they are not redundant, with
  sound in the window. Silent windows give near-zero dSTRFs, which add noise to the PCA.
  `snr_threshold=5` (the default) also drops outlier samples.
- **Mean-centered PCA.** The dPCs describe variation *around the mean dSTRF*.
  `compute_dpcs(..., as_dict=True)['input']` also returns `'mean'` (unit, chan, lag) and
  `'projection'` (unit, t_index, pc), the dSTRF samples' coordinates.
- **Variance.** Use `pc_var` (`return_var=True`, or the `'pc_var'` key with `as_dict=True`): the
  fraction of the unit's total dSTRF variance along each dPC, relative to all components, not just
  the `pc_count` returned. `pc_mag` is a standard deviation (sqrt(explained variance), or
  sqrt(ratio) with `norm_mag=True`), so do not normalize `pc_mag` by its sum to get fractions.
  The ratios are relative to all components, not just the `pc_count` returned.
- **Signs.** `compute_dpcs(flip_sign=True)` (the default) applies a heuristic sign. For
  interpretation ("red = more spikes"), call `dpc_sign_by_resp` with the response or the
  prediction. `dpc_marginals` flips signs again unless `flip_sign=False`
  (`'resp'` = the response rises with the projection; `True` = positive mean at the shortest lags).
  TSI does not depend on the sign.
- **Degenerate units.** Units with all-zero or NaN dSTRFs get NaN dPCs and do not raise an
  error. Filter them before pooling.
- **Multiple inputs.** For models with several inputs, `dstrf` and `compute_dpcs(as_dict=True)`
  are keyed by input name.

## Related

- Plotting STRFs, dPCs, SSRFs and predicted PSTHs: the `nems-visualization` skill.
- `Model.dstrf_multi` (several inputs at once) and `method='delta'` (finite differences) are
  alternatives to the default jacobian.
- LBHB lab code (nems_db, `nems_lbhb.analysis.dstrf`) adds Gabor fits to dPCs (`fit_dpc_gabor`), the
  `dstrf` xforms keyword that caches dPCs in `model.meta`, and a `dpc_marginals(modelspec, ...)`
  wrapper that reads `model.meta['dpc']`.
