<!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: new subspace-analysis skill | date: 2026-12-20] -->
# Array conventions and options (nems.tools.dstrf, Model.dstrf)

## Shapes

| object | shape | notes |
|---|---|---|
| `Model.dstrf(X, ...)` | dict `{input_name: (unit, t_index, chan, lag)}` | `X` without a name is keyed `'input'` |
| `compute_dpcs(d)` | `pcs (unit, pc, chan, lag)`, `pc_mag (pc, unit)` | tuple when `as_dict=False` (default); `return_var=True` adds `pc_var (pc, unit)` |
| `compute_dpcs(d, as_dict=True)[name]` | `pcs`, `pc_mag`, `pc_var`, `projection (unit, t_index, pc)`, `mean (unit, chan, lag)` | |
| `dpc_marginals(pcs, X, resp)` | dict: `x`, `y (n_out, pc, bins)`, `tsi (n_out, pc)`, `sign`, `sd (n_out, pc)`, `out_channels` | `resp (T, n)` columns matching `pcs` axis 0; a list of resps gives lists for x / y / tsi |
| `nl_marginal(x, y)` | `(x_bins, y_bins, tsi)` | 1-D binned mean + TSI for any pair of signals |
| `dpc_project(pcs, X)` | `(unit, pc, T)`; `(pc, T)` for one unit's `(pc, chan, lag)` | causal, zero-padded convolution, the same as an FIR layer |
| `dpc_sign_by_resp(pcs, X, resp)` | `(pcs copy, corr (unit, pc))` | `resp` is `(T, unit)`, columns matching `pcs` axis 0; NaN bins skipped |
| `compute_ssrf(X, y, pcs_unit, pairs)` | dict | `y` is `(T,)` for one unit; `pcs_unit` is `(pc, chan, lag)` |

**Lag order.** In dSTRFs and dPCs the last lag index is lag 0 (the current bin). For display with
lag 0 on the left, reverse it: `pcs[..., ::-1]`. LN STRFs built from FIR coefficients
(`fir.coefficients[lag, ...]`) are lag-0-first, so flip one of the two before comparing
(eg `np.corrcoef(pcs[0, 0, :, ::-1].ravel(), strf.ravel())`).

**Units vs output channels.** `out_channels` selects model outputs. Axis 0 of the dSTRF and dPCs
indexes that list, not the model's channel numbers. Keep `units` around to index `Y` / `pred`.

## Model.dstrf options

`model.dstrf(stim, D=25, out_channels=None, t_indexes=None, backend='tf', reset_backend=False,
method='jacobian', backend_options=None, remove_nl=False, verbose=1, warmup=0, **eval_kwargs)`

- `out_channels` defaults to `[0]`. `t_indexes` defaults to `np.arange(D, 10*D, D) + warmup`
  (9 points: only enough for a smoke test).
- `remove_nl=True` drops the final static nonlinearity before taking the gradient. This gives the
  "linear part" dSTRF: no gain modulation from the output NL's slope.
- `warmup=W` evaluates `D + W` bins per time point and keeps the last D lags of the jacobian. Use
  it for stateful layers (stp); otherwise each slice starts from an onset pad.
- The backend is cached on the model (`model.dstrf_backend`) and rebuilt automatically when
  `D + warmup` changes; pass `reset_backend=True` after refitting.
- Memory: about `len(units) * len(t_idx) * chans * D` floats. Split `t_idx` or `units` into
  batches for large populations.

## compute_dpcs options

`compute_dpcs(dstrf, pc_count=3, norm_mag=False, snr_threshold=5, first_lin=False, as_dict=False,
flip_sign=True, method='pca', return_var=False)`

- `snr_threshold`: drop dSTRF samples whose deviation from the unit's mean dSTRF is more than
  this many times the mean's SD (outlier frames); `None` keeps all.
- `first_lin=True`: component 1 is the normalized mean dSTRF (the "linear" filter). The rest are
  PCs of what remains after removing it. With `first_lin`, `norm_mag=True` gives plain variance
  fractions, not their square roots.
- `method='fa'`: factor analysis instead of PCA.
- `pc_var` uses one definition for every method: centered variance of the fit samples along the
  unit-norm component divided by their total variance. For PCA it equals sklearn's
  `explained_variance_ratio_`. FA components are not orthogonal, so their fractions can overlap.

## dpc_marginals options

`dpc_marginals(dpcs, X, resp, out_channels=None, pc_count=3, ex_pct=0.025, bins=25, smoothwin=7,
stride=1, flip_sign=True, flip_lags=4, exclude_silence=True, norm_x=True)`

- `exclude_silence` drops bins where `X.sum(1)` is at its minimum (silence).
- `norm_x` returns bin centers in SD units of the projection.
- `stride` handles a response sampled `stride` times slower than the stimulus.
- The TSI is `1 - |sum(dy)| / sum(|dy|)` of the smoothed binned curve, given a sign from where it
  rises and falls. `tsi_color(tsi, bd=0.33)` gives the blue / orange / green convention for
  inverted U / monotonic / U.

## SSRF details

`compute_ssrf(X, y, dpcs, pairs=((0, 1), (0, 2)), bins=20, ex_pct=0.025, minN=2, spont=None,
mask=None, overlap_fraction=1.0)`

- Bin edges span the `ex_pct`..`100 - ex_pct` percentiles of each projection (`ex_pct` is in
  percent: 0.025 trims 0.025% per side). Bins with fewer than `minN` samples are NaN.
- `overlap_fraction=1.0` (default) averages each bin over a window twice the bin width, which
  smooths the map. Use 0 for non-overlapping bins.
- `spont=None` subtracts the map value at the bin nearest (0, 0) of the first pair, so all pairs
  share one baseline. Pass a number (eg the spontaneous rate) to fix it.
- `mask` (T,) bool restricts the time bins used (eg exclude silence, or est vs val).
- Use the **prediction** for a smooth picture of the model's tuning. Use the **response** to check
  it against data (noisier; needs more data per bin).
- `histmean2d(a, b, d, ...)` is the binning engine, for any 2-D binned mean.
