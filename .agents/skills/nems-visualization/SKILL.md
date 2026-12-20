---
name: nems-visualization
description: Plotting fitted NEMS models - STRFs (LN, population and low-rank wc-fir models), STRF tuning (nonparametric BF / latency / bandwidth / modulation peak with get_strf_tuning, 2-D Gabor fits with fit_gabor_2d / plot_gabor), predicted vs actual PSTHs (plot_predictions), dSTRF and dPC (subspace filter) images, 1-D tuning along each dPC (dpc_marginals, tsi_color), SSRF maps (plot_ssrf), layer outputs (Model.plot) and block diagrams (Model.plot_diagram). Use when making or debugging figures of a NEMS model's filters, tuning or predictions. Computing dSTRFs / dPCs / SSRFs is in the nems-subspace skill.
---
<!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: new visualization skill | date: 2026-12-20] -->

# Visualizing NEMS models

Functions live in `nems.visualization.model` (generic plots), `nems.models.LN` (STRF tuning and
Gabor fits) and `nems.tools.dstrf` (SSRFs). Below, `X` / `Y` are (T, chans) / (T, R) arrays,
`fs` is the sampling rate (Hz), and `f_min` / `f_max` is the frequency range of the spectrogram.
Recipes for figures that have no ready-made function (dPC grids, 1-D dPC tuning, multi-unit
PSTH panels) are in `references/recipes.md`.

## Model overview

```python
model.plot_diagram()                  # block diagram: box height ~ channels, labels = keywords
model.plot(X, target=Y)               # every layer's output over time (nems.visualization.model.plot_model)
```

`plot_model_diagram('wc.Nx1x90.g-fir.15x1x90-...-dexp.R')` also takes an unbuilt keyword string,
with N / R placeholders. `layer.label` / `layer.long_label` give the keyword-style text.

## STRFs

```python
from nems.models.LN import LNpop_get_strf
from nems.visualization.model import simple_strf, plot_strf

# wc -> fir [-> wc] stack (LN_pop, or keywords 'wc.NxRk-fir.LxR-wc.RxU-...'): (chan, lag, unit), lag 0 first
strf = LNpop_get_strf(model)            # layer=1 stops before the 2nd wc: one STRF per FIR filter
s = strf[:, :, u]
mx = np.abs(s).max()
plt.imshow(s, origin='lower', aspect='auto', cmap='bwr', vmin=-mx, vmax=mx,
           extent=[0, s.shape[1] * 1000 / fs, 0, s.shape[0]])   # x = lag (ms), y = channel (low freq at bottom)

simple_strf(model, fir_idx=1, wc_idx=0, fs=fs)  # single-unit wc -> fir model (+ the output NL if last); fs=None: lag in bins
plot_strf(model.layers['fir'], wc_layer=model.layers['wc'], fs=fs, ax=ax)
```

Pre-built classes have methods: `LN_STRF.plot_strf()`, and `LN_pop.plot_strf(...)` (grid of all units, with
`show_tuning` / `show_gabor`; needs `model.meta['cellids']`, `['r_test']`). Use a symmetric color
scale (`vmin=-mx`) so white = 0. For a nonlinear model, the STRF of its first wc/fir stage is
not the unit's filter: use dPCs (nems-subspace) instead.

## Tuning: nonparametric and Gabor

```python
from nems.models.LN import get_strf_tuning, fit_gabor_2d, Gabor2D, plot_gabor

t = get_strf_tuning(s, f_min=f_min, f_max=f_max, timestep=1 / fs)   # s: (chan, lag), lag 0 first
# bf (Hz, channel-center frequency), lat / offlat (s, onset / offset latency), bw (octaves, 30-70% of
# spectral mass), bfidx / bloidx / bhiidx (channel positions), wf (cyc/oct) and wt (Hz) at the
# modulation-power peak (wf_signed keeps sweep direction), fcurve / tcurve (spectral / temporal profiles)

phi, E = fit_gabor_2d(s, fs=fs, f_min=f_min, f_max=f_max)
# phi: logBF (log2 Hz), BW (oct), Wf (cyc/oct), Pf, t0 (s), BWt (s), Wt (Hz), Pt, g[, offset]
# E: fraction of STRF variance explained by the Gabor
logf = np.linspace(np.log2(f_min), np.log2(f_max), s.shape[0] + 1); logf = logf[:-1] + np.diff(logf)[0] / 2
lags = np.arange(s.shape[1]) / fs
plot_gabor(phi, ax=ax, logf=logf, t=lags)                     # image; show_contours=True for outlines
```

- Per unit for a population model: `LN_pop.get_tuning()` (nonparametric) and
  `LN_pop.get_gabor_tuning()` (Gabor). Both return DataFrames indexed by cellid. The Gabor
  table is cached in `model.meta['gabor_tuning']`.
- `get_strf_tuning(..., threshold=k)` zeros coefficients below k x RMS before measuring, to
  reduce noise.
- Both work on a dPC as well as an STRF. Reverse its lag axis first: `dpc[:, ::-1]`.
- A low `E` (< ~0.3) means the filter is not Gabor-like (noisy, or several subfields). Report
  `E`, or exclude those fits.

## Predicted vs actual PSTH

```python
from nems.visualization.model import plot_predictions
pred_v = model.predict(Xv); pred_v = pred_v['output'] if isinstance(pred_v, dict) else pred_v
fig = plot_predictions({'LN': p_ln[:, [u]], 'CNN': pred_v[:, [u]]}, input=Xv, target=Yv[:, [u]],
                       correlation=True, display_ratio=1.0)
```

The arrays must be 2-D: `[:, [u]]`, not `[:, u]`. `display_ratio` (default 0.5) plots only
the first half. Use the test set (`Xv`, `Yv` averaged over repeats), where the PSTH is reliable.

## dSTRFs, dPCs (subspace filters) and SSRFs

```python
from nems.visualization.model import plot_dstrf
from nems.tools.dstrf import plot_ssrf

plot_dstrf(d[:, :10])          # first 10 dSTRF frames of the first unit (d from model.dstrf(...)['input'])
ax, ssrf = plot_ssrf(ssrf)     # one panel per dPC pair, shared color scale; or plot_ssrf(X=X, y=y, dpcs=pcs[j])
```

- **dPC images.** Use `imshow` like the STRF above, on `pcs[j, k, :, ::-1]` (lag 0 first). Label
  each panel with its variance fraction (`pc_var`, from `compute_dpcs(..., return_var=True)`). Multiply each
  channel by the stimulus SD (`X.std(0)[:, None]`) so that weights on channels with little input
  variance are not overemphasized. Tutorial 18 and `references/recipes.md` show the grid.
- **Sign.** Call `dpc_sign_by_resp` first, so red means "more of this pattern, more response".
- **SSRF.** `cmap='Greens'` by default, with zero lines through the origin. Pass `ax=[...]` to
  place the panels in your own grid. `labels=False` drops the dPC axis labels.
- `plot_dpcs(compute_dpcs(d, as_dict=True)['input'])` plots the dSTRF samples' dPC
  coordinates over time for the first unit, not the filters.

## Related

- Computing dSTRFs, dPCs, projections and SSRFs: the `nems-subspace` skill.
- Full example figure (LN STRF next to LN+STP dPCs and SSRFs): `tutorials/18_ln_stp_population_fit.py`.
- LBHB lab code (nems_db) has more figure helpers: `nems_lbhb.analysis.dstrf.plot_dpcs` (dPC rows
  with marginal tuning colored by tuning symmetry), and `nems_lbhb.plots.set_plot_preferences()`.
