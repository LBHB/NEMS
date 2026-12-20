<!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: new visualization skill | date: 2026-12-20] -->
# Figure recipes

All assume `X` (T, chans) is the stimulus the model was fit on, `fs` is in Hz, and `units`,
`pcs`, `pc_var`, `pred` come from the nems-subspace workflow
(`pcs, pc_mag, pc_var = compute_dpcs(d, pc_count=3, return_var=True)`, then
`pcs, _ = dpc_sign_by_resp(pcs, X, Y[:, units])`).

## dPC grid: one row per unit, STRF-style images

```python
import numpy as np, matplotlib.pyplot as plt

sd = X.std(axis=0)                                   # weight each channel by its input SD
dpc = pcs[..., ::-1] * sd[None, None, :, None]       # (unit, pc, chan, lag), lag 0 first
n_pc = dpc.shape[1]
fig, ax = plt.subplots(len(units), n_pc, figsize=(1.6 * n_pc, 1.3 * len(units)), squeeze=False)
for j in range(len(units)):
    for k in range(n_pc):
        a, im = ax[j, k], dpc[j, k]
        mx = np.nanmax(np.abs(im))
        a.imshow(im, origin='lower', aspect='auto', cmap='bwr', vmin=-mx, vmax=mx,
                 extent=[0, im.shape[1] * 1000 / fs, 0, im.shape[0]])
        a.text(.97, .95, f'{pc_var[k, j]:.2f}', transform=a.transAxes, ha='right', va='top', fontsize=6)
        a.set_yticks([])
        if j == 0: a.set_title(f'dPC{k + 1}', fontsize=8)
    ax[j, 0].set_ylabel(f'unit {units[j]}', fontsize=7)
for a in ax[-1]: a.set_xlabel('lag (ms)')
fig.tight_layout()
```

Each panel has its own color scale (sign and shape matter, not size). Use the number in the
corner (variance fraction) to compare dPCs.

## 1-D tuning along each dPC (nonparametric)

The SSRF is 2-D. The 1-D version bins the prediction (or response) along one dPC projection at a
time. A monotonic curve means the unit responds to one sign of the pattern. A U shape means both
signs drive it (eg an energy-like or onset/offset-symmetric feature).

```python
from nems.tools.dstrf import dpc_marginals, tsi_color

M = dpc_marginals(pcs, X, [pred[:, units], Y[:, units]], flip_sign=False)   # x in SD units of the projection
j = 0                                                       # row in units / pcs
fig, ax = plt.subplots(1, pcs.shape[1], figsize=(2 * pcs.shape[1], 1.8), squeeze=False)
for k, a in enumerate(ax[0]):
    tsi = M['tsi'][0][j, k]
    a.plot(M['x'][1][j, k], M['y'][1][j, k], color='gray', lw=.8, label='actual')
    a.plot(M['x'][0][j, k], M['y'][0][j, k], color=tsi_color(tsi), lw=1.5, label='predicted')
    a.axvline(0, color='gray', lw=.5)
    a.text(.03, .97, f'TSI {tsi:.2f}', transform=a.transAxes, fontsize=6, va='top', color=tsi_color(tsi))
    a.set_xlabel(f'dPC{k + 1} projection (SD)')
ax[0, 0].set_ylabel('mean rate'); ax[0, 0].legend(fontsize=6, frameon=False)
fig.tight_layout()
```

`nl_marginal(x, y)` gives the same binned curve and TSI for any 1-D projection.

## Predicted vs actual PSTH, several units, without plot_predictions

```python
from nems.metrics import correlation
r = correlation(pred_v, Yv)                          # one r per unit
t = np.arange(Yv.shape[0]) / fs
fig, ax = plt.subplots(len(units), 1, figsize=(7, 1.2 * len(units)), sharex=True, squeeze=False)
for j, u in enumerate(units):
    a = ax[j, 0]
    a.plot(t, Yv[:, u], color='gray', lw=.8, label='actual')
    a.plot(t, pred_v[:, u], color='C0', lw=1, label='predicted')
    a.text(.01, .9, f'unit {u}  r={r[u]:.2f}', transform=a.transAxes, fontsize=7, va='top')
ax[0, 0].legend(fontsize=6, frameon=False, loc='upper right')
ax[-1, 0].set_xlabel('time (s)')
```

`pred_v` is the model output for the test stimulus. For a fair r, `Yv` should be the
repeat-averaged response.

## STRF next to its Gabor fit

```python
from nems.models.LN import fit_gabor_2d, Gabor2D
phi, E = fit_gabor_2d(s, fs=fs, f_min=f_min, f_max=f_max)
logf = np.linspace(np.log2(f_min), np.log2(f_max), s.shape[0] + 1); logf = logf[:-1] + np.diff(logf)[0] / 2
G = Gabor2D(phi, x=logf, t=np.arange(s.shape[1]) / fs)     # same grid as s
fig, ax = plt.subplots(1, 2, figsize=(4, 1.8), sharey=True)
for a, im, ttl in zip(ax, [s, G], ['STRF', f'Gabor (E={E:.2f})']):
    mx = np.abs(im).max()
    a.imshow(im, origin='lower', aspect='auto', cmap='bwr', vmin=-mx, vmax=mx); a.set_title(ttl, fontsize=8)
```
