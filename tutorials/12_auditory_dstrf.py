# [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: rewrite around the tested dSTRF / dPC / SSRF tools in nems.tools.dstrf; plot_dpcs_comparison removed | date: 2026-12-20]
"""dSTRFs, dPCs and subspace receptive fields of a single neuron

A linear-nonlinear (LN) model has one STRF. A nonlinear model (here a small CNN)
does not: at each time point its output is locally linear in the recent
stimulus, and that local filter -- the dynamic STRF (dSTRF), the gradient of the
output with respect to the input window -- changes with the stimulus. This
tutorial:

1. fits an LN model and a small CNN to one neuron of the demo recording
   (TAR010c, A1, natural sounds, 18-channel spectrogram at 100 Hz) and plots
   their predicted vs actual PSTH on the test set (`plot_predictions`),
2. computes dSTRFs at many time points (`Model.dstrf`) and shows a few of them
   (`plot_dstrf`): constant up to a gain for the LN model, changing for the CNN,
3. summarizes each model's dSTRFs by their principal components (dPCs,
   `compute_dpcs`), with the fraction of dSTRF variance each one captures
   (`pc_var`) and signs set so that the stimulus projected onto a dPC
   correlates positively with the response (`dpc_sign_by_resp`). The LN model's
   dPC1 is its STRF,
4. shows the 1-D tuning along each dPC: the prediction and the actual response
   binned against the stimulus projected onto that dPC (`dpc_marginals`), with
   the tuning symmetry index (TSI: ~0 monotonic, > 0 U-shaped, < 0 inverted U),
5. shows the CNN's subspace receptive field (SSRF): its prediction binned in 2-D
   over the projections onto pairs of dPCs (`compute_ssrf`, `plot_ssrf`).

The nems-subspace and nems-visualization agent skills (.agents/skills/) cover
these functions in more detail. Tutorial 18 applies them to a population model
with short-term plasticity. The fits take a few minutes on a CPU.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import nems
from nems import Model
from nems.metrics import correlation
from nems.tools.dstrf import (compute_dpcs, dpc_sign_by_resp, dpc_marginals, tsi_color,
                              compute_ssrf, plot_ssrf)
from nems.visualization.model import plot_predictions, plot_dstrf

CID = 40               # demo neuron (TAR010c-51-1: the CNN predicts it much better than the LN model)
D = 15                 # dSTRF window, lags (0-140 ms); matches the 15-lag fir
TIMESTEP = 10          # spacing of dSTRF time points, bins
N_PC = 3               # dPCs to show
FS = 100
EPOCH_LEN = 550        # bins per training sample (for the validation split)
FIGDIR = os.environ.get('NEMS_TUTORIAL_FIGDIR')  # if set, save figures there instead of showing them

########################################################
# Data
# est: stimuli presented once; val (test): stimuli presented many times,
# response averaged over repeats.
########################################################
try:
    training_dict, test_dict = nems.load_demo("TAR010c_data.npz")
except ValueError:
    nems.download_demo()
    training_dict, test_dict = nems.load_demo("TAR010c_data.npz")
cellid = training_dict['cellid'][CID]

# Log-compress the spectrogram, then scale each channel to [0, 1] using the fit data.
lo = np.log1p(training_dict['spectrogram']).min(axis=0)
hi = np.log1p(training_dict['spectrogram']).max(axis=0)
def prep(x):
    return (np.log1p(x) - lo) / (hi - lo)

X_est, Y_est = prep(training_dict['spectrogram']), training_dict['response'][:, [CID]]
X_val, Y_val = prep(test_dict['spectrogram']), test_dict['response'][:, [CID]]
n_chan = X_est.shape[1]

# Cut the fit data into samples (S, T, N) so 20% can be held out for early stopping.
n_ep = X_est.shape[0] // EPOCH_LEN
Xs = X_est[:n_ep * EPOCH_LEN].reshape(n_ep, EPOCH_LEN, n_chan)
Ys = Y_est[:n_ep * EPOCH_LEN].reshape(n_ep, EPOCH_LEN, 1)

########################################################
# Models and fits
#   LN:  2 gaussian spectral filters -> 15-lag temporal filters -> sum -> dexp
#   CNN: 8 gaussian spectral filters -> 15-lag temporal filters -> relu -> weighted sum -> dexp
# Both start from a random sample of their priors (seed 1).
########################################################
ln = Model.from_keywords(f'wc.{n_chan}x1x2.g-fir.15x1x2-wc.2x1-dexp.1').sample_from_priors(seed=1); ln.name = 'LN'
cnn = Model.from_keywords(f'wc.{n_chan}x1x8.g-fir.15x1x8-relu.8.s-wc.8x1-dexp.1').sample_from_priors(seed=1); cnn.name = 'CNN'
fo = {'cost_function': 'nmse', 'learning_rate': 1e-3, 'epochs': 3000, 'validation_split': 0.2,
      'early_stopping_delay': 100, 'early_stopping_patience': 150, 'early_stopping_tolerance': 1e-4}
ln = ln.fit(Xs, Ys, backend='tf', fitter_options=fo, batch_size=None, verbose=0)
cnn = cnn.fit(Xs, Ys, backend='tf', fitter_options=fo, batch_size=None, verbose=0)


def predict(model, X):
    """Model output for X; keyword models also return intermediate layer outputs (dict), keep the last."""
    p = model.predict(X)
    return p['output'] if isinstance(p, dict) else p


figs = {}

########################################################
# 1. Predicted vs actual PSTH (test set)
########################################################
p_ln, p_cnn = predict(ln, X_val), predict(cnn, X_val)
r_ln, r_cnn = [float(np.ravel(correlation(p, Y_val))[0]) for p in (p_ln, p_cnn)]
print(f'{cellid}: test r LN {r_ln:.3f}, CNN {r_cnn:.3f}')
figs['psth'] = plot_predictions({'LN': p_ln, 'CNN': p_cnn}, input=X_val, target=Y_val,
                                correlation=True, display_ratio=1.0)

########################################################
# 2. dSTRFs
# Time points every TIMESTEP bins of the fit data, with sound at the newest and
# oldest lag of the D-bin window (silent windows give near-zero dSTRFs).
# dstrf['input'] is (output channel, time point, spectral channel, lag), with
# the last lag index = lag 0.
########################################################
smag = X_est.sum(axis=1)
t_idx = np.arange(D, X_est.shape[0], TIMESTEP)
t_idx = t_idx[(smag[t_idx] > 0) & (smag[t_idx - D + 1] > 0)]
d_ln = ln.dstrf(X_est, D=D, t_indexes=t_idx, reset_backend=True)['input']
d_cnn = cnn.dstrf(X_est, D=D, t_indexes=t_idx, reset_backend=True)['input']
print(f'dSTRFs at {len(t_idx)} time points: shape {d_cnn.shape}')

# 10 dSTRFs spread over the fit data (lag 0 at the left), on one color scale:
# the LN dSTRF only changes in gain (the slope of the output nonlinearity). The
# CNN dSTRF also changes shape, as its relu subunits turn on and off; frame to
# frame the changes are subtle, and the dPCs below summarize them.
show = np.linspace(0, len(t_idx) - 1, 10).astype(int)
for name, d in [('LN', d_ln), ('CNN', d_cnn)]:
    plot_dstrf(d[:, show], title=f'{name} dSTRFs, 10 time points')
    figs[f'dstrf_{name.lower()}'] = plt.gcf()

########################################################
# 3. dPCs
# pcs: (output channel, pc, spectral channel, lag); pc_var: (pc, output
# channel), the fraction of the dSTRF variance along each dPC. Each dPC is then
# signed so that the stimulus projected onto it correlates positively with the
# response (red = more of this pattern, more spikes).
########################################################
pcs_ln, _, var_ln = compute_dpcs(d_ln, pc_count=N_PC, return_var=True)
pcs_cnn, _, var_cnn = compute_dpcs(d_cnn, pc_count=N_PC, return_var=True)
pcs_ln, _ = dpc_sign_by_resp(pcs_ln, X_est, Y_est)
pcs_cnn, _ = dpc_sign_by_resp(pcs_cnn, X_est, Y_est)

# The LN model's dPC1 is its STRF (wc x fir x wc), and it holds all the variance.
wc1, fir, wc2 = ln.layers[0].coefficients[:, 0, :], ln.layers[1].coefficients[:, 0, :], ln.layers[2].coefficients[:, 0]
strf = np.einsum('fk,lk,k->fl', wc1, fir, wc2)              # (chan, lag), lag 0 first
c = np.corrcoef(pcs_ln[0, 0, :, ::-1].ravel(), strf.ravel())[0, 1]
print(f'LN dPC1 vs STRF: r = {c:.3f}; LN pc_var {np.round(var_ln[:, 0], 3)}, CNN pc_var {np.round(var_cnn[:, 0], 3)}')

# Each channel is scaled by the stimulus SD so that weights on channels with
# little input variance are not overemphasized.
sd = X_est.std(axis=0)
fig, ax = plt.subplots(2, N_PC, figsize=(2.2 * N_PC, 4), sharex=True, sharey=True)
for row, (name, pcs, var) in enumerate([('LN', pcs_ln, var_ln), ('CNN', pcs_cnn, var_cnn)]):
    for k in range(N_PC):
        im = pcs[0, k, :, ::-1] * sd[:, None]                # lag 0 first
        mx = np.abs(im).max()
        ax[row, k].imshow(im, origin='lower', aspect='auto', cmap='bwr', vmin=-mx, vmax=mx,
                          extent=[0, D * 1000 / FS, 0, n_chan])
        ax[row, k].set_title(f'{name} dPC{k + 1} (var {var[k, 0]:.2f})', fontsize=8)
    ax[row, 0].set_ylabel('channel (low to high freq)')
for a in ax[-1]:
    a.set_xlabel('lag (ms)')
fig.tight_layout()
figs['dpcs'] = fig

########################################################
# 4. 1-D tuning along each dPC: prediction (color, by TSI) and actual response
# (gray), binned against the projection (in SD units)
########################################################
M = dpc_marginals(pcs_cnn, X_est, [predict(cnn, X_est), Y_est], pc_count=N_PC, flip_sign=False)
fig, ax = plt.subplots(1, N_PC, figsize=(2.2 * N_PC, 2.2), squeeze=False)
for k, a in enumerate(ax[0]):
    tsi = M['tsi'][0][0, k]
    a.plot(M['x'][1][0, k], M['y'][1][0, k], color='gray', lw=.8, label='actual')
    a.plot(M['x'][0][0, k], M['y'][0][0, k], color=tsi_color(tsi), lw=1.5, label='CNN prediction')
    a.axvline(0, color='gray', lw=.5)
    a.set_title(f'CNN dPC{k + 1}, TSI {tsi:.2f}', fontsize=8)
    a.set_xlabel('projection (SD)')
ax[0, 0].set_ylabel('mean rate')
ax[0, 0].legend(fontsize=6, frameon=False)
fig.tight_layout()
figs['dpc_tuning'] = fig

########################################################
# 5. SSRF: the CNN prediction binned over pairs of dPC projections, minus its
# value at (0, 0). An LN model's SSRF varies only along dPC1; structure along
# the other axes is the CNN's nonlinear tuning.
########################################################
ssrf = compute_ssrf(X_est, predict(cnn, X_est)[:, 0], pcs_cnn[0], pairs=[(0, 1), (0, 2)])
ax, _ = plot_ssrf(ssrf)
ax[0].figure.suptitle('CNN SSRF', fontsize=9)
ax[0].figure.tight_layout()
figs['ssrf'] = ax[0].figure

if FIGDIR:
    os.makedirs(FIGDIR, exist_ok=True)
    for k, f in figs.items():
        f.savefig(os.path.join(FIGDIR, f'12_dstrf_{k}.png'), dpi=150)
    print(f'figures saved in {FIGDIR}')
else:
    plt.show()
# [AGENT EDIT END]
