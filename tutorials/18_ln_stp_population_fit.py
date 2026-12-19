# [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: new tutorial, LN vs LN+STP population models on the demo data (adapted from 05_auditory_population_fit) | date: 2026-12-18]
"""LN vs LN+STP population models

Adapted from 05_auditory_population_fit.py. Two population models are fit to the
55-neuron demo recording (TAR010c, A1, natural sounds, 18-channel spectrogram at
100 Hz):

    LN:      wc.18x1x120.p.l2:4 - fir.25x1x120 - wc.120x55.l2:4 - dexp.55
    LN+STP:  wc.18x1x120.p.l2:4 - stp.1x120.u2 - fir.25x1x120 - wc.120x55.l2:4 - dexp.55

Both share a bank of 120 non-negative spectral filters (wc.p) and 25-lag temporal
filters (fir), mixed into the 55 outputs (wc) and passed through a double-
exponential output nonlinearity (dexp). The LN+STP model adds a short-term
plasticity (synaptic depression) stage to each of the 120 spectral channels
before the temporal filter. STP needs non-negative input, hence `.p` on the
first wc; `.l2:4` adds a weak L2 penalty (1e-4) to both wc layers. Compared with
Gaussian spectral filters (wc.g), this gives about the same prediction accuracy,
and the LN STRFs and LN+STP dPCs come out much more alike. `.u2` raises the upper
bound on the STP release fraction u from its default 0.2 to 2: in our batch 390
fits the default bound held u down, and the raised bound gave the best
predictions.

Then:
0. draw block diagrams of both models (`Model.plot_diagram`),
1. compare prediction accuracy (correlation on the held-out test set) per neuron,
2. compare the LN STRF of example neurons with the dynamic STRF (dSTRF) of the
   LN+STP model, summarized by its principal components (dPCs),
3. show each example neuron's subspace receptive field (SSRF): the LN+STP
   prediction as a function of the stimulus projected onto its first two dPCs.

The LN model's STRF is fixed: wc x fir x wc. The LN+STP model is nonlinear
before its temporal filter, so its "STRF" changes with the stimulus history. The
dSTRF is the gradient of the model output at one time point with respect to the
recent input; its PCs summarize how it varies across time points.

dSTRF warm-up: the STP layer has memory longer than the dSTRF window. dSTRFs
are computed on a short slice of stimulus ending at each time point, and STP
pads the start of each slice with copies of its first bin. Without a warm-up,
the oldest lag of the dSTRF stands in for all earlier history and picks up a
large, spurious component. `Model.dstrf(..., warmup=W)` evaluates W extra bins
of real history before the D-lag window and keeps only the last D lags.

Fitting follows the LBHB pipeline used for the batch 390 fits
(lite.tf.init.lr1e3.t3.es20.rb4-lite.tf.lr1e4.t5e4). A GPU is recommended;
with RAND_COUNT=4 both models take a while to fit. Set RAND_COUNT=1 for a
quicker, slightly worse fit.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import nems
from nems import Model
from nems.metrics import correlation
from nems.tools.dstrf import compute_dpcs, dpc_sign_by_resp, compute_ssrf, plot_ssrf

RAND_COUNT = 4         # random initial conditions for stage A, keep the best (rb4)
SEED = 0
EPOCH_LEN = 550        # bins per training sample (49500 = 90 x 550); needed for the validation split
D = 25                 # dSTRF window, lags (0-240 ms); matches the 25-lag fir. dSTRFs with D = 30
                       # were near zero beyond 250 ms
WARMUP = 100           # dSTRF warm-up, bins of history before the window (1 s)
TIMESTEP = 47          # spacing of dSTRF time points, bins
MAX_FRAMES = 3000      # max dSTRF time points
N_PC = 2               # dPCs to show per unit; the SSRF is drawn for dPC1 vs dPC2
N_EXAMPLES = 6         # example units: LN r >= R_MIN, largest STP gain (r_STP - r_LN) first;
R_MIN = 0.3           # or set EXAMPLE_UNITS to a list of unit indices
EXAMPLE_UNITS = None
FS = 100
FIGDIR = os.environ.get('NEMS_TUTORIAL_FIGDIR')  # if set, save figures there instead of showing them
FIGDIR = None  # if set, save figures there instead of showing them

########################################################
# Data
# est: 49500 bins of stimuli presented once; val (test): 1650 bins of
# stimuli presented many times, response averaged over repeats.
########################################################
try:
    training_dict, test_dict = nems.load_demo("TAR010c_data.npz")
except ValueError:
    nems.download_demo()
    training_dict, test_dict = nems.load_demo("TAR010c_data.npz")

cellids = training_dict['cellid']
# Log-compress the spectrogram, then scale each channel to [0, 1] using the
# fit data (like the LBHB loader's norm.l1).
lo = np.log1p(training_dict['spectrogram']).min(axis=0)
hi = np.log1p(training_dict['spectrogram']).max(axis=0)
def prep(x):
    return (np.log1p(x) - lo) / (hi - lo)

X_est, Y_est = prep(training_dict['spectrogram']), training_dict['response']
X_val, Y_val = prep(test_dict['spectrogram']), test_dict['response']
n_chan, n_units = X_est.shape[1], Y_est.shape[1]
print(f'fit: {X_est.shape} stim, {Y_est.shape} resp; test: {X_val.shape}, {Y_val.shape}')

# Cut the fit data into samples (S, T, N) so 20% of them can be held out for
# early stopping. STP restarts at each sample (padded with its first bin).
n_ep = X_est.shape[0] // EPOCH_LEN
Xs = X_est[:n_ep * EPOCH_LEN].reshape(n_ep, EPOCH_LEN, n_chan)
Ys = Y_est[:n_ep * EPOCH_LEN].reshape(n_ep, EPOCH_LEN, n_units)

########################################################
# Models
########################################################
LN_KW = f'wc.{n_chan}x1x120.p.l2:4-fir.25x1x120-wc.120x{n_units}.l2:4-dexp.{n_units}'
STP_KW = f'wc.{n_chan}x1x120.p.l2:4-stp.1x120.u2-fir.25x1x120-wc.120x{n_units}.l2:4-dexp.{n_units}'

# Block diagrams of the two architectures. Box height ~ number of channels;
# blue = linear, green = STP (adaptive, history-dependent gain), orange = static
# output nonlinearity. Labels give the layer keyword, shape and options.
fig, ax = plt.subplots(2, 1, figsize=(6.5, 5))
Model.from_keywords(LN_KW).plot_diagram(ax=ax[0], title='LN')
Model.from_keywords(STP_KW).plot_diagram(ax=ax[1], title='LN+STP')
fig.tight_layout()
figs = {'diagrams': fig}

########################################################
# Fitting (LBHB 2-stage fit)
# Stage A (lite.tf.init.lr1e3.t3.es20.rb4): for each of RAND_COUNT initial
# conditions (prior means, then random samples from the priors), fit with the
# output nonlinearity skipped, initialize the dexp from the response
# statistics, and fit again with it. Keep the init with the lowest error.
# Stage B (lite.tf.lr1e4.t5e4): continue with a smaller learning rate.
########################################################
STAGE_A = {'cost_function': 'nmse', 'learning_rate': 1e-3, 'early_stopping_tolerance': 1e-3,
           'validation_split': 0.2, 'early_stopping_patience': 150, 'early_stopping_delay': 100,
           'epochs': 5000}
STAGE_B = {**STAGE_A, 'learning_rate': 1e-4, 'early_stopping_tolerance': 5e-4, 'validation_split': 0.0}


def init_dexp(model, Y):
    """Start the dexp near the response range: base = mean - sd, amplitude = 4 sd."""
    r = Y.reshape(-1, Y.shape[-1])
    sd = r.std(axis=0)
    nl = model.layers[-1]
    nl.set_parameter_values({'base': r.mean(axis=0) - sd, 'amplitude': 4 * sd,
                             'shift': nl['shift'].values, 'kappa': np.zeros_like(sd)})
    return model


def fit_lbhb(model, X, Y, rand_count=RAND_COUNT, seed=SEED):
    inits = [model.copy()] + [model.sample_from_priors(seed=seed + i) for i in range(rand_count - 1)]
    fits, E = [], []
    for i, m in enumerate(inits):
        print(f'{model.name}: stage A, init {i + 1}/{rand_count}')
        m.layers[-1].skip_nonlinearity()
        m = m.fit(X, Y, backend='tf', fitter_options=STAGE_A, batch_size=None, verbose=0)
        m.layers[-1].unskip_nonlinearity()
        m = init_dexp(m, Y)
        m = m.fit(X, Y, backend='tf', fitter_options=STAGE_A, batch_size=None, verbose=0)
        fits.append(m)
        E.append(m.results.final_error)
    E = np.nan_to_num(np.array(E, dtype=float), nan=np.inf)
    best = fits[int(np.argmin(E))]
    print(f'{model.name}: stage A errors {np.round(E, 4)}, best init {np.argmin(E) + 1}; stage B')
    return best.fit(X, Y, backend='tf', fitter_options=STAGE_B, batch_size=None, verbose=0)


ln = Model.from_keywords(LN_KW); ln.name = 'LN'
stp = Model.from_keywords(STP_KW); stp.name = 'LN+STP'
ln = fit_lbhb(ln, Xs, Ys)
stp = fit_lbhb(stp, Xs, Ys)

########################################################
# Prediction accuracy on the test set
########################################################
def predict(model, X):
    """Model output for X; keyword models also return intermediate layer outputs (dict), keep the last."""
    p = model.predict(X)
    return p['output'] if isinstance(p, dict) else p


r_ln = correlation(predict(ln, X_val), Y_val)
r_stp = correlation(predict(stp, X_val), Y_val)
better = np.mean(r_stp > r_ln)
print(f'mean r: LN {r_ln.mean():.3f}, LN+STP {r_stp.mean():.3f}; LN+STP better for {better:.0%} of {n_units} units')

fig, ax = plt.subplots(figsize=(3.2, 3.2))
ax.scatter(r_ln, r_stp, s=10, c='k')
m_ = max(r_ln.max(), r_stp.max()) * 1.05
ax.plot([0, m_], [0, m_], 'k--', lw=.5)
ax.set_xlim(0, m_); ax.set_ylim(0, m_); ax.set_aspect('equal')
ax.set_xlabel('LN prediction r'); ax.set_ylabel('LN+STP prediction r')
ax.set_title(f'test set, {n_units} units\nmean {r_ln.mean():.3f} vs {r_stp.mean():.3f}; '
             f'STP better {better:.0%}', fontsize=9)
fig.tight_layout()
figs['scatter'] = fig

########################################################
# LN STRF vs LN+STP dSTRF PCs for example units
########################################################
# Example units: well predicted (LN r >= R_MIN) and improved most by STP.
if EXAMPLE_UNITS is not None:
    units = list(EXAMPLE_UNITS)
else:
    ok = np.where(r_ln >= R_MIN)[0]
    units = list(ok[np.argsort(-(r_stp[ok] - r_ln[ok]))][:N_EXAMPLES])
print('example units (LN r, STP r):', [(str(cellids[u]), round(float(r_ln[u]), 3), round(float(r_stp[u]), 3)) for u in units])
sd = X_est.std(axis=0)   # filters below are scaled per channel by the stimulus SD


def ln_strf(model):
    """(R, chan, lag) STRFs of the wc -> fir -> wc stack, lag 0 first."""
    wc1 = model.layers[0].coefficients[:, 0, :]
    fir = model.layers[1].coefficients[:, 0, :]
    wc2 = model.layers[2].coefficients
    return np.einsum('fk,lk,kr->rfl', wc1, fir, wc2)


# dSTRF time points: every TIMESTEP bins, with D + WARMUP bins of history and
# sound present at the newest and oldest lag of the window.
smag = X_est.sum(axis=1)
t_idx = np.arange(D + WARMUP + 1, X_est.shape[0], TIMESTEP)
t_idx = t_idx[(smag[t_idx] > 0) & (smag[t_idx - D + 1] > 0)]
if len(t_idx) > MAX_FRAMES:
    t_idx = t_idx[np.linspace(0, len(t_idx) - 1, MAX_FRAMES).astype(int)]
print(f'dSTRF at {len(t_idx)} time points, D={D}, warm-up {WARMUP}')

dstrf = stp.dstrf(X_est, D=D, warmup=WARMUP, out_channels=units, t_indexes=t_idx, reset_backend=True)
# (unit, time point, chan, lag) -> dPCs (unit, pc, chan, lag); lag order oldest first
pcs, pc_mag = compute_dpcs(dstrf['input'], pc_count=max(N_PC, 5), flip_sign=False)

# Sign each dPC so the fit stimulus projected onto it correlates positively with
# the unit's response. PCA signs are arbitrary; this makes red mean "more spikes".
pcs, _ = dpc_sign_by_resp(pcs, X_est, Y_est[:, units])

# Subspace receptive field (SSRF): the LN+STP prediction on the fit data, averaged
# in a 2-D grid over the stimulus projected onto dPC1 and dPC2, minus its value at
# (0, 0). An LN model's SSRF would vary only along dPC1; structure along dPC2 shows
# how the STP model's tuning depends on stimulus history.
pred_est = predict(stp, X_est)
pairs = [(0, 1)]
ssrf = [compute_ssrf(X_est, pred_est[:, u], pcs[j], pairs=pairs) for j, u in enumerate(units)]

strf = ln_strf(ln) * sd[None, :, None]
dpc = pcs[..., ::-1] * sd[None, None, :, None]           # lag 0 first
var_frac = pc_mag / pc_mag.sum(axis=0, keepdims=True)

n_col = 1 + N_PC + len(pairs)
fig, ax = plt.subplots(len(units), n_col, figsize=(1.6 * n_col + .5, 1.3 * len(units)), squeeze=False)
for j, u in enumerate(units):
    panels = [('LN STRF', strf[u], '')] + \
             [(f'STP dPC{p + 1}', dpc[j, p], f'{var_frac[p, j]:.2f}') for p in range(N_PC)]
    for c, (name, k, txt) in enumerate(panels):
        a = ax[j, c]
        mx = np.abs(k).max()
        a.imshow(k, origin='lower', aspect='auto', cmap='bwr', vmin=-mx, vmax=mx,
                 extent=[0, k.shape[1] * 1000 / FS, 0, n_chan])
        a.set_xlim(0, D * 1000 / FS)
        a.text(.97, .95, txt, transform=a.transAxes, ha='right', va='top', fontsize=6)
        if j == 0: a.set_title(name, fontsize=8)
        if j < len(units) - 1: a.set_xticklabels([])
        else: a.set_xlabel('lag (ms)')
        a.set_yticks([])
    ax[j, 0].set_ylabel(f'{cellids[u]}\nr {r_ln[u]:.2f} / {r_stp[u]:.2f}', fontsize=7)
    a_ss = ax[j, 1 + N_PC:]
    plot_ssrf(ssrf[j], ax=a_ss, labels=False)
    for a, (p1, p2) in zip(a_ss, pairs):
        a.set_xticks([]); a.set_yticks([])
        if j == 0: a.set_title('SSRF (LN+STP pred)', fontsize=8)
        if j == len(units) - 1: a.set_xlabel(f'dPC{p1 + 1}', fontsize=7)
        a.set_ylabel(f'dPC{p2 + 1}', fontsize=7)
fig.suptitle('LN STRF vs LN+STP dSTRF PCs (number: dPC variance fraction) and SSRF (LN+STP prediction)\n'
             'row label: test r LN / LN+STP; channels low to high frequency', fontsize=8)
fig.tight_layout()
figs['strf_dpc'] = fig

# Fitted STP parameters: u (release fraction per bin) vs tau (recovery time)
# for each spectral channel, and a "net" u and tau for each unit.
# Each STP channel reaches unit j through its fir and the final wc, so its
# effective weight is w[k, j] = wc2[k, j] * ||fir_k|| (the split of gain between
# fir and wc2 is arbitrary, so wc2 alone is not comparable across channels).
# Channels whose first-layer (wc.p) weights are all zero get no input and are
# left out. u alone trades off against the scale of the first wc (depletion
# per bin is u x input), so each channel's u is scaled by its mean input,
# u_in = u x mean(x_k): the fraction released per bin at the average drive.
# (On the demo fit, scaling by input SD instead ranks units identically.)
# Two summaries per unit:
#   mean: sum_k |w| u_in / sum_k |w|             (weighted average; used below)
#   rms:  sqrt(sum_k (w u_in)^2 / sum_k w^2)     (rms of weight x u_in, sign-free)
# Net tau is weighted by |w| x u_in, so channels without depression (u near its
# lower bound, where tau has no effect) do not count.
u_, tau_ = [np.abs(np.ravel(p)) for p in stp.layers[1].get_parameter_values('u', 'tau')]
tau_ms = tau_ * 100 * 1000 / FS             # tau is in units of 100 bins
x_stp = np.asarray(stp.layers[0].evaluate(X_est)).reshape(X_est.shape[0], -1)
live = x_stp.mean(axis=0) > 1e-6 * x_stp.mean(axis=0).max()
fir_norm = np.linalg.norm(stp.layers[2].coefficients[:, 0, :], axis=0)
W = stp.layers[3].coefficients * fir_norm[:, None]      # (channel, unit)
W[~live] = 0
A = np.abs(W)
u_in = u_ * x_stp.mean(axis=0)
u_net = (A * u_in[:, None]).sum(0) / A.sum(0)
u_rms = np.sqrt(((W * u_in[:, None]) ** 2).sum(0) / (W ** 2).sum(0))
Au = A * u_in[:, None]
tau_net = (Au * tau_ms[:, None]).sum(0) / Au.sum(0)
gain = r_stp - r_ln
print(f'STP channels with input: {live.sum()} of {len(live)}; '
      f'u at lower bound (< 1e-4): {(u_[live] < 1e-4).sum()}')

fig, ax = plt.subplots(1, 3, figsize=(10, 3))
imp = A.sum(axis=1)
ax[0].scatter(tau_ms[live], u_[live], s=5 + 60 * imp[live] / imp.max(), c='k', alpha=.6)
ax[0].set(xscale='log', yscale='log', xlabel='tau (ms)', ylabel='u',
          title='STP channels (size: weight to units)')
sc = ax[1].scatter(tau_net, u_net, c=gain, cmap='viridis', s=18)
fig.colorbar(sc, ax=ax[1], label='r LN+STP - r LN')
ax[1].set(xlabel='net tau (ms)', ylabel='net u x input', title='units: |w|-weighted mean')
ax[2].scatter(u_net, u_rms, s=12, c='k')
lim = [0, max(u_net.max(), u_rms.max()) * 1.05]
ax[2].plot(lim, lim, 'r:', lw=1)
ax[2].set(xlim=lim, ylim=lim, xlabel='net u x input, |w| mean', ylabel='net u x input, rms',
          title='units: two weightings')
fig.tight_layout()
figs['stp_parms'] = fig

if FIGDIR:
    os.makedirs(FIGDIR, exist_ok=True)
    for k, f in figs.items():
        f.savefig(os.path.join(FIGDIR, f'18_ln_stp_{k}.png'), dpi=150)
    print(f'figures saved in {FIGDIR}')
else:
    plt.show()
# [AGENT EDIT END]
