---
name: nems-getting-started
description: First NEMS model fits using the bundled demo data (A1 natural-sound spectrograms and responses) and the numbered tutorials/ scripts - fit an LN STRF with the scipy backend, a population or CNN model with the TensorFlow backend, then predict, score and plot. Use when a user is new to NEMS, asks for a demo or example fit, or wants a minimal working script to adapt to their own data.
---
<!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: stub getting-started skill | date: 2026-12-02] -->

# Getting started with model fitting

> **Stub.** A minimal path through the demos. Prerequisite: NEMS installed (`nems-install` skill).
> Model and layer concepts are covered in the `nems-components` skill.

## 1. Demo data

```python
import nems
nems.download_demo()                         # once; saves to nems/tools/demo_data/saved_data/
train, test = nems.load_demo()               # 'TAR010c-18-2.npz': one A1 neuron
train, test = nems.load_demo('TAR010c_data.npz')   # 55 simultaneously recorded A1 neurons
X, Y = train['spectrogram'], train['response']     # (T, 18) and (T, N), 100 Hz
Xt, Yt = test['spectrogram'], test['response']
```

`load_demo(tutorial_subset=True)` truncates the data for fast toy fits.

## 2. Single-neuron LN model (scipy backend, CPU)

```python
from nems import Model
m = Model.from_keywords('wc.18x2.g-fir.15x2-dexp.1')
m = m.sample_from_priors()   # optional random init
m = m.fit(X, Y, backend='scipy', fitter_options={'options': {'maxiter': 100, 'ftol': 1e-4}})
pred = m.predict(Xt)['output']   # see gotcha below
r = m.score(Xt, Yt)          # correlation by default (r ~0.39 here with tutorial_subset)
m.plot(Xt, target=Yt)
```

Based on `tutorials/02_auditory_data_fit.py`.

**Gotcha:** keyword-built models name each layer's output (`'wc'`, `'fir'`, ...), so `predict()`
returns a dict of all intermediate arrays and the prediction is under `'output'`. Models built with
`add_layers(...)` and unnamed layers return a plain array. `score()` handles both cases.

## 3. Population or CNN model (TF backend, GPU recommended)

```python
fo = {'cost_function': 'squared_error', 'learning_rate': 1e-3, 'epochs': 2000,
      'early_stopping_delay': 50, 'early_stopping_patience': 100, 'early_stopping_tolerance': 1e-3}
train, test = nems.load_demo('TAR010c_data.npz')      # Y is (T, 55)
# 30 parallel rank-1 spectral filters -> FIR -> ReLU -> mix to 55 neurons -> ReLU
m = Model.from_keywords('wc.18x1x30-fir.15x1x30-relu.30-wc.30x55-relu.55')
m = m.fit(train['spectrogram'], train['response'], backend='tf', fitter_options=fo)
r = m.score(test['spectrogram'], test['response'])    # one r per neuron
```

Same architecture as `tutorials/05_auditory_population_fit.py` (built there with `add_layers`).
Pre-built classes (`LN_pop`, `CNN_pop`) are an alternative to keyword strings. Common practice is to initialize with a short, high-learning-rate
fit, then refine with a lower learning rate.

## 4. Tutorial map (`tutorials/`)

| Script | Topic |
|---|---|
| `01_simple_fit.py` | toy data, build/fit/predict a 2-layer model |
| `02_auditory_data_fit.py` | LN STRF on demo neuron, scipy |
| `03_cnn_model.py` | LN vs CNN on one cell, TF |
| `04_backend_fits.py` | scipy vs TF options |
| `05_auditory_population_fit.py` | population LN/CNN on 55 cells, TF |
| `06_less_simple_fit.py` | multiple named inputs, custom Layer |
| `07_keywords.py` | building models from keywords |
| `08_freeze_parameters.py` | staged fits with frozen layers |
| `09_preprocessing.py` | est/val splits, jackknife |
| `10_new_layers_pt1.py` | writing a new Layer |
| `11_diagnosing_fits.py` | fit debugger |
| `12_auditory_dstrf.py` | one neuron, LN vs small CNN: predicted vs actual PSTH, dSTRFs, dPCs (`pc_var`, response-signed), 1-D dPC tuning with TSI (`dpc_marginals`), SSRF; a few min on CPU <!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: tutorial 12 rewrite | date: 2026-12-20] --> |
| `13_state.py` | state-dependent models (StateGain) |
| `14_manifold_projection.py` | project a sound into the ACNet manifold (`load_acnet().get_embeddings`) |
| `15_nn_simple.py` (+ `.ipynb`) | LN vs a small 2-layer network on synthetic data with a 2nd-order term |
| `17_acnet_embeddings.py` | pretrained ACNet front end |
| `18_ln_stp_population_fit.py` | population LN vs LN+STP (`stp.u2`) on 55 cells: test r scatter, LN STRF vs STP dPCs (dSTRF warm-up) and SSRFs (`nems.tools.dstrf.compute_ssrf` / `plot_ssrf`), TF; model block diagrams (`Model.plot_diagram`), STP u vs tau and per-unit net u, tau; ~15 min on a GPU <!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: tutorial 18 | date: 2026-12-18] --> |

<!-- [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: record headless test run of all tutorials | date: 2026-12-20] -->
All tutorials ran headless (`MPLBACKEND=Agg`) on 2026-12-20, on a workstation with a GPU:
under 10 s for 01, 06-11, 13, 14, 17; about 30-60 s for 02, 03, 05, 15; ~1.5 min for 12;
~5 min for 04 (five scipy fits); ~15 min for 18. Fits on synthetic data with `maxiter` 2-10
(01, 06, 08) report "Fit successful: False" because they stop at the iteration limit, which is
expected. `tutorials/tests/` holds developer test scripts (STRF layer, keras "canned" fit), not
tutorials.
<!-- [AGENT EDIT END] -->

## 5. Tips
- Interactive figures: `plt.ion()` or set `backend: Qt5Agg` / `interactive: True` in matplotlibrc.
- Quick toy fits: scipy `fitter_options={'options': {'maxiter': 2, 'ftol': 1e-2}}`.
- If TF fits are slow, check the GPU is in use (`nems-install` skill, `scripts/check_gpu.py`).
- Fit options, staged fits, random restarts and the LBHB recipe: `nems-fitting` skill.  <!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: link fitting skill | date: 2026-12-20] -->

## TODO (expand this stub)
- Fitting your own data: from a (T, N) array, and from a `Recording`
- Jackknifed or held-out evaluation and noise-corrected r (`nems.metrics`)
- Saving and reloading fitted models
