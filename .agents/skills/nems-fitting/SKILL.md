---
name: nems-fitting
description: Fitting a NEMS model well - choosing the scipy or TensorFlow backend, fitter_options for each (cost functions, learning rate, epochs, early stopping, validation split), data shapes and batch_size, staged fits (output nonlinearity skipped first, frozen layers or parameters), random restarts from the priors, the LBHB two-stage recipe (Model.fit_LBHB, tutorial 18's fit_lbhb), est/val splits and jackknifed fits, and scoring. Use when a fit is slow, stuck, unstable or worse than expected, when setting up fits of a new model or dataset, or when comparing fits across options. Building models is in nems-components; first demo fits are in nems-getting-started.
---
<!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: new fitting skill (gap found while testing all tutorials) | date: 2026-12-20] -->

# Fitting NEMS models

`Model.fit(input, target, backend=..., fitter_options={...}, **eval_kwargs)` returns a fitted
**copy**; the original is unchanged. `fitted.results` (a `FitResults`) has `initial_error`, `final_error`,
initial and final parameters and backend details. Tutorials: 04 (backend options, random
restarts), 08 (freezing), 09 (splits, jackknife), 18 (the LBHB recipe on a population model).

## Backends

| | `backend='scipy'` (default) | `backend='tf'` |
|---|---|---|
| Optimizer | `scipy.optimize.minimize` (L-BFGS-B) | Adam, gradients through TensorFlow |
| Use for | small models, LN STRFs of single neurons, CPU | CNNs, populations, STP, anything with >~1000 parameters; GPU |
| `fitter_options` | `{'cost_function': 'nmse', 'options': {'maxiter': 100, 'ftol': 1e-4}}` | `{'cost_function', 'learning_rate', 'epochs', 'early_stopping_*', 'validation_split'}` |
| Default cost | `'nmse'` | `'squared_error'` |
| Needs | nothing extra | every layer's `as_tensorflow_layer` (all built-in layers have one) |

TF options (`nems/backends/tf/backend.py::_fit`): `cost_function` (`'squared_error'`, `'nmse'`,
`'nmse_shrinkage'`, `'poisson'`, `'binary_crossentropy'`, or a callable), `learning_rate`
(1e-3), `epochs` (1000), `early_stopping_delay` (100 epochs before checking), `early_stopping_patience`
(150), `early_stopping_tolerance` (5e-4; 0 disables), `validation_split` (fraction of samples held
out to drive early stopping; needs data with a sample axis, see below), `validation_data`,
`grad_clipnorm` (1.0), `fit_algorithm='can'` (keras `Model.fit` instead of the custom loop).
Unknown keys are logged and ignored, so check spelling.

## Data shape and batch_size

- Arrays are `(T, N)` or `(S, T, N)` (samples / trials / epochs first). The TF backend always
  fits `(S, T, N)`; a 2-D array becomes one sample.
- `validation_split` splits **samples**, so cut a long `(T, N)` recording into samples first, eg
  `X.reshape(S, T // S, N)` (tutorials 12 and 18 use 550-bin samples). With one sample there is
  nothing to hold out.
- Pass `batch_size=None` to fit all samples as one batch (what the LBHB fits do); an int gives
  minibatches.
- Named inputs: pass a dict, `model.fit({'stim': X, 'state': S}, Y, input_name='stim',
  state_name='state')` (tutorials 06, 13).

## Staged fits

The usual problem is a saturating output nonlinearity (`dexp`, `relu` with shift) that starts far
from the data, so gradients vanish. Fit the linear part first:

```python
model.layers[-1].skip_nonlinearity()          # output NL becomes identity (+ offset)
model = model.fit(X, Y, backend='tf', fitter_options=fo)
model.layers[-1].unskip_nonlinearity()
model = model.fit(X, Y, backend='tf', fitter_options=fo)
```

Freezing: `model.freeze_layers('wc', 'fir')` / `unfreeze_layers()` (names or indices),
`layer.freeze_parameters('kappa')`, and `fit(..., freeze_layers=[...])` for one call;
`model.parameter_info` shows the counts (tutorial 08).

## Random restarts

`model.sample_from_priors(seed=i)` returns a copy with parameters drawn from the priors (the
initial values are the prior means). Fit several and keep the lowest `results.final_error` on
the fit data. `Model_List(model, samples=N).fit(...)` does this for you, then
`.get_best_fit` (a property; tutorial 04).

## LBHB recipe

`Model.fit_LBHB(X, Y)` (`nems/models/base.py`): fresh sample of the priors (`init_from_priors`,
`seed`), stage 1 with the output NL skipped at 10x learning rate and tolerance for `epochs // 2`,
then stage 2 with it on. Defaults `nmse`, lr 1e-3, 8000 epochs, tolerance 1e-4, `batch_size=None`;
X and Y must be `(S, T, N)`. Subclasses override `fit_LBHB_defaults`.

Tutorial 18's `fit_lbhb` is the fuller version used for the batch 390 population fits
(`lite.tf.init.lr1e3.t3.es20.rb4-lite.tf.lr1e4.t5e4`): 4 random restarts of stage A
(NL skipped, then NL on after `init_dexp` sets the dexp base / amplitude from the response mean
and SD), keep the best, then stage B at lr 1e-4 on all data. Copy it for new population models.

## Evaluation

- Hold out data: `nems.preprocessing.indices_by_fraction` + `split_at_indices` (time or neurons),
  or the demo's separate test set.
- Jackknife: `JackknifeIterator(X, target=Y, samples=K)`, `get_fitted_jackknifes(model)`,
  `get_predicted_jackknifes(fits)` -> dict with `'output'` and `'target'` stitched from the
  held-out folds (tutorial 09).
- Score: `model.score(X, Y)` (correlation by default) or `nems.metrics.correlation(pred, Y)`,
  per output channel.

## Common problems

- **TF fit stops after ~delay epochs with little change:** tolerance too large for the cost scale
  (`squared_error` on spike counts can be large); use `nmse` or lower the tolerance.
- **NaN cost:** learning rate too high, or a layer's prior/bounds allow invalid values; lower lr,
  check `model.layers[i].bounds`.
- **Different results each run:** priors are sampled without a seed; pass `seed=`.
- **"Backend (tf) prediction differs from numpy" warning:** large layers on Ampere+ GPUs used
  TF32; nems disables it, so this now indicates a real mismatch in a layer's TF code.
- **`predict` returns a dict:** the model has several named outputs (eg from `input=`/`output=`
  layer options); take `pred[model.output_name]` or the last layer's output name. Models built
  with `from_keywords` return an array (since 2026-12-20; models saved between 2026-09-25 and then
  still return a dict with an `'output'` key).
