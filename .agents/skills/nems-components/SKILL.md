---
name: nems-components
description: The building blocks of a NEMS model - the Model class and its pre-built subclasses (LN_STRF, LN_pop, CNN_pop, decoders, MultiTaskModel, ACNet), Layer subclasses with their Phi/Parameter containers and keyword registry, and how input/target/state data must be shaped and named. Use when building or reading a NEMS model, choosing layers or keywords, writing a new Layer, or debugging shape/name errors in Model.evaluate or Model.fit.
---
<!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: stub components skill | date: 2026-12-02] -->

# NEMS model components

> **Stub.** Overview plus pointers to source. Deeper material goes in `references/` (TODO).

A model is an ordered list of **Layers**. `Model.evaluate()` passes data through them in order
(NumPy). `Model.fit()` hands the same model to a **backend** (`scipy` or `tf`) for optimization and
returns a fitted copy.

## 1. Model (`nems/models/base.py`)

```python
from nems import Model
from nems.layers import WeightChannels, FIR, DoubleExponential

m = Model(name='LN')
m.add_layers(WeightChannels(shape=(18, 2)), FIR(shape=(15, 2)), DoubleExponential(shape=(1,)))
# same thing from keywords:
m = Model.from_keywords('wc.18x2-fir.15x2-dexp.1')
```

Key methods: `add_layers`, `insert_layers`, `get_layer` / `m.layers[...]`, `evaluate`, `predict`,
`fit`, `score`, `freeze_layers` / `unfreeze_layers`, `sample_from_priors`, `get/set_parameter_vector`,
`plot`, `summary`, `to_json` / `from_json`, `copy`, `dstrf`. `Model_List` holds several fits
(eg random initial conditions) and picks the best.

### Pre-built subclasses (`nems/models/`)

| Class | File | What it is |
|---|---|---|
| `LN_STRF` | `LN.py` | single-neuron linear-nonlinear STRF (optional low-rank / Gaussian `wc`) |
| `LN_pop` | `LN.py` | population LN model, shared or per-unit tuning |
| `CNN_pop` | `CNN.py` | population CNN (stacked wc/fir/relu) |
| `LN_reconstruction`, `CNN_reconstruction` | `decoder.py` | stimulus reconstruction (decoding) from neural responses |
| `binary` | `decoder.py` | binary decoder |
| `MultiTaskModel` | `Multitask.py` | shared layers + task-specific heads |
| `ACNet`, `load_acnet` | `ACNet.py` | pretrained auditory-cortex front end, used for embeddings |

## 2. Layer (`nems/layers/base/`)

Each Layer defines:
- `initial_parameters()` returns a `Phi`, a container of `Parameter` objects (values, bounds,
  priors from `nems.distributions`, frozen flag).
- `evaluate(*inputs)` is the NumPy forward pass.
- `from_keyword(kw)` is a staticmethod decorated with `@layer('kw')` (`nems/registry.py`) that parses
  a keyword string into a Layer.
- `as_tensorflow_layer()` is optional. It is required for `backend='tf'`.

Common layers (`from nems.layers import ...`) and their keywords:

| Keyword | Layer | Role |
|---|---|---|
| `wc` | `WeightChannels` (`.g` = `WeightChannelsGaussian`) | spectral weighting / channel mixing |
| `fir` | `FiniteImpulseResponse` / `FIR` | temporal filter (conv over time) |
| `strf` | `STRF` | full-rank spectro-temporal filter |
| `dexp`, `relu`, `sig`, `lvl`, `dlog`, `prelu`, `srelu` | nonlinearities | static output nonlinearity, level shift, log compression |
| `stategain`, `sdexp`, `statehinge` | state layers | modulate a prediction by a state signal (pupil, behavior) |
| `stp` | `ShortTermPlasticity` | synaptic depression/facilitation |
| `conv2d`, `dfir`, `bn`, `pow`, `cat`, `mult` | misc | CNN pieces, concatenation, products |

List everything registered: `from nems.registry import keyword_lib; keyword_lib.list`.
Keyword grammar: layers joined by `-`, options by `.`, shapes by `x` (eg `wc.18x3.g`, `fir.15x3`).
Writing a new Layer: `tutorials/10_new_layers_pt1.py` and the `nems-new-layer` skill (layer contract).

## 3. Data formatting

- Arrays are **(T, N)**: time bins × channels. With trials/samples: **(S, T, N)**. The TF backend
  always works on (S, T, N) and adds S=1 if needed.
- `input` can be one array or a dict of named arrays. Default names (`nems/tools/dataset.py`
  `DataSet`): `'input'`, `'state'`, `'target'`, `'output'`.
- Layers pick their data by name with `input=` / `output=` kwargs, eg
  `WeightChannels(shape=(18,4), input='stimulus')`, `StateGain(..., input=['pred','state'])`.
  See `tutorials/06_less_simple_fit.py` and `13_state.py`.
- Demo data (`nems.load_demo()`) returns `(train, test)` dicts with `'spectrogram'` (T, 18) and
  `'response'` (T, N_cells).
- `nems.tools.recording.Recording` / `signal.py` hold epoch-annotated signals (the format nems_db
  produces). `Model.predict_recording(rec, input_name='stim', output_name='resp')` evaluates on one.
- dtype defaults to float32 for TF fits.

## TODO (expand this stub)
- `references/layers.md`: full keyword table with options (generate from `keyword_lib`)
- `references/data.md`: Recording/Signal/epochs and jackknife splitting (`nems.preprocessing`)
- Parameter freezing, priors, regularizers (`tutorials/08_freeze_parameters.py`)
- Save/load (`nems.tools.json`) and `model.meta`
