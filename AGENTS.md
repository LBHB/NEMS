# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, Gemini CLI, etc.) working in this repository.
This is the canonical agent-instructions file; `CLAUDE.md` just imports it.

<!-- [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: agent skills index; AGENTS.md is now canonical | date: 2026-12-02] -->
## Agent skills

Task-focused skills live in `.agents/skills/<name>/SKILL.md` (Agent Skills format: YAML front matter
with `name` + `description`, then Markdown). `.claude/skills` is a symlink to the same folder, so
Claude Code loads them natively; other agents should read the relevant `SKILL.md` when a task
matches its description.

| Skill | Use when |
|---|---|
| `nems-install` | installing NEMS, setting up a Python env, getting TensorFlow to see the GPU (CUDA/cuDNN) |
| `nems-components` | understanding `Model` / subclasses, `Layer` / `Phi` / `Parameter`, keywords, and data shapes |
| `nems-new-layer` | writing or modifying a `Layer` subclass and registering its keyword |
| `nems-getting-started` | first model fits from the demo data and `tutorials/` scripts (scipy and TF backends) |
| `nems-fitting` | backends and fitter options, data shapes / batch_size, staged fits, freezing, random restarts, the LBHB recipe (`fit_LBHB`), jackknife, common fit problems |  <!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: fitting skill | date: 2026-12-20] -->
| `nems-subspace` | dSTRFs, dPCs (subspace filters), projecting a stimulus onto them, and SSRFs (`nems.tools.dstrf`) |  <!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: subspace skill | date: 2026-12-20] -->
| `nems-visualization` | plotting STRFs, STRF tuning (nonparametric, Gabor), predicted vs actual PSTHs, dPCs, SSRFs, model diagrams |  <!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: visualization skill | date: 2026-12-20] -->

New skills: one folder per skill, `name` must match the folder name (lowercase, hyphens), keep
`SKILL.md` short and put long material in `references/` next to it.
<!-- [AGENT EDIT END] -->



## Project Overview

NEMS (Neural Encoding Model System) is a Python library for fitting mathematical models to time series data, primarily used to develop and test computational models of auditory encoding in the brains of behaving mammals. Published as `PyNEMS` on PyPI.

This is a refactored version of the archived [NEMS0](https://github.com/LBHB/NEMS0).

## Build & Test Commands

```bash
# Install (editable, with dev tools)
pip install -e .[dev]

# Install with TensorFlow/GPU support
pip install -e .[dev,tf]     # and/or torch: .[dev,torch]

# Run all tests
pytest

# Run a single test file
pytest tests/test_registry.py

# Run a specific test
pytest tests/test_registry.py::test_function_name -v
```

## Architecture

### Core Pipeline: Model → Layers → Backend → Fit

The central workflow is: build a `Model` from `Layer`s, then call `model.fit(input, target, backend=...)` which delegates to a `Backend` for optimization.

**`nems.models.base.Model`** — The primary user-facing class (`from nems import Model`). Holds an ordered collection of Layers, manages evaluation (forward pass), fitting, and prediction. Pre-built model subclasses exist in `nems/models/` (e.g., `LN_STRF`, `CNN_pop`).

**`nems.layers.base.Layer`** — Each Layer encapsulates one data-transformation step. Layers define:
- `evaluate()` — the forward computation (NumPy-based)
- `initial_parameters()` — returns a `Phi` containing `Parameter` objects
- `from_keyword()` — constructs a Layer from a keyword string (registered via `@layer` decorator)

All Layer subclasses auto-register in `Layer.subclasses` dict via `__init_subclass__`.

**`nems.layers.base.Phi` / `Parameter`** — `Phi` is a container for a Layer's fittable parameters. Each `Parameter` has values, bounds, and optional priors (from `nems.distributions`).

**`nems.backends`** — Backends translate the NumPy-based Model into an optimization framework:
- `scipy` (default) — SciPy minimize-based optimization
- `tf` / `tensorflow` — TensorFlow-based optimization (optional dependency, only imported if used)
- `torch` / `pytorch` — PyTorch version of the `tf` backend, same `fitter_options` (optional dependency, only imported if used). Layers need `as_torch_layer()`. Don't use `torch.optim` in NEMS: creating an optimizer after TensorFlow was imported can crash python.

Each backend implements `_build()`, `_fit()`, and `predict()`. Selected via `model.fit(..., backend='scipy')` or `model.fit(..., backend='tf')`.

**`nems.models.dataset.DataSet`** — Container that tracks input/state/target/output arrays flowing through a Model during evaluation and fitting.

### Keyword Registry System

`nems.registry.keyword_lib` is a global `KeywordRegistry` that maps short string keywords to Layer constructors. Layers register via the `@layer('keyword_name')` decorator on their `from_keyword` staticmethod. Models can be constructed from keyword strings: e.g., `Model.from_keywords('wc.18x1-fir.15x1-dexp.1')`.

### Data I/O (`nems.tools`)

- `signal.py` — `SignalBase`, `RasterizedSignal`, `PointProcess` classes for time series data with epoch/channel metadata
- `recording.py` — `Recording` class that holds a dictionary of Signal objects
- `epoch.py` — Epoch manipulation utilities (merge, intersect, filter by name)
- `demo_data/` — Download and load demo datasets

### Other Modules

- `nems.preprocessing` — Spectrogram generation, normalization, raster conversion, data splitting (jackknife)
- `nems.metrics` — Performance metrics (correlation, noise-corrected r)
- `nems.visualization` — matplotlib-based plotting for models, layers, fits, and dSTRF analysis
- `nems.distributions` — Prior distributions for Bayesian parameter specification (Normal, HalfNormal, Uniform, Beta, Gamma, Exponential)

## Key Conventions

- Data arrays are shaped `(T, N)` where T = time bins, N = channels. When samples are present: `(S, T, N)`.
- `numpy >= 1.24.4` is required. NumPy 2.x is supported (the py3.12 env runs 2.5). <!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: NumPy 2 now supported | date: 2026-12-02] -->
- TensorFlow backend is optional and lazily imported — code should work without it installed.
- The `@layer` decorator in `nems.registry` is used to register Layer keyword parsers; new layers should follow this pattern.
<!-- [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: record the wc.g sd-bound parity issue | date: 2026-11-23] -->
- The TF backend rescales some parameters internally (eg `WeightChannelsGaussian.sd` ×10, divided back in `weights_to_values`). Bounds passed to TF must be on the same scale, and changing them changes fit results: a 2026 bound fix that scaled the sd lower bound made `wc.g` fits worse than 2024 ones, and was offset by setting the default lower bound to 0.005 (`b42ff3c`). History and parity tests: nems_db `.claude/skills/nems_models/references/fit_parity_2024_2026.md`.
<!-- [AGENT EDIT END] -->
- Tutorials are in `tutorials/` (numbered Python scripts) and `tutorials/notebooks/` (Jupyter).
- **Agent code edits:** Wrap any new or modified block of code introduced by an agent with start/end comment tags:
  ```python
  # [AGENT EDIT START | agent: <agent> | user: <user> | reason: <description> | date: YYYY-MM-DD]
  ... new/edited code ...
  # [AGENT EDIT END]
  ```
  This makes agent-introduced changes easy to search for (e.g., `grep -r "AGENT EDIT"`), audit, and revert.
