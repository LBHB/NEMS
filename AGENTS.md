# NEMS v2 Rehaul Agent Guide

## Mission
Implement the NEMS rehaul on a dedicated development branch nems_v2 while preserving the core layer-based modeling concept and prior/parameter workflow.

## Environment
Use conda environment `nems_v2` for all validation and test runs.

## Primary Architecture Targets
1. Keep flexible layer-based model construction as the core abstraction. Models can be defined by a series/list of nems layers names or a keyword string. The backends build a model based on the nems layers list (has to compile a backend model based on the nems front end)
2. Keep TensorFlow/Keras backend support for model fitting and inference.
3. Add a PyTorch backend with matching core fit/infer behavior.
4. Remove runtime reliance on numpy-based evaluation paths for fit/predict.
5. Replace DataSet-centric runtime flows with generator/batch-first data handling.
6. Accept numpy arrays as user input, then auto-convert to backend tensors and iterator/batch form.
7. Preserve current priors and core layer structures unless explicitly re-scoped. 

## Non-Goals For Early Milestones
1. Full parity for every advanced layer in the first Torch milestone.
2. New feature expansion unrelated to backend/runtime migration.
3. Cosmetic API changes without measurable runtime/test benefits.

## Validation Gates
Use ferret data from `nems_db` recording URIs for backend validation.

### Gate 1: Single-Backend Smoke Fit
1. Fit a canonical popLN (population LN STRF) model on ferret data using one backend (`tf` or `torch`).
2. Report:
`results.final_error`, holdout correlation, fit runtime seconds.
3. Pass criterion (default):
holdout correlation >= `0.05`.

### Gate 2: TensorFlow vs PyTorch Parity
1. Fit equivalent models on the same ferret dataset split for `tf` and `torch`.
2. Report both backend metrics and their deltas.
3. Pass criteria (default):
each backend holdout correlation >= `0.05`, and absolute correlation delta <= `0.10`.


### Gate 3: Build identical TensorFlow and PyTorch model from same nems layers
1. Define nems layers both as list of layers objects as well as based on keyword strings
2. Make sure backend for both tf and torch have build constructors that properly handle nems layer to backend model conversion
3. Fit both models and check equivalence

### Gate 4: Model similarity check
1. Build model with either TensorFlow or PyTorch backend and fit.
2. Transfer learned parameters from fit model to identical layer structure with different backend and evaluate. Should have near similar prediction. 


## Canonical Validation Script
Use:
`scripts/validation/backend_validation.py`

Modes:
1. `smoke` for one backend
2. `parity` for `tf` vs `torch`

Notes:
1. The validation gate now defaults to a population LN (`popLN`) style fit (multi-cell output), not a single-cell LN proxy.
2. `--cell-index` remains available as a debug override for single-cell troubleshooting.
3. The script can save STRF artifacts for top test-correlated cells (including a TF/Torch difference panel when both backends are present).
4. `--two-stage-fit` enables LN-style fitting: stage 1 skip output nonlinearity, stage 2 enable output nonlinearity.

## Local Skills In This Repo
1. `skills/backend-fit-smoke`
Run fast, single-backend validation on ferret data from `nems_db`.
2. `skills/backend-parity-validation`
Run TensorFlow vs PyTorch parity validation and summarize gating outcomes.
3. `skills/hrtf-backend-validation`
Run synthetic HRTF backend gates and real-data HRTF parity/fidelity checks (including plot artifacts).

## Environment Requirements
1. `NEMS_DB_RECORDING_URI` must point to a ferret recording URI resolvable by `nems.tools.recording.load_recording`.
2. TensorFlow and PyTorch dependencies must be installed for the backends under test.
3. If Torch backend is not yet implemented, run parity with `--allow-missing-backends` and mark status as blocked, not passed.

## Progress Report (Updated: 2026-02-24)
1. Backend-first predict routing is implemented in `Model.predict` with safe fallback to NEMS/numpy evaluate paths.
2. `Model.predict(..., return_raw=True)` is implemented and returns dict-like forward outputs for TF/Torch backends.
3. Torch `predict` now runs backend-native forward pass (no recursion through `Model.predict`), with shape handling for 2D and 3D inputs.
4. TF `predict` now selects final output consistently in multi-output models and supports raw output dict mode.
5. Added `InputAdapter` migration layer:
`nems/models/input_adapter.py`
This currently provides:
`for_fit`, `for_predict`, `for_evaluate`.
6. `Model.fit` now uses `InputAdapter.for_fit(...)` instead of ad-hoc input-branching logic.
7. `Model.predict` uses `InputAdapter.for_predict(...)` to infer/filter dict input keys.
8. `Model.evaluate` uses `InputAdapter.for_evaluate(...)` and now supports tf dataset/sequence output-only evaluation via backend when `return_full_data=False`.
9. Combined dict input support added for fit:
`{'stim': X, 'resp': Y}` can be passed as `input` with `target=None`, and adapter infers target/input mapping.
10. `simple_generator` bugfixes in `nems/backends/tf/tools.py`:
fixed non-dict input packaging and missing `copy` import.
11. Added/updated tests:
- `tests/models/test_model.py` (backend-first predict + return_raw behavior)
- `tests/models/test_input_adapter.py` (adapter routing/inference behavior)
- `tests/integration/test_input_format_gate.py` (format gate for array vs dict vs generator under TF fit/predict/evaluate)
12. Current targeted test status for migration work:
`21 passed, 11 deselected` in focused model+integration runs.
13. Torch input materialization path added in `InputAdapter`:
- torch fit now accepts tf `Sequence`, tf `Dataset`, and fn-style generator inputs by normalizing to array-backed `DataSet`.
- torch backend `predict` now accepts generator/sequence inputs via adapter materialization.
14. Added torch input-format gate in
`tests/integration/test_input_format_gate.py`
covering `fit`, `predict`, and `evaluate` across array/dict/generator formats.
15. Latest targeted validation in `nems_v2` conda env:
- `tests/models/test_input_adapter.py` + `tests/integration/test_input_format_gate.py`: `14 passed`.
- torch regression subset in `tests/models/test_model.py`: `4 passed` (`18 deselected`).
16. Added batch metadata to adapter outputs:
- `AdaptedInput` now tracks `has_batch_dim`, `was_unbatched`, `preserve_batch_chunks`.
- `broadcasted_data()` now prepends a singleton sample axis for unbatched inputs before sample broadcasting.
- `Model.evaluate(...)` now consumes evaluate-time batch metadata and preserves adapted data when batching.
17. Added tests for new metadata behavior and batched evaluate handling:
- `tests/models/test_input_adapter.py` (metadata + unbatched broadcast prepend behavior)
- `tests/models/test_model.py::TestEvaluate::test_evaluate_unbatched_with_batch_size_none`
18. Latest validation after metadata changes (`nems_v2` env):
- `tests/models/test_input_adapter.py` + selected `tests/models/test_model.py`: `8 passed`.
- `tests/integration/test_input_format_gate.py`: `2 passed`.
19. Added canonical adapter entrypoint:
- `InputAdapter.prepare(mode='fit'|'predict'|'evaluate', ...)`
  now serves as the single model-entry data normalization path.
20. `Model.fit`, `Model.predict`, and `Model.evaluate` now call
`InputAdapter.prepare(...)` directly instead of separate adapter methods.
21. Added adapter tests for unified prepare path:
- `tests/models/test_input_adapter.py` now validates `prepare(...)` for fit/predict/evaluate modes.
22. Latest validation after unified-entrypoint refactor (`nems_v2` env):
- `tests/models/test_input_adapter.py` + selected `tests/models/test_model.py`: `11 passed`.
- `tests/integration/test_input_format_gate.py`: `2 passed`.
23. Added backend payload plumbing from adapter:
- `PreparedInput.to_backend_payload(...)` now emits canonical backend-facing payload.
- `Model.fit(...)` now passes `prepared_input` and `backend_payload` into backend init and backend `_fit`.
24. Backend interfaces updated to accept adapter plumbing args:
- `Backend.__init__`, `Backend._build`, `Backend._fit`
- TF/Torch/SciPy backend signatures now accept/ignore/use `prepared_input` + `backend_payload` compatibly.
25. Added regression test for payload propagation:
- `tests/models/test_model.py::test_fit_passes_prepared_payload_to_backend`
26. Latest validation after backend payload plumbing (`nems_v2` env):
- `tests/models/test_model.py` targeted fit/evaluate subset: `11 passed` (`14 deselected`).
- `tests/models/test_input_adapter.py` + `tests/integration/test_input_format_gate.py`: `20 passed`.
27. Default fit backend switched to torch:
- `Model.fit(..., backend='torch')` is now the API default.
- `Model_List.fit(..., backend='torch')` is now the API default.
- Added regression test `tests/models/test_model.py::test_fit_default_backend_is_torch`.
28. Reduced direct `DataSet` creation in runtime helpers:
- `Model.generate_batch_data(...)` now routes input normalization through `InputAdapter.prepare(mode='evaluate')`.
- `Model.generate_layer_data(...)` now routes input normalization through `InputAdapter.prepare(mode='evaluate')`.
- Added explicit guardrails for tf dataset/sequence inputs in these legacy helper methods (`NotImplementedError` with guidance to use backend-native evaluate/predict).
29. Added tests for new helper guardrails:
- `tests/models/test_model.py::test_generate_layer_data_rejects_tf_dataset`
- `tests/models/test_model.py::test_generate_batch_data_rejects_tf_dataset`
30. Latest validation after helper migration (`nems_v2` env):
- selected `tests/models/test_model.py` fit/evaluate/helper subset: `13 passed` (`15 deselected`).
- `tests/models/test_input_adapter.py` + `tests/integration/test_input_format_gate.py`: `20 passed`.
31. Introduced array-focused runtime container:
- `nems/models/runtime_data.py::RuntimeData` added as a lightweight evaluate-loop data container for array/dict paths.
32. Evaluate helper migration:
- `InputAdapter.prepare(mode='evaluate')` now defaults to `RuntimeData` for array input and can force legacy `DataSet` via `prefer_dataset=True`.
- `Model.evaluate(...)` passes `prefer_dataset=as_dataset` so explicit `as_dataset=True` keeps legacy behavior.
- `Model.generate_layer_data(...)` and `Model.generate_batch_data(...)` now run through adapter normalization and operate on `RuntimeData` for array paths.
33. Output concatenation now uses adapter helper (`InputAdapter.concatenate_sample_outputs`) instead of hard-coding `DataSet` static helpers.
34. Latest validation after RuntimeData migration (`nems_v2` env):
- `tests/models/test_input_adapter.py` + `tests/models/test_model.py` + `tests/integration/test_input_format_gate.py`: `52 passed`.
- `tests/backends/test_backend_registry.py`: `4 passed`.
35. Added named-routing integration gate:
- new test `tests/integration/test_named_routing_gate.py` verifies a branched model with explicit input/output names (`stim` and `ctx` routed to separate initial layers, merged via `ConcatSignals`) and asserts convergence structure/shape invariants.
- gate covers numpy evaluate path and TensorFlow fit/predict/evaluate behavior, including `predict(..., return_raw=True)` output exposure for branch/intermediate/final outputs.
36. Latest validation with routing gate (`nems_v2` env):
- `tests/integration/test_named_routing_gate.py`: `2 passed`.
- `tests/integration/test_input_format_gate.py` + `tests/models/test_input_adapter.py` + `tests/models/test_model.py`: `52 passed`.
37. TensorFlow backend now prefers adapter payload fields (`data_format`, `inputs`, `targets`, `source`) in `_build`/`_fit` rather than assuming direct `DataSet` internals.
38. Latest post-payload-refactor validation (`nems_v2` env):
- `tests/integration/test_named_routing_gate.py`: `2 passed`.
- `tests/integration/test_input_format_gate.py` + `tests/models/test_input_adapter.py` + `tests/models/test_model.py`: `52 passed`.
- `tests/backends/test_backend_registry.py`: `4 passed`.
39. Added torch multi-input layer implementations:
- `ConcatSignals.as_torch_layer(...)`
- `MultiplySignals.as_torch_layer(...)`
40. Torch backend refactor:
- replaced strict `nn.Sequential` forward assumption with data-map-driven graph execution in `nems/backends/torch/backend.py`.
- torch forward now routes tensors by layer `input`/`output` names, enabling branch/merge topologies in backend-native fit/predict.
41. Added torch named-routing integration coverage:
- `tests/integration/test_named_routing_gate.py::test_named_routing_gate_torch_dict`
validates fit/predict/evaluate + `return_raw=True` for a branched (`stim`/`ctx`) model that converges via `ConcatSignals`.
42. Latest torch-routing validation (`nems_v2` env):
- `tests/integration/test_named_routing_gate.py`: `3 passed`.
- `tests/models/test_model.py -k torch`: `5 passed`.
- `tests/integration/test_input_format_gate.py` + `tests/models/test_input_adapter.py`: `22 passed`.
- `tests/models/test_model.py` + `tests/models/test_input_adapter.py` + `tests/integration/test_input_format_gate.py`: `52 passed`.
- `tests/backends/test_backend_registry.py`: `4 passed`.
43. Added torch fallback infrastructure for unported layers:
- `Layer.as_torch_layer(...)` now defaults to a numpy-evaluate wrapper (`nems/backends/torch/layer_tools.py`) so torch backend model construction no longer fails solely because a class lacks a native method.
- backend now tracks non-autograd fallback layers and blocks torch fitting with an explicit error message (prevents silent bad gradients).
44. Added native torch implementations for additional TF-backed layers:
- algebra: `SwapDims`, `ConcatSkip`, `ApplyHRTF`, `MultiplyByExp`, `ApplyHRTFGainLayer` (plus existing `ConcatSignals`, `MultiplySignals`)
- nonlinearity: `StaticNonlinearity`, `DoubleExponential`, `LogCompress`, `Sigmoid`, `Hinge` (plus existing `RectifiedLinear`)
- weight channels: `WeightChannelsMulti`, `WeightChannelsGaussian`, `WeightChannelsMultiGaussian`, `WeightGaussianExpand` (plus existing `WeightChannels`)
45. Added layer-level torch parity tests:
- `tests/layers/test_algebra.py`
- additions in `tests/layers/test_weight_channels.py`
- additions in `tests/layers/test_nonlinearity.py`
46. Added explicit model-level regression for fallback-fit rejection:
- `tests/models/test_model.py::test_fit_torch_rejects_numpy_fallback_layers`
47. Latest validation after broad torch layer expansion (`nems_v2` env):
- `tests/layers/test_algebra.py` + `tests/layers/test_weight_channels.py` + `tests/layers/test_nonlinearity.py`: `20 passed`
- `tests/models/test_model.py -k torch`: `6 passed`
- `tests/integration/test_named_routing_gate.py` + `tests/integration/test_input_format_gate.py` + `tests/models/test_input_adapter.py`: `25 passed`
- `tests/models/test_model.py` + `tests/models/test_input_adapter.py` + `tests/integration/test_input_format_gate.py`: `53 passed`
- `tests/backends/test_backend_registry.py`: `4 passed`
48. Added native torch implementations for core state layers:
- `StateGain.as_torch_layer(...)`
- `StateDexp.as_torch_layer(...)`
- `StateHinge.as_torch_layer(...)`
These preserve existing 2D numpy behavior and add sample-batched (3D) handling in torch backend flows.
49. State-layer test/coverage updates:
- Added torch parity checks in `tests/layers/test_state.py` for `StateGain`, `StateDexp`, and `StateHinge`.
- Added torch stategain fit smoke test:
`tests/models/test_model.py::test_fit_torch_backend_stategain_smoke`.
- Updated fallback-fit rejection test to use `ShortTermPlasticity` (still fallback-backed), since `StateGain` is now native.
50. Latest validation after state torch ports (`nems_v2` env):
- `tests/layers/test_state.py`: `7 passed`
- `tests/layers/test_algebra.py` + `tests/layers/test_weight_channels.py` + `tests/layers/test_nonlinearity.py` + `tests/layers/test_state.py`: `27 passed`
- `tests/models/test_model.py -k torch`: `7 passed`
- `tests/integration/test_named_routing_gate.py` + `tests/integration/test_input_format_gate.py` + `tests/models/test_input_adapter.py`: `25 passed`
- `tests/models/test_model.py` + `tests/models/test_input_adapter.py` + `tests/integration/test_input_format_gate.py`: `54 passed`
- `tests/backends/test_backend_registry.py`: `4 passed`
51. Current torch native coverage of TF-backed layers:
- native `as_torch_layer` now present for 23 TF-backed classes.
- remaining non-native (currently fallback-wrapped): `Conv2d`, `STRF`, `HRTF`, `HRTFGainLayer`, `HRTFGainLayerSinCos`, `HRTFGainLayerMLP`, `HRTFGainLayerMLPReg`, `DistanceAttenuationLayer`, `ShortTermPlasticity`.
52. Enforced fit-time batch-first internal contract in `InputAdapter` for array-style inputs:
- unbatched `(T, F)` / `(T, C)` inputs are now normalized to singleton-batch `(1, T, F)` / `(1, T, C)` inside `InputAdapter.for_fit(...)`.
- `was_unbatched` metadata is preserved so user-facing predict/evaluate squeezing behavior can remain compatible.
53. Prevented double-batching regressions after adapter batching:
- `PreparedInput.broadcasted_data()` / `AdaptedInput.broadcasted_data()` now skip `prepend_samples()` if `has_samples=True`.
- TensorFlow backend `_build(...)` also avoids re-prepending sample dimension and refreshes payload inputs after any internal prepend.
54. TensorFlow `WeightChannels` and `WeightChannelsGaussian` made rank-robust for batched/unbatched inputs:
- TF implementations now contract over the last input axis (`axes=[[-1],[0]]`) instead of hard-coded axis `2`.
- This removed a popLN TF failure triggered by 2D input arrays during migration work.
55. `scripts/validation/backend_validation.py` refactored into a true popLN parity gate:
- default fit target is multi-cell/population LN (reduced-rank `WeightChannels -> FIR -> WeightChannels -> NL`).
- report now includes `n_response_channels`, `cellids`, and per-backend `n_test_cells`.
- gate correlation metric is mean per-cell test correlation across valid cells (rather than a single-channel correlation).
56. Added STRF plotting artifacts to `backend_validation.py`:
- plots top-K cells by test correlation using popLN coefficients (`WC/FIR/WC`) and saves a PNG next to the report JSON.
- titles include backend, `cellid`, and `r_test` values for each selected cell.
57. Verified STRF extraction correctness:
- gate STRF extraction matches `nems.models.LN.LNpop_get_strf(...)` exactly (`max abs diff = 0`) for both TF and torch fitted models.
- initial “identical STRFs across cells” issue was traced to symmetric initialization / underfitting, not plotting math.
58. Improved popLN STRF visualization + parity inspection:
- STRF panels now use more `LN_plot_strf`-like styling (time-lag axis formatting, cleaner subplot labels, shared coefficient scale).
- automatic third-column difference panel (`torch - tf`) added when both backends are present, with separate diff color scale/colorbar.
59. Added sampled-prior initialization for popLN backend validation models:
- `backend_validation.py` now calls `sample_from_priors()` before backend copies to break rank/cell symmetry and produce informative STRFs while preserving identical TF/Torch starts.
60. Added optional LN-style two-stage fit to `backend_validation.py` (`--two-stage-fit`):
- stage 1 skips output nonlinearity (`skip_nonlinearity()`), stage 2 reenables it (`unskip_nonlinearity()`).
- stage-1 hyperparameters are derived from stage-2 options (approximately mirroring `LN_pop.fit_LBHB`: half epochs, 10x LR, 10x tolerance).
- recent validation showed stronger convergence but larger TF/Torch divergence than one-stage fits (useful parity stress test).
61. Added seed control and backend fit-stage diagnostics to `backend_validation.py`:
- new `--seed` option applies best-effort numpy/python + backend seeds (TF/Torch) for reproducible parity debugging.
- report now includes `backend_fit_details` with stage-wise timings/errors/correlations (especially useful for `--two-stage-fit`).
62. HRTF real-data parity script fidelity-stage bugfixes (in `scripts/validation/hrtf_real_data_parity.py`):
- fixed stale layer references across stage transitions (`fit()` returns new model copies), so freeze/unfreeze and NL skip/unskip now apply to the active model.
- added HRTF parameter-delta diagnostics and stage selection by eval correlation (no longer blindly taking final stage 5c).
63. HRTF real-data parity script now supports generic-HRTF prefit initialization:
- backend-specific prefit model/training stage added before neural fitting (closer to the original multisite HRTF script recipe).
- prefit HRTF plot artifacts are saved separately from final learned HRTF plots.
64. Added popLN backend parity skill wrapper and docs:
- `skills/backend-parity-validation/scripts/run_backend_parity_popln.sh` presets popLN parity + STRF plotting + two-stage fit.
- `skills/backend-parity-validation/SKILL.md` updated with popLN/STRF usage and reporting guidance.
65. Centralized predict-time singleton batching in `InputAdapter` for backend-first array/dict inputs:
- `InputAdapter.prepare(mode='predict', backend_first=True, ...)` now normalizes unbatched `(T, F)` style payloads to singleton-batch before backend calls and marks `_adapter_prebatched` for backend predict methods.
- `Model.predict(...)` now performs shared squeeze-back of singleton batch outputs at the model boundary (including `return_raw=True`) so user-facing shapes remain compatible.
66. Backend predict methods now honor adapter pre-batching to avoid double-prepending sample axes:
- TensorFlow and torch backend `predict(...)` paths skip legacy auto-batching when `_adapter_prebatched=True`.
- Added unit coverage for predict-time adapter batching and backend input-shape expectations (`tests/models/test_input_adapter.py`, `tests/models/test_model.py`).

## Current Known Gaps
1. `DataSet` is still used as a compatibility runtime container internally; removal is not complete.
2. Torch generator/sequence support currently materializes batches to in-memory arrays (not streaming minibatch training yet).
3. `Model.evaluate` with tf dataset/sequence currently supports output-only behavior; full-data (`return_full_data=True`) remains unsupported in that path.
4. Legacy scipy/numpy evaluation paths still exist and some behavior differences remain when intermediate outputs are saved in dict form.
5. Fit-time and backend-first predict singleton batching are now centralized via `InputAdapter`, but `Model.evaluate` still uses legacy batch semantics (`batch_size=0` means unbatched time-first), so evaluate-path unification remains incomplete.
6. Two-stage popLN parity runs currently show larger TF/Torch divergence than one-stage fits; seed controls and stage-wise metric reporting are now exposed in `backend_validation.py`, but deterministic-mode tuning is still open.

## Prioritized TODOs
1. Continue replacing remaining backend-internal `DataSet` assumptions with payload-field consumption (`inputs`, `targets`, `data_format`, `source`) where feasible.
Current status: TensorFlow `_build`/`_fit` now uses payload-first resolution; remaining cleanup is mainly compatibility branches and SciPy legacy flow.
2. Continue reducing direct `DataSet` usage in `Model.evaluate` internals and layer-loop bookkeeping (currently compatibility methods still mirror DataSet APIs).
3. Expand integration tests for mixed dict key conventions (`input/target`, `stim/resp`, multistream inputs with `state`) across fit/predict/evaluate.
Current status: named multistream routing/convergence gate is implemented for numpy/TF/torch; remaining coverage should add more alias permutations and state-kwarg paths.
4. Complete native torch ports for remaining fallback classes (`Conv2d`, `STRF`, `HRTF`, `HRTFGainLayer`, `HRTFGainLayerSinCos`, `HRTFGainLayerMLP`, `HRTFGainLayerMLPReg`, `DistanceAttenuationLayer`, `ShortTermPlasticity`) so torch fit can run without fallback guardrails on those model types.
5. Expand parity gates to include input-format invariance (same data in array/dict/generator formats should produce comparable fit/predict metrics).
6. Continue TF/Torch parity checks on canonical popLN with agreed split/hyperparameter settings and record deltas.
Current status: popLN gate now exists, includes STRF/diff artifacts, and supports optional two-stage fit for stronger convergence stress testing.
7. Add an optional streaming torch dataloader path to avoid forced in-memory materialization for large generators.
8. Keep design doc synchronized with implemented migration milestones:
`docs/source/design/backend_binding_fitter_design.md`.
9. Centralize `Model.evaluate` singleton batching in `InputAdapter` (predict path is now centralized) without breaking legacy `batch_size=0` evaluate semantics; then remove remaining backend-specific predict squeeze heuristics.
10. Tune/standardize seed usage and add optional deterministic-mode settings for `backend_validation.py` two-stage parity comparisons.
Current status: `--seed` and stage-wise reporting are implemented in `backend_validation.py`.

## Session Handoff (for LLM context)
1. Primary active refactor axis:
Input handling unification (`InputAdapter`) and backend-first runtime paths (fit/predict/evaluate).
2. Validation priority:
popLN parity on same split/hparams (now with STRF/diff artifacts and optional two-stage fit), then input-format invariance across backend paths.
3. Near-term milestone:
reduce/contain `DataSet` usage to compatibility edges only, and finish adapter-centralized batch normalization for `Model.evaluate` to complete the batch-first contract across fit/predict/evaluate.
4. Canonical files to inspect first in new sessions:
`nems/models/base.py`,
`nems/models/input_adapter.py`,
`nems/backends/tf/backend.py`,
`nems/backends/torch/backend.py`,
`scripts/validation/backend_validation.py`,
`tests/integration/test_input_format_gate.py`,
`docs/source/design/backend_binding_fitter_design.md`.
