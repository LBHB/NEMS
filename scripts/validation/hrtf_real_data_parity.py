#!/usr/bin/env python3
"""Condensed real-data multisite HRTF parity gate for TF vs Torch."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from nems import Model
from nems.backends import get_backend
from nems.layers import (
    ApplyHRTFGainLayer,
    DoubleExponential,
    FiniteImpulseResponse,
    LogCompress,
    WeightChannels,
)
from nems.layers.state import DistanceAttenuationLayer, HRTFGainLayerMLPReg

# Back-compat shim for older nems_db modules expecting scipy.integrate.cumtrapz.
try:
    import scipy.integrate as _scipy_integrate

    if (
        not hasattr(_scipy_integrate, 'cumtrapz')
        and hasattr(_scipy_integrate, 'cumulative_trapezoid')
    ):
        _scipy_integrate.cumtrapz = _scipy_integrate.cumulative_trapezoid
except Exception:  # noqa: BLE001
    pass

try:
    from nems_lbhb import xforms
    from nems_lbhb.free_tools import free_split_rec, load_free_data, load_hrtf, stim_apply_hrtf
except Exception as exc:  # noqa: BLE001
    raise ImportError(
        "Failed to import nems_lbhb modules required for real-data HRTF parity. "
        "Ensure nems_db/nems_lbhb is installed or on PYTHONPATH."
    ) from exc


@dataclass
class BackendFitResult:
    backend: str
    status: str
    reason: str
    fit_seconds: Optional[float]
    train_error: Optional[float]
    test_correlation: Optional[float]
    n_test_cells: Optional[int]
    site_correlations: Optional[Dict[str, float]] = None
    details: Optional[Dict[str, object]] = None


def _prediction_to_array(prediction):
    if isinstance(prediction, dict):
        for key in ('prediction', 'output', 'resp', 'response'):
            if key in prediction:
                return np.asarray(prediction[key])
        if len(prediction) == 1:
            return np.asarray(next(iter(prediction.values())))
        raise ValueError(
            "Prediction dict has multiple keys and no recognized output key. "
            f"Keys: {sorted(prediction.keys())}"
        )
    return np.asarray(prediction)


def _align_prediction_target(prediction: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(prediction)
    targ = np.asarray(target)

    # Some backend predict paths squeeze a singleton sample axis.
    if (pred.ndim + 1 == targ.ndim) and (targ.shape[0] == 1):
        targ = targ[0]
    elif (targ.ndim + 1 == pred.ndim) and (pred.shape[0] == 1):
        pred = pred[0]
    return pred, targ


def _to_scalar(value) -> Optional[float]:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return float(arr.reshape(-1)[0])


def _normalize_backend_name(name: str) -> str:
    lowered = name.lower().strip()
    if lowered == 'tensorflow':
        return 'tf'
    return lowered


def _backend_available(name: str) -> Tuple[bool, str]:
    try:
        backend_class = get_backend(name)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    if hasattr(backend_class, 'is_available'):
        available, reason = backend_class.is_available()
        if not available:
            return False, reason or f'{name} backend is unavailable.'
    return True, ''


def _parse_json_dict(raw: Optional[str], arg_name: str) -> Optional[Dict[str, object]]:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f'{arg_name} is not valid JSON: {exc}') from exc
    if not isinstance(parsed, dict):
        raise ValueError(f'{arg_name} must decode to a JSON object.')
    return parsed


def _mode_int(values: Sequence[int]) -> int:
    unique, counts = np.unique(np.asarray(values, dtype=np.int64), return_counts=True)
    return int(unique[np.argmax(counts)])


def _extract_window_slices(rec, siteid: str) -> List[Dict[str, object]]:
    epochs = rec['resp'].epochs
    window_epochs = epochs[epochs['name'] == 'WINDOW']
    if len(window_epochs) == 0:
        return []

    fs = rec['resp'].fs
    slices: List[Dict[str, object]] = []
    for _, row in window_epochs.iterrows():
        start_idx = int(row['start'] * fs)
        end_idx = int(row['end'] * fs)

        stim = rec['stim'].as_continuous()[:, start_idx:end_idx].T.astype(np.float32)
        hdlc = rec['disttheta'].as_continuous()[:6, start_idx:end_idx].T.astype(np.float32)
        resp = rec['resp'].as_continuous()[:, start_idx:end_idx].T.astype(np.float32)

        if np.isfinite(hdlc).mean() < 0.5:
            continue

        slices.append(
            {
                'stim': stim,
                'hdlc': hdlc,
                'output': resp,
                'task_id': siteid,
            }
        )
    return slices


def _load_multisite_arrays(
    siteids: Sequence[str],
    *,
    batch: int,
    rasterfs: int,
    channels: int,
    f_min: int,
    f_max: int,
    popln_firlen: int,
    max_windows_per_site: int,
    seed: int,
) -> Dict[str, object]:
    rng = np.random.RandomState(seed)
    all_slices: List[Dict[str, object]] = []
    neuron_counts: Dict[str, int] = {}
    window_counts_pre_filter: Dict[str, int] = {}
    load_errors: Dict[str, str] = {}

    for siteid in siteids:
        try:
            ctx = load_free_data(
                siteid,
                batch=batch,
                rasterfs=rasterfs,
                ani=False,
                dlc_chans=10,
                compute_position=True,
                arena_config=True,
                recache=False,
            )
            ctx.update(xforms.normalize_sig(sig='resp', norm_method='minmax', **ctx))
            rec = ctx['rec']

            rec_with_disttheta = stim_apply_hrtf(
                rec,
                hrtf_format='az',
                angle_format='sincos',
                interpolation='linear',
                smooth_win=2,
                f_min=f_min,
                f_max=f_max,
                channels=channels,
                return_gain=False,
            )['rec']
            rec['disttheta'] = rec_with_disttheta['disttheta']

            split_ctx = free_split_rec(
                rec,
                apply_hrtf=False,
                add_window_epochs=True,
                meta={'modelspecname': f'fir.{popln_firlen}x1'},
            )
            rec = split_ctx['rec']

            site_slices = _extract_window_slices(rec, siteid)
            if len(site_slices) == 0:
                load_errors[siteid] = 'No valid WINDOW epochs after extraction.'
                continue

            if (max_windows_per_site > 0) and (len(site_slices) > max_windows_per_site):
                keep_idx = np.arange(len(site_slices))
                rng.shuffle(keep_idx)
                keep_idx = np.sort(keep_idx[:max_windows_per_site])
                site_slices = [site_slices[i] for i in keep_idx]

            all_slices.extend(site_slices)
            neuron_counts[siteid] = len(rec['resp'].chans)
            window_counts_pre_filter[siteid] = len(site_slices)
        except Exception as exc:  # noqa: BLE001
            load_errors[siteid] = str(exc)

    if len(all_slices) == 0:
        raise RuntimeError(
            'No WINDOW slices were loaded from any site. '
            f'Errors: {load_errors}'
        )

    target_window_size = _mode_int([s['output'].shape[0] for s in all_slices])
    valid_slices = [s for s in all_slices if s['output'].shape[0] == target_window_size]
    if len(valid_slices) == 0:
        raise RuntimeError('No slices remained after enforcing consistent window size.')

    loaded_siteids: List[str] = []
    for siteid in siteids:
        if any(s['task_id'] == siteid for s in valid_slices):
            loaded_siteids.append(siteid)

    output_inds: Dict[str, Tuple[int, int]] = {}
    offset = 0
    for siteid in loaded_siteids:
        n = neuron_counts[siteid]
        output_inds[siteid] = (offset, offset + n)
        offset += n
    total_neurons = offset
    if total_neurons <= 0:
        raise RuntimeError('Total neuron count is zero after loading multisite data.')

    stim = np.stack([s['stim'] for s in valid_slices], axis=0).astype(np.float32)
    hdlc = np.stack([s['hdlc'] for s in valid_slices], axis=0).astype(np.float32)
    site_labels = np.asarray([s['task_id'] for s in valid_slices])

    # Keep NaN padding for missing per-site neurons; backends now mask NaNs in loss.
    target = np.full(
        (len(valid_slices), target_window_size, total_neurons),
        np.nan,
        dtype=np.float32,
    )
    for i, s in enumerate(valid_slices):
        start, end = output_inds[s['task_id']]
        n_site = int(end - start)
        target[i, :, start:end] = s['output'][:, :n_site]

    stim = np.nan_to_num(stim, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    hdlc = np.nan_to_num(hdlc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    window_counts_final = {
        siteid: int(np.sum(site_labels == siteid))
        for siteid in loaded_siteids
    }

    return {
        'inputs': {'stim': stim, 'hdlc': hdlc},
        'target': target,
        'site_labels': site_labels,
        'siteids': loaded_siteids,
        'output_inds': output_inds,
        'total_neurons': total_neurons,
        'window_size': target_window_size,
        'window_counts_pre_filter': window_counts_pre_filter,
        'window_counts_final': window_counts_final,
        'load_errors': load_errors,
    }


def _split_indices_by_site(
    site_labels: np.ndarray,
    *,
    train_fraction: float,
    eval_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    train_idx: List[int] = []
    eval_idx: List[int] = []
    test_idx: List[int] = []

    for siteid in sorted(np.unique(site_labels).tolist()):
        idx = np.where(site_labels == siteid)[0]
        rng.shuffle(idx)
        n = len(idx)

        if n <= 1:
            train_idx.extend(idx.tolist())
            continue
        if n == 2:
            train_idx.append(int(idx[0]))
            test_idx.append(int(idx[1]))
            continue

        n_train = max(1, int(np.floor(n * train_fraction)))
        n_eval = max(0, int(np.floor(n * eval_fraction)))
        if n_train + n_eval >= n:
            n_eval = max(0, n_eval - 1)
        if n_train + n_eval >= n:
            n_train = max(1, n - 1 - n_eval)
        n_test = n - n_train - n_eval
        if n_test <= 0:
            if n_train > 1:
                n_train -= 1
            elif n_eval > 0:
                n_eval -= 1
            n_test = n - n_train - n_eval

        train_idx.extend(idx[:n_train].tolist())
        eval_idx.extend(idx[n_train:n_train + n_eval].tolist())
        test_idx.extend(idx[n_train + n_eval:].tolist())

    return (
        np.asarray(sorted(train_idx), dtype=np.int64),
        np.asarray(sorted(eval_idx), dtype=np.int64),
        np.asarray(sorted(test_idx), dtype=np.int64),
    )


def _build_multisite_hrtf_model(
    *,
    channels: int,
    total_neurons: int,
    rank: int,
    fir_taps: int,
    hidden_units: Tuple[int, ...],
    dist_atten: float,
) -> Model:
    stim_count = channels * 2
    model = Model(name='hrtf_real_data_parity')
    model.add_layers(
        HRTFGainLayerMLPReg(
            shape=(channels, 2),
            hidden_units=hidden_units,
            input='hdlc',
            output='hrtf_gains',
        ),
        DistanceAttenuationLayer(
            dist_atten=dist_atten,
            num_sources=2,
            input='hdlc',
            output='distance_gains',
        ),
        ApplyHRTFGainLayer(
            freq_bins=channels,
            num_sources=2,
            input=['hrtf_gains', 'distance_gains', 'stim'],
            output='binaural_out',
        ),
        LogCompress(
            shape=(stim_count,),
            input='binaural_out',
            output='log_out',
        ),
        WeightChannels(
            shape=(stim_count, 1, rank),
            input='log_out',
            output='rank_projection',
        ),
        FiniteImpulseResponse(
            shape=(fir_taps, 1, rank),
            include_anticausal=False,
            input='rank_projection',
            output='temporal_filtered',
        ),
        WeightChannels(
            shape=(rank, total_neurons),
            input='temporal_filtered',
            output='linear_out',
        ),
        DoubleExponential(
            shape=(total_neurons,),
            input='linear_out',
            output='prediction',
        ),
    )
    return model


def _score_prediction(prediction: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, float]:
    pred, targ = _align_prediction_target(prediction, target)

    if pred.shape != targ.shape:
        raise ValueError(f'Prediction shape {pred.shape} does not match target shape {targ.shape}.')

    pred_flat = pred.reshape(-1, pred.shape[-1])
    targ_flat = targ.reshape(-1, targ.shape[-1])
    cc = np.full(pred_flat.shape[-1], np.nan, dtype=np.float64)
    for i in range(pred_flat.shape[-1]):
        mask = np.isfinite(targ_flat[:, i]) & np.isfinite(pred_flat[:, i])
        if np.sum(mask) < 10:
            continue
        p = pred_flat[mask, i]
        t = targ_flat[mask, i]
        p_std = float(np.std(p))
        t_std = float(np.std(t))
        if (p_std < 1e-12) or (t_std < 1e-12):
            continue
        cc[i] = np.corrcoef(p, t)[0, 1]
    return cc, float(np.nanmean(cc))


def _normalized_squared_error(prediction: np.ndarray, target: np.ndarray) -> float:
    pred, targ = _align_prediction_target(prediction, target)
    if pred.shape != targ.shape:
        raise ValueError(f'Prediction shape {pred.shape} does not match target shape {targ.shape}.')
    mask = np.isfinite(targ) & np.isfinite(pred)
    if not np.any(mask):
        return float('nan')
    r = targ[mask]
    p = pred[mask]
    denom = float(np.mean(r ** 2))
    return float(np.mean((r - p) ** 2) / (1e-6 + denom))


def _predict_metrics(model: Model, input_payload: Dict[str, np.ndarray], target_payload: np.ndarray) -> Dict[str, float]:
    prediction = _prediction_to_array(model.predict(input_payload, batch_size=1))
    cc, corr = _score_prediction(prediction, target_payload)
    loss = _normalized_squared_error(prediction, target_payload)
    return {
        'corr': float(corr),
        'loss': float(loss),
        'n_cells': int(np.sum(np.isfinite(cc))),
    }


def _default_fitter_options(backend: str) -> Dict[str, object]:
    if backend == 'tf':
        return {
            'cost_function': 'squared_error',
            'epochs': 120,
            'learning_rate': 1e-3,
            'early_stopping_delay': 20,
            'early_stopping_patience': 20,
            'early_stopping_tolerance': 1e-4,
            'validation_split': 0.0,
            'shuffle': False,
        }
    if backend == 'torch':
        return {
            'cost_function': 'squared_error',
            'epochs': 80,
            'learning_rate': 1e-3,
            'early_stopping_delay': 20,
            'early_stopping_patience': 20,
            'early_stopping_tolerance': 1e-4,
        }
    return {}


def _default_fidelity_stage_options(backend: str) -> Tuple[Dict[str, object], Dict[str, object]]:
    # Mirrors multisite_hrtf_mlp_fitter_v2 stage intent:
    # stage-a (faster coarse fit), then stage-b/c (slower refinement).
    if backend == 'tf':
        stage_a = {
            'cost_function': 'squared_error',
            'epochs': 1200,
            'learning_rate': 1e-2,
            'early_stopping_delay': 80,
            'early_stopping_patience': 80,
            'early_stopping_tolerance': 1e-3,
            'validation_split': 0.0,
            'shuffle': False,
        }
        stage_bc = {
            'cost_function': 'squared_error',
            'epochs': 2400,
            'learning_rate': 1e-3,
            'early_stopping_delay': 120,
            'early_stopping_patience': 120,
            'early_stopping_tolerance': 5e-4,
            'validation_split': 0.0,
            'shuffle': False,
        }
        return stage_a, stage_bc

    if backend == 'torch':
        stage_a = {
            'cost_function': 'squared_error',
            'epochs': 800,
            'learning_rate': 1e-2,
            'early_stopping_delay': 80,
            'early_stopping_patience': 80,
            'early_stopping_tolerance': 1e-3,
        }
        stage_bc = {
            'cost_function': 'squared_error',
            'epochs': 1600,
            'learning_rate': 1e-3,
            'early_stopping_delay': 120,
            'early_stopping_patience': 120,
            'early_stopping_tolerance': 5e-4,
        }
        return stage_a, stage_bc

    return {}, {}


def _default_hrtf_prefit_options(backend: str) -> Dict[str, object]:
    # Generic-HRTF prefit is a synthetic supervised task on the HRTF MLP only.
    # Keep defaults moderate because full parity runs are already long.
    if backend == 'tf':
        return {
            'cost_function': 'squared_error',
            'epochs': 800,
            'learning_rate': 1e-2,
            'early_stopping_delay': 40,
            'early_stopping_patience': 40,
            'early_stopping_tolerance': 1e-4,
            'validation_split': 0.0,
            'shuffle': True,
        }
    if backend == 'torch':
        return {
            'cost_function': 'squared_error',
            'epochs': 800,
            'learning_rate': 1e-2,
            'early_stopping_delay': 40,
            'early_stopping_patience': 40,
            'early_stopping_tolerance': 1e-4,
        }
    return {}


def _merge_options(defaults: Dict[str, object], overrides: Optional[Dict[str, object]]) -> Dict[str, object]:
    merged = dict(defaults)
    if overrides:
        merged.update(overrides)
    return merged


def _safe_float(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        as_float = float(value)
    except Exception:  # noqa: BLE001
        return None
    if not np.isfinite(as_float):
        return None
    return as_float


def _set_logcompress_shift(model: Model) -> None:
    for layer in model.layers:
        if isinstance(layer, LogCompress):
            shift = np.full_like(layer['shift'].values, -1.0)
            layer.set_permanent_values({'shift': shift})
            break


def _build_hrtf_prefit_model(
    *,
    channels: int,
    hidden_units: Tuple[int, ...],
) -> Model:
    return Model(
        layers=[
            HRTFGainLayerMLPReg(
                shape=(channels, 2),
                hidden_units=hidden_units,
                input='hdlc',
                output='prediction',
            )
        ],
        name='hrtf_prefit_model',
    )


def _generate_uniform_hrtf_training_data(
    *,
    channels: int,
    f_min: int,
    f_max: int,
    n_samples: int,
    distance_range: Tuple[float, float] = (0.5, 2.0),
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    from scipy import interpolate

    rng = np.random.RandomState(seed)
    l0_gt, r0_gt, _, az_gt = load_hrtf(
        format='az',
        fmin=f_min,
        fmax=f_max,
        num_freqs=channels,
    )

    interp_left = interpolate.interp1d(
        az_gt, l0_gt, axis=1, kind='linear', fill_value='extrapolate'
    )
    interp_right = interpolate.interp1d(
        az_gt, r0_gt, axis=1, kind='linear', fill_value='extrapolate'
    )

    azimuth_degrees = rng.uniform(-180.0, 180.0, int(n_samples)).astype(np.float32)
    azimuth_radians = np.deg2rad(azimuth_degrees).astype(np.float32)
    distances = rng.uniform(
        float(distance_range[0]), float(distance_range[1]), int(n_samples)
    ).astype(np.float32)

    hdlc_input = np.zeros((int(n_samples), 6), dtype=np.float32)
    hdlc_input[:, 0] = distances
    hdlc_input[:, 1] = np.sin(azimuth_radians)
    hdlc_input[:, 2] = np.cos(azimuth_radians)
    hdlc_input[:, 3] = distances
    hdlc_input[:, 4] = np.sin(azimuth_radians)
    hdlc_input[:, 5] = np.cos(azimuth_radians)

    left_gains = np.asarray(interp_left(azimuth_degrees), dtype=np.float32)
    right_gains = np.asarray(interp_right(azimuth_degrees), dtype=np.float32)

    # Target matches HRTFGainLayerMLPReg output layout:
    # [source1(channels x [L,R]), source2(channels x [L,R])]
    source1 = np.stack([left_gains, right_gains], axis=2)  # [samples, channels, 2]
    source1_flat = source1.reshape(int(n_samples), -1)
    source2_flat = source1_flat.copy()
    hrtf_target = np.concatenate([source1_flat, source2_flat], axis=1).astype(np.float32)

    return hdlc_input, hrtf_target


def _fit_hrtf_prefit_model(
    *,
    backend: str,
    channels: int,
    hidden_units: Tuple[int, ...],
    f_min: int,
    f_max: int,
    n_samples: int,
    fitter_options: Dict[str, object],
    seed: int,
) -> Tuple[Dict[str, object], Optional[Model]]:
    backend = _normalize_backend_name(backend)
    hdlc_input, hrtf_target = _generate_uniform_hrtf_training_data(
        channels=channels,
        f_min=f_min,
        f_max=f_max,
        n_samples=int(n_samples),
        seed=int(seed),
    )
    model = _build_hrtf_prefit_model(
        channels=channels,
        hidden_units=hidden_units,
    ).sample_from_priors()
    try:
        t0 = time.perf_counter()
        fitted = model.fit(
            input={'hdlc': hdlc_input},
            target=hrtf_target,
            backend=backend,
            fitter_options=fitter_options,
        )
        fit_seconds = float(time.perf_counter() - t0)
        pred = _prediction_to_array(fitted.predict({'hdlc': hdlc_input}))
        pred, target = _align_prediction_target(pred, hrtf_target)
        if pred.shape != target.shape:
            raise ValueError(
                f"HRTF prefit prediction shape {pred.shape} != target shape {target.shape}"
            )
        # Flatten over samples and outputs.
        cc = float(np.corrcoef(pred.reshape(-1), target.reshape(-1))[0, 1])
        nrmse = _normalized_squared_error(pred, target)
        return (
            {
                'status': 'passed',
                'reason': 'ok',
                'fit_seconds': fit_seconds,
                'train_error': _safe_float(_to_scalar(getattr(fitted.results, 'final_error', None))),
                'prefit_corr': _safe_float(cc),
                'prefit_loss': _safe_float(nrmse),
                'n_samples': int(n_samples),
                'fitter_options': dict(fitter_options),
            },
            fitted,
        )
    except Exception as exc:  # noqa: BLE001
        return (
            {
                'status': 'failed',
                'reason': f'{exc}\n{traceback.format_exc()}',
                'fit_seconds': None,
                'train_error': None,
                'prefit_corr': None,
                'prefit_loss': None,
                'n_samples': int(n_samples),
                'fitter_options': dict(fitter_options),
            },
            None,
        )


def _site_split_metrics(model: Model, payload: Dict[str, object]) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {
        'train': _predict_metrics(
            model,
            payload['train_input'],
            payload['train_target'],
        ),
        'test': _predict_metrics(
            model,
            payload['test_input'],
            payload['test_target'],
        ),
    }
    if (
        ('eval_input' in payload)
        and ('eval_target' in payload)
        and (payload['eval_input'] is not None)
        and (payload['eval_target'] is not None)
    ):
        metrics['eval'] = _predict_metrics(
            model,
            payload['eval_input'],
            payload['eval_target'],
        )
    return metrics


def _site_metrics_from_split_prediction(
    *,
    prediction: np.ndarray,
    target: np.ndarray,
    output_inds: Dict[str, Tuple[int, int]],
) -> Dict[str, Dict[str, float]]:
    pred, targ = _align_prediction_target(prediction, target)
    if pred.shape != targ.shape:
        raise ValueError(f'Prediction shape {pred.shape} does not match target shape {targ.shape}.')

    site_metrics: Dict[str, Dict[str, float]] = {}
    for siteid, (start, end) in output_inds.items():
        if (start < 0) or (end <= start) or (end > pred.shape[-1]):
            continue
        pred_site = pred[..., start:end]
        targ_site = targ[..., start:end]
        cc, corr = _score_prediction(pred_site, targ_site)
        loss = _normalized_squared_error(pred_site, targ_site)
        site_metrics[siteid] = {
            'corr': float(corr),
            'loss': float(loss),
            'n_cells': int(np.sum(np.isfinite(cc))),
        }
    return site_metrics


def _multisite_site_split_metrics(
    *,
    model: Model,
    payload: Dict[str, object],
    output_inds: Dict[str, Tuple[int, int]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    split_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}

    train_pred = _prediction_to_array(model.predict(payload['train_input'], batch_size=1))
    split_metrics['train'] = _site_metrics_from_split_prediction(
        prediction=train_pred,
        target=payload['train_target'],
        output_inds=output_inds,
    )

    test_pred = _prediction_to_array(model.predict(payload['test_input'], batch_size=1))
    split_metrics['test'] = _site_metrics_from_split_prediction(
        prediction=test_pred,
        target=payload['test_target'],
        output_inds=output_inds,
    )

    if (
        ('eval_input' in payload)
        and ('eval_target' in payload)
        and (payload['eval_input'] is not None)
        and (payload['eval_target'] is not None)
    ):
        eval_pred = _prediction_to_array(model.predict(payload['eval_input'], batch_size=1))
        split_metrics['eval'] = _site_metrics_from_split_prediction(
            prediction=eval_pred,
            target=payload['eval_target'],
            output_inds=output_inds,
        )

    return split_metrics


def _fit_one_backend(
    *,
    backend: str,
    base_model: Model,
    train_input: Dict[str, np.ndarray],
    train_target: np.ndarray,
    test_input: Dict[str, np.ndarray],
    test_target: np.ndarray,
    fitter_options: Dict[str, object],
    allow_missing_backends: bool,
) -> BackendFitResult:
    backend = _normalize_backend_name(backend)
    available, reason = _backend_available(backend)
    if not available:
        status = 'skipped' if allow_missing_backends else 'failed'
        return BackendFitResult(
            backend=backend,
            status=status,
            reason=f'Backend unavailable: {reason}',
            fit_seconds=None,
            train_error=None,
            test_correlation=None,
            n_test_cells=None,
        )

    try:
        model = base_model.copy(name=f'{base_model.name}_{backend}')
        start = time.perf_counter()
        fitted = model.fit(
            input=train_input,
            target=train_target,
            backend=backend,
            fitter_options=fitter_options,
            batch_size=1,
        )
        fit_seconds = time.perf_counter() - start
        prediction = _prediction_to_array(fitted.predict(test_input))
        cc, mean_corr = _score_prediction(prediction, test_target)

        return BackendFitResult(
            backend=backend,
            status='passed',
            reason='ok',
            fit_seconds=fit_seconds,
            train_error=_to_scalar(getattr(fitted.results, 'final_error', None)),
            test_correlation=mean_corr,
            n_test_cells=int(np.sum(np.isfinite(cc))),
        )
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        return BackendFitResult(
            backend=backend,
            status='failed',
            reason=f'{exc}\n{tb}',
            fit_seconds=None,
            train_error=None,
            test_correlation=None,
            n_test_cells=None,
        )


def _fit_one_site_fidelity(
    *,
    backend: str,
    payload: Dict[str, object],
    channels: int,
    rank: int,
    fir_taps: int,
    hidden_units: Tuple[int, ...],
    dist_atten: float,
    n_inits: int,
    stage_a_options: Dict[str, object],
    stage_bc_options: Dict[str, object],
    min_train_loss_drop: float,
    min_test_corr_gain: float,
    seed: int,
    prefit_hrtf_model: Optional[Model] = None,
) -> Tuple[Dict[str, object], Optional[Model]]:
    def _hrtf_param_vector(stage_model: Model) -> Optional[np.ndarray]:
        try:
            values = stage_model.layers[0].get_parameter_values(as_dict=True)
        except Exception:  # noqa: BLE001
            return None
        chunks: List[np.ndarray] = []
        for key in sorted(values.keys()):
            chunks.append(np.asarray(values[key], dtype=np.float64).reshape(-1))
        if len(chunks) == 0:
            return None
        arr = np.concatenate(chunks)
        if arr.size == 0:
            return None
        return arr

    def _hrtf_delta_from_init(stage_model: Model, init_vec: Optional[np.ndarray]) -> Optional[float]:
        if init_vec is None:
            return None
        current = _hrtf_param_vector(stage_model)
        if current is None:
            return None
        if current.shape != init_vec.shape:
            return None
        return float(np.linalg.norm(current - init_vec))

    def _get_stage_layers(stage_model: Model):
        hrtf_layer = stage_model.layers[0]
        nl_layer = stage_model.layers[-1]
        if not hasattr(hrtf_layer, 'freeze_parameters'):
            raise RuntimeError('HRTF layer does not expose freeze_parameters().')
        if not hasattr(hrtf_layer, 'unfreeze_parameters'):
            raise RuntimeError('HRTF layer does not expose unfreeze_parameters().')
        if not hasattr(nl_layer, 'skip_nonlinearity'):
            raise RuntimeError('Output nonlinearity does not expose skip_nonlinearity().')
        if not hasattr(nl_layer, 'unskip_nonlinearity'):
            raise RuntimeError('Output nonlinearity does not expose unskip_nonlinearity().')
        return hrtf_layer, nl_layer

    init_records: List[Dict[str, object]] = []
    best_init: Optional[Dict[str, object]] = None
    best_model: Optional[Model] = None
    best_eval_corr = -np.inf

    for init_idx in range(int(n_inits)):
        np.random.seed(int(seed + init_idx))
        model = _build_multisite_hrtf_model(
            channels=channels,
            total_neurons=int(payload['n_neurons']),
            rank=rank,
            fir_taps=fir_taps,
            hidden_units=hidden_units,
            dist_atten=dist_atten,
        )
        if prefit_hrtf_model is None:
            model = model.sample_from_priors()
        else:
            # Start from backend-specific generic-HRTF prefit weights, then
            # randomize downstream neural layers for each init.
            model.layers[0].set_parameter_values(
                prefit_hrtf_model.layers[0].get_parameter_values(as_dict=True)
            )
            for downstream_layer in model.layers[1:]:
                downstream_layer.sample_from_priors(inplace=True)
        _set_logcompress_shift(model)
        hrtf_init_vec = _hrtf_param_vector(model)

        initial_metrics = _site_split_metrics(model, payload)
        stage_history: List[Dict[str, object]] = []
        stage_models: List[Model] = []

        try:
            # Stage 5a: freeze HRTF, skip NL.
            hrtf_layer, nl_layer = _get_stage_layers(model)
            hrtf_layer.freeze_parameters()
            nl_layer.skip_nonlinearity()
            t0 = time.perf_counter()
            model = model.fit(
                input=payload['train_input'],
                target=payload['train_target'],
                backend=backend,
                fitter_options=stage_a_options,
                batch_size=1,
            )
            stage_history.append(
                {
                    'stage': '5a_freeze_hrtf_skip_nl',
                    'fit_seconds': float(time.perf_counter() - t0),
                    'initial_error': _safe_float(_to_scalar(getattr(model.results, 'initial_error', None))),
                    'train_error': _safe_float(_to_scalar(getattr(model.results, 'final_error', None))),
                    'hrtf_param_delta_from_init': _safe_float(_hrtf_delta_from_init(model, hrtf_init_vec)),
                    'metrics': _site_split_metrics(model, payload),
                }
            )
            stage_models.append(model.copy())

            # Stage 5b: unfreeze HRTF, still skip NL.
            hrtf_layer, nl_layer = _get_stage_layers(model)
            hrtf_layer.unfreeze_parameters()
            nl_layer.skip_nonlinearity()
            t1 = time.perf_counter()
            model = model.fit(
                input=payload['train_input'],
                target=payload['train_target'],
                backend=backend,
                fitter_options=stage_bc_options,
                batch_size=1,
            )
            stage_history.append(
                {
                    'stage': '5b_unfreeze_hrtf_skip_nl',
                    'fit_seconds': float(time.perf_counter() - t1),
                    'initial_error': _safe_float(_to_scalar(getattr(model.results, 'initial_error', None))),
                    'train_error': _safe_float(_to_scalar(getattr(model.results, 'final_error', None))),
                    'hrtf_param_delta_from_init': _safe_float(_hrtf_delta_from_init(model, hrtf_init_vec)),
                    'metrics': _site_split_metrics(model, payload),
                }
            )
            stage_models.append(model.copy())

            # Stage 5c: enable NL.
            hrtf_layer, nl_layer = _get_stage_layers(model)
            hrtf_layer.unfreeze_parameters()
            nl_layer.unskip_nonlinearity()
            t2 = time.perf_counter()
            model = model.fit(
                input=payload['train_input'],
                target=payload['train_target'],
                backend=backend,
                fitter_options=stage_bc_options,
                batch_size=1,
            )
            stage_history.append(
                {
                    'stage': '5c_enable_nl',
                    'fit_seconds': float(time.perf_counter() - t2),
                    'initial_error': _safe_float(_to_scalar(getattr(model.results, 'initial_error', None))),
                    'train_error': _safe_float(_to_scalar(getattr(model.results, 'final_error', None))),
                    'hrtf_param_delta_from_init': _safe_float(_hrtf_delta_from_init(model, hrtf_init_vec)),
                    'metrics': _site_split_metrics(model, payload),
                }
            )
            stage_models.append(model.copy())
        except Exception as exc:  # noqa: BLE001
            init_records.append(
                {
                    'init_index': int(init_idx),
                    'status': 'failed',
                    'reason': f'{exc}\n{traceback.format_exc()}',
                    'initial_metrics': initial_metrics,
                    'stage_history': stage_history,
                }
            )
            continue

        def _stage_eval_corr(stage_entry: Dict[str, object]) -> float:
            metrics = stage_entry.get('metrics', {})
            eval_block = metrics.get('eval', metrics.get('test', {}))
            corr = _safe_float(eval_block.get('corr'))
            if corr is None:
                return float('-inf')
            return float(corr)

        selected_stage_index = int(
            max(range(len(stage_history)), key=lambda i: _stage_eval_corr(stage_history[i]))
        )
        selected_stage = stage_history[selected_stage_index]
        final_metrics = selected_stage['metrics']
        model = stage_models[selected_stage_index]
        eval_corr = final_metrics.get('eval', final_metrics['test'])['corr']
        stage_initial_error = _safe_float(stage_history[0].get('initial_error'))
        stage_final_error = _safe_float(selected_stage.get('train_error'))
        if (stage_initial_error is not None) and (stage_final_error is not None):
            train_loss_drop = stage_initial_error - stage_final_error
        else:
            train_loss_drop = initial_metrics['train']['loss'] - final_metrics['train']['loss']
        test_corr_gain = final_metrics['test']['corr'] - initial_metrics['test']['corr']
        fit_seconds = float(sum(s['fit_seconds'] for s in stage_history))

        record = {
            'init_index': int(init_idx),
            'status': 'passed',
            'reason': 'ok',
            'fit_seconds': fit_seconds,
            'selected_stage': selected_stage.get('stage'),
            'selected_stage_index': selected_stage_index,
            'initial_metrics': initial_metrics,
            'final_metrics': final_metrics,
            'train_error': _safe_float(selected_stage.get('train_error')),
            'test_correlation': _safe_float(final_metrics['test']['corr']),
            'n_test_cells': int(final_metrics['test']['n_cells']),
            'train_loss_drop': _safe_float(train_loss_drop),
            'test_corr_gain': _safe_float(test_corr_gain),
            'eval_corr_for_selection': _safe_float(eval_corr),
            'stage_history': stage_history,
        }
        init_records.append(record)

        if np.isfinite(eval_corr) and (eval_corr > best_eval_corr):
            best_eval_corr = float(eval_corr)
            best_init = record
            best_model = model

    if best_init is None:
        return (
            {
                'status': 'failed',
                'reason': 'All fidelity initializations failed.',
                'fit_seconds': None,
                'train_error': None,
                'test_correlation': None,
                'n_test_cells': None,
                'train_loss_drop': None,
                'test_corr_gain': None,
                'details': {'inits': init_records},
            },
            None,
        )

    train_loss_drop = _safe_float(best_init.get('train_loss_drop'))
    test_corr_gain = _safe_float(best_init.get('test_corr_gain'))
    convergence_reasons: List[str] = []
    if (train_loss_drop is None) or (train_loss_drop <= min_train_loss_drop):
        convergence_reasons.append(
            f"train loss drop {train_loss_drop} <= min {min_train_loss_drop}"
        )
    if (test_corr_gain is None) or (test_corr_gain <= min_test_corr_gain):
        convergence_reasons.append(
            f"test corr gain {test_corr_gain} <= min {min_test_corr_gain}"
        )

    return (
        {
            'status': 'passed' if len(convergence_reasons) == 0 else 'failed',
            'reason': 'ok' if len(convergence_reasons) == 0 else '; '.join(convergence_reasons),
            'fit_seconds': _safe_float(best_init.get('fit_seconds')),
            'train_error': _safe_float(best_init.get('train_error')),
            'test_correlation': _safe_float(best_init.get('test_correlation')),
            'n_test_cells': int(best_init['n_test_cells']) if best_init.get('n_test_cells') is not None else None,
            'train_loss_drop': train_loss_drop,
            'test_corr_gain': test_corr_gain,
            'details': {
                'best_init_index': int(best_init['init_index']),
                'best_eval_corr': _safe_float(best_init.get('eval_corr_for_selection')),
                'best_init': best_init,
                'inits': init_records,
            },
        },
        best_model,
    )


def _plot_hrtf_comparison_png(
    *,
    model: Model,
    channels: int,
    f_min: int,
    f_max: int,
    save_path: Path,
    title_prefix: str,
) -> Dict[str, float]:
    # Keep plotting imports local so non-plot runs do not require matplotlib.
    import matplotlib
    from scipy import interpolate

    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt

    l0_gt, r0_gt, freq_axis, az_gt = load_hrtf(
        format='az',
        fmin=f_min,
        fmax=f_max,
        num_freqs=channels,
    )

    n_az = 72
    azimuth_degrees = np.linspace(-180.0, 180.0, n_az, endpoint=False)
    azimuth_radians = np.deg2rad(azimuth_degrees)

    hdlc_input = np.zeros((n_az, 6), dtype=np.float32)
    hdlc_input[:, 0] = 1.0
    hdlc_input[:, 1] = np.sin(azimuth_radians)
    hdlc_input[:, 2] = np.cos(azimuth_radians)
    hdlc_input[:, 3] = 1.0
    hdlc_input[:, 4] = np.sin(azimuth_radians)
    hdlc_input[:, 5] = np.cos(azimuth_radians)

    mlp_layer = model.layers[0]
    mlp_output = np.asarray(mlp_layer.evaluate(hdlc_input))
    if (mlp_output.ndim == 3) and (mlp_output.shape[0] == 1):
        mlp_output = mlp_output[0]
    if mlp_output.ndim != 2:
        raise ValueError(f'Unexpected HRTF MLP output shape for plotting: {mlp_output.shape}')

    gains_per_source = int(mlp_output.shape[-1] // 2)
    source1_flat = mlp_output[:, :gains_per_source]
    source1 = source1_flat.reshape(n_az, channels, 2)
    l0_pred = source1[:, :, 0].T
    r0_pred = source1[:, :, 1].T

    interp_left = interpolate.interp1d(
        az_gt, l0_gt, axis=1, kind='linear', fill_value='extrapolate'
    )
    interp_right = interpolate.interp1d(
        az_gt, r0_gt, axis=1, kind='linear', fill_value='extrapolate'
    )
    l0_gt_interp = interp_left(azimuth_degrees)
    r0_gt_interp = interp_right(azimuth_degrees)

    ild_gt = l0_gt_interp - r0_gt_interp
    ild_pred = l0_pred - r0_pred
    l_diff = l0_pred - l0_gt_interp
    r_diff = r0_pred - r0_gt_interp
    ild_diff = ild_pred - ild_gt

    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    extent = [azimuth_degrees[0], azimuth_degrees[-1], freq_axis[0] / 1000.0, freq_axis[-1] / 1000.0]

    all_hrtf = np.concatenate(
        [l0_gt_interp.flatten(), r0_gt_interp.flatten(), l0_pred.flatten(), r0_pred.flatten()]
    )
    vmin_hrtf = np.percentile(all_hrtf, 1)
    vmax_hrtf = np.percentile(all_hrtf, 99)
    vmax_diff = max(abs(l_diff).max(), abs(r_diff).max())
    vmax_ild = max(abs(ild_gt).max(), abs(ild_pred).max())
    vmax_ild_diff = float(max(abs(ild_diff.min()), abs(ild_diff.max())))

    im = axes[0, 0].imshow(
        l0_gt_interp, origin='lower', aspect='auto', extent=extent,
        cmap='viridis', vmin=vmin_hrtf, vmax=vmax_hrtf
    )
    axes[0, 0].set_title(f'{title_prefix}Left Ear Ground Truth')
    axes[0, 0].set_ylabel('Frequency (kHz)')
    plt.colorbar(im, ax=axes[0, 0], label='dB')

    im = axes[0, 1].imshow(
        l0_pred, origin='lower', aspect='auto', extent=extent,
        cmap='viridis', vmin=vmin_hrtf, vmax=vmax_hrtf
    )
    axes[0, 1].set_title(f'{title_prefix}Left Ear Learned')
    plt.colorbar(im, ax=axes[0, 1], label='dB')

    im = axes[0, 2].imshow(
        l_diff, origin='lower', aspect='auto', extent=extent,
        cmap='RdBu_r', vmin=-vmax_diff, vmax=vmax_diff
    )
    axes[0, 2].set_title(f'{title_prefix}Left Ear Diff')
    plt.colorbar(im, ax=axes[0, 2], label='dB')

    im = axes[1, 0].imshow(
        r0_gt_interp, origin='lower', aspect='auto', extent=extent,
        cmap='viridis', vmin=vmin_hrtf, vmax=vmax_hrtf
    )
    axes[1, 0].set_title(f'{title_prefix}Right Ear Ground Truth')
    axes[1, 0].set_ylabel('Frequency (kHz)')
    plt.colorbar(im, ax=axes[1, 0], label='dB')

    im = axes[1, 1].imshow(
        r0_pred, origin='lower', aspect='auto', extent=extent,
        cmap='viridis', vmin=vmin_hrtf, vmax=vmax_hrtf
    )
    axes[1, 1].set_title(f'{title_prefix}Right Ear Learned')
    plt.colorbar(im, ax=axes[1, 1], label='dB')

    im = axes[1, 2].imshow(
        r_diff, origin='lower', aspect='auto', extent=extent,
        cmap='RdBu_r', vmin=-vmax_diff, vmax=vmax_diff
    )
    axes[1, 2].set_title(f'{title_prefix}Right Ear Diff')
    plt.colorbar(im, ax=axes[1, 2], label='dB')

    im = axes[2, 0].imshow(
        ild_gt, origin='lower', aspect='auto', extent=extent,
        cmap='RdBu_r', vmin=-vmax_ild, vmax=vmax_ild
    )
    axes[2, 0].set_title(f'{title_prefix}ILD Ground Truth')
    axes[2, 0].set_xlabel('Azimuth (deg)')
    axes[2, 0].set_ylabel('Frequency (kHz)')
    plt.colorbar(im, ax=axes[2, 0], label='dB')

    im = axes[2, 1].imshow(
        ild_pred, origin='lower', aspect='auto', extent=extent,
        cmap='RdBu_r', vmin=-vmax_ild, vmax=vmax_ild
    )
    axes[2, 1].set_title(f'{title_prefix}ILD Learned')
    axes[2, 1].set_xlabel('Azimuth (deg)')
    plt.colorbar(im, ax=axes[2, 1], label='dB')

    im = axes[2, 2].imshow(
        ild_diff, origin='lower', aspect='auto', extent=extent,
        cmap='RdBu_r', vmin=-vmax_ild_diff, vmax=vmax_ild_diff
    )
    axes[2, 2].set_title(f'{title_prefix}ILD Diff')
    axes[2, 2].set_xlabel('Azimuth (deg)')
    plt.colorbar(im, ax=axes[2, 2], label='dB')

    l_corr = float(np.corrcoef(l0_pred.flatten(), l0_gt_interp.flatten())[0, 1])
    r_corr = float(np.corrcoef(r0_pred.flatten(), r0_gt_interp.flatten())[0, 1])
    ild_corr = float(np.corrcoef(ild_pred.flatten(), ild_gt.flatten())[0, 1])
    l_rmse = float(np.sqrt(np.mean(l_diff ** 2)))
    r_rmse = float(np.sqrt(np.mean(r_diff ** 2)))
    ild_rmse = float(np.sqrt(np.mean(ild_diff ** 2)))

    fig.suptitle(
        f'{title_prefix.strip()} HRTF map: '
        f'L r={l_corr:.3f}, R r={r_corr:.3f}, ILD r={ild_corr:.3f}',
        fontsize=11,
    )
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return {
        'L_corr': l_corr,
        'R_corr': r_corr,
        'ILD_corr': ild_corr,
        'L_rmse': l_rmse,
        'R_rmse': r_rmse,
        'ILD_rmse': ild_rmse,
    }


def _save_hrtf_plot_artifacts(
    *,
    backend_site_models: Dict[str, Dict[str, Model]],
    channels: int,
    f_min: int,
    f_max: int,
    mode: str,
    output_json: Optional[str],
) -> Dict[str, Dict[str, object]]:
    if len(backend_site_models) == 0:
        return {}

    if output_json:
        report_path = Path(output_json)
        plot_dir = report_path.parent
        stem = report_path.stem
    else:
        plot_dir = Path.cwd()
        stem = 'hrtf_real_data_parity'

    artifacts: Dict[str, Dict[str, object]] = {}
    for backend, site_models in backend_site_models.items():
        artifacts[backend] = {}
        for siteid, model in site_models.items():
            png_path = plot_dir / f'{stem}_{mode}_{backend}_{siteid}_learned_hrtf.png'
            try:
                metrics = _plot_hrtf_comparison_png(
                    model=model,
                    channels=channels,
                    f_min=f_min,
                    f_max=f_max,
                    save_path=png_path,
                    title_prefix=f'{backend.upper()} {siteid} ',
                )
                artifacts[backend][siteid] = {
                    'status': 'saved',
                    'path': str(png_path),
                    'metrics': metrics,
                }
            except Exception as exc:  # noqa: BLE001
                artifacts[backend][siteid] = {
                    'status': 'failed',
                    'reason': str(exc),
                    'path': str(png_path),
                }

    return artifacts


def _fit_backend_across_sites(
    *,
    backend: str,
    mode: str,
    fit_scope: str,
    siteids: Sequence[str],
    site_payloads: Dict[str, Dict[str, object]],
    global_payload: Optional[Dict[str, object]],
    output_inds: Optional[Dict[str, Tuple[int, int]]],
    channels: int,
    rank: int,
    fir_taps: int,
    hidden_units: Tuple[int, ...],
    dist_atten: float,
    f_min: int,
    f_max: int,
    condensed_fitter_options: Optional[Dict[str, object]],
    fidelity_stage_a_options: Optional[Dict[str, object]],
    fidelity_stage_bc_options: Optional[Dict[str, object]],
    hrtf_prefit_enabled: bool,
    hrtf_prefit_samples: int,
    hrtf_prefit_options: Optional[Dict[str, object]],
    n_inits: int,
    min_train_loss_drop: float,
    min_test_corr_gain: float,
    seed: int,
    allow_missing_backends: bool,
) -> Tuple[BackendFitResult, Dict[str, Model], Optional[Model]]:
    backend = _normalize_backend_name(backend)
    available, reason = _backend_available(backend)
    if not available:
        status = 'skipped' if allow_missing_backends else 'failed'
        return (
            BackendFitResult(
                backend=backend,
                status=status,
                reason=f'Backend unavailable: {reason}',
                fit_seconds=None,
                train_error=None,
                test_correlation=None,
                n_test_cells=None,
                details={'mode': mode, 'fit_scope': fit_scope},
            ),
            {},
            None,
        )

    site_correlations: Dict[str, float] = {}
    train_errors: List[float] = []
    n_test_cells_total = 0
    fit_seconds_total = 0.0
    failed_sites: List[str] = []
    site_details: Dict[str, object] = {}
    best_site_models: Dict[str, Model] = {}
    train_loss_drops: List[float] = []
    test_corr_gains: List[float] = []
    details: Dict[str, object] = {
        'mode': mode,
        'fit_scope': fit_scope,
        'site_results': site_details,
    }
    prefit_model: Optional[Model] = None
    if mode == 'fidelity' and hrtf_prefit_enabled:
        prefit_opts = hrtf_prefit_options or _default_hrtf_prefit_options(backend)
        prefit_result, maybe_prefit_model = _fit_hrtf_prefit_model(
            backend=backend,
            channels=channels,
            hidden_units=hidden_units,
            f_min=f_min,
            f_max=f_max,
            n_samples=int(hrtf_prefit_samples),
            fitter_options=prefit_opts,
            seed=int(seed + 98765),
        )
        details['hrtf_prefit'] = prefit_result
        if prefit_result.get('fit_seconds') is not None:
            fit_seconds_total += float(prefit_result['fit_seconds'])
        if prefit_result.get('status') != 'passed' or maybe_prefit_model is None:
            return (
                BackendFitResult(
                    backend=backend,
                    status='failed',
                    reason=f"HRTF prefit failed: {prefit_result.get('reason')}",
                    fit_seconds=None,
                    train_error=None,
                    test_correlation=None,
                    n_test_cells=None,
                    details=details,
                ),
                {},
                None,
            )
        prefit_model = maybe_prefit_model

    if fit_scope == 'multisite':
        if global_payload is None:
            return (
                BackendFitResult(
                    backend=backend,
                    status='failed',
                    reason='fit_scope=multisite requires a non-empty global payload.',
                    fit_seconds=None,
                    train_error=None,
                    test_correlation=None,
                    n_test_cells=None,
                    details=details,
                ),
                {},
                prefit_model,
            )
        if not output_inds:
            return (
                BackendFitResult(
                    backend=backend,
                    status='failed',
                    reason='fit_scope=multisite requires output_inds.',
                    fit_seconds=None,
                    train_error=None,
                    test_correlation=None,
                    n_test_cells=None,
                    details=details,
                ),
                {},
                prefit_model,
            )

        if mode == 'fidelity':
            stage_a = fidelity_stage_a_options or {}
            stage_bc = fidelity_stage_bc_options or {}
            result, best_model = _fit_one_site_fidelity(
                backend=backend,
                payload=global_payload,
                channels=channels,
                rank=rank,
                fir_taps=fir_taps,
                hidden_units=hidden_units,
                dist_atten=dist_atten,
                n_inits=n_inits,
                stage_a_options=stage_a,
                stage_bc_options=stage_bc,
                min_train_loss_drop=min_train_loss_drop,
                min_test_corr_gain=min_test_corr_gain,
                seed=int(seed),
                prefit_hrtf_model=prefit_model,
            )
            details['global_fit'] = result
            if result.get('fit_seconds') is not None:
                fit_seconds_total += float(result['fit_seconds'])
            if result.get('train_error') is not None:
                train_errors.append(float(result['train_error']))
            if result.get('train_loss_drop') is not None:
                train_loss_drops.append(float(result['train_loss_drop']))
            if result.get('test_corr_gain') is not None:
                test_corr_gains.append(float(result['test_corr_gain']))

            if (result['status'] != 'passed') or (best_model is None):
                return (
                    BackendFitResult(
                        backend=backend,
                        status='failed',
                        reason=str(result.get('reason', 'Global multisite fidelity fit failed.')),
                        fit_seconds=None,
                        train_error=None,
                        test_correlation=None,
                        n_test_cells=None,
                        details=details,
                    ),
                    {},
                    prefit_model,
                )
            best_site_models['shared'] = best_model

            split_site_metrics = _multisite_site_split_metrics(
                model=best_model,
                payload=global_payload,
                output_inds=output_inds,
            )
            for siteid in siteids:
                per_split: Dict[str, Dict[str, float]] = {}
                for split_name in ('train', 'eval', 'test'):
                    split_block = split_site_metrics.get(split_name, {})
                    if siteid in split_block:
                        per_split[split_name] = split_block[siteid]
                site_details[siteid] = {
                    'status': 'passed' if 'test' in per_split else 'failed',
                    'reason': 'ok' if 'test' in per_split else 'Missing test slice metrics.',
                    'metrics': per_split,
                }
                test_metrics = per_split.get('test')
                if test_metrics is None:
                    failed_sites.append(f'{siteid}: missing test slice metrics')
                    continue
                corr = _safe_float(test_metrics.get('corr'))
                if corr is None:
                    failed_sites.append(f'{siteid}: invalid test correlation')
                    continue
                site_correlations[siteid] = corr
                n_test_cells_total += int(test_metrics.get('n_cells', 0))

        else:
            np.random.seed(int(seed))
            shared_model = _build_multisite_hrtf_model(
                channels=channels,
                total_neurons=int(global_payload['n_neurons']),
                rank=rank,
                fir_taps=fir_taps,
                hidden_units=hidden_units,
                dist_atten=dist_atten,
            ).sample_from_priors()
            _set_logcompress_shift(shared_model)
            try:
                start_time = time.perf_counter()
                fitted = shared_model.fit(
                    input=global_payload['train_input'],
                    target=global_payload['train_target'],
                    backend=backend,
                    fitter_options=condensed_fitter_options or {},
                    batch_size=1,
                )
                fit_seconds_total += float(time.perf_counter() - start_time)
                train_error_scalar = _safe_float(_to_scalar(getattr(fitted.results, 'final_error', None)))
                if train_error_scalar is not None:
                    train_errors.append(train_error_scalar)
            except Exception as exc:  # noqa: BLE001
                return (
                    BackendFitResult(
                        backend=backend,
                        status='failed',
                        reason=f'{exc}\n{traceback.format_exc()}',
                        fit_seconds=None,
                        train_error=None,
                        test_correlation=None,
                        n_test_cells=None,
                        details=details,
                    ),
                    {},
                    prefit_model,
                )

            split_site_metrics = _multisite_site_split_metrics(
                model=fitted,
                payload=global_payload,
                output_inds=output_inds,
            )
            details['global_fit'] = {
                'status': 'passed',
                'reason': 'ok',
                'fit_seconds': _safe_float(fit_seconds_total),
                'train_error': _safe_float(_to_scalar(getattr(fitted.results, 'final_error', None))),
                'metrics': split_site_metrics,
            }

            for siteid in siteids:
                per_split: Dict[str, Dict[str, float]] = {}
                for split_name in ('train', 'eval', 'test'):
                    split_block = split_site_metrics.get(split_name, {})
                    if siteid in split_block:
                        per_split[split_name] = split_block[siteid]
                site_details[siteid] = {
                    'status': 'passed' if 'test' in per_split else 'failed',
                    'reason': 'ok' if 'test' in per_split else 'Missing test slice metrics.',
                    'metrics': per_split,
                }
                test_metrics = per_split.get('test')
                if test_metrics is None:
                    failed_sites.append(f'{siteid}: missing test slice metrics')
                    continue
                corr = _safe_float(test_metrics.get('corr'))
                if corr is None:
                    failed_sites.append(f'{siteid}: invalid test correlation')
                    continue
                site_correlations[siteid] = corr
                n_test_cells_total += int(test_metrics.get('n_cells', 0))

    else:
        for site_idx, siteid in enumerate(siteids):
            payload = site_payloads.get(siteid)
            if payload is None:
                continue

            if mode == 'fidelity':
                stage_a = fidelity_stage_a_options or {}
                stage_bc = fidelity_stage_bc_options or {}
                result, best_model = _fit_one_site_fidelity(
                    backend=backend,
                    payload=payload,
                    channels=channels,
                    rank=rank,
                    fir_taps=fir_taps,
                    hidden_units=hidden_units,
                    dist_atten=dist_atten,
                    n_inits=n_inits,
                    stage_a_options=stage_a,
                    stage_bc_options=stage_bc,
                    min_train_loss_drop=min_train_loss_drop,
                    min_test_corr_gain=min_test_corr_gain,
                    seed=int(seed + (site_idx * 1000)),
                    prefit_hrtf_model=prefit_model,
                )
                site_details[siteid] = result

                if (result['status'] != 'passed') or (result.get('test_correlation') is None):
                    failed_sites.append(f'{siteid}: {result["reason"]}')
                    continue

                site_correlations[siteid] = float(result['test_correlation'])
                if result.get('fit_seconds') is not None:
                    fit_seconds_total += float(result['fit_seconds'])
                if result.get('train_error') is not None:
                    train_errors.append(float(result['train_error']))
                if result.get('n_test_cells') is not None:
                    n_test_cells_total += int(result['n_test_cells'])
                if result.get('train_loss_drop') is not None:
                    train_loss_drops.append(float(result['train_loss_drop']))
                if result.get('test_corr_gain') is not None:
                    test_corr_gains.append(float(result['test_corr_gain']))
                if best_model is not None:
                    best_site_models[siteid] = best_model
                continue

            np.random.seed(int(seed + site_idx))
            site_model = _build_multisite_hrtf_model(
                channels=channels,
                total_neurons=int(payload['n_neurons']),
                rank=rank,
                fir_taps=fir_taps,
                hidden_units=hidden_units,
                dist_atten=dist_atten,
            ).sample_from_priors()
            _set_logcompress_shift(site_model)

            site_result = _fit_one_backend(
                backend=backend,
                base_model=site_model,
                train_input=payload['train_input'],
                train_target=payload['train_target'],
                test_input=payload['test_input'],
                test_target=payload['test_target'],
                fitter_options=condensed_fitter_options or {},
                allow_missing_backends=False,
            )
            site_details[siteid] = {
                'status': site_result.status,
                'reason': site_result.reason,
                'fit_seconds': _safe_float(site_result.fit_seconds),
                'train_error': _safe_float(site_result.train_error),
                'test_correlation': _safe_float(site_result.test_correlation),
                'n_test_cells': site_result.n_test_cells,
            }

            if (site_result.status != 'passed') or (site_result.test_correlation is None):
                failed_sites.append(f'{siteid}: {site_result.reason}')
                continue

            site_correlations[siteid] = float(site_result.test_correlation)
            if site_result.fit_seconds is not None:
                fit_seconds_total += float(site_result.fit_seconds)
            if site_result.train_error is not None:
                train_errors.append(float(site_result.train_error))
            if site_result.n_test_cells is not None:
                n_test_cells_total += int(site_result.n_test_cells)

    if mode == 'fidelity':
        details.update(
            {
                'n_inits': int(n_inits),
                'stage_a_options': fidelity_stage_a_options,
                'stage_bc_options': fidelity_stage_bc_options,
                'min_train_loss_drop': float(min_train_loss_drop),
                'min_test_corr_gain': float(min_test_corr_gain),
                'mean_train_loss_drop': _safe_float(np.nanmean(train_loss_drops)) if len(train_loss_drops) > 0 else None,
                'mean_test_corr_gain': _safe_float(np.nanmean(test_corr_gains)) if len(test_corr_gains) > 0 else None,
            }
        )
    else:
        details['fitter_options'] = condensed_fitter_options

    if len(failed_sites) > 0:
        return (
            BackendFitResult(
                backend=backend,
                status='failed',
                reason='; '.join(failed_sites),
                fit_seconds=None,
                train_error=None,
                test_correlation=None,
                n_test_cells=None,
                site_correlations=site_correlations or None,
                details=details,
            ),
            best_site_models,
            prefit_model,
        )

    if len(site_correlations) == 0:
        return (
            BackendFitResult(
                backend=backend,
                status='failed',
                reason='No successful site-level fits.',
                fit_seconds=None,
                train_error=None,
                test_correlation=None,
                n_test_cells=None,
                site_correlations=None,
                details=details,
            ),
            best_site_models,
            prefit_model,
        )

    return (
        BackendFitResult(
            backend=backend,
            status='passed',
            reason='ok',
            fit_seconds=float(fit_seconds_total),
            train_error=float(np.mean(train_errors)) if len(train_errors) > 0 else None,
            test_correlation=float(np.mean(list(site_correlations.values()))),
            n_test_cells=int(n_test_cells_total),
            site_correlations=site_correlations,
            details=details,
        ),
        best_site_models,
        prefit_model,
    )


def _evaluate_parity(
    results: Sequence[BackendFitResult],
    min_correlation: float,
    max_correlation_delta: float,
) -> Tuple[str, List[str], Optional[float]]:
    reasons: List[str] = []
    corr_values: Dict[str, float] = {}
    any_failed = False
    any_passed = False

    for item in results:
        if item.status == 'failed':
            any_failed = True
            reasons.append(f'{item.backend} failed: {item.reason}')
            continue
        if item.status == 'skipped':
            reasons.append(f'{item.backend} skipped: {item.reason}')
            continue
        any_passed = True
        if item.test_correlation is None:
            any_failed = True
            reasons.append(f'{item.backend} missing test correlation.')
            continue
        corr_values[item.backend] = item.test_correlation
        if item.test_correlation < min_correlation:
            any_failed = True
            reasons.append(
                f'{item.backend} correlation {item.test_correlation:.4f} < min {min_correlation:.4f}.'
            )

    if any_failed:
        return 'failed', reasons, None
    if not any_passed:
        return 'skipped', reasons, None
    if len(corr_values) < 2:
        reasons.append('Less than two backend correlation values available.')
        return 'skipped', reasons, None

    ordered = sorted(corr_values.items())
    delta = abs(ordered[0][1] - ordered[1][1])
    if delta > max_correlation_delta:
        reasons.append(f'Correlation delta {delta:.4f} > max {max_correlation_delta:.4f}.')
        return 'failed', reasons, delta

    reasons.append(f'Real-data HRTF parity gate passed with correlation delta {delta:.4f}.')
    return 'passed', reasons, delta


def _build_site_payloads(
    *,
    data: Dict[str, object],
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[Dict[str, Dict[str, object]], Dict[str, Dict[str, int]]]:
    site_payloads: Dict[str, Dict[str, object]] = {}
    site_split_counts: Dict[str, Dict[str, int]] = {}

    for siteid in data['siteids']:
        site_rows = np.where(data['site_labels'] == siteid)[0]
        site_train = np.intersect1d(train_idx, site_rows)
        site_eval = np.intersect1d(eval_idx, site_rows)
        site_test = np.intersect1d(test_idx, site_rows)
        if (len(site_train) == 0) or (len(site_test) == 0):
            continue

        start, end = data['output_inds'][siteid]
        n_neurons = int(end - start)
        stim_dim = data['inputs']['stim'].shape[-1]
        hdlc_dim = data['inputs']['hdlc'].shape[-1]

        payload: Dict[str, object] = {
            'n_neurons': n_neurons,
            'train_input': {
                'stim': data['inputs']['stim'][site_train].reshape(1, -1, stim_dim),
                'hdlc': data['inputs']['hdlc'][site_train].reshape(1, -1, hdlc_dim),
            },
            'train_target': data['target'][site_train, :, start:end].reshape(1, -1, n_neurons),
            'test_input': {
                'stim': data['inputs']['stim'][site_test].reshape(1, -1, stim_dim),
                'hdlc': data['inputs']['hdlc'][site_test].reshape(1, -1, hdlc_dim),
            },
            'test_target': data['target'][site_test, :, start:end].reshape(1, -1, n_neurons),
        }

        if len(site_eval) > 0:
            payload['eval_input'] = {
                'stim': data['inputs']['stim'][site_eval].reshape(1, -1, stim_dim),
                'hdlc': data['inputs']['hdlc'][site_eval].reshape(1, -1, hdlc_dim),
            }
            payload['eval_target'] = data['target'][site_eval, :, start:end].reshape(1, -1, n_neurons)
        else:
            payload['eval_input'] = None
            payload['eval_target'] = None

        site_payloads[siteid] = payload
        site_split_counts[siteid] = {
            'train_windows': int(len(site_train)),
            'eval_windows': int(len(site_eval)),
            'test_windows': int(len(site_test)),
        }

    return site_payloads, site_split_counts


def _build_global_payload(
    *,
    data: Dict[str, object],
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Optional[Dict[str, object]]:
    if (len(train_idx) == 0) or (len(test_idx) == 0):
        return None

    stim_dim = data['inputs']['stim'].shape[-1]
    hdlc_dim = data['inputs']['hdlc'].shape[-1]
    total_neurons = data['target'].shape[-1]

    payload: Dict[str, object] = {
        'n_neurons': int(total_neurons),
        'train_input': {
            'stim': data['inputs']['stim'][train_idx].reshape(1, -1, stim_dim),
            'hdlc': data['inputs']['hdlc'][train_idx].reshape(1, -1, hdlc_dim),
        },
        'train_target': data['target'][train_idx].reshape(1, -1, total_neurons),
        'test_input': {
            'stim': data['inputs']['stim'][test_idx].reshape(1, -1, stim_dim),
            'hdlc': data['inputs']['hdlc'][test_idx].reshape(1, -1, hdlc_dim),
        },
        'test_target': data['target'][test_idx].reshape(1, -1, total_neurons),
    }

    if len(eval_idx) > 0:
        payload['eval_input'] = {
            'stim': data['inputs']['stim'][eval_idx].reshape(1, -1, stim_dim),
            'hdlc': data['inputs']['hdlc'][eval_idx].reshape(1, -1, hdlc_dim),
        }
        payload['eval_target'] = data['target'][eval_idx].reshape(1, -1, total_neurons)
    else:
        payload['eval_input'] = None
        payload['eval_target'] = None

    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Run TF vs Torch parity on real multisite HRTF data.'
    )
    parser.add_argument('--mode', choices=('condensed', 'fidelity'), default='condensed')
    parser.add_argument('--siteids', default='PRN043a,PRN044a,PRN050a')
    parser.add_argument('--batch', type=int, default=348)
    parser.add_argument('--rasterfs', type=int, default=50)
    parser.add_argument('--channels', type=int, default=18)
    parser.add_argument('--f-min', type=int, default=200)
    parser.add_argument('--f-max', type=int, default=20000)
    parser.add_argument('--rank', type=int, default=30)
    parser.add_argument('--fir-taps', type=int, default=15)
    parser.add_argument('--hidden-units', default='128,64,32')
    parser.add_argument('--dist-atten', type=float, default=6.0)
    parser.add_argument('--max-windows-per-site', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.70)
    parser.add_argument('--eval-fraction', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--fit-scope', choices=('multisite', 'per-site'), default='multisite')
    parser.add_argument('--backends', default='tf,torch')
    parser.add_argument('--tf-fitter-options-json', default=None)
    parser.add_argument('--torch-fitter-options-json', default=None)
    parser.add_argument('--n-inits', type=int, default=3)
    parser.add_argument('--tf-stage-a-options-json', default=None)
    parser.add_argument('--tf-stage-bc-options-json', default=None)
    parser.add_argument('--torch-stage-a-options-json', default=None)
    parser.add_argument('--torch-stage-bc-options-json', default=None)
    parser.add_argument('--disable-hrtf-prefit', action='store_true')
    parser.add_argument('--hrtf-prefit-samples', type=int, default=20000)
    parser.add_argument('--tf-hrtf-prefit-options-json', default=None)
    parser.add_argument('--torch-hrtf-prefit-options-json', default=None)
    parser.add_argument('--min-train-loss-drop', type=float, default=0.0)
    parser.add_argument('--min-test-corr-gain', type=float, default=0.0)
    parser.add_argument('--min-correlation', type=float, default=-0.25)
    parser.add_argument('--max-correlation-delta', type=float, default=0.35)
    parser.add_argument('--allow-missing-backends', action='store_true')
    parser.add_argument('--output-json', default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    siteids = [s.strip() for s in args.siteids.split(',') if s.strip()]
    if len(siteids) == 0:
        parser.error('--siteids cannot be empty.')

    hidden_units = tuple(int(x.strip()) for x in args.hidden_units.split(',') if x.strip())
    if len(hidden_units) == 0:
        parser.error('--hidden-units must contain at least one integer.')

    try:
        tf_overrides = _parse_json_dict(args.tf_fitter_options_json, '--tf-fitter-options-json')
        torch_overrides = _parse_json_dict(args.torch_fitter_options_json, '--torch-fitter-options-json')
        tf_stage_a_overrides = _parse_json_dict(args.tf_stage_a_options_json, '--tf-stage-a-options-json')
        tf_stage_bc_overrides = _parse_json_dict(args.tf_stage_bc_options_json, '--tf-stage-bc-options-json')
        torch_stage_a_overrides = _parse_json_dict(args.torch_stage_a_options_json, '--torch-stage-a-options-json')
        torch_stage_bc_overrides = _parse_json_dict(args.torch_stage_bc_options_json, '--torch-stage-bc-options-json')
        tf_hrtf_prefit_overrides = _parse_json_dict(args.tf_hrtf_prefit_options_json, '--tf-hrtf-prefit-options-json')
        torch_hrtf_prefit_overrides = _parse_json_dict(args.torch_hrtf_prefit_options_json, '--torch-hrtf-prefit-options-json')
    except ValueError as exc:
        print(str(exc))
        return 2

    if (args.mode == 'fidelity') and (args.n_inits <= 0):
        parser.error('--n-inits must be >= 1 in fidelity mode.')
    if args.hrtf_prefit_samples <= 0:
        parser.error('--hrtf-prefit-samples must be >= 1.')

    try:
        data = _load_multisite_arrays(
            siteids,
            batch=args.batch,
            rasterfs=args.rasterfs,
            channels=args.channels,
            f_min=args.f_min,
            f_max=args.f_max,
            popln_firlen=args.fir_taps,
            max_windows_per_site=args.max_windows_per_site,
            seed=args.seed,
        )
    except Exception as exc:  # noqa: BLE001
        report = {
            'overall_status': 'failed',
            'gate': 'hrtf_multisite_real_data_parity',
            'reason': f'Data load failed: {exc}',
            'siteids_requested': siteids,
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1

    train_idx, eval_idx, test_idx = _split_indices_by_site(
        data['site_labels'],
        train_fraction=args.train_fraction,
        eval_fraction=args.eval_fraction,
        seed=args.seed,
    )
    if len(test_idx) == 0:
        report = {
            'overall_status': 'failed',
            'gate': 'hrtf_multisite_real_data_parity',
            'reason': 'Split produced empty test set.',
            'siteids_loaded': data['siteids'],
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1

    site_payloads, site_split_counts = _build_site_payloads(
        data=data,
        train_idx=train_idx,
        eval_idx=eval_idx,
        test_idx=test_idx,
    )
    global_payload = _build_global_payload(
        data=data,
        train_idx=train_idx,
        eval_idx=eval_idx,
        test_idx=test_idx,
    )

    if len(site_payloads) == 0:
        report = {
            'overall_status': 'failed',
            'gate': 'hrtf_multisite_real_data_parity',
            'reason': 'No site had both train and test windows after split.',
            'siteids_loaded': data['siteids'],
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1

    backend_names = [
        _normalize_backend_name(x)
        for x in args.backends.split(',')
        if x.strip()
    ]
    results: List[BackendFitResult] = []
    backend_site_models: Dict[str, Dict[str, Model]] = {}
    backend_prefit_models: Dict[str, Dict[str, Model]] = {}

    for backend in backend_names:
        normalized = _normalize_backend_name(backend)

        condensed_fit_opts: Optional[Dict[str, object]] = None
        stage_a_opts: Optional[Dict[str, object]] = None
        stage_bc_opts: Optional[Dict[str, object]] = None
        hrtf_prefit_opts: Optional[Dict[str, object]] = None

        if args.mode == 'fidelity':
            default_stage_a, default_stage_bc = _default_fidelity_stage_options(normalized)
            default_hrtf_prefit = _default_hrtf_prefit_options(normalized)
            if normalized == 'tf':
                stage_a_opts = _merge_options(default_stage_a, tf_stage_a_overrides)
                stage_bc_opts = _merge_options(default_stage_bc, tf_stage_bc_overrides)
                hrtf_prefit_opts = _merge_options(default_hrtf_prefit, tf_hrtf_prefit_overrides)
            elif normalized == 'torch':
                stage_a_opts = _merge_options(default_stage_a, torch_stage_a_overrides)
                stage_bc_opts = _merge_options(default_stage_bc, torch_stage_bc_overrides)
                hrtf_prefit_opts = _merge_options(default_hrtf_prefit, torch_hrtf_prefit_overrides)
            else:
                stage_a_opts = default_stage_a
                stage_bc_opts = default_stage_bc
                hrtf_prefit_opts = default_hrtf_prefit
        else:
            defaults = _default_fitter_options(normalized)
            overrides = tf_overrides if normalized == 'tf' else torch_overrides if normalized == 'torch' else None
            condensed_fit_opts = _merge_options(defaults, overrides)

        backend_result, site_models, prefit_model = _fit_backend_across_sites(
            backend=normalized,
            mode=args.mode,
            fit_scope=args.fit_scope,
            siteids=data['siteids'],
            site_payloads=site_payloads,
            global_payload=global_payload,
            output_inds=data['output_inds'],
            channels=args.channels,
            rank=args.rank,
            fir_taps=args.fir_taps,
            hidden_units=hidden_units,
            dist_atten=args.dist_atten,
            f_min=args.f_min,
            f_max=args.f_max,
            condensed_fitter_options=condensed_fit_opts,
            fidelity_stage_a_options=stage_a_opts,
            fidelity_stage_bc_options=stage_bc_opts,
            hrtf_prefit_enabled=(not args.disable_hrtf_prefit),
            hrtf_prefit_samples=args.hrtf_prefit_samples,
            hrtf_prefit_options=hrtf_prefit_opts,
            n_inits=args.n_inits,
            min_train_loss_drop=args.min_train_loss_drop,
            min_test_corr_gain=args.min_test_corr_gain,
            seed=args.seed,
            allow_missing_backends=args.allow_missing_backends,
        )
        results.append(backend_result)
        if len(site_models) > 0:
            backend_site_models[normalized] = site_models
        if prefit_model is not None:
            backend_prefit_models[normalized] = {'prefit': prefit_model}

    overall_status, gate_reasons, corr_delta = _evaluate_parity(
        results,
        min_correlation=args.min_correlation,
        max_correlation_delta=args.max_correlation_delta,
    )

    hrtf_plot_artifacts: Dict[str, Dict[str, object]] = {}
    hrtf_prefit_plot_artifacts: Dict[str, Dict[str, object]] = {}
    if args.mode == 'fidelity':
        hrtf_plot_artifacts = _save_hrtf_plot_artifacts(
            backend_site_models=backend_site_models,
            channels=args.channels,
            f_min=args.f_min,
            f_max=args.f_max,
            mode=args.mode,
            output_json=args.output_json,
        )
        if len(backend_prefit_models) > 0:
            hrtf_prefit_plot_artifacts = _save_hrtf_plot_artifacts(
                backend_site_models=backend_prefit_models,
                channels=args.channels,
                f_min=args.f_min,
                f_max=args.f_max,
                mode=f'{args.mode}_prefit',
                output_json=args.output_json,
            )

    report = {
        'overall_status': overall_status,
        'gate': 'hrtf_multisite_real_data_parity',
        'mode': args.mode,
        'fit_scope': args.fit_scope,
        'siteids_requested': siteids,
        'siteids_loaded': data['siteids'],
        'load_errors': data['load_errors'],
        'output_inds': {k: [int(v[0]), int(v[1])] for k, v in data['output_inds'].items()},
        'total_neurons': int(data['total_neurons']),
        'window_size': int(data['window_size']),
        'n_windows_total': int(data['inputs']['stim'].shape[0]),
        'n_windows_train': int(len(train_idx)),
        'n_windows_eval': int(len(eval_idx)),
        'n_windows_test': int(len(test_idx)),
        'site_split_counts': site_split_counts,
        'window_counts_pre_filter': data['window_counts_pre_filter'],
        'window_counts_final': data['window_counts_final'],
        'rank': args.rank,
        'fir_taps': args.fir_taps,
        'hidden_units': list(hidden_units),
        'train_fraction': args.train_fraction,
        'eval_fraction': args.eval_fraction,
        'min_correlation': args.min_correlation,
        'max_correlation_delta': args.max_correlation_delta,
        'n_inits': int(args.n_inits),
        'hrtf_prefit_enabled': bool(not args.disable_hrtf_prefit),
        'hrtf_prefit_samples': int(args.hrtf_prefit_samples),
        'min_train_loss_drop': float(args.min_train_loss_drop),
        'min_test_corr_gain': float(args.min_test_corr_gain),
        'correlation_delta': corr_delta,
        'gate_reasons': gate_reasons,
        'results': [asdict(r) for r in results],
    }
    if len(hrtf_plot_artifacts) > 0:
        report.setdefault('artifacts', {})
        report['artifacts']['hrtf_plots'] = hrtf_plot_artifacts
    if len(hrtf_prefit_plot_artifacts) > 0:
        report.setdefault('artifacts', {})
        report['artifacts']['hrtf_prefit_plots'] = hrtf_prefit_plot_artifacts

    output = json.dumps(report, indent=2, sort_keys=True)
    print(output)
    if args.output_json:
        with open(args.output_json, 'w', encoding='utf-8') as handle:
            handle.write(output + '\n')

    return 0 if overall_status != 'failed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
