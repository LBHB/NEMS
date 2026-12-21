#!/usr/bin/env python3
"""Backend fit validation on ferret data loaded through nems_db-compatible URIs."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# Configure XLA to find libdevice for GPU acceleration.
# This allows TensorFlow's XLA compiler to JIT-compile kernels for the GPU.
_libdevice_dir = os.path.join(
    os.path.dirname(sys.executable).replace("bin", "libdevice")
)
if os.path.exists(_libdevice_dir):
    os.environ.setdefault("XLA_FLAGS", f"--xla_gpu_cuda_data_dir={_libdevice_dir}")
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Configure TensorFlow for GPU support
# Disable XLA to avoid libdevice path issues; use eager execution instead
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')  # Suppress TF warnings

from nems import Model
from nems.backends import get_backend
from nems.layers import FiniteImpulseResponse, RectifiedLinear, WeightChannels
from nems.tools.recording import load_recording


DEFAULT_STIM_KEYS = ("stim", "spectrogram", "input")
DEFAULT_RESP_KEYS = ("resp", "response", "output")


@dataclass
class BackendFitResult:
    backend: str
    status: str
    reason: str
    fit_seconds: Optional[float]
    train_error: Optional[float]
    test_correlation: Optional[float]
    n_test_cells: Optional[int]


def _parse_backend_list(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _normalize_backend_name(name: str) -> str:
    lowered = name.lower()
    if lowered == "tensorflow":
        return "tf"
    return lowered


def _to_scalar(value) -> Optional[float]:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return float(arr.reshape(-1)[0])


def _set_random_seeds(seed: Optional[int], backend: Optional[str] = None) -> None:
    """Best-effort seed control for reproducible parity/debug runs."""
    if seed is None:
        return
    seed_i = int(seed)
    random.seed(seed_i)
    np.random.seed(seed_i)

    backend_norm = _normalize_backend_name(backend) if isinstance(backend, str) else None

    if backend_norm in (None, "tf"):
        try:
            import tensorflow as tf  # noqa: PLC0415

            tf.random.set_seed(seed_i)
        except Exception:
            pass

    if backend_norm in (None, "torch"):
        try:
            import torch  # noqa: PLC0415

            torch.manual_seed(seed_i)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_i)
        except Exception:
            pass


def _prediction_to_array(prediction) -> np.ndarray:
    """Normalize `Model.predict(...)` output into a single ndarray."""
    if isinstance(prediction, dict):
        # Favor canonical output keys used by NEMS models.
        for key in ("output", "prediction", "resp", "response"):
            if key in prediction:
                return np.asarray(prediction[key])
        if len(prediction) == 1:
            return np.asarray(next(iter(prediction.values())))
        raise ValueError(
            "Prediction dict has multiple keys and no recognized output key. "
            f"Keys: {sorted(prediction.keys())}"
        )
    return np.asarray(prediction)


def _score_population_correlation(prediction, target) -> Tuple[np.ndarray, Optional[float]]:
    """Compute per-cell Pearson correlation and mean correlation across valid cells."""
    pred = np.asarray(prediction)
    targ = np.asarray(target)

    if (pred.ndim == targ.ndim + 1) and (pred.shape[0] == 1):
        pred = pred[0]
    if (targ.ndim == pred.ndim + 1) and (targ.shape[0] == 1):
        targ = targ[0]

    if pred.ndim == 1:
        pred = pred[:, np.newaxis]
    if targ.ndim == 1:
        targ = targ[:, np.newaxis]

    if pred.shape != targ.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match target shape {targ.shape}")

    pred_flat = pred.reshape(-1, pred.shape[-1])
    targ_flat = targ.reshape(-1, targ.shape[-1])
    cc = np.full(pred_flat.shape[-1], np.nan, dtype=np.float64)
    for i in range(pred_flat.shape[-1]):
        p = pred_flat[:, i]
        t = targ_flat[:, i]
        mask = np.isfinite(p) & np.isfinite(t)
        if np.sum(mask) < 10:
            continue
        p = p[mask]
        t = t[mask]
        p_std = float(np.std(p))
        t_std = float(np.std(t))
        if (p_std < 1e-12) or (t_std < 1e-12):
            continue
        cc[i] = float(np.corrcoef(p, t)[0, 1])

    if not np.any(np.isfinite(cc)):
        return cc, None
    return cc, float(np.nanmean(cc))


def _backend_available(name: str) -> Tuple[bool, str]:
    try:
        backend_class = get_backend(name)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    if hasattr(backend_class, "is_available"):
        available, reason = backend_class.is_available()
        if not available:
            return False, reason or f"{name} backend is unavailable."
    return True, ""


def _pick_signal_key(available_keys: Sequence[str], preferred: Optional[str], fallback: Sequence[str]) -> str:
    if preferred:
        if preferred in available_keys:
            return preferred
        raise KeyError(f"Requested signal key '{preferred}' not found. Available keys: {list(available_keys)}")
    for candidate in fallback:
        if candidate in available_keys:
            return candidate
    raise KeyError(f"Could not infer signal key from candidates {list(fallback)}. Available keys: {list(available_keys)}")


def _load_ferret_arrays(
    recording_uri: str,
    stim_key: Optional[str],
    resp_key: Optional[str],
    cell_index: Optional[int],
    max_cells: int,
    max_timebins: int,
    train_fraction: float,
) -> Dict[str, object]:
    """Load NEMS recording data, split by stimulus repetitions, normalize, and prepare for fitting.
    
    Uses epoch-based splitting (high-repeat stims for test, low-repeat for train) rather than
    temporal splitting to ensure proper train/test separation and consistent statistics.
    """
    rec = load_recording(recording_uri)
    available = tuple(rec.signals.keys())

    stim_name = _pick_signal_key(available, stim_key, DEFAULT_STIM_KEYS)
    resp_name = _pick_signal_key(available, resp_key, DEFAULT_RESP_KEYS)

    # Rasterize and convert to continuous arrays
    stim_signal = rec[stim_name].rasterize().as_continuous()  # (n_channels, n_time)
    resp_signal = rec[resp_name].rasterize().as_continuous()  # (n_channels, n_time)

    # Get epochs to determine train/test split based on stimulus repetitions
    stim_epochs = rec[stim_name].epochs  # DataFrame with 'name', 'start', 'end'
    
    # Count stimulus repetitions and categorize
    stim_counts = stim_epochs['name'].value_counts()
    # Low-repeat stimuli (< median) for training, high-repeat for testing
    median_count = stim_counts.median()
    train_stim_names = set(stim_counts[stim_counts <= median_count].index)
    test_stim_names = set(stim_counts[stim_counts > median_count].index)
    
    # Extract epochs for train and test sets
    fs = rec[stim_name].fs  # Sampling rate
    stim_data_train = []
    resp_data_train = []
    stim_data_test = []
    resp_data_test = []
    
    for _, epoch in stim_epochs.iterrows():
        epoch_name = epoch['name']
        start_idx = int(epoch['start'] * fs)
        end_idx = int(epoch['end'] * fs)
        
        # Extract this epoch from stim and response
        stim_epoch = stim_signal[:, start_idx:end_idx]  # (n_channels, time)
        resp_epoch = resp_signal[:, start_idx:end_idx]  # (n_channels, time)
        
        if epoch_name in train_stim_names:
            stim_data_train.append(stim_epoch)
            resp_data_train.append(resp_epoch)
        elif epoch_name in test_stim_names:
            stim_data_test.append(stim_epoch)
            resp_data_test.append(resp_epoch)
    
    # Stack all epochs to create full train/test arrays
    # Concatenate along time axis: (n_channels, total_time_train) and (n_channels, total_time_test)
    stim_train = np.concatenate(stim_data_train, axis=1) if stim_data_train else np.array([]).reshape(stim_signal.shape[0], 0)
    resp_train = np.concatenate(resp_data_train, axis=1) if resp_data_train else np.array([]).reshape(resp_signal.shape[0], 0)
    stim_test = np.concatenate(stim_data_test, axis=1) if stim_data_test else np.array([]).reshape(stim_signal.shape[0], 0)
    resp_test = np.concatenate(resp_data_test, axis=1) if resp_data_test else np.array([]).reshape(resp_signal.shape[0], 0)
    
    # Validate data
    if stim_train.shape[1] == 0 or resp_train.shape[1] == 0:
        raise ValueError("No training data extracted. Check stimulus names and epochs.")
    if stim_test.shape[1] == 0 or resp_test.shape[1] == 0:
        raise ValueError("No test data extracted. Check stimulus names and epochs.")
    
    resp_chans = list(getattr(rec[resp_name], "chans", []))
    if len(resp_chans) != resp_train.shape[0]:
        resp_chans = [f"cell_{i}" for i in range(resp_train.shape[0])]

    if cell_index is not None:
        if cell_index < 0 or cell_index >= resp_train.shape[0]:
            raise IndexError(
                f"cell_index={cell_index} out of bounds for response channels={resp_train.shape[0]}"
            )
        keep_idx = np.asarray([cell_index], dtype=int)
    else:
        keep_idx = np.arange(resp_train.shape[0], dtype=int)
        if max_cells > 0:
            keep_idx = keep_idx[:max_cells]

    resp_train = resp_train[keep_idx, :]
    resp_test = resp_test[keep_idx, :]
    kept_cellids = [resp_chans[int(i)] for i in keep_idx.tolist()]
    
    # Limit time bins if requested (after splitting to preserve train/test structure)
    if max_timebins > 0:
        # Limit each set independently
        stim_train = stim_train[:, :min(max_timebins, stim_train.shape[1])]
        resp_train = resp_train[:, :min(max_timebins, resp_train.shape[1])]
        stim_test = stim_test[:, :min(max_timebins, stim_test.shape[1])]
        resp_test = resp_test[:, :min(max_timebins, resp_test.shape[1])]
    
    # Preprocess: normalize on FULL dataset (before train/test split) to ensure consistency
    # Combine train+test for computing normalization statistics
    stim_full = np.concatenate([stim_train, stim_test], axis=1)
    resp_full = np.concatenate([resp_train, resp_test], axis=1)
    
    # Stim: log-compress (guard against negative values)
    stim_full = np.log1p(np.clip(stim_full, a_min=0.0, a_max=None))
    
    # Resp: per-cell z-score normalization (mean=0, std=1) on full dataset
    resp_mean = np.mean(resp_full, axis=1, keepdims=True)
    resp_std = np.std(resp_full, axis=1, keepdims=True)
    resp_std = np.where(resp_std < 1e-6, 1.0, resp_std)
    resp_full = (resp_full - resp_mean) / resp_std
    
    # Split back into train/test using original shapes
    n_stim_train_time = stim_train.shape[1]
    n_resp_train_time = resp_train.shape[1]
    
    stim_train = stim_full[:, :n_stim_train_time]
    stim_test = stim_full[:, n_stim_train_time:]
    resp_train = resp_full[:, :n_resp_train_time]
    resp_test = resp_full[:, n_resp_train_time:]
    
    # Transpose to (time, channels) for model fitting
    stim_train = stim_train.T
    stim_test = stim_test.T
    resp_train = resp_train.T
    resp_test = resp_test.T

    return {
        "recording_name": getattr(rec, "name", "unknown"),
        "stim_key": stim_name,
        "resp_key": resp_name,
        "stim_fs": float(fs),
        "x_train": stim_train,
        "y_train": resp_train,
        "x_test": stim_test,
        "y_test": resp_test,
        "n_timebins": int(stim_train.shape[0] + stim_test.shape[0]),
        "split_index": int(stim_train.shape[0]),
        "n_inputs": int(stim_train.shape[1]),
        "n_response_channels": int(resp_train.shape[1]),
        "cellids": kept_cellids,
        "train_stim_names": sorted(list(train_stim_names)),
        "test_stim_names": sorted(list(test_stim_names)),
    }


def _build_reference_model(n_inputs: int, n_outputs: int, rank: int, fir_taps: int) -> Model:
    model = Model(name="backend_validation_model")
    model.add_layers(
        # Canonical reduced-rank popLN STRF factorization.
        WeightChannels(shape=(n_inputs, 1, rank)),
        FiniteImpulseResponse(shape=(fir_taps, 1, rank)),
        WeightChannels(shape=(rank, n_outputs)),
        RectifiedLinear(shape=(n_outputs,), no_shift=False, no_offset=False),
    )
    # Break symmetry across rank/output channels so STRF visualizations are
    # informative and rank-reduced fits do not stay degenerate.
    return model.sample_from_priors()


def _extract_popln_strfs(model: Model) -> np.ndarray:
    """Extract population STRFs (freq x time x cells) from the canonical popLN stack."""
    if len(model.layers) < 3:
        raise ValueError("Model does not have enough layers to extract popLN STRFs.")

    wc1 = np.asarray(getattr(model.layers[0], "coefficients"))
    fir = np.asarray(getattr(model.layers[1], "coefficients"))
    wc2 = np.asarray(getattr(model.layers[2], "coefficients"))

    if wc1.ndim == 2:
        wc1 = wc1[:, np.newaxis, :]
    if fir.ndim == 2:
        fir = fir[:, np.newaxis, :]
    if wc1.ndim != 3:
        raise ValueError(f"Expected first WeightChannels coefficients with 3 dims, got {wc1.shape}")
    if fir.ndim != 3:
        raise ValueError(f"Expected FIR coefficients with 3 dims, got {fir.shape}")
    if wc2.ndim > 2:
        wc2 = np.squeeze(wc2)
    if wc2.ndim == 1:
        wc2 = wc2[:, np.newaxis]
    if wc2.ndim != 2:
        raise ValueError(f"Expected second WeightChannels coefficients with 2 dims, got {wc2.shape}")

    rank = fir.shape[2]
    if (wc1.shape[2] != rank) or (wc2.shape[0] != rank):
        raise ValueError(
            f"Rank mismatch across popLN factors: wc1={wc1.shape}, fir={fir.shape}, wc2={wc2.shape}"
        )

    strf_rank = np.stack([wc1[:, :, i] @ fir[:, :, i].T for i in range(rank)], axis=2)
    strf = np.tensordot(strf_rank, wc2, axes=(2, 0))
    return np.asarray(strf)


def _save_strf_plot_artifact(
    *,
    models_by_backend: Dict[str, Model],
    per_cell_corrs_by_backend: Dict[str, np.ndarray],
    cellids: Sequence[str],
    mode: str,
    output_json: Optional[str],
    top_k: int,
    stim_fs: Optional[float] = None,
    f_min: Optional[float] = None,
    f_max: Optional[float] = None,
) -> Dict[str, object]:
    """Save a grid of top STRFs across available backends for visual parity checks."""
    if top_k <= 0:
        return {"status": "skipped", "reason": f"Invalid top_k={top_k}"}
    if len(models_by_backend) == 0:
        return {"status": "skipped", "reason": "No successful fitted models available for STRF plotting."}

    # Keep plotting import local so CLI still works on headless/test systems.
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    backend_names = sorted(models_by_backend.keys())
    include_diff_panel = ('tf' in backend_names) and ('torch' in backend_names)
    strfs_by_backend: Dict[str, np.ndarray] = {}
    for backend in backend_names:
        strfs_by_backend[backend] = _extract_popln_strfs(models_by_backend[backend])

    if len(cellids) == 0:
        max_cells = min([arr.shape[-1] for arr in strfs_by_backend.values()])
        cellids = [f"cell_{i}" for i in range(max_cells)]

    inferred_n_cells = min(
        [len(cellids)]
        + [arr.shape[-1] for arr in strfs_by_backend.values()]
        + [len(np.asarray(v).reshape(-1)) for v in per_cell_corrs_by_backend.values()]
    )
    if inferred_n_cells <= 0:
        return {"status": "skipped", "reason": "No cells available for STRF plotting."}

    corr_matrix = np.full((len(backend_names), inferred_n_cells), np.nan, dtype=np.float64)
    for b_idx, backend in enumerate(backend_names):
        cc = np.asarray(per_cell_corrs_by_backend.get(backend, np.array([])), dtype=np.float64).reshape(-1)
        corr_matrix[b_idx, : min(inferred_n_cells, len(cc))] = cc[:inferred_n_cells]

    finite_counts = np.sum(np.isfinite(corr_matrix), axis=0)
    finite_sums = np.nansum(corr_matrix, axis=0)
    mean_corr = np.full(inferred_n_cells, np.nan, dtype=np.float64)
    valid_mean = finite_counts > 0
    mean_corr[valid_mean] = finite_sums[valid_mean] / finite_counts[valid_mean]
    valid = np.where(np.isfinite(mean_corr))[0]
    if len(valid) == 0:
        return {"status": "skipped", "reason": "No finite per-cell test correlations available for STRF plotting."}

    rank_order = valid[np.argsort(mean_corr[valid])[::-1]]
    selected = rank_order[: min(int(top_k), len(rank_order))]
    if len(selected) == 0:
        return {"status": "skipped", "reason": "No cells selected for STRF plotting."}

    shown_arrays: List[np.ndarray] = []
    for backend in backend_names:
        arr = strfs_by_backend[backend]
        for idx in selected:
            shown_arrays.append(np.asarray(arr[:, :, int(idx)], dtype=np.float64))
    vmax = float(np.nanmax([np.nanmax(np.abs(a)) for a in shown_arrays])) if shown_arrays else 1.0
    if (not np.isfinite(vmax)) or (vmax <= 0):
        vmax = 1.0

    diff_arrays_by_cell: Dict[int, np.ndarray] = {}
    vmax_diff = 1.0
    if include_diff_panel:
        diff_vals = []
        tf_strf = strfs_by_backend['tf']
        torch_strf = strfs_by_backend['torch']
        for idx in selected:
            d = np.asarray(torch_strf[:, :, int(idx)] - tf_strf[:, :, int(idx)], dtype=np.float64)
            diff_arrays_by_cell[int(idx)] = d
            diff_vals.append(np.nanmax(np.abs(d)))
        if len(diff_vals) > 0:
            vmax_diff = float(np.nanmax(diff_vals))
            if (not np.isfinite(vmax_diff)) or (vmax_diff <= 0):
                vmax_diff = 1.0

    n_rows = len(selected)
    panel_keys = list(backend_names)
    if include_diff_panel:
        panel_keys.append('diff_torch_minus_tf')
    n_cols = len(panel_keys)
    fig_w = max(3.2 * n_cols, 6.0)
    fig_h = max(2.0 * n_rows, 3.0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    fs = float(stim_fs) if (stim_fs is not None and stim_fs > 0) else 100.0

    def _extent_for_strf(strf):
        t_bins = strf.shape[1]
        tt = np.arange(t_bins) / fs
        if t_bins > 1:
            dt = (tt[1] - tt[0]) / 2.0
        else:
            dt = 0.5 / fs
        if (f_min is not None) and (f_max is not None) and (f_min > 0) and (f_max > f_min):
            logf = np.linspace(np.log2(f_min), np.log2(f_max), strf.shape[0] + 1)
            y0, y1 = float(logf[0]), float(logf[-1])
        else:
            y0, y1 = -0.5, strf.shape[0] - 0.5
        return [float(tt[0] - dt), float(tt[-1] + dt), y0, y1]

    def _apply_axis_style(ax, strf, row_index, col_index):
        # LN_plot_strf style: time-lag x-axis and concise y labeling.
        if row_index == n_rows - 1:
            ax.set_xlabel("Time lag (s)", fontsize=7)
        else:
            ax.set_xticklabels([])
        if col_index == 0:
            if (f_min is not None) and (f_max is not None) and (f_min > 0) and (f_max > f_min):
                logf = np.linspace(np.log2(f_min), np.log2(f_max), strf.shape[0] + 1)
                ticks = np.array([logf[0], np.mean(logf[[0, -1]]), logf[-1]])
                labels = np.round((2 ** ticks) / 1000.0, 1)
                ax.set_yticks(ticks, labels)
                ax.set_ylabel("Freq (kHz)", fontsize=7)
            else:
                n_f = strf.shape[0]
                yticks = [0, max(0, n_f // 2), max(0, n_f - 1)]
                ax.set_yticks(yticks, [str(y) for y in yticks])
                ax.set_ylabel("Freq bin", fontsize=7)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="both", labelsize=6, length=2)

    coeff_im = None
    diff_im = None
    for r, cell_idx in enumerate(selected.tolist()):
        cellid = str(cellids[cell_idx]) if cell_idx < len(cellids) else f"cell_{cell_idx}"
        for c, panel_key in enumerate(panel_keys):
            ax = axes[r, c]
            if panel_key == 'diff_torch_minus_tf':
                strf = diff_arrays_by_cell[int(cell_idx)]
                panel_title_prefix = 'diff'
                local_vmax = vmax_diff
            else:
                strf = np.asarray(strfs_by_backend[panel_key][:, :, cell_idx], dtype=np.float64)
                panel_title_prefix = panel_key
                local_vmax = vmax
            extent = _extent_for_strf(strf)
            im = ax.imshow(
                strf,
                aspect="auto",
                cmap="bwr",
                origin="lower",
                interpolation="none",
                extent=extent,
                vmin=-local_vmax,
                vmax=local_vmax,
            )
            if panel_key == 'diff_torch_minus_tf':
                tf_r = corr_matrix[backend_names.index('tf'), cell_idx]
                th_r = corr_matrix[backend_names.index('torch'), cell_idx]
                max_abs = float(np.nanmax(np.abs(strf)))
                l2 = float(np.linalg.norm(strf))
                title = f"{panel_title_prefix} | {cellid}\nmax|d|={max_abs:.2e}, L2={l2:.2e}"
                diff_im = im
            else:
                r_test = corr_matrix[backend_names.index(panel_key), cell_idx]
                if np.isfinite(r_test):
                    title = f"{panel_title_prefix} | {cellid}\nr_test={r_test:.3f}"
                else:
                    title = f"{panel_title_prefix} | {cellid}\nr_test=nan"
                coeff_im = im
            ax.set_title(title, fontsize=8)
            _apply_axis_style(ax, strf, r, c)

    fig.suptitle(
        (
            f"Top {len(selected)} popLN STRFs by mean test correlation ({mode})"
            + (" + torch-tf diff" if include_diff_panel else "")
        ),
        fontsize=11,
    )
    right_margin = 0.94 if include_diff_panel else 0.98
    fig.tight_layout(rect=(0, 0, right_margin, 0.97))
    if coeff_im is not None:
        cbar = fig.colorbar(coeff_im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01)
        cbar.set_label("Coefficient", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
    if include_diff_panel and (diff_im is not None):
        # Add a dedicated colorbar for the diff panel scale.
        cax = fig.add_axes([0.945, 0.12, 0.015, 0.76])
        cbar_diff = fig.colorbar(diff_im, cax=cax)
        cbar_diff.set_label("torch - tf", fontsize=8)
        cbar_diff.ax.tick_params(labelsize=7)

    if output_json:
        out_base = Path(output_json)
        out_dir = out_base.parent
        stem = out_base.stem
    else:
        out_dir = Path.cwd()
        stem = "backend_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}_{mode}_strf_top{len(selected)}.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    selected_cells = []
    for cell_idx in selected.tolist():
        selected_cells.append(
            {
                "cell_index": int(cell_idx),
                "cellid": str(cellids[cell_idx]) if cell_idx < len(cellids) else f"cell_{cell_idx}",
                "mean_r_test": _to_scalar(mean_corr[cell_idx]),
                "backend_r_test": {
                    backend: _to_scalar(corr_matrix[b_idx, cell_idx])
                    for b_idx, backend in enumerate(backend_names)
                },
            }
        )

    return {
        "status": "saved",
        "path": str(png_path),
        "top_k_requested": int(top_k),
        "top_k_saved": int(len(selected)),
        "backends": backend_names,
        "panels": panel_keys,
        "difference_panel": bool(include_diff_panel),
        "difference_vmax": float(vmax_diff) if include_diff_panel else None,
        "selected_cells": selected_cells,
    }


def _fit_one_backend(
    backend: str,
    base_model: Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    fitter_options: Optional[Dict[str, object]],
    allow_missing_backends: bool,
    two_stage_fit: bool = False,
    seed: Optional[int] = None,
) -> Tuple[BackendFitResult, Optional[Model], Optional[np.ndarray], Optional[Dict[str, object]]]:
    normalized = _normalize_backend_name(backend)
    available, reason = _backend_available(normalized)
    if not available:
        status = "skipped" if allow_missing_backends else "failed"
        return BackendFitResult(
            backend=normalized,
            status=status,
            reason=f"Backend unavailable: {reason}",
            fit_seconds=None,
            train_error=None,
            test_correlation=None,
            n_test_cells=None,
        ), None, None, None

    opts = dict(fitter_options or {})

    try:
        _set_random_seeds(seed, backend=normalized)
        model = base_model.copy(name=f"{base_model.name}_{normalized}")
        start = time.perf_counter()
        stage_records: List[Dict[str, object]] = []
        if two_stage_fit:
            nl_layer = model.layers[-1]
            if not hasattr(nl_layer, "skip_nonlinearity") or not hasattr(nl_layer, "unskip_nonlinearity"):
                raise RuntimeError(
                    "Two-stage fit requested, but final layer does not support "
                    "skip_nonlinearity()/unskip_nonlinearity()."
                )
            stage1_opts = _derive_stage1_fitter_options(opts)
            nl_layer.skip_nonlinearity()
            t_stage1 = time.perf_counter()
            fitted = model.fit(
                x_train,
                y_train,
                backend=normalized,
                fitter_options=stage1_opts,
                batch_size=1,
            )
            stage1_seconds = float(time.perf_counter() - t_stage1)
            stage1_pred = _prediction_to_array(fitted.predict(x_test))
            stage1_cc, stage1_corr = _score_population_correlation(stage1_pred, np.asarray(y_test))
            stage_records.append(
                {
                    "stage": "1_skip_output_nonlinearity",
                    "fit_seconds": stage1_seconds,
                    "initial_error": _to_scalar(getattr(fitted.results, "initial_error", None)),
                    "final_error": _to_scalar(getattr(fitted.results, "final_error", None)),
                    "test_correlation": stage1_corr,
                    "n_test_cells": int(np.sum(np.isfinite(stage1_cc))),
                    "fitter_options": dict(stage1_opts),
                }
            )
            # Model.fit returns a new model copy, so reacquire the layer.
            nl_layer = fitted.layers[-1]
            nl_layer.unskip_nonlinearity()
            t_stage2 = time.perf_counter()
            fitted = fitted.fit(
                x_train,
                y_train,
                backend=normalized,
                fitter_options=opts,
                batch_size=1,
            )
            stage2_seconds = float(time.perf_counter() - t_stage2)
            stage_records.append(
                {
                    "stage": "2_enable_output_nonlinearity",
                    "fit_seconds": stage2_seconds,
                    "initial_error": _to_scalar(getattr(fitted.results, "initial_error", None)),
                    "final_error": _to_scalar(getattr(fitted.results, "final_error", None)),
                    "fitter_options": dict(opts),
                }
            )
        else:
            fitted = model.fit(
                x_train,
                y_train,
                backend=normalized,
                fitter_options=opts,
                batch_size=1,
            )
            stage_records.append(
                {
                    "stage": "fit",
                    "fit_seconds": float(time.perf_counter() - start),
                    "initial_error": _to_scalar(getattr(fitted.results, "initial_error", None)),
                    "final_error": _to_scalar(getattr(fitted.results, "final_error", None)),
                    "fitter_options": dict(opts),
                }
            )
        fit_seconds = time.perf_counter() - start

        train_error = _to_scalar(getattr(fitted.results, "final_error", None))
        prediction = _prediction_to_array(fitted.predict(x_test))
        cc, test_corr = _score_population_correlation(prediction, np.asarray(y_test))
        n_test_cells = int(np.sum(np.isfinite(cc)))
        if len(stage_records) > 0:
            stage_records[-1]["test_correlation"] = test_corr
            stage_records[-1]["n_test_cells"] = n_test_cells
            stage_records[-1]["fit_seconds"] = _to_scalar(stage_records[-1].get("fit_seconds"))

        fit_details = {
            "fit_strategy": "two_stage" if two_stage_fit else "one_stage",
            "stages": stage_records,
        }

        return BackendFitResult(
            backend=normalized,
            status="passed",
            reason="ok",
            fit_seconds=fit_seconds,
            train_error=train_error,
            test_correlation=test_corr,
            n_test_cells=n_test_cells,
        ), fitted, cc, fit_details
    except Exception as exc:  # noqa: BLE001
        return BackendFitResult(
            backend=normalized,
            status="failed",
            reason=str(exc),
            fit_seconds=None,
            train_error=None,
            test_correlation=None,
            n_test_cells=None,
        ), None, None, None


def _default_fitter_options(backend: str) -> Dict[str, object]:
    backend = _normalize_backend_name(backend)
    if backend == "tf":
        return {
            "epochs": 3000,
            "learning_rate": 1e-3,
            "early_stopping_delay": 20,
            "early_stopping_patience": 20,
            "early_stopping_tolerance": 1e-4,
            "validation_split": 0.0,
        }
    if backend == "torch":
        return {
            "epochs": 3000,
            "learning_rate": 1e-3,
        }
    return {}


def _merge_options(defaults: Dict[str, object], overrides: Optional[Dict[str, object]]) -> Dict[str, object]:
    merged = dict(defaults)
    if overrides:
        merged.update(overrides)
    return merged


def _derive_stage1_fitter_options(final_opts: Dict[str, object]) -> Dict[str, object]:
    """Approximate LN_pop.fit_LBHB stage-1 hyperparameters."""
    stage1 = dict(final_opts or {})
    if "epochs" in stage1:
        try:
            stage1["epochs"] = max(1, int(np.ceil(float(stage1["epochs"]) / 2.0)))
        except Exception:  # noqa: BLE001
            pass
    if "learning_rate" in stage1:
        try:
            stage1["learning_rate"] = float(stage1["learning_rate"]) * 10.0
        except Exception:  # noqa: BLE001
            pass
    if "early_stopping_tolerance" in stage1:
        try:
            stage1["early_stopping_tolerance"] = float(stage1["early_stopping_tolerance"]) * 10.0
        except Exception:  # noqa: BLE001
            pass
    if "validation_split" in stage1:
        stage1["validation_split"] = 0.0
    return stage1


def _parse_json_dict(raw: Optional[str], arg_name: str) -> Optional[Dict[str, object]]:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{arg_name} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object.")
    return parsed


def _evaluate_smoke(result: BackendFitResult, min_corr: float) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    if result.status == "failed":
        reasons.append(f"{result.backend} failed: {result.reason}")
        return "failed", reasons
    if result.status == "skipped":
        reasons.append(f"{result.backend} skipped: {result.reason}")
        return "skipped", reasons
    corr = result.test_correlation
    if corr is None:
        reasons.append(f"{result.backend} missing test correlation.")
        return "failed", reasons
    if corr < min_corr:
        reasons.append(f"{result.backend} correlation {corr:.4f} < min {min_corr:.4f}.")
        return "failed", reasons
    reasons.append(f"{result.backend} passed smoke gate.")
    return "passed", reasons


def _evaluate_parity(results: Sequence[BackendFitResult], min_corr: float, max_corr_delta: float) -> Tuple[str, List[str], Optional[float]]:
    reasons: List[str] = []
    corr_values: Dict[str, float] = {}

    any_failed = False
    any_passed = False

    for item in results:
        if item.status == "failed":
            any_failed = True
            reasons.append(f"{item.backend} failed: {item.reason}")
            continue
        if item.status == "skipped":
            reasons.append(f"{item.backend} skipped: {item.reason}")
            continue
        any_passed = True
        if item.test_correlation is None:
            any_failed = True
            reasons.append(f"{item.backend} missing test correlation.")
            continue
        corr_values[item.backend] = item.test_correlation
        if item.test_correlation < min_corr:
            any_failed = True
            reasons.append(f"{item.backend} correlation {item.test_correlation:.4f} < min {min_corr:.4f}.")

    if any_failed:
        return "failed", reasons, None
    if not any_passed:
        return "skipped", reasons, None

    if len(corr_values) < 2:
        reasons.append("Less than two backend correlation values available.")
        return "skipped", reasons, None

    ordered = sorted(corr_values.items())
    first = ordered[0][1]
    second = ordered[1][1]
    delta = abs(first - second)
    if delta > max_corr_delta:
        reasons.append(f"Correlation delta {delta:.4f} > max {max_corr_delta:.4f}.")
        return "failed", reasons, delta

    reasons.append(f"Parity gate passed with correlation delta {delta:.4f}.")
    return "passed", reasons, delta


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate backend fitting on ferret data from nems_db.")
    parser.add_argument("--mode", choices=("smoke", "parity"), default="parity")
    parser.add_argument("--recording-uri", default=os.getenv("NEMS_DB_RECORDING_URI"))
    parser.add_argument("--stim-key", default=None)
    parser.add_argument("--resp-key", default=None)
    parser.add_argument(
        "--cell-index",
        type=int,
        default=None,
        help="Optional debug override. If omitted, fit a population LN on all response channels.",
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=0,
        help="Optional cap on number of response channels when fitting population LN (0 = all).",
    )
    parser.add_argument("--max-timebins", type=int, default=4000)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--fir-taps", type=int, default=20)
    parser.add_argument("--backend", default="tf")
    parser.add_argument("--backends", default="tf,torch")
    parser.add_argument("--tf-fitter-options-json", default=None)
    parser.add_argument("--torch-fitter-options-json", default=None)
    parser.add_argument("--min-correlation", type=float, default=0.05)
    parser.add_argument("--max-correlation-delta", type=float, default=0.10)
    parser.add_argument("--allow-missing-backends", action="store_true")
    parser.add_argument(
        "--two-stage-fit",
        action="store_true",
        help="Use LN-style two-stage fit: stage 1 skip output nonlinearity, stage 2 enable it.",
    )
    parser.add_argument(
        "--no-strf-plots",
        action="store_true",
        help="Disable saving STRF visualization artifact for fitted population models.",
    )
    parser.add_argument(
        "--strf-top-k",
        type=int,
        default=10,
        help="Number of top test-correlated cells to include in the STRF plot.",
    )
    parser.add_argument("--output-json", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.recording_uri:
        parser.error("Missing --recording-uri and NEMS_DB_RECORDING_URI is not set.")

    try:
        tf_overrides = _parse_json_dict(args.tf_fitter_options_json, "--tf-fitter-options-json")
        torch_overrides = _parse_json_dict(args.torch_fitter_options_json, "--torch-fitter-options-json")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        data = _load_ferret_arrays(
            recording_uri=args.recording_uri,
            stim_key=args.stim_key,
            resp_key=args.resp_key,
            cell_index=args.cell_index,
            max_cells=args.max_cells,
            max_timebins=args.max_timebins,
            train_fraction=args.train_fraction,
        )
    except Exception as exc:  # noqa: BLE001
        report = {
            "overall_status": "failed",
            "reason": f"Data load failed: {exc}",
            "recording_uri": args.recording_uri,
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1

    _set_random_seeds(args.seed)

    base_model = _build_reference_model(
        n_inputs=data["n_inputs"],
        n_outputs=data["n_response_channels"],
        rank=args.rank,
        fir_taps=args.fir_taps,
    )

    results: List[BackendFitResult] = []
    fitted_models: Dict[str, Model] = {}
    per_cell_corrs: Dict[str, np.ndarray] = {}
    backend_fit_details: Dict[str, Dict[str, object]] = {}
    corr_delta: Optional[float] = None
    gate_reasons: List[str] = []

    if args.mode == "smoke":
        backend = _normalize_backend_name(args.backend)
        defaults = _default_fitter_options(backend)
        overrides = tf_overrides if backend == "tf" else torch_overrides if backend == "torch" else None
        options = _merge_options(defaults, overrides)
        one, fitted_model, cc, fit_detail = _fit_one_backend(
            backend=backend,
            base_model=base_model,
            x_train=data["x_train"],
            y_train=data["y_train"],
            x_test=data["x_test"],
            y_test=data["y_test"],
            fitter_options=options,
            allow_missing_backends=args.allow_missing_backends,
            two_stage_fit=args.two_stage_fit,
            seed=args.seed,
        )
        results.append(one)
        if (fitted_model is not None) and (cc is not None):
            fitted_models[backend] = fitted_model
            per_cell_corrs[backend] = np.asarray(cc, dtype=np.float64)
        if fit_detail is not None:
            backend_fit_details[backend] = fit_detail
        overall_status, gate_reasons = _evaluate_smoke(one, args.min_correlation)
    else:
        backend_names = [_normalize_backend_name(x) for x in _parse_backend_list(args.backends)]
        for backend in backend_names:
            defaults = _default_fitter_options(backend)
            if backend == "tf":
                overrides = tf_overrides
            elif backend == "torch":
                overrides = torch_overrides
            else:
                overrides = None
            options = _merge_options(defaults, overrides)
            result, fitted_model, cc, fit_detail = _fit_one_backend(
                backend=backend,
                base_model=base_model,
                x_train=data["x_train"],
                y_train=data["y_train"],
                x_test=data["x_test"],
                y_test=data["y_test"],
                fitter_options=options,
                allow_missing_backends=args.allow_missing_backends,
                two_stage_fit=args.two_stage_fit,
                seed=args.seed,
            )
            results.append(result)
            if (fitted_model is not None) and (cc is not None):
                fitted_models[backend] = fitted_model
                per_cell_corrs[backend] = np.asarray(cc, dtype=np.float64)
            if fit_detail is not None:
                backend_fit_details[backend] = fit_detail

        overall_status, gate_reasons, corr_delta = _evaluate_parity(
            results, args.min_correlation, args.max_correlation_delta
        )

    strf_artifact: Optional[Dict[str, object]] = None
    if not args.no_strf_plots:
        try:
            strf_artifact = _save_strf_plot_artifact(
                models_by_backend=fitted_models,
                per_cell_corrs_by_backend=per_cell_corrs,
                cellids=data.get("cellids", []),
                mode=args.mode,
                output_json=args.output_json,
                top_k=args.strf_top_k,
                stim_fs=data.get("stim_fs"),
            )
        except Exception as exc:  # noqa: BLE001
            strf_artifact = {
                "status": "failed",
                "reason": str(exc),
            }

    report = {
        "overall_status": overall_status,
        "mode": args.mode,
        "recording_uri": args.recording_uri,
        "recording_name": data["recording_name"],
        "stim_key": data["stim_key"],
        "resp_key": data["resp_key"],
        "cell_index": args.cell_index,
        "max_cells": args.max_cells,
        "cellids": data.get("cellids"),
        "n_timebins": data["n_timebins"],
        "split_index": data["split_index"],
        "n_response_channels": data["n_response_channels"],
        "seed": args.seed,
        "rank": args.rank,
        "fir_taps": args.fir_taps,
        "two_stage_fit": bool(args.two_stage_fit),
        "min_correlation": args.min_correlation,
        "max_correlation_delta": args.max_correlation_delta,
        "correlation_delta": corr_delta,
        "gate_reasons": gate_reasons,
        "results": [asdict(r) for r in results],
    }
    if strf_artifact is not None:
        report.setdefault("artifacts", {})
        report["artifacts"]["strf_plot"] = strf_artifact
    if backend_fit_details:
        report["backend_fit_details"] = backend_fit_details

    output = json.dumps(report, indent=2, sort_keys=True)
    print(output)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            handle.write(output + "\n")

    if overall_status == "failed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
