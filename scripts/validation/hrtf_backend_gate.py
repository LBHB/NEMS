#!/usr/bin/env python3
"""HRTF pipeline backend gate using a multisite-like multi-input model stack."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from nems import Model
from nems.layers import (
    ApplyHRTFGainLayer,
    DoubleExponential,
    FiniteImpulseResponse,
    LogCompress,
    WeightChannels,
    WeightChannelsGaussian,
)
from nems.layers.state import DistanceAttenuationLayer, HRTFGainLayerMLPReg
from nems.metrics import correlation


@dataclass
class BackendFitResult:
    backend: str
    status: str
    reason: str
    fit_seconds: Optional[float]
    train_error: Optional[float]
    test_correlation: Optional[float]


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
    from nems.backends import get_backend

    try:
        backend_class = get_backend(name)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    if hasattr(backend_class, 'is_available'):
        available, reason = backend_class.is_available()
        if not available:
            return False, reason or f'{name} backend is unavailable.'
    return True, ''


def _build_multisite_like_model(
    *,
    channels: int,
    total_neurons: int,
    rank: int,
    fir_taps: int,
    hidden_units: Tuple[int, ...],
    dist_atten: float,
) -> Model:
    stim_count = channels * 2
    model = Model(name='hrtf_backend_gate_model')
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
        LogCompress(shape=(stim_count,), input='binaural_out', output='log_out'),
        WeightChannelsGaussian(
            shape=(stim_count, 1, rank),
            input='log_out',
            output='rank_projection',
        ),
        FiniteImpulseResponse(
            shape=(fir_taps, 1, rank),
            input='rank_projection',
            output='temporal_filtered',
            include_anticausal=False,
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


def _generate_synthetic_hrtf_data(
    *,
    n_timebins: int,
    channels: int,
    total_neurons: int,
    rank: int,
    fir_taps: int,
    hidden_units: Tuple[int, ...],
    dist_atten: float,
    noise_std: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)

    az1 = rng.uniform(-np.pi, np.pi, size=n_timebins).astype(np.float32)
    az2 = rng.uniform(-np.pi, np.pi, size=n_timebins).astype(np.float32)
    dist1 = rng.uniform(0.5, 2.0, size=n_timebins).astype(np.float32)
    dist2 = rng.uniform(0.5, 2.0, size=n_timebins).astype(np.float32)
    hdlc = np.stack(
        [dist1, np.sin(az1), np.cos(az1), dist2, np.sin(az2), np.cos(az2)],
        axis=1,
    ).astype(np.float32)

    stim = rng.gamma(shape=2.0, scale=1.0, size=(n_timebins, channels * 2)).astype(np.float32)

    teacher = _build_multisite_like_model(
        channels=channels,
        total_neurons=total_neurons,
        rank=rank,
        fir_taps=fir_taps,
        hidden_units=hidden_units,
        dist_atten=dist_atten,
    ).sample_from_priors()
    target = _prediction_to_array(teacher.predict({'hdlc': hdlc, 'stim': stim})).astype(np.float32)
    target += rng.randn(*target.shape).astype(np.float32) * float(noise_std)

    return {'hdlc': hdlc, 'stim': stim, 'target': target}


def _default_fitter_options(backend: str) -> Dict[str, object]:
    if backend == 'tf':
        return {
            'epochs': 120,
            'learning_rate': 1e-3,
            'early_stopping_delay': 20,
            'early_stopping_patience': 20,
            'early_stopping_tolerance': 1e-4,
            'validation_split': 0.0,
        }
    if backend == 'torch':
        return {
            'epochs': 80,
            'learning_rate': 1e-3,
            'early_stopping_delay': 20,
            'early_stopping_patience': 20,
            'early_stopping_tolerance': 1e-4,
        }
    return {}


def _fit_one_backend(
    *,
    backend: str,
    train_input: Dict[str, np.ndarray],
    train_target: np.ndarray,
    test_input: Dict[str, np.ndarray],
    test_target: np.ndarray,
    channels: int,
    total_neurons: int,
    rank: int,
    fir_taps: int,
    hidden_units: Tuple[int, ...],
    dist_atten: float,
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
        )

    model = _build_multisite_like_model(
        channels=channels,
        total_neurons=total_neurons,
        rank=rank,
        fir_taps=fir_taps,
        hidden_units=hidden_units,
        dist_atten=dist_atten,
    ).sample_from_priors()

    try:
        start = time.perf_counter()
        fitted = model.fit(
            input=train_input,
            target=train_target,
            backend=backend,
            fitter_options=_default_fitter_options(backend),
        )
        fit_seconds = time.perf_counter() - start
        pred = _prediction_to_array(fitted.predict(test_input))
        pred_2d = np.asarray(pred).reshape(-1, np.asarray(pred).shape[-1])
        target_2d = np.asarray(test_target).reshape(-1, np.asarray(test_target).shape[-1])
        test_corr = _to_scalar(correlation(pred_2d, target_2d))
        train_error = _to_scalar(getattr(fitted.results, 'final_error', None))
        return BackendFitResult(
            backend=backend,
            status='passed',
            reason='ok',
            fit_seconds=fit_seconds,
            train_error=train_error,
            test_correlation=test_corr,
        )
    except Exception as exc:  # noqa: BLE001
        return BackendFitResult(
            backend=backend,
            status='failed',
            reason=str(exc),
            fit_seconds=None,
            train_error=None,
            test_correlation=None,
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

    reasons.append(f'HRTF parity gate passed with correlation delta {delta:.4f}.')
    return 'passed', reasons, delta


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run TF vs torch parity on multisite-like HRTF stack.')
    parser.add_argument('--backends', default='tf,torch')
    parser.add_argument('--n-timebins', type=int, default=1200)
    parser.add_argument('--train-fraction', type=float, default=0.8)
    parser.add_argument('--channels', type=int, default=18)
    parser.add_argument('--total-neurons', type=int, default=6)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--fir-taps', type=int, default=15)
    parser.add_argument('--hidden-units', default='32,16,8')
    parser.add_argument('--dist-atten', type=float, default=6.0)
    parser.add_argument('--noise-std', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--min-correlation', type=float, default=-0.25)
    parser.add_argument('--max-correlation-delta', type=float, default=0.35)
    parser.add_argument('--allow-missing-backends', action='store_true')
    parser.add_argument('--output-json', default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    hidden_units = tuple(int(x.strip()) for x in args.hidden_units.split(',') if x.strip())
    if len(hidden_units) == 0:
        parser.error('--hidden-units must contain at least one integer.')

    data = _generate_synthetic_hrtf_data(
        n_timebins=args.n_timebins,
        channels=args.channels,
        total_neurons=args.total_neurons,
        rank=args.rank,
        fir_taps=args.fir_taps,
        hidden_units=hidden_units,
        dist_atten=args.dist_atten,
        noise_std=args.noise_std,
        seed=args.seed,
    )

    split_index = int(args.n_timebins * args.train_fraction)
    split_index = max(1, min(split_index, args.n_timebins - 1))

    # Use explicit sample axis so both TF and torch backends see consistent
    # (samples, time, channels) inputs for this multi-input gate.
    hdlc = data['hdlc'][np.newaxis, ...]
    stim = data['stim'][np.newaxis, ...]
    target = data['target'][np.newaxis, ...]

    train_input = {
        'hdlc': hdlc[:, :split_index, :],
        'stim': stim[:, :split_index, :],
    }
    test_input = {
        'hdlc': hdlc[:, split_index:, :],
        'stim': stim[:, split_index:, :],
    }
    train_target = target[:, :split_index, :]
    test_target = target[:, split_index:, :]

    backend_names = [
        _normalize_backend_name(b)
        for b in args.backends.split(',')
        if b.strip()
    ]
    results = [
        _fit_one_backend(
            backend=backend,
            train_input=train_input,
            train_target=train_target,
            test_input=test_input,
            test_target=test_target,
            channels=args.channels,
            total_neurons=args.total_neurons,
            rank=args.rank,
            fir_taps=args.fir_taps,
            hidden_units=hidden_units,
            dist_atten=args.dist_atten,
            allow_missing_backends=args.allow_missing_backends,
        )
        for backend in backend_names
    ]

    overall_status, gate_reasons, corr_delta = _evaluate_parity(
        results,
        min_correlation=args.min_correlation,
        max_correlation_delta=args.max_correlation_delta,
    )

    report = {
        'overall_status': overall_status,
        'gate': 'hrtf_multisite_like_parity',
        'n_timebins': args.n_timebins,
        'split_index': split_index,
        'channels': args.channels,
        'total_neurons': args.total_neurons,
        'rank': args.rank,
        'fir_taps': args.fir_taps,
        'hidden_units': list(hidden_units),
        'min_correlation': args.min_correlation,
        'max_correlation_delta': args.max_correlation_delta,
        'correlation_delta': corr_delta,
        'gate_reasons': gate_reasons,
        'results': [asdict(r) for r in results],
    }

    output = json.dumps(report, indent=2, sort_keys=True)
    print(output)
    if args.output_json:
        with open(args.output_json, 'w', encoding='utf-8') as handle:
            handle.write(output + '\n')

    return 0 if overall_status != 'failed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
