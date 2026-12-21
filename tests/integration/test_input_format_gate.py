import importlib

import numpy as np
import pytest

from nems import Model
from nems.models.dataset import DataSet


def _make_simple_generator(x, y, batch_size):
    from nems.backends.tf.tools import simple_generator

    return simple_generator({'input': x}, y, batch_size=batch_size, shuffle=False)


def _fit_small_tf_model(model, input_data, target=None, **kwargs):
    fitter_options = {
        'epochs': 1,
        'learning_rate': 1e-3,
        'early_stopping_tolerance': 0,
        'validation_split': 0,
    }
    return model.fit(
        input_data,
        target=target,
        backend='tf',
        verbose=0,
        fitter_options=fitter_options,
        **kwargs,
    )


def _fit_small_torch_model(model, input_data, target=None, **kwargs):
    fitter_options = {
        'epochs': 2,
        'learning_rate': 5e-3,
        'early_stopping_delay': 0,
        'early_stopping_patience': 5,
        'early_stopping_tolerance': 0,
    }
    return model.fit(
        input_data,
        target=target,
        backend='torch',
        verbose=0,
        fitter_options=fitter_options,
        **kwargs,
    )


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason='TensorFlow not installed')
def test_tf_input_formats_gate(spectrogram_with_samples, response_with_samples):
    x = spectrogram_with_samples.astype(np.float32)
    y = response_with_samples.astype(np.float32)

    formats = {
        'array': {
            'fit_input': x,
            'fit_target': y,
            'fit_kwargs': {'batch_size': None},
            'eval_input': x,
            'predict_input': x,
            'eval_kwargs': {'batch_size': None},
            'predict_kwargs': {'batch_size': None},
        },
        'dict': {
            'fit_input': {'stim': x, 'resp': y},
            'fit_target': None,
            'fit_kwargs': {'batch_size': None},
            'eval_input': {'stim': x, 'resp': y},
            'predict_input': {'stim': x, 'resp': y},
            'eval_kwargs': {'batch_size': None},
            'predict_kwargs': {'batch_size': None},
        },
        'generator': {
            'fit_input': _make_simple_generator(x, y, batch_size=x.shape[0]),
            'fit_target': None,
            'fit_kwargs': {'batch_size': None},
            'eval_input': _make_simple_generator(x, y, batch_size=x.shape[0]),
            'predict_input': _make_simple_generator(x, y, batch_size=x.shape[0]),
            'eval_kwargs': {'batch_size': 0},
            'predict_kwargs': {},
        },
    }

    outputs = {}
    eval_outputs = {}
    for name, spec in formats.items():
        model = Model.from_keywords('wc.18x2-fir.15x2-relu.1')
        fitted = _fit_small_tf_model(
            model,
            spec['fit_input'],
            target=spec['fit_target'],
            **spec['fit_kwargs'],
        )

        pred = fitted.predict(spec['predict_input'], **spec['predict_kwargs'])
        ev = fitted.evaluate(
            spec['eval_input'], return_full_data=False, **spec['eval_kwargs']
        )
        if isinstance(ev, dict):
            if DataSet.default_output in ev:
                ev = ev[DataSet.default_output]
            elif len(ev) == 1:
                ev = next(iter(ev.values()))

        outputs[name] = pred
        eval_outputs[name] = ev

        assert isinstance(pred, np.ndarray)
        assert isinstance(ev, np.ndarray)
        assert pred.shape == y.shape
        assert ev.shape == y.shape

    # Format parity gate: all formats should be numerically close for this deterministic setup.
    np.testing.assert_allclose(outputs['array'], outputs['dict'], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(outputs['array'], outputs['generator'], atol=1e-5, rtol=1e-5)

    np.testing.assert_allclose(eval_outputs['array'], eval_outputs['dict'], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(eval_outputs['array'], eval_outputs['generator'], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    (importlib.util.find_spec('torch') is None) or (importlib.util.find_spec('tensorflow') is None),
    reason='Torch and TensorFlow are both required for torch generator gate',
)
def test_torch_input_formats_gate(spectrogram_with_samples, response_with_samples):
    x = spectrogram_with_samples.astype(np.float32)
    y = response_with_samples.astype(np.float32)

    formats = {
        'array': {
            'fit_input': x,
            'fit_target': y,
            'fit_kwargs': {'batch_size': None},
            'eval_input': x,
            'predict_input': x,
            'eval_kwargs': {'batch_size': None},
            'predict_kwargs': {'batch_size': None},
        },
        'dict': {
            'fit_input': {'stim': x, 'resp': y},
            'fit_target': None,
            'fit_kwargs': {'batch_size': None},
            'eval_input': {'stim': x, 'resp': y},
            'predict_input': {'stim': x, 'resp': y},
            'eval_kwargs': {'batch_size': None},
            'predict_kwargs': {'batch_size': None},
        },
        'generator': {
            'fit_input': _make_simple_generator(x, y, batch_size=1),
            'fit_target': None,
            'fit_kwargs': {'batch_size': None},
            'eval_input': _make_simple_generator(x, y, batch_size=1),
            'predict_input': _make_simple_generator(x, y, batch_size=1),
            'eval_kwargs': {'batch_size': 0},
            'predict_kwargs': {},
        },
    }

    outputs = {}
    eval_outputs = {}
    base_model = Model.from_keywords('wc.18x2-fir.15x2-relu.1')
    for name, spec in formats.items():
        model = base_model.copy()
        fitted = _fit_small_torch_model(
            model,
            spec['fit_input'],
            target=spec['fit_target'],
            **spec['fit_kwargs'],
        )

        pred = fitted.predict(spec['predict_input'], **spec['predict_kwargs'])
        ev = fitted.evaluate(
            spec['eval_input'], return_full_data=False, **spec['eval_kwargs']
        )
        if isinstance(ev, dict):
            if DataSet.default_output in ev:
                ev = ev[DataSet.default_output]
            elif len(ev) == 1:
                ev = next(iter(ev.values()))

        outputs[name] = pred
        eval_outputs[name] = ev

        assert isinstance(pred, np.ndarray)
        assert isinstance(ev, np.ndarray)
        assert pred.shape == y.shape
        assert ev.shape == y.shape

    np.testing.assert_allclose(outputs['array'], outputs['dict'], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(outputs['array'], outputs['generator'], atol=1e-4, rtol=1e-4)

    np.testing.assert_allclose(eval_outputs['array'], eval_outputs['dict'], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(eval_outputs['array'], eval_outputs['generator'], atol=1e-4, rtol=1e-4)
