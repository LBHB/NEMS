import importlib

import numpy as np
import pytest

from nems import Model
from nems.layers import ConcatSignals, FiniteImpulseResponse, WeightChannels
from nems.models.dataset import DataSet


def _build_named_routing_model():
    return Model(
        layers=[
            WeightChannels(
                shape=(18, 2),
                input='stim',
                output='stim_w',
                name='stim_wc',
            ),
            WeightChannels(
                shape=(2, 1),
                input='ctx',
                output='ctx_w',
                name='ctx_wc',
            ),
            ConcatSignals(
                input=['stim_w', 'ctx_w'],
                output='join',
                name='join_cat',
            ),
            FiniteImpulseResponse(
                shape=(5, 3),
                input='join',
                output='output',
                name='head',
            ),
        ]
    )


def _extract_array_output(value):
    if isinstance(value, dict):
        if DataSet.default_output in value:
            return value[DataSet.default_output]
        if len(value) == 1:
            return next(iter(value.values()))
    return value


def _make_multistream_generator(stim, ctx, resp, batch_size):
    from nems.backends.tf.tools import simple_generator

    return simple_generator(
        {'stim': stim, 'ctx': ctx},
        resp,
        batch_size=batch_size,
        shuffle=False,
    )


def test_named_routing_gate_numpy_evaluate(
    spectrogram_with_samples, state_with_samples
):
    stim = spectrogram_with_samples.astype(np.float32)
    ctx = state_with_samples.astype(np.float32)

    model = _build_named_routing_model()
    evaluated = model.evaluate({'stim': stim, 'ctx': ctx}, batch_size=None)

    assert {'stim_w', 'ctx_w', 'join', 'output'}.issubset(evaluated.keys())
    assert evaluated['stim_w'].shape == (stim.shape[0], stim.shape[1], 2)
    assert evaluated['ctx_w'].shape == (ctx.shape[0], ctx.shape[1], 1)
    assert evaluated['join'].shape == (stim.shape[0], stim.shape[1], 3)
    assert evaluated['output'].shape == (stim.shape[0], stim.shape[1], 1)

    np.testing.assert_allclose(
        evaluated['join'][..., :2], evaluated['stim_w'], atol=1e-7, rtol=1e-7
    )
    np.testing.assert_allclose(
        evaluated['join'][..., 2:], evaluated['ctx_w'], atol=1e-7, rtol=1e-7
    )

    raw = model.predict(
        {'stim': stim, 'ctx': ctx},
        backend_first=False,
        return_raw=True,
        batch_size=None,
    )
    assert {'stim_w', 'ctx_w', 'join', 'output'}.issubset(raw.keys())
    np.testing.assert_allclose(raw['join'][..., :2], raw['stim_w'], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(raw['join'][..., 2:], raw['ctx_w'], atol=1e-7, rtol=1e-7)


@pytest.mark.skipif(
    importlib.util.find_spec('tensorflow') is None,
    reason='TensorFlow not installed',
)
def test_named_routing_gate_tf_dict_and_generator(
    spectrogram_with_samples, state_with_samples
):
    stim = spectrogram_with_samples.astype(np.float32)
    ctx = state_with_samples.astype(np.float32)
    # Deterministic synthetic target that depends on both streams.
    resp = (0.8 * stim[..., :1] + 0.2 * ctx[..., :1]).astype(np.float32)

    model = _build_named_routing_model()
    fitted = model.fit(
        {'stim': stim, 'ctx': ctx},
        target=resp,
        backend='tf',
        verbose=0,
        batch_size=None,
        fitter_options={
            'epochs': 1,
            'learning_rate': 1e-3,
            'early_stopping_tolerance': 0,
            'validation_split': 0,
        },
    )

    pred_dict = fitted.predict({'stim': stim, 'ctx': ctx}, batch_size=None)
    eval_dict = fitted.evaluate(
        {'stim': stim, 'ctx': ctx},
        return_full_data=False,
        batch_size=None,
    )

    generator = _make_multistream_generator(stim, ctx, resp, batch_size=1)
    pred_gen = fitted.predict(generator)
    eval_gen = fitted.evaluate(generator, return_full_data=False, batch_size=0)

    pred_dict = _extract_array_output(pred_dict)
    eval_dict = _extract_array_output(eval_dict)
    eval_gen = _extract_array_output(eval_gen)

    assert isinstance(pred_dict, np.ndarray)
    assert isinstance(pred_gen, np.ndarray)
    assert isinstance(eval_dict, np.ndarray)
    assert isinstance(eval_gen, np.ndarray)
    assert pred_dict.shape == resp.shape
    assert pred_gen.shape == resp.shape
    assert eval_dict.shape == resp.shape
    assert eval_gen.shape == resp.shape

    np.testing.assert_allclose(pred_dict, pred_gen, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(eval_dict, eval_gen, atol=1e-5, rtol=1e-5)

    raw = fitted.predict(
        {'stim': stim, 'ctx': ctx},
        return_raw=True,
        batch_size=None,
    )
    assert {'stim_wc', 'ctx_wc', 'join_cat', 'head', 'output'}.issubset(raw.keys())
    assert raw['stim_wc'].shape == (stim.shape[0], stim.shape[1], 2)
    assert raw['ctx_wc'].shape == (ctx.shape[0], ctx.shape[1], 1)
    assert raw['join_cat'].shape == (stim.shape[0], stim.shape[1], 3)
    assert raw['output'].shape == resp.shape


@pytest.mark.skipif(
    importlib.util.find_spec('torch') is None,
    reason='PyTorch not installed',
)
def test_named_routing_gate_torch_dict(spectrogram_with_samples, state_with_samples):
    stim = spectrogram_with_samples.astype(np.float32)
    ctx = state_with_samples.astype(np.float32)
    resp = (0.8 * stim[..., :1] + 0.2 * ctx[..., :1]).astype(np.float32)

    model = _build_named_routing_model()
    fitted = model.fit(
        {'stim': stim, 'ctx': ctx},
        target=resp,
        backend='torch',
        verbose=0,
        batch_size=None,
        fitter_options={
            'epochs': 2,
            'learning_rate': 5e-3,
            'early_stopping_delay': 0,
            'early_stopping_patience': 5,
            'early_stopping_tolerance': 0,
        },
    )

    pred = fitted.predict({'stim': stim, 'ctx': ctx}, batch_size=None)
    ev = fitted.evaluate(
        {'stim': stim, 'ctx': ctx},
        return_full_data=False,
        batch_size=None,
    )
    ev = _extract_array_output(ev)

    assert isinstance(pred, np.ndarray)
    assert isinstance(ev, np.ndarray)
    assert pred.shape == resp.shape
    assert ev.shape == resp.shape

    raw = fitted.predict(
        {'stim': stim, 'ctx': ctx},
        return_raw=True,
        batch_size=None,
    )
    assert {'stim_w', 'ctx_w', 'join', 'output'}.issubset(raw.keys())
    assert raw['stim_w'].shape == (stim.shape[0], stim.shape[1], 2)
    assert raw['ctx_w'].shape == (ctx.shape[0], ctx.shape[1], 1)
    assert raw['join'].shape == (stim.shape[0], stim.shape[1], 3)
    assert raw['output'].shape == resp.shape
    np.testing.assert_allclose(raw['join'][..., :2], raw['stim_w'], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(raw['join'][..., 2:], raw['ctx_w'], atol=1e-6, rtol=1e-6)
