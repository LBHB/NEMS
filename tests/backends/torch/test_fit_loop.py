# [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
"""TorchBackend: fit loop, costs, dSTRFs, and parity with the TF backend."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nems import Model
from nems.backends.torch.backend import parse_regularizer
from nems.backends.torch.cost import get_cost
from nems.layers.state import HRTFGainLayerMLPReg
from nems.tools.json import load_model, save_model

LN = 'wc.6x3-fir.5x3x2-dexp.2'
STP = 'stp.6-wc.6x3-fir.5x3x2-relu.2.o.s'
CNN = 'wc.6x4.g-fir.5x1x4-relu.4.s-wc.4x5.l2:4-relu.5.s-wc.5x2.l2:4-dexp.2'
FAST = {'learning_rate': 5e-3, 'epochs': 60, 'early_stopping_tolerance': 0}


def make_data(n_samples=8, n_time=60, seed=0, nan=True):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, (n_samples, n_time, 6)).astype(np.float32)
    y = np.stack([np.maximum(x[..., 0] - x[..., 1], 0), x[..., 2] * 0.5], axis=-1)
    y = np.concatenate([y[:, :1], y[:, :-1]], axis=1) + rng.normal(0, 0.05, y.shape)
    if nan:
        y[n_samples // 4, 10:20, 0] = np.nan
    return x, y.astype(np.float32)


def make_model(keywords, seed=1):
    np.random.seed(seed)
    return Model.from_keywords(keywords).sample_from_priors()


def history(model):
    return model.results.misc['misc']['PyTorch History']


@pytest.mark.parametrize('keywords', [LN, CNN, STP])
def test_fit_decreases_error_and_matches_evaluate(keywords):
    x, y = make_data()
    model = make_model(keywords)
    before = model.get_parameter_vector()
    fitted = model.fit(x, y, backend='torch', batch_size=4, fitter_options=FAST, verbose=0)
    loss = history(fitted)['loss']
    assert len(loss) == 60 and loss[-1] < loss[0] * 0.9
    assert fitted.results.backend == 'PyTorch'
    np.testing.assert_array_equal(model.get_parameter_vector(), before)  # copied

    pred = fitted.predict(x, batch_size=None)
    from nems.backends import get_backend
    from nems.models.dataset import DataSet
    backend = get_backend('torch')(fitted, DataSet(x, has_samples=True), verbose=0,
                                   eval_kwargs={'batch_size': None})
    np.testing.assert_allclose(backend.predict(x, batch_size=3), pred, atol=1e-4)


@pytest.mark.parametrize('n_dims', [2, 3])
def test_no_sample_dimension(n_dims):
    x, y = make_data(1)
    if n_dims == 2:
        fitted = make_model(LN).fit(x[0], y[0], backend='torch', fitter_options=FAST, verbose=0)
    else:
        fitted = make_model(LN).fit(x, y, backend='torch', batch_size=None,
                                    fitter_options=FAST, verbose=0)
    assert np.isfinite(fitted.results.final_error)


def test_bounds_and_frozen_parameters():
    x, y = make_data()
    model = make_model('wc.6x2-relu.2.s')
    model.layers[0].parameters['coefficients'].bounds = (-0.01, 0.01)
    model.layers[1].freeze_parameters()
    frozen = model.layers[1].get_parameter_values()
    fitted = model.fit(x, y, backend='torch', batch_size=None,
                       fitter_options={**FAST, 'learning_rate': 0.1}, verbose=0)
    w = fitted.layers[0].coefficients
    assert w.min() >= -0.010001 and w.max() <= 0.010001
    for a, b in zip(frozen, fitted.layers[1].get_parameter_values()):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_early_stopping_restores_best_weights():
    x, y = make_data()
    options = {'learning_rate': 0.05, 'epochs': 500, 'early_stopping_delay': 5,
               'early_stopping_patience': 8, 'early_stopping_tolerance': 1e-3,
               'validation_split': 0.25}
    fitted = make_model(LN).fit(x, y, backend='torch', batch_size=4, fitter_options=options, verbose=0)
    val = history(fitted)['val_loss']
    assert len(val) < 500
    pred = fitted.predict(x[6:], batch_size=None)
    cost = get_cost('squared_error')(torch.from_numpy(y[6:]), torch.from_numpy(pred.astype(np.float32)))
    assert float(cost) == pytest.approx(val[-1 - 8], rel=1e-3)


def test_nan_loss_restores_finite_weights():
    x, y = make_data(nan=False)
    calls = []

    def cost(response, prediction):
        calls.append(0)
        loss = (response - prediction).square().mean()
        return loss * float('nan') if len(calls) > 5 else loss

    fitted = make_model(LN).fit(x, y, backend='torch', batch_size=None,
                                fitter_options={**FAST, 'cost_function': cost}, verbose=0)
    assert np.isfinite(fitted.get_parameter_vector()).all()
    assert len(history(fitted)['loss']) == 5


def test_validation_data_overrides_split():
    x, y = make_data()
    fitted = make_model(LN).fit(
        x[2:], y[2:], backend='torch', batch_size=2, verbose=0,
        fitter_options={'epochs': 2, 'validation_data': (x[:2], y[:2]), 'validation_split': 0.25})
    assert len(history(fitted)['val_loss']) == 2


def test_validation_split_without_training_data_raises():
    x, y = make_data(1)
    with pytest.raises(ValueError, match='no training data'):
        make_model(LN).fit(x, y, backend='torch', batch_size=None, verbose=0,
                           fitter_options={'validation_split': 0.2})


def test_layer_penalties_added_to_loss():
    x = np.random.default_rng(456).normal(size=(4, 5, 6)).astype(np.float32)
    y = np.ones((4, 5, 12), dtype=np.float32)

    def initial_error(weight):
        np.random.seed(0)
        model = Model(layers=[HRTFGainLayerMLPReg(shape=(3, 2), hidden_units=(4, 4, 4),
                                                  hrtf_regularization={'freq_smooth': weight})])
        fitted = model.sample_from_priors().fit(
            x, y, backend='torch', batch_size=2, verbose=0, fitter_options={'epochs': 1})
        return fitted.results.initial_error[0]

    a, b, c = initial_error(0.), initial_error(100.), initial_error(200.)
    assert b > a
    assert c - a == pytest.approx(2 * (b - a), rel=1e-3)


def test_adam_matches_torch_optim():
    """In a separate process, because torch.optim can crash if TF is loaded."""
    import subprocess, sys
    code = """
import torch
from nems.backends.torch.backend import Adam
torch.manual_seed(0)
a = torch.nn.Parameter(torch.randn(5, 3, dtype=torch.float64))
b = torch.nn.Parameter(a.detach().clone())
adam, ref = Adam([a], 0.01, clipnorm=0.5, epsilon=0), torch.optim.Adam([b], lr=0.01, eps=0)
for i in range(20):
    x = torch.randn(3, dtype=torch.float64)
    adam.step((a @ x).square().sum())
    ref.zero_grad()
    (b @ x).square().sum().backward()
    torch.nn.utils.clip_grad_norm_([b], 0.5)
    ref.step()
assert torch.allclose(a, b, rtol=1e-4), (a - b).abs().max()
"""
    subprocess.run([sys.executable, '-c', code], check=True)


@pytest.mark.parametrize('reg,expected', [
    ('l2:4', (0, 1e-4)), ('l1:3', (1e-3, 0)), ('l2', (0, 1e-3)), ('l25', (0, 1e-5)),
    ('l1l2:3:4', (1e-3, 1e-4)), ('l2:3d5', (0, 10 ** -3.5))])
def test_regularizer_strings(reg, expected):
    assert parse_regularizer(reg) == pytest.approx(expected)


@pytest.mark.parametrize('name', ['squared_error', 'nmse', 'nmse_shrinkage', 'poisson',
                                  'binary_crossentropy'])
def test_costs_match_tf(name):
    tf = pytest.importorskip("tensorflow")
    from nems.backends.tf.cost import get_cost as get_tf_cost
    # TF poisson doesn't mask NaN responses.
    x, y = make_data(nan=(name != 'poisson'))
    y = np.clip(y, 0, 1)  # keeps NaN
    pred = np.clip(np.nan_to_num(y) + np.random.default_rng(0).normal(0, .3, y.shape), 0.01, 0.99
                   ).astype(np.float32)
    p_tf, p = tf.constant(pred), torch.from_numpy(pred).requires_grad_()
    with tf.GradientTape() as tape:
        tape.watch(p_tf)
        expected = tf.reduce_mean(get_tf_cost(name)(tf.constant(y), p_tf))
    loss = get_cost(name)(torch.from_numpy(y), p).mean()
    loss.backward()
    assert float(loss) == pytest.approx(float(expected), rel=1e-5)
    np.testing.assert_allclose(p.grad.numpy(), tape.gradient(expected, p_tf).numpy(), atol=1e-6)


@pytest.mark.parametrize('cost', ['squared_error', 'nmse'])
@pytest.mark.parametrize('keywords', [LN, CNN])
def test_fit_matches_tf(keywords, cost):
    """Same initial parameters and options: nearly identical optimization."""
    pytest.importorskip("tensorflow")
    x, y = make_data()
    model = make_model(keywords)
    options = {**FAST, 'cost_function': cost, 'validation_split': 0.25, 'shuffle': False}
    fits = [model.fit(x, y, backend=b, batch_size=2, fitter_options=options, verbose=0)
            for b in ('tf', 'torch')]
    tf_history = fits[0].results.misc['misc']['TensorFlow History']
    for k, v in history(fits[1]).items():
        np.testing.assert_allclose(v, tf_history[k], rtol=2e-3)
    assert fits[1].results.initial_error == pytest.approx(fits[0].results.initial_error, rel=1e-4)
    pred_tf, pred_torch = [m.predict(x, batch_size=None) for m in fits]
    np.testing.assert_allclose(pred_torch, pred_tf, atol=5e-3)


@pytest.mark.parametrize('source', ['scipy', 'tf'])
def test_continue_fit_from_other_backend(source, tmp_path):
    """Models fit by other backends can be saved, loaded, and used in torch."""
    if source == 'tf':
        pytest.importorskip("tensorflow")
    x, y = make_data(1, nan=False)
    options = FAST if source == 'tf' else {'cost_function': 'mse', 'options': {'maxiter': 5}}
    fitted = make_model(LN).fit(x[0], y[0], backend=source, fitter_options=options, verbose=0)
    save_model(fitted, tmp_path / 'model.json')
    loaded = load_model(tmp_path / 'model.json')
    expected = get_cost('squared_error')(
        torch.from_numpy(y[0]), torch.from_numpy(fitted.predict(x[0]).astype(np.float32)))
    refit = loaded.fit(x[0], y[0], backend='torch', fitter_options=FAST, verbose=0)
    assert refit.results.initial_error[0] == pytest.approx(float(expected), rel=1e-3)
    assert refit.results.final_error <= refit.results.initial_error[0]

    save_model(refit, tmp_path / 'model2.json')
    np.testing.assert_allclose(load_model(tmp_path / 'model2.json').predict(x[0]),
                               refit.predict(x[0]), atol=1e-5)


def test_dstrf_of_linear_model_is_strf():
    x, _ = make_data(1, n_time=100)
    model = make_model('wc.6x2-fir.5x2x3')
    dstrf = model.dstrf(x[0], D=8, out_channels=[0, 2], t_indexes=[40, 60, 90], backend='torch')['input']
    assert dstrf.shape == (2, 3, 6, 8)
    wc, fir = model.layers
    # dstrf has the most recent time bin last.
    strf = np.einsum('ir,tro->oit', wc.coefficients, fir.coefficients)[[0, 2], :, ::-1]
    for i in range(3):
        np.testing.assert_allclose(dstrf[:, i, :, 3:], strf, atol=1e-5)
        np.testing.assert_allclose(dstrf[:, i, :, :3], 0, atol=1e-6)


@pytest.mark.parametrize('keywords', [CNN, STP])
def test_dstrf_matches_tf(keywords):
    pytest.importorskip("tensorflow")
    x, _ = make_data(1, n_time=150)
    kwargs = dict(D=8, out_channels=[0, 1], t_indexes=[50, 80, 140], reset_backend=True)
    tf_, torch_ = [make_model(keywords).dstrf(x[0], backend=b, **kwargs)['input']
                   for b in ('tf', 'torch')]
    assert np.abs(tf_).max() > 1e-4
    np.testing.assert_allclose(torch_, tf_, atol=1e-6)


def test_dstrf_multi():
    # Not compared to TF: with Keras 3, `target_layer` fails there.
    x, _ = make_data(1, n_time=150)
    model = make_model('wc.6x2-fir.5x2x3')
    kwargs = dict(D=8, out_channels=[0, 2], t_indexes=[50, 80, 140], backend='torch')
    expected = model.dstrf(x[0], **kwargs)
    np.testing.assert_allclose(model.dstrf_multi(x[0], **kwargs)['input'], expected['input'], atol=1e-7)

    name = model.layers[0].name
    res = model.dstrf_multi(x[0], target_layer=name, reset_backend=True, **kwargs)[name]
    fir = model.layers[1].coefficients  # (time, rank, out)
    for i in range(3):
        np.testing.assert_allclose(res[:, i, :, 3:], fir[::-1, :, [0, 2]].transpose(2, 1, 0), atol=1e-6)


def test_dstrf_default_backend_follows_fit():
    x, y = make_data()
    fitted = make_model(LN).fit(x, y, backend='torch', batch_size=None,
                                fitter_options={'epochs': 1}, verbose=0)
    assert fitted._get_dstrf_backend_name() == 'torch'
    assert fitted._get_dstrf_backend_name('tf') == 'tf'
# [AGENT EDIT END]
