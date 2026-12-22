# [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
"""Torch versions of Layers should match numpy `evaluate`, and TF gradients."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nems.layers import *
from nems.layers.acnet_block import ResAdd
from nems.layers.algebra import (ApplyHRTF, ApplyHRTFGainLayer, ConcatSignals, ConcatSkip,
                                 MultiplyByExp, MultiplySignals, SwapDims)
from nems.layers.batchnorm import BatchNorm1d
from nems.layers.compression import PowerCompress
from nems.layers.conv2d import Conv2d
from nems.layers.depthwise_fir import DepthwiseFIR
from nems.layers.filter import STRF, FiniteImpulseResponse, PoleZeroFIR
from nems.layers.nonlinearity import (DoubleExponential, Hinge, LevelShift, LogCompress,
                                      RectifiedLinear, Sigmoid, SoftRelu)
from nems.layers.state import (DistanceAttenuationLayer, HRTFGainLayer, HRTFGainLayerFourier,
                               HRTFGainLayerMLP, HRTFGainLayerMLPReg, HRTFGainLayerSinCos,
                               StateDexp, StateGain, StateHinge)
from nems.layers.stp import ShortTermPlasticity
from nems.layers.weight_channels import (WeightChannels, WeightChannelsGaussian,
                                         WeightChannelsMulti, WeightChannelsMultiGaussian,
                                         WeightGaussianExpand)

T = 57
MLP_REG = {k: 0.1 for k in ('freq_smooth', 'az_smooth', 'symmetry', 'ild_lowfreq',
                            'ild_frontal', 'range')}
FOURIER_REG = {k: 0.1 for k in ('freq_smooth', 'symmetry', 'laplacian', 'dft_smooth')}
FREE = dict(no_shift=False, no_offset=False, no_gain=False)

# name: (layer constructor, input shapes without time, compare to TF?)
CASES = {
    'wc': (lambda: WeightChannels(shape=(6, 4)), [(6,)], True),
    'wc.n': (lambda: WeightChannels(shape=(6, 4), norm_coefficients=True), [(6,)], True),
    'wc.p': (lambda: WeightChannels(shape=(6, 4), positive_only=True), [(6,)], True),
    'wc.3d': (lambda: WeightChannels(shape=(6, 1, 4)), [(6,)], True),
    'wc.g': (lambda: WeightChannelsGaussian(shape=(6, 4)), [(6,)], True),
    'wc.g.3d': (lambda: WeightChannelsGaussian(shape=(6, 1, 4)), [(6,)], True),
    'wc.b': (lambda: WeightChannelsMulti(shape=(6, 3, 2)), [(6, 2)], True),
    'wc.b.stacked': (lambda: WeightChannelsMulti(shape=(6, 3, 2)), [(12,)], True),
    # TF versions of these two don't run, or don't match numpy.
    'wc.b.g': (lambda: WeightChannelsMultiGaussian(shape=(6, 3, 2)), [(6, 2)], False),
    'wc.expand': (lambda: WeightGaussianExpand(shape=(4, 6)), [(4,)], True),
    'fir': (lambda: FiniteImpulseResponse(shape=(7, 4)), [(4,)], True),
    'fir.bank': (lambda: FiniteImpulseResponse(shape=(7, 4, 5)), [(4,)], True),
    'fir.per_channel': (lambda: FiniteImpulseResponse(shape=(7, 1, 4)), [(4,)], True),
    'fir.4d_input': (lambda: FiniteImpulseResponse(shape=(7, 2, 4)), [(2, 4)], True),
    'fir.shared': (lambda: FiniteImpulseResponse(shape=(7, 3, 1)), [(3, 4)], True),
    'fir.anticausal': (lambda: FiniteImpulseResponse(shape=(8, 1, 4), include_anticausal=True), [(4,)], True),
    'fir.stride': (lambda: FiniteImpulseResponse(shape=(7, 1, 4), stride=5), [(4,)], True),
    'fir.decimate': (lambda: FiniteImpulseResponse(shape=(7, 1, 4), stride=5, pool_mode='decimate'), [(4,)], True),
    'fir.skip': (lambda: FiniteImpulseResponse(shape=(7, 2, 4), skip_alpha=0.3), [(2, 4)], True),
    'strf.2d': (lambda: STRF(shape=(4, 7), activation='relu'), [(4,)], True),
    'strf.4d': (lambda: STRF(shape=(6, 2, 7, 4)), [(6,)], True),
    'strf.skip': (lambda: STRF(shape=(3, 1, 7, 5), activation='relu', skip_alpha=-0.4, stride=2), [(3,)], True),
    'strf.skip2': (lambda: STRF(shape=(6, 1, 7, 4), activation='relu', skip_alpha=0.4), [(6,)], True),
    'lvl': (lambda: LevelShift(shape=(4,)), [(4,)], True),
    'dexp': (lambda: DoubleExponential(shape=(4,)), [(4,)], True),
    'dexp.broadcast': (lambda: DoubleExponential(shape=(4,)), [(1,)], True),
    'dlog': (lambda: LogCompress(shape=(4,)), [(4,)], True),
    'sig': (lambda: Sigmoid(shape=(4,)), [(4,)], True),
    'sig.os.g': (lambda: Sigmoid(shape=(4,), **FREE), [(4,)], True),
    'relu': (lambda: RectifiedLinear(shape=(4,)), [(4,)], True),
    'relu.os.g': (lambda: RectifiedLinear(shape=(4,), **FREE), [(4,)], True),
    'relu.normalized': (lambda: RectifiedLinear(shape=(4,), normalize_output=True), [(4,)], False),
    'srelu.os.g': (lambda: SoftRelu(shape=(4,), **FREE), [(4,)], True),
    'prelu': (lambda: Hinge(shape=(4,)), [(4,)], True),
    'stp': (lambda: ShortTermPlasticity(shape=(4,)), [(4,)], True),
    'stp.nopad': (lambda: ShortTermPlasticity(shape=(4,), pad_onsets=0, chunksize=10), [(4,)], True),
    'sd': (lambda: SwapDims(), [(4, 2)], True),
    'skip': (lambda: ConcatSkip(shape=(6, 4), input=['a', 'b', 'c']), [(5,), (6,), (3,)], True),
    'cat': (lambda: ConcatSignals(input=['a', 'b']), [(5,), (6,)], True),
    'cat.s': (lambda: ConcatSignals(input=['a', 'b'], compute_sum=True), [(5,), (6,)], True),
    'mult': (lambda: MultiplySignals(), [(5,), (5,)], True),
    'mult.hrtf': (lambda: ApplyHRTF(), [(12, 2), (12,)], True),
    'mult.hrtf.ears': (lambda: ApplyHRTF(), [(6, 2, 3), (12,)], True),
    'multexp': (lambda: MultiplyByExp(), [(5,), (5,)], True),
    'applyhrtf': (lambda: ApplyHRTFGainLayer(freq_bins=5), [(20,), (2, 2), (10,)], True),
    'bn': (lambda: BatchNorm1d(shape=(4,)), [(4,)], True),
    'pow': (lambda: PowerCompress(), [(4,)], True),
    'pow.sqrt': (lambda: PowerCompress(mode='sqrt'), [(4,)], True),
    'pow.log10x': (lambda: PowerCompress(mode='log10x'), [(4,)], True),
    'dfir': (lambda: DepthwiseFIR(shape=(7, 4)), [(4,)], True),
    'resadd': (lambda: ResAdd(shape=(3, 4), res_scale=0.1, input=['a', 'b']), [(4,), (3,)], True),
    'stategain': (lambda: StateGain(shape=(3, 4)), [(4,), (3,)], True),
    'stategain.bias': (lambda: StateGain(shape=(4, 4)), [(4,), (3,)], True),
    'stategain.broadcast': (lambda: StateGain(shape=(3, 1)), [(4,), (3,)], True),
    # TF version swaps kappa and offset relative to numpy. For > 1 output, see
    # test_state_dexp_multiple_outputs.
    'sdexp': (lambda: StateDexp(shape=(3, 1)), [(1,), (3,)], False),
    'statehinge': (lambda: StateHinge(shape=(3, 4)), [(4,), (3,)], True),
    'statehinge.m': (lambda: StateHinge(shape=(3, 4), match_sign=True), [(4,), (3,)], True),
    'hrtfgain': (lambda: HRTFGainLayer(shape=(12, 3, 5, 2)), ['az'], True),
    'hrtfgainsincos': (lambda: HRTFGainLayerSinCos(shape=(12, 1, 5, 2)), ['sincos'], True),
    'hrtfmlp': (lambda: HRTFGainLayerMLP(shape=(5, 2), hidden_units=(8, 6, 4)), ['sincos'], True),
    'hrtfmlpreg': (lambda: HRTFGainLayerMLPReg(shape=(5, 2), hidden_units=(8, 6, 4),
                                               hrtf_regularization=MLP_REG), ['sincos'], True),
    'hrtffourier': (lambda: HRTFGainLayerFourier(shape=(5, 2), fourier_order=4,
                                                 hrtf_regularization=FOURIER_REG), ['sincos'], True),
    'distanceatten': (lambda: DistanceAttenuationLayer(), ['sincos'], True),
}
for _dims, _shape in ((2, (5, 3)), (3, (5, 3, 4)), (4, (5, 3, 1, 4))):
    for _pool in ('AVG', 'STACK', 'CAT', 'MAX', 'SUM', 'STD'):
        CASES[f'conv2d.{_dims}.{_pool}'] = (
            lambda s=_shape, p=_pool: Conv2d(shape=s, pool_type=p), [(6,)],
            not (_dims == 2 and _pool == 'STD'))  # gradient of sqrt(0)
CASES['conv2d.channels'] = (lambda: Conv2d(shape=(5, 3, 2, 4), pool_type='STACK'), [(6, 2)], True)
CASES['conv2d.symmetric'] = (lambda: Conv2d(shape=(5, 3, 4), pad_type='symmetric', pad_axes='both'), [(6,)], True)
CASES['conv2d.reflect'] = (lambda: Conv2d(shape=(5, 3, 4), pad_type='reflect', pad_axes='both'), [(6,)], True)


def make_case(name):
    """Layer with random parameters, and float32 inputs with shape (T, ...)."""
    constructor, shapes, compare_tf = CASES[name]
    np.random.seed(0)
    layer = constructor()
    layer.parameters.sample(inplace=True)
    layer.set_dtype(np.float32) if hasattr(layer, 'set_dtype') else layer.parameters.set_dtype(np.float32)
    rng = np.random.default_rng(1)
    inputs = []
    for shape in shapes:
        if shape == 'az':
            az = rng.uniform(-179, 179, (T, 2))
            x = np.stack([np.ones(T), az[:, 0], np.ones(T), az[:, 1]], axis=1)
        elif shape == 'sincos':
            d, az = rng.uniform(0.5, 2, (T, 2)), rng.uniform(-3.1, 3.1, (T, 2))
            x = np.stack([d[:, 0], np.sin(az[:, 0]), np.cos(az[:, 0]),
                          d[:, 1], np.sin(az[:, 1]), np.cos(az[:, 1])], axis=1)
        else:
            x = rng.uniform(0, 1, (T,) + shape)
        inputs.append(x.astype(np.float32))
    return layer, inputs, compare_tf


@pytest.mark.parametrize('name', CASES)
def test_matches_numpy(name):
    layer, inputs, _ = make_case(name)
    expected = layer.evaluate(*[x.copy() for x in inputs])
    module = layer.as_torch_layer().eval()
    # Second sample is different, to check that samples are independent.
    batch = [torch.from_numpy(np.stack([x, x[::-1]])) for x in inputs]
    with torch.no_grad():
        out = module(*batch).numpy()
    assert out.shape[1:] == expected.shape
    np.testing.assert_allclose(out[0], expected, atol=2e-5, rtol=2e-5)
    expected = layer.evaluate(*[x[::-1].copy() for x in inputs])
    np.testing.assert_allclose(out[1], expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize('name', CASES)
def test_parameters_round_trip(name):
    """Values can be copied to torch and back without changing."""
    layer, _, _ = make_case(name)
    before = layer.get_parameter_values(as_dict=True)
    after = layer.as_torch_layer().weights_to_values()
    if not isinstance(layer, StateHinge):  # match_sign changes values on read
        assert set(before) == set(after)
        for k in before:
            np.testing.assert_allclose(after[k], before[k], rtol=1e-6)
    layer.set_parameter_values(after, ignore_bounds=True)


@pytest.mark.parametrize('name', [k for k, v in CASES.items() if v[2]])
def test_matches_tf_output_gradient_and_penalty(name):
    tf = pytest.importorskip("tensorflow")
    layer, inputs, _ = make_case(name)

    keras_layer = layer.as_tensorflow_layer(
        input_shape=[(1,) + x.shape for x in inputs] if len(inputs) > 1 else (1,) + inputs[0].shape)
    tf_inputs = [tf.constant(x[None]) for x in inputs]
    with tf.GradientTape() as tape:
        tape.watch(tf_inputs)
        tf_out = keras_layer(tf_inputs if len(tf_inputs) > 1 else tf_inputs[0])
        tf_loss = tf.reduce_mean(tf.sin(tf_out)) + tf.add_n([0.0] + list(keras_layer.losses))
    tf_grads = tape.gradient(tf_loss, tf_inputs + keras_layer.trainable_weights)

    module = layer.as_torch_layer()
    module.eval()
    torch_inputs = [torch.from_numpy(x[None]).requires_grad_() for x in inputs]
    out = module(*torch_inputs)
    loss = out.sin().mean()
    if module.extra_loss() is not None:
        loss = loss + module.extra_loss()
    params = dict(module.named_parameters())
    grads = torch.autograd.grad(loss, torch_inputs + list(params.values()), allow_unused=True)

    np.testing.assert_allclose(out.detach().numpy(), tf_out.numpy(), atol=2e-5, rtol=2e-5)
    assert float(loss) == pytest.approx(float(tf_loss), rel=1e-4, abs=1e-6)
    assert len(grads) == len(tf_grads)
    for g, g_tf in zip(grads, tf_grads):
        if g is None or g_tf is None:
            other = g_tf if g is None else g
            assert other is None or np.allclose(np.asarray(other), 0)
            continue
        g, g_tf = g.numpy(), tf.convert_to_tensor(g_tf).numpy()
        if g.shape != g_tf.shape or 'coefficients' in params and isinstance(layer, FiniteImpulseResponse) \
                and g.ndim >= 2 and g_tf.shape[0] == layer.fshape[0]:
            g_tf = g_tf[::-1].reshape(g.shape)  # TF stores FIR coefficients time-reversed
        scale = max(np.abs(g_tf).max(), 1e-6)
        np.testing.assert_allclose(g / scale, g_tf / scale, atol=1e-3)


def test_skip_nonlinearity():
    for layer in (DoubleExponential(shape=(4,)), RectifiedLinear(shape=(4,), no_shift=False)):
        layer.skip_nonlinearity()
        module = layer.as_torch_layer()
        assert [k for k, _ in module.named_parameters()] == ['shift']
        x = np.random.default_rng(0).normal(size=(20, 4))
        np.testing.assert_allclose(module(torch.from_numpy(x[None]))[0].detach().numpy(),
                                   layer.evaluate(x.copy()))


def test_dexp_overflow_gradient_is_finite():
    layer = DoubleExponential(shape=(1,))
    module = layer.as_torch_layer()
    x = torch.tensor([[[-1e4], [0.], [1e4]]], dtype=torch.float64, requires_grad=True)
    module(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in module.parameters())


def test_batchnorm_training_updates_match_numpy():
    layer = BatchNorm1d(shape=(4,))
    module = layer.as_torch_layer().train()
    x = np.random.default_rng(0).normal(2, 3, size=(50, 4))
    layer.train_mode()
    expected = layer.evaluate(x)
    np.testing.assert_allclose(module(torch.from_numpy(x[None]))[0].detach().numpy(), expected)
    for k, v in module.weights_to_values().items():
        np.testing.assert_allclose(v, layer.parameters[k].values, rtol=1e-6)


def test_state_dexp_multiple_outputs():
    # Compared to one output at a time instead of `evaluate`, because
    # numexpr's sum() is incorrect for the non-contiguous `out` used there.
    rng = np.random.default_rng(0)
    layer = StateDexp(shape=(3, 4))
    layer.parameters.sample(inplace=True)
    x, state = rng.random((T, 4)), rng.random((T, 3))
    with torch.no_grad():
        out = layer.as_torch_layer()(torch.from_numpy(x[None]), torch.from_numpy(state[None]))[0]
    for i in range(4):
        single = StateDexp(shape=(3, 1))
        single.set_parameter_values({k: v[:, [i]] for k, v in
                                     layer.get_parameter_values(as_dict=True).items()},
                                    ignore_bounds=True)
        np.testing.assert_allclose(out[:, [i]].numpy(), single.evaluate(x[:, [i]], state))


def test_unsupported_layers_raise():
    with pytest.raises(NotImplementedError):
        PoleZeroFIR(shape=(10, 2), n_poles=2, n_zeros=1, fs=100).as_torch_layer()
    with pytest.raises(NotImplementedError):
        StateDexp(shape=(3, 1), per_channel=True).as_torch_layer()
# [AGENT EDIT END]
