import importlib

import numpy as np
import pytest

from nems.layers.algebra import SwapDims, ConcatSkip, ApplyHRTFGainLayer


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_swapdims_torch_matches_numpy():
    import torch

    x = np.random.RandomState(0).randn(2, 12, 4).astype(np.float32)
    layer = SwapDims(dim1=1, dim2=2)
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(x)
    actual = torch_layer(torch.tensor(x, dtype=torch.float32)).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-7)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_concatskip_torch_matches_numpy():
    import torch

    rng = np.random.RandomState(1)
    x0 = rng.randn(20, 2).astype(np.float32)
    x1 = rng.randn(20, 2).astype(np.float32)

    layer = ConcatSkip(shape=(4, 4), input=['x0', 'x1'])
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(x0, x1)
    actual = torch_layer(
        torch.tensor(x0, dtype=torch.float32),
        torch.tensor(x1, dtype=torch.float32),
    ).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_apply_hrtf_gain_layer_torch_matches_numpy():
    import torch

    rng = np.random.RandomState(2)
    freq_bins = 4
    num_sources = 2
    batch = 2
    time = 6

    layer = ApplyHRTFGainLayer(freq_bins=freq_bins, num_sources=num_sources)
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    stim = rng.rand(batch, time, num_sources * freq_bins).astype(np.float32)
    hrtf = rng.randn(batch, time, num_sources * 2 * freq_bins).astype(np.float32)
    distance = rng.randn(batch, time, num_sources, 2).astype(np.float32)

    expected = layer.evaluate(hrtf, distance, stim)
    actual = torch_layer(
        torch.tensor(hrtf, dtype=torch.float32),
        torch.tensor(distance, dtype=torch.float32),
        torch.tensor(stim, dtype=torch.float32),
    ).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason="TensorFlow not installed")
def test_apply_hrtf_gain_layer_tf_preserves_batch_and_matches_numpy():
    import tensorflow as tf

    rng = np.random.RandomState(22)
    freq_bins = 4
    num_sources = 2
    batch = 3
    time = 7

    layer = ApplyHRTFGainLayer(freq_bins=freq_bins, num_sources=num_sources)
    tf_layer = layer.as_tensorflow_layer()

    stim = rng.rand(batch, time, num_sources * freq_bins).astype(np.float32)
    hrtf = rng.randn(batch, time, num_sources * 2 * freq_bins).astype(np.float32)
    distance = rng.randn(batch, time, num_sources, 2).astype(np.float32)

    expected = layer.evaluate(hrtf, distance, stim)
    actual = tf_layer(
        [
            tf.constant(hrtf, dtype=tf.float32),
            tf.constant(distance, dtype=tf.float32),
            tf.constant(stim, dtype=tf.float32),
        ]
    ).numpy()

    assert actual.shape == expected.shape == (batch, time, freq_bins * 2)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
