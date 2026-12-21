import importlib

import numpy as np
import pytest

from nems.layers.state import (
    DistanceAttenuationLayer,
    HRTFGainLayer,
    HRTFGainLayerMLP,
    HRTFGainLayerMLPReg,
    HRTFGainLayerSinCos,
)


def _make_sincos_dlc(time_bins=80, seed=0):
    rng = np.random.RandomState(seed)
    az1 = rng.uniform(-np.pi, np.pi, size=time_bins)
    az2 = rng.uniform(-np.pi, np.pi, size=time_bins)
    dist1 = rng.uniform(0.5, 2.0, size=time_bins)
    dist2 = rng.uniform(0.5, 2.0, size=time_bins)
    return np.stack(
        [dist1, np.sin(az1), np.cos(az1), dist2, np.sin(az2), np.cos(az2)],
        axis=1,
    ).astype(np.float32)


def _make_sincos_dlc_batch(batch=3, time_bins=80, seed=0):
    rng = np.random.RandomState(seed)
    return np.stack(
        [_make_sincos_dlc(time_bins=time_bins, seed=int(rng.randint(0, 1_000_000))) for _ in range(batch)],
        axis=0,
    ).astype(np.float32)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_distance_attenuation_torch_matches_numpy():
    import torch

    dlc = _make_sincos_dlc()
    layer = DistanceAttenuationLayer(dist_atten=6.0, num_sources=2)
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(dlc)
    actual = torch_layer(torch.tensor(dlc, dtype=torch.float32)).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_hrtfgain_torch_matches_numpy():
    import torch

    rng = np.random.RandomState(1)
    time_bins = 80
    dlc = np.stack(
        [
            rng.uniform(0.5, 2.0, size=time_bins),
            rng.uniform(-170.0, 170.0, size=time_bins),
            rng.uniform(0.5, 2.0, size=time_bins),
            rng.uniform(-170.0, 170.0, size=time_bins),
        ],
        axis=1,
    ).astype(np.float32)

    layer = HRTFGainLayer(shape=(36, 1, 8, 2), num_sources=2)
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(dlc)
    actual = torch_layer(torch.tensor(dlc, dtype=torch.float32)).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_hrtfgain_sincos_torch_matches_numpy():
    import torch

    dlc = _make_sincos_dlc(seed=2)
    layer = HRTFGainLayerSinCos(shape=(36, 1, 8, 2), num_sources=2)
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(dlc)
    actual = torch_layer(torch.tensor(dlc, dtype=torch.float32)).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_hrtfmlp_torch_matches_numpy():
    import torch

    dlc = _make_sincos_dlc(seed=3)
    layer = HRTFGainLayerMLP(shape=(8, 2), hidden_units=(12, 8, 6))
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(dlc)
    actual = torch_layer(torch.tensor(dlc, dtype=torch.float32)).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_hrtfmlpreg_torch_matches_numpy():
    import torch

    dlc = _make_sincos_dlc(seed=4)
    layer = HRTFGainLayerMLPReg(shape=(8, 2), hidden_units=(12, 8, 6))
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(dlc)
    actual = torch_layer(torch.tensor(dlc, dtype=torch.float32)).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason="TensorFlow not installed")
def test_distance_attenuation_tf_preserves_batch():
    import tensorflow as tf

    dlc = _make_sincos_dlc_batch(batch=3, time_bins=40, seed=10)
    layer = DistanceAttenuationLayer(dist_atten=6.0, num_sources=2)
    tf_layer = layer.as_tensorflow_layer()

    expected = layer.evaluate(dlc)
    actual = tf_layer(tf.constant(dlc, dtype=tf.float32)).numpy()

    assert actual.shape == expected.shape == (3, 40, 2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason="TensorFlow not installed")
def test_hrtfmlp_tf_preserves_batch_and_matches_numpy():
    import tensorflow as tf

    dlc = _make_sincos_dlc_batch(batch=3, time_bins=40, seed=11)
    layer = HRTFGainLayerMLP(shape=(8, 2), hidden_units=(12, 8, 6))
    tf_layer = layer.as_tensorflow_layer()

    expected = layer.evaluate(dlc)
    actual = tf_layer(tf.constant(dlc, dtype=tf.float32)).numpy()

    assert actual.shape == expected.shape == (3, 40, 32)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason="TensorFlow not installed")
def test_hrtfmlpreg_tf_preserves_batch_and_matches_numpy():
    import tensorflow as tf

    dlc = _make_sincos_dlc_batch(batch=3, time_bins=40, seed=12)
    layer = HRTFGainLayerMLPReg(shape=(8, 2), hidden_units=(12, 8, 6))
    tf_layer = layer.as_tensorflow_layer()

    expected = layer.evaluate(dlc)
    actual = tf_layer(tf.constant(dlc, dtype=tf.float32)).numpy()

    assert actual.shape == expected.shape == (3, 40, 32)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason="TensorFlow not installed")
def test_hrtfgain_sincos_tf_preserves_batch():
    import tensorflow as tf

    dlc = _make_sincos_dlc_batch(batch=3, time_bins=40, seed=13)
    layer = HRTFGainLayerSinCos(shape=(36, 1, 8, 2), num_sources=2)
    tf_layer = layer.as_tensorflow_layer()

    actual = tf_layer(tf.constant(dlc, dtype=tf.float32)).numpy()

    assert actual.shape[0] == 3
    assert actual.shape[1] == 40
