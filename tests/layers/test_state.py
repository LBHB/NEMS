import pytest

import numpy as np
import tensorflow as tf
import importlib
from nems.layers.state import StateGain, StateDexp, StateHinge


def test_constructor():
    with pytest.raises(TypeError):
        # Shape has too few dimensions
        sg = StateGain(shape=(1,))
    sg = StateGain(shape=(2,2))


def test_evaluate(spectrogram, state):
    # Don't think anyone would change the output shape to 1, but just incase.
    assert spectrogram.shape[-1] > 1
    fake_weighted = spectrogram[..., :2]  # pretend 2 weighted channels.
    n_states = state.shape[-1]
    sg = StateGain(shape=(n_states, 2))
    out = sg.evaluate(fake_weighted, state)
    assert out.shape == fake_weighted.shape


def test_broadcast(spectrogram, state):
    assert spectrogram.shape[-1] > 1
    fake_weighted = spectrogram[..., :3]
    n_states = state.shape[-1]
    sg = StateGain(shape=(n_states, 1))
    out = sg.evaluate(fake_weighted, state)
    # Second dim of SG is 1, should broadcast to number of input channels.
    assert out.shape == fake_weighted.shape

def test_tf_vs_scipy():
    X=np.random.randn(100,3)
    S2=np.zeros((100,2))
    S2[:,0]=0.5
    S2[50:,1]=1
    S3=np.zeros((100,3))
    S3[:,0]=1
    S3[:,1]=0.5
    S3[50:,2]=1
    sg=StateGain(shape=(3,3))
    sg3=StateGain(shape=(3,3))
    g = np.zeros((3,3))
    g[0,:]=1
    g[1,1]=0.5
    g[2,2]=-0.5
    d = np.zeros((3,3))
    d[0,:]=1
    sg['gain']=g
    sg['offset']=d
    sg3['gain']=g
    sg3['offset']=d
    Y2=sg.evaluate(X, state=S2)
    Y3=sg.evaluate(X, state=S3)

    e2=sg.as_tensorflow_layer(input_shape=[X.shape, S2.shape])
    yt2=e2([X,S2]).numpy()
    e3=sg3.as_tensorflow_layer(input_shape=[X.shape, S3.shape])
    yt3=e3([X,S3]).numpy()
    
    assert np.std(Y2-yt2) < 1e-8
    assert np.std(Y2-Y3) < 1e-8
    assert np.std(Y2-yt3) < 1e-8


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_stategain_torch_vs_numpy(spectrogram, state):
    import torch

    x = spectrogram[:, :2].astype(np.float32)
    s = state.astype(np.float32)
    sg = StateGain(shape=(s.shape[-1], x.shape[-1]))
    tg = sg.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = sg.evaluate(x, s)
    actual = tg(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(s, dtype=torch.float32),
    ).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_statedexp_torch_vs_numpy(spectrogram, state):
    import torch

    x = spectrogram[:, :1].astype(np.float32)
    s = state.astype(np.float32)
    layer = StateDexp(shape=(s.shape[-1], x.shape[-1]))
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    base_g, amp_g, kappa_g, offset_g, base_d, amp_d, kappa_d, offset_d = \
        layer.get_parameter_values()
    n_states = base_g.shape[0]
    s_use = s[..., :n_states]

    state_expanded = np.expand_dims(s_use, axis=-1)
    state_g = np.sum(
        base_g[np.newaxis, ...]
        + amp_g[np.newaxis, ...]
        * np.exp(
            -np.exp(
                -np.exp(kappa_g[np.newaxis, ...])
                * (state_expanded - offset_g[np.newaxis, ...])
            )
        ),
        axis=1,
    )
    state_d = np.sum(
        base_d[np.newaxis, ...]
        + amp_d[np.newaxis, ...]
        * np.exp(
            -np.exp(
                -np.exp(kappa_d[np.newaxis, ...])
                * (state_expanded - offset_d[np.newaxis, ...])
            )
        ),
        axis=1,
    )
    expected = state_g * x + state_d
    actual = torch_layer(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(s, dtype=torch.float32),
    ).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_statehinge_torch_vs_numpy(spectrogram, state):
    import torch

    x = spectrogram[:, :1].astype(np.float32)
    s = state.astype(np.float32)
    layer = StateHinge(shape=(s.shape[-1], x.shape[-1]))
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(x, s)
    actual = torch_layer(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(s, dtype=torch.float32),
    ).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
