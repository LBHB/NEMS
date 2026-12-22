import pytest

import numpy as np
import tensorflow as tf
from nems.layers.state import StateDexp, StateGain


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


# [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: StateDexp fix | date: 2026-12-21]
@pytest.mark.parametrize('n_outputs,n_inputs,per_channel,dtype', [
    (4, 4, False, np.float64), (4, 4, False, np.float32), (1, 4, False, np.float64),
    (1, 1, False, np.float64), (1, 1, True, np.float64)])
def test_state_dexp(n_outputs, n_inputs, per_channel, dtype):
    rng = np.random.default_rng(0)
    x, state = rng.random((50, n_inputs)).astype(dtype), rng.random((50, 3)).astype(dtype)
    layer = StateDexp(shape=(3, n_outputs), per_channel=per_channel)
    p = {k: rng.normal(size=(3, n_outputs)) for k in layer.parameters.keys()}
    layer.set_parameter_values(p, ignore_bounds=True)

    def dexp(which):
        base, amp, kappa, offset = [p[f'{k}_{which}'] for k in ('base', 'amp', 'kappa', 'offset')]
        y = base + amp * np.exp(-np.exp(-np.exp(kappa) * (state[..., None] - offset)))
        return y[..., 0] if per_channel else y.sum(axis=1)

    np.testing.assert_allclose(layer.evaluate(x, state), dexp('g') * x + dexp('d'), rtol=1e-5)
# [AGENT EDIT END]
