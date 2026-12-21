import pytest
import numpy as np
import importlib

from nems.layers.nonlinearity import (
    DoubleExponential,
    RectifiedLinear,
    Sigmoid,
    Hinge,
)


def test_constructors():
    # dexp
    with pytest.raises(TypeError):
        # No shape specified.
        dexp = DoubleExponential()
    dexp = DoubleExponential(shape=(5,))
    dexp = DoubleExponential(shape=(2,1))

    # ReLU
    with pytest.raises(TypeError):
        # Shape has too few dimensions.
        relu = RectifiedLinear(shape=())
    relu = RectifiedLinear(shape=(1,))
    relu = RectifiedLinear(shape=(1,2,3))

class TestEvaluate:

    def test_dexp1(self, spectrogram):
        dexp = DoubleExponential(shape=(1,))
        out = dexp.evaluate(spectrogram)
        # This should work b/c dexp should broadcast to however many channels
        # spectrogram has. Nonlinearities shouldn't change shape of inputs.
        assert out.shape == spectrogram.shape

    def test_dexp3(self, spectrogram):
        dexp = DoubleExponential(shape=(3,))
        if (spectrogram.shape[-1] == 3) or (spectrogram.shape[-1] == 1):
            out = dexp.evaluate(spectrogram)
            assert out.shape == spectrogram.shape
        else:
            with pytest.raises(ValueError):
                # Can't broadcast unless spectrogram has 1 output channel.
                dexp.evaluate(spectrogram)

    def test_dexp_to_1(self, spectrogram):
        dexp = DoubleExponential(shape=(2,))
        newax = spectrogram[..., np.newaxis]
        out = dexp.evaluate(newax)  # spectrogram should broadcast
        assert out.shape == spectrogram.shape + (2,)

    def test_relu1(self, spectrogram):
        relu = RectifiedLinear(shape=(1,))
        out = relu.evaluate(spectrogram)
        assert out.shape == spectrogram.shape

    def test_relu_multi(self, spectrogram):
        newax = spectrogram[..., np.newaxis]
        relu = RectifiedLinear(shape=(1,3))
        out = relu.evaluate(newax)
        # Multi-dim nonlinearities should also work. ReLU should broadcast to
        # input for 1->spectral, input should broadcast to relu for 1->3.
        assert out.shape == spectrogram.shape + (3,)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_sigmoid_torch_matches_numpy(spectrogram):
    import torch

    x = spectrogram.astype(np.float32)
    layer = Sigmoid(shape=(x.shape[-1],), no_shift=False, no_offset=False, no_gain=False)
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(x)
    actual = torch_layer(torch.tensor(x, dtype=torch.float32)).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_hinge_torch_matches_numpy(spectrogram):
    import torch

    x = spectrogram.astype(np.float32)
    layer = Hinge(shape=(x.shape[-1],))
    torch_layer = layer.as_torch_layer(device='cpu', dtype=torch.float32)

    expected = layer.evaluate(x)
    actual = torch_layer(torch.tensor(x, dtype=torch.float32)).detach().cpu().numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
