import importlib

import pytest
import numpy as np

from nems import Model
import nems.models.base as model_base
from nems.backends.base import FitResults
from nems.models.dataset import DataSet
from nems.models.runtime_data import RuntimeData
from nems.layers import (
    WeightChannels,
    FiniteImpulseResponse,
    DoubleExponential,
    ShortTermPlasticity,
)
from nems.layers.base import Layer, Phi


def test_constructor():
    # No required args
    model = Model()
    assert len(model.layers) == 0

    # Should be able to specify name, meta, layers
    layer = WeightChannels(shape=(5,1))
    name = 'test'
    meta = {'testing': 123}
    model2 = Model(layers=[layer], name=name, meta=meta)
    assert model2.layers[0] == layer
    assert model2.name == name
    assert model2.meta == meta


def test_add_layers():
    layers = [WeightChannels(shape=(10,2)), FiniteImpulseResponse(shape=(5,2))]
    model1 = Model(layers=layers)
    model2 = Model()
    model2.add_layers(*layers)
    # same as constructor?
    assert model1 == model2
    # all layers?
    assert len(model2.layers) == 2
    # correct order?
    assert model2.layers[0] == layers[0]
    assert model2.layers[1] == layers[1]


def test_indexing():
    model = Model()
    model.add_layers(
        Layer(name='zero', input='zero'), Layer(name='one', input='one'),
        Layer(name='two', input='two')
    )

    # Index int
    assert model.layers[0].name == 'zero'
    assert model.layers[-1].name == 'two'
    # Multiple ints
    assert model.layers[0, 1][1].name == 'one'
    # String
    assert model.layers['zero'].input == 'zero'
    assert len(model.layers['one', 'two']) == 2
    # Slice
    assert len(model.layers[0:None]) == 3


def test_get_set():
    wc_zero = np.zeros(shape=(5, 3))
    fir_one = np.ones(shape=(10, 3))
    wc = WeightChannels(shape=(5, 3), name='wc')
    fir = FiniteImpulseResponse(shape=(10, 3), name='fir')

    model = Model(layers=[wc, fir]).sample_from_priors()
    values = model.get_parameter_values()
    # Fetching the correct values?
    assert np.allclose(values['wc']['coefficients'],
                       model.layers['wc'].get_parameter_values())
    assert np.allclose(values['fir']['coefficients'],
                       model.layers['fir'].get_parameter_values())

    model.set_parameter_values(
        {'wc': {'coefficients': wc_zero}, 'fir': {'coefficients': fir_one}}
        )
    # Setting correct values?
    assert np.allclose(model.layers['wc'].get_parameter_values(), wc_zero)
    assert np.allclose(model.layers['fir'].get_parameter_values(), fir_one)


class TestEvaluate:

    def test_evaluate(self, spectrogram, state):
        time, spectral = spectrogram.shape
        _, n_states = state.shape
        # Basic sequential model, each layer should pass output to the next one
        # and state should be automatically added to inputs for stategain.
        model = Model.from_keywords(
            f'wc.{spectral}x1-fir.15x1-dexp.1-stategain.{n_states}x1'
            )
        out = model.evaluate(spectrogram, state=state)
        # Should be one output, same number of time bins
        assert out[DataSet.default_output].shape == (time, 1)
        # state kwarg gets mapped automatically since StateGain.input is None.
        assert model.layers[-1].data_map.kwargs == \
            {'state': DataSet.default_state}

    def test_evaluate_batches(self, spectrogram, state_with_samples):
        # Prepend singleton sample axis.
        # This should broadcast to number of state samples.
        spectrogram = spectrogram[np.newaxis, ...]
        spectral = spectrogram.shape[-1]
        samples, time, n_states = state_with_samples.shape
        model = Model.from_keywords(
            f'wc.{spectral}x1-fir.15x1-dexp.1-stategain.{n_states}x1'
            )

        with pytest.raises(Exception):
            # default batch_size=0 not compatible with sample dimension.
            model.evaluate(spectrogram, state=state_with_samples)

        out1 = model.evaluate(spectrogram, state=state_with_samples,
                              batch_size=None)
        assert out1[DataSet.default_output].shape == (samples, time, 1)
        # Even though spectrogram broadcasts, the original shape should be
        # preserved in the output.
        assert out1[DataSet.default_input].shape == (1, time, spectral)

    def test_evaluate_unbatched_with_batch_size_none(self, spectrogram):
        spectral = spectrogram.shape[-1]
        model = Model.from_keywords(f'wc.{spectral}x1-fir.15x1-dexp.1')

        out = model.evaluate(spectrogram, batch_size=None)

        assert out[DataSet.default_input].shape[0] == 1
        assert out[DataSet.default_output].shape[0] == 1

    def test_evaluate_as_dataset_uses_legacy_dataset(self, spectrogram):
        model = Model.from_keywords('wc.18x1')
        out = model.evaluate(spectrogram, as_dataset=True)
        assert isinstance(out, DataSet)

    def test_generate_layer_data_uses_runtime_data_for_arrays(self, spectrogram):
        model = Model.from_keywords('wc.18x1')
        layer_data = next(model.generate_layer_data(spectrogram))
        assert isinstance(layer_data['data'], RuntimeData)


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason="TensorFlow not installed")
def test_generate_layer_data_rejects_tf_dataset(spectrogram):
    import tensorflow as tf

    x = spectrogram[np.newaxis, ...].astype(np.float32)
    dataset = tf.data.Dataset.from_tensor_slices({'input': x}).batch(1)
    model = Model.from_keywords('wc.18x1')

    with pytest.raises(NotImplementedError, match='generate_layer_data does not support'):
        _ = list(model.generate_layer_data(dataset))


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason="TensorFlow not installed")
def test_generate_batch_data_rejects_tf_dataset(spectrogram):
    import tensorflow as tf

    x = spectrogram[np.newaxis, ...].astype(np.float32)
    dataset = tf.data.Dataset.from_tensor_slices({'input': x}).batch(1)
    model = Model.from_keywords('wc.18x1')

    with pytest.raises(NotImplementedError, match='generate_batch_data does not support'):
        _ = list(model.generate_batch_data(dataset, batch_size=None))


# Just for basic syntax. Detailed fit tests should go with backends if testing
# different implementations, layers if testing fit behavior for specific layers.
def test_fit(spectrogram, response, spectrogram_with_samples,
             response_with_samples):
    model = Model.from_keywords(f'wc.18x2-fir.15x2-dexp.1')
    scipy_model = model.fit(
        spectrogram, response, backend='scipy',
        fitter_options={'options': {'ftol': 1e2, 'maxiter': 2}}
        )
    scipy_prediction = scipy_model.predict(spectrogram)
    # This can bee false when broadcasting, but should be true here.
    assert scipy_prediction.shape == response.shape

    scipy_model_b = model.fit(
        spectrogram_with_samples, response_with_samples, backend='scipy',
        batch_size=None, fitter_options={'options': {'ftol': 1e2, 'maxiter': 2}}
        )
    scipy_prediction_b = scipy_model_b.predict(spectrogram_with_samples,
                                               batch_size=None)
    assert scipy_prediction_b.shape == response_with_samples.shape

    # Only test TF fit if installed.
    if importlib.util.find_spec('tensorflow') is not None:
        pass
        # TODO: This doesn't seem to work? Looks like TF might have to be
        #       tested separately due to how graph construction works.
        # tf_model = model.fit(
        #     spectrogram, response, backend='tf',
        #     fitter_options={'epochs': 2, 'early_stopping_tolerance': 1e2}
        # )
        # nems_prediction = tf_model.predict(spectrogram)
        # tf_prediction = tf_model.backend.predict(spectrogram)
        # assert np.allclose(nems_prediction, tf_model, atol=1e-6)
        # assert tf_prediction.shape == scipy_prediction.shape


def test_fit_passes_prepared_payload_to_backend(monkeypatch, spectrogram, response):
    captured = {}

    class DummyBackend:
        @classmethod
        def is_available(cls):
            return True, ""

        def __init__(
            self,
            nems_model,
            data,
            verbose=1,
            eval_kwargs=None,
            prepared_input=None,
            backend_payload=None,
            **backend_options
        ):
            del data, verbose, eval_kwargs, backend_options
            captured['init_prepared'] = prepared_input
            captured['init_backend_payload'] = backend_payload
            self.nems_model = nems_model

        def _fit(
            self,
            data,
            eval_kwargs=None,
            prepared_input=None,
            backend_payload=None,
            **kwargs
        ):
            del data, eval_kwargs, kwargs
            captured['fit_prepared'] = prepared_input
            captured['fit_backend_payload'] = backend_payload
            parameters = self.nems_model.get_parameter_vector()
            return FitResults(
                parameters,
                parameters,
                0.0,
                0.0,
                backend_name='Dummy'
            )

        def predict(self, input, **eval_kwargs):
            del input, eval_kwargs
            return np.zeros_like(response)

    monkeypatch.setattr(model_base, 'get_backend', lambda name: DummyBackend)

    model = Model.from_keywords('wc.18x1')
    _ = model.fit(spectrogram, response, backend='dummy', verbose=0)

    init_prepared = captured['init_prepared']
    fit_prepared = captured['fit_prepared']
    init_payload = captured['init_backend_payload']
    fit_payload = captured['fit_backend_payload']

    assert init_prepared.mode == 'fit'
    assert fit_prepared.mode == 'fit'
    assert init_payload['mode'] == 'fit'
    assert fit_payload['mode'] == 'fit'
    assert init_payload['data_format'] == 'array'
    assert fit_payload['data_format'] == 'array'
    assert isinstance(init_payload['inputs'], dict)
    assert isinstance(fit_payload['targets'], dict)
    assert init_payload['inputs'][DataSet.default_input].shape == spectrogram.shape
    assert fit_payload['targets'][DataSet.default_target].shape == response.shape


def test_fit_accepts_dataset_input(spectrogram, response):
    model = Model.from_keywords(f'wc.18x2-fir.15x2-dexp.1')
    data = DataSet(spectrogram, target=response)
    scipy_model = model.fit(
        data, target=None, backend='scipy',
        fitter_options={'options': {'ftol': 1e2, 'maxiter': 2}}
    )
    prediction = scipy_model.predict(spectrogram)
    if isinstance(prediction, dict):
        prediction = prediction[DataSet.default_output]
    assert prediction.shape == response.shape


def test_predict_prefers_backend_output(spectrogram):
    model = Model.from_keywords('wc.18x1')
    expected_shape = (spectrogram.shape[0], 1)

    class DummyBackend:
        def __init__(self):
            self.calls = 0

        def predict(self, input, **kwargs):
            del input, kwargs
            self.calls += 1
            return np.full(expected_shape, 7.0)

    backend = DummyBackend()
    model.backend = backend

    prediction = model.predict(spectrogram)
    assert backend.calls == 1
    assert prediction.shape == expected_shape
    assert np.all(prediction == 7.0)


def test_predict_backend_receives_adapter_batched_input_and_user_gets_unbatched(spectrogram):
    model = Model.from_keywords('wc.18x1')
    expected = np.full((1, spectrogram.shape[0], 1), 5.0)
    captured = {}

    class DummyBackend:
        def predict(self, input, **kwargs):
            captured['input_type'] = type(input)
            captured['kwargs'] = dict(kwargs)
            captured['input_shape'] = input.shape
            return expected

    model.backend = DummyBackend()
    prediction = model.predict(spectrogram)

    assert captured['input_shape'] == (1, *spectrogram.shape)
    assert captured['kwargs'].get('_adapter_prebatched') is True
    assert prediction.shape == (spectrogram.shape[0], 1)
    assert np.all(prediction == 5.0)


def test_predict_falls_back_to_evaluate_on_backend_error(spectrogram):
    model = Model.from_keywords('wc.18x1')
    expected = model.evaluate(spectrogram, return_full_data=False)

    class BrokenBackend:
        def predict(self, input, **kwargs):
            del input, kwargs
            raise RuntimeError('backend predict failure')

    model.backend = BrokenBackend()
    prediction = model.predict(spectrogram)

    assert np.allclose(prediction, expected)


def test_predict_skips_scipy_backend_alias(spectrogram):
    model = Model.from_keywords('wc.18x1')
    expected = model.evaluate(spectrogram, return_full_data=False)

    class SciPyBackend:
        def __init__(self):
            self.calls = 0

        def predict(self, input, **kwargs):
            del input, kwargs
            self.calls += 1
            return np.full_like(expected, fill_value=11.0)

    backend = SciPyBackend()
    model.backend = backend
    prediction = model.predict(spectrogram)

    assert backend.calls == 0
    assert np.allclose(prediction, expected)


def test_predict_return_raw_uses_backend_dict(spectrogram):
    model = Model.from_keywords('wc.18x1')
    expected = {
        'wc1': np.full((spectrogram.shape[0], 1), 2.0),
        DataSet.default_output: np.full((spectrogram.shape[0], 1), 3.0),
    }

    class DummyBackend:
        def __init__(self):
            self.calls = 0

        def predict(self, input, raw_output=False, **kwargs):
            del input, kwargs
            self.calls += 1
            assert raw_output is True
            return expected

    backend = DummyBackend()
    model.backend = backend
    prediction = model.predict(spectrogram, return_raw=True)

    assert backend.calls == 1
    assert isinstance(prediction, dict)
    assert set(expected.keys()) <= set(prediction.keys())
    assert np.allclose(prediction[DataSet.default_output], expected[DataSet.default_output])


def test_predict_return_raw_without_backend_returns_output_dict(spectrogram):
    model = Model.from_keywords('wc.18x1')
    prediction = model.predict(spectrogram, return_raw=True, backend_first=False)

    assert isinstance(prediction, dict)
    assert DataSet.default_output in prediction
    assert prediction[DataSet.default_output].shape == (spectrogram.shape[0], 1)


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason="TensorFlow not installed")
def test_fit_rejects_tf_dataset_for_non_tf_backend(spectrogram, response):
    import tensorflow as tf

    x = spectrogram[np.newaxis, ...].astype(np.float32)
    y = response[np.newaxis, ...].astype(np.float32)
    dataset = tf.data.Dataset.from_tensor_slices(({"input": x}, y)).batch(1)
    model = Model.from_keywords(f'wc.18x2-fir.15x2-dexp.1')

    with pytest.raises(ValueError, match="tf.data.Dataset input is only supported with backend='tf'"):
        model.fit(
            dataset, target=None, backend='scipy',
            fitter_options={'options': {'ftol': 1e2, 'maxiter': 2}}
        )


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_fit_torch_backend_smoke(spectrogram, response):
    model = Model.from_keywords(f'wc.18x2-fir.15x2-relu.1')
    torch_model = model.fit(
        spectrogram, response, backend='torch',
        fitter_options={'epochs': 3, 'learning_rate': 1e-2}
    )
    assert torch_model.results.backend == 'PyTorch'
    prediction = torch_model.predict(spectrogram)
    if isinstance(prediction, dict):
        prediction = prediction[DataSet.default_output]
    assert prediction.shape == response.shape


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_fit_default_backend_is_torch(spectrogram, response):
    model = Model.from_keywords(f'wc.18x2-fir.15x2-relu.1')
    fitted = model.fit(
        spectrogram,
        response,
        fitter_options={'epochs': 2, 'learning_rate': 1e-2}
    )
    assert fitted.results.backend == 'PyTorch'


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_fit_torch_backend_unbatched_with_batch_size_none(spectrogram, response):
    model = Model.from_keywords(f'wc.18x2-fir.15x2-relu.1')
    torch_model = model.fit(
        spectrogram,
        response,
        backend='torch',
        batch_size=None,
        fitter_options={'epochs': 2, 'learning_rate': 1e-2}
    )
    prediction = torch_model.predict(spectrogram)
    if isinstance(prediction, dict):
        prediction = prediction[DataSet.default_output]
    assert prediction.shape == response.shape


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_fit_torch_backend_syncs_parameters_to_nems(spectrogram, response):
    model = Model.from_keywords(f'wc.18x2-fir.15x2-relu.1')
    torch_model = model.fit(
        spectrogram, response, backend='torch',
        fitter_options={'epochs': 10, 'learning_rate': 1e-2}
    )

    assert torch_model.results.n_parameters_changed > 0

    prediction = torch_model.predict(spectrogram)
    if isinstance(prediction, dict):
        prediction = prediction[DataSet.default_output]

    backend = torch_model.backend
    torch = backend.model['torch']
    x_torch = torch.tensor(
        spectrogram[np.newaxis, ...],
        dtype=backend.model['dtype'],
        device=backend.model['device'],
    )
    with torch.no_grad():
        backend_prediction = backend._forward(x_torch).detach().cpu().numpy()[0]

    assert np.allclose(prediction, backend_prediction, atol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_fit_torch_backend_predict_return_raw(spectrogram, response):
    model = Model.from_keywords(f'wc.18x2-fir.15x2-relu.1')
    torch_model = model.fit(
        spectrogram, response, backend='torch',
        fitter_options={'epochs': 2, 'learning_rate': 1e-2}
    )
    prediction = torch_model.predict(spectrogram, return_raw=True)

    assert isinstance(prediction, dict)
    assert DataSet.default_output in prediction
    assert prediction[DataSet.default_output].shape == response.shape


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_fit_torch_backend_stategain_smoke(spectrogram, response, state):
    model = Model.from_keywords('wc.18x1-stategain.2x1')
    torch_model = model.fit(
        spectrogram,
        response,
        state=state,
        backend='torch',
        fitter_options={'epochs': 2, 'learning_rate': 1e-2},
    )

    prediction = torch_model.predict(
        spectrogram,
        state=state,
        backend_first=False,
    )
    if isinstance(prediction, dict):
        prediction = prediction[DataSet.default_output]
    assert prediction.shape == response.shape


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason="PyTorch not installed")
def test_fit_torch_rejects_numpy_fallback_layers(spectrogram, response, state):
    del response, state

    class PassThroughNoTorch(Layer):
        def initial_parameters(self):
            return Phi()

        def evaluate(self, input):
            return input

    model = Model(layers=[PassThroughNoTorch()])
    with pytest.raises(NotImplementedError, match='numpy-fallback layers'):
        model.fit(
            spectrogram,
            spectrogram,
            backend='torch',
            fitter_options={'epochs': 1, 'learning_rate': 1e-2},
        )


def test_freeze_layers(spectrogram):
    time, spectral = spectrogram.shape
    wc = WeightChannels(shape=(spectral, 3))
    fir = FiniteImpulseResponse(shape=(15, 3, 1))
    dexp = DoubleExponential(shape=(1,))

    model = Model(layers=[wc, fir, dexp])
    p_count = model.parameter_count
    assert p_count == (wc.parameter_count + fir.parameter_count
                       + dexp.parameter_count)
    assert p_count == spectral*3 + 15*3 + 4
    p_info = model.parameter_info
    assert p_info['model']['frozen'] == 0
    assert p_info['model']['unfrozen'] == p_count

    out = model.predict(spectrogram)
    model.freeze_layers()
    frozen_out = model.predict(spectrogram)
    # Total count shouldn't change.
    # Frozen/unfrozen counts should.
    assert model.parameter_count == p_count
    assert model.parameter_info['model']['frozen'] == p_count
    assert model.parameter_info['model']['unfrozen'] == 0
    # Parameter vector should not include frozen parameters.
    assert len(model.get_parameter_vector(as_list=True)) == 0
    # Evaluation shouldn't change.
    assert np.allclose(out, frozen_out)

    model.unfreeze_layers()
    unfrozen_out = model.predict(spectrogram)
    # Total count shouldn't change.
    # Frozen/unfrozen counts should.
    assert model.parameter_count == p_count
    assert model.parameter_info['model']['frozen'] == 0
    assert model.parameter_info['model']['unfrozen'] == p_count
    # Parameter vector should include everything again.
    assert len(model.get_parameter_vector(as_list=True)) == p_count
    # Evaluation shouldn't change.
    assert np.allclose(out, unfrozen_out)


def test_frozen_bounds():
    # Relu.1 has 3 frozen (permanent) parameters by default
    model = Model.from_keywords(f'wc.18x4-fir.15x4-relu.1')
    p_info = model.parameter_info
    relu_key = [k for k in p_info.keys() if k.startswith('relu')][0]
    assert p_info[relu_key]['frozen'] == 3
    assert len(model.get_parameter_vector(as_list=True)) == \
        model.parameter_count - 3
    assert len(model.get_bounds_vector()) == \
        model.parameter_count - 3

def test_insert_layers():
    layers = [WeightChannels(shape=(10,2)), FiniteImpulseResponse(shape=(5,2))]
    model1 = Model(layers=layers)
    model2 = Model()
    model2.add_layers(*layers)
    # same as constructor?
    assert model1 == model2
    # all layers?
    assert len(model2.layers) == 2
    # correct order?
    assert model2.layers[0] == layers[0]
    assert model2.layers[1] == layers[1]

    layers.insert(1, WeightChannels(shape=(5,2)))
    model2.insert_layers(1, layers[1])
    
    assert model2.layers[0] == layers[0]
    assert model2.layers[1] == layers[1]
    assert model2.layers[2] == layers[2]

def test_insert_layer_keyerror():
    with pytest.raises(TypeError, match="An Index integer value must be provided as the first argument"):
        layers = [FiniteImpulseResponse(shape=(5,2))]
        model = Model(layers=[WeightChannels(shape=(10,2))])
        model.insert_layers(layers)

def test_insert_layer_valueerror():
    with pytest.raises(ValueError, match="Index value out of range"):
        layers = [FiniteImpulseResponse(shape=(5,2))]
        model = Model(layers=[WeightChannels(shape=(10,2))])
        model.insert_layers(2, layers)
