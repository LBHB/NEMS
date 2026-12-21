import importlib

import numpy as np
import pytest

from nems.models.dataset import DataSet
from nems.models.input_adapter import InputAdapter
from nems.models.runtime_data import RuntimeData


class _IndexableGenerator:
    def __init__(self, x, y):
        self._x = x
        self._y = y

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self._x, self._y


class _NonIndexableGenerator:
    def __iter__(self):
        yield np.zeros((10, 2)), np.zeros((10, 1))


class _IndexableBatchedGenerator:
    def __init__(self, x, y):
        self._x = x
        self._y = y

    def __len__(self):
        return self._x.shape[0]

    def __getitem__(self, index):
        if index < 0 or index >= self.__len__():
            raise IndexError(index)
        return self._x[index:index + 1], self._y[index:index + 1]


def test_for_fit_array_input(spectrogram, response):
    adapted = InputAdapter.for_fit(
        input=spectrogram,
        target=response,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='scipy',
        tf_module=None,
    )

    assert isinstance(adapted.data, DataSet)
    assert adapted.data.data_format == 'array'
    x = adapted.data.inputs[adapted.data.input_name]
    y = adapted.data.targets[adapted.data.target_name]
    assert adapted.data.has_samples
    assert x.shape == (1, *spectrogram.shape)
    assert y.shape == (1, *response.shape)
    assert isinstance(adapted.probe_input, dict)
    assert adapted.probe_input[adapted.data.input_name].shape == x.shape
    assert adapted.was_unbatched
    assert not adapted.has_batch_dim
    assert not adapted.preserve_batch_chunks
    assert not adapted.requires_sample_broadcast(batch_size=0)
    assert adapted.requires_sample_broadcast(batch_size=None)


def test_for_fit_dict_input(spectrogram, response):
    input_dict = {'stimulus': spectrogram}
    target_dict = {'response': response}

    adapted = InputAdapter.for_fit(
        input=input_dict,
        target=target_dict,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='scipy',
        tf_module=None,
    )

    assert isinstance(adapted.data, DataSet)
    assert adapted.data.data_format == 'array'
    assert adapted.data.has_samples
    assert adapted.data.inputs['stimulus'].shape == (1, *spectrogram.shape)
    assert adapted.data.targets['response'].shape == (1, *response.shape)
    assert adapted.probe_input['stimulus'].shape == (1, *spectrogram.shape)


def test_for_fit_combined_stim_resp_dict(spectrogram, response):
    data_dict = {'stim': spectrogram, 'resp': response}

    adapted = InputAdapter.for_fit(
        input=data_dict,
        target=None,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='scipy',
        tf_module=None,
    )

    assert isinstance(adapted.data, DataSet)
    assert adapted.data.data_format == 'array'
    assert set(adapted.data.inputs.keys()) == {'stim'}
    assert set(adapted.data.targets.keys()) == {'resp'}
    assert adapted.eval_kwargs.get('input_name') == 'stim'
    assert adapted.data.inputs['stim'].shape == (1, *spectrogram.shape)
    assert adapted.data.targets['resp'].shape == (1, *response.shape)
    assert adapted.probe_input['stim'].shape == (1, *spectrogram.shape)


def test_for_fit_indexable_generator_input(spectrogram, response):
    gen = _IndexableGenerator(spectrogram, response)

    adapted = InputAdapter.for_fit(
        input=gen,
        target=None,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='scipy',
        tf_module=None,
    )

    assert isinstance(adapted.data, DataSet)
    assert adapted.data.data_format == 'fn'
    assert adapted.probe_input is spectrogram
    assert adapted.was_unbatched
    assert not adapted.has_batch_dim
    assert adapted.preserve_batch_chunks


def test_for_predict_strips_target_like_keys(spectrogram, response):
    adapted_input, adapted_kwargs = InputAdapter.for_predict(
        {'stim': spectrogram, 'resp': response},
        eval_kwargs={},
        backend_first=True,
    )
    assert adapted_kwargs.get('input_name') == 'stim'
    assert set(adapted_input.keys()) == {'stim'}


def test_prepare_predict_strips_target_like_keys(spectrogram, response):
    prepared = InputAdapter.prepare(
        mode='predict',
        input={'stim': spectrogram, 'resp': response},
        eval_kwargs={},
        backend_first=True,
        tf_module=None,
    )
    assert prepared.mode == 'predict'
    assert prepared.input_name == 'stim'
    assert set(prepared.input.keys()) == {'stim'}
    assert prepared.was_unbatched
    assert prepared.auto_batched
    assert prepared.input['stim'].shape == (1, *spectrogram.shape)
    assert prepared.eval_kwargs.get('_adapter_prebatched') is True


def test_prepare_predict_backend_false_preserves_unbatched_shape(spectrogram, response):
    prepared = InputAdapter.prepare(
        mode='predict',
        input={'stim': spectrogram, 'resp': response},
        eval_kwargs={},
        backend_first=False,
        tf_module=None,
    )
    assert prepared.mode == 'predict'
    assert prepared.input_name == 'stim'
    assert set(prepared.input.keys()) == {'stim', 'resp'}
    assert prepared.was_unbatched
    assert not prepared.auto_batched
    assert prepared.input['stim'].shape == spectrogram.shape
    assert '_adapter_prebatched' not in prepared.eval_kwargs


def test_for_evaluate_infers_input_name_from_dict(spectrogram, response):
    input_dict, input_name = InputAdapter.for_evaluate(
        {'stim': spectrogram, 'resp': response},
        input_name=None,
    )
    assert input_dict.keys() == {'stim', 'resp'}
    assert input_name == 'stim'


def test_prepare_evaluate_builds_dataset(spectrogram, state):
    prepared = InputAdapter.prepare(
        mode='evaluate',
        input=spectrogram,
        state=state,
        input_name=None,
        state_name='state',
        output_name='output',
        dtype=np.float64,
        tf_module=None,
        prefer_dataset=True,
    )
    assert prepared.mode == 'evaluate'
    assert isinstance(prepared.data, DataSet)
    assert prepared.was_unbatched
    assert prepared.data.inputs[prepared.data.input_name].shape == spectrogram.shape
    assert prepared.data.inputs['state'].shape == state.shape


def test_prepare_evaluate_prefers_runtime_data(spectrogram, state):
    prepared = InputAdapter.prepare(
        mode='evaluate',
        input=spectrogram,
        state=state,
        input_name=None,
        state_name='state',
        output_name='output',
        dtype=np.float64,
        tf_module=None,
    )
    assert prepared.mode == 'evaluate'
    assert isinstance(prepared.data, RuntimeData)
    assert prepared.data.inputs[prepared.data.input_name].shape == spectrogram.shape
    assert prepared.data.inputs['state'].shape == state.shape


def test_prepare_evaluate_can_force_dataset(spectrogram):
    prepared = InputAdapter.prepare(
        mode='evaluate',
        input=spectrogram,
        eval_kwargs={},
        dtype=np.float64,
        tf_module=None,
        prefer_dataset=True,
    )
    assert isinstance(prepared.data, DataSet)


def test_for_evaluate_with_metadata_marks_unbatched(spectrogram):
    adapted = InputAdapter.for_evaluate_with_metadata(
        spectrogram,
        input_name=None,
    )
    assert adapted.was_unbatched
    assert not adapted.has_batch_dim


def test_for_fit_non_indexable_generator_raises():
    gen = _NonIndexableGenerator()

    with pytest.raises(ValueError, match='must support index access'):
        InputAdapter.for_fit(
            input=gen,
            target=None,
            target_name=None,
            prediction_name=None,
            eval_kwargs={},
            backend_name='scipy',
            tf_module=None,
        )


def test_materialize_source_indexable_generator(spectrogram_with_samples, response_with_samples):
    gen = _IndexableBatchedGenerator(spectrogram_with_samples, response_with_samples)

    merged_input, merged_target = InputAdapter.materialize_source(gen, include_target=True)

    assert isinstance(merged_input, np.ndarray)
    assert isinstance(merged_target, np.ndarray)
    assert merged_input.shape == spectrogram_with_samples.shape
    assert merged_target.shape == response_with_samples.shape
    np.testing.assert_allclose(merged_input, spectrogram_with_samples)
    np.testing.assert_allclose(merged_target, response_with_samples)


def test_for_fit_torch_materializes_fn_input(spectrogram_with_samples, response_with_samples):
    gen = _IndexableBatchedGenerator(spectrogram_with_samples, response_with_samples)

    adapted = InputAdapter.for_fit(
        input=gen,
        target=None,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='torch',
        tf_module=None,
    )

    assert isinstance(adapted.data, DataSet)
    assert adapted.data.data_format == 'array'
    assert adapted.data.inputs[adapted.data.input_name].shape == spectrogram_with_samples.shape
    assert adapted.data.targets[adapted.data.target_name].shape == response_with_samples.shape
    assert adapted.has_batch_dim
    assert not adapted.was_unbatched
    assert not adapted.preserve_batch_chunks


def test_prepare_fit_returns_canonical_payload(spectrogram, response):
    prepared = InputAdapter.prepare(
        mode='fit',
        input=spectrogram,
        target=response,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='torch',
        tf_module=None,
    )
    assert prepared.mode == 'fit'
    assert isinstance(prepared.data, DataSet)
    assert prepared.data.has_samples
    assert prepared.data.inputs[prepared.data.input_name].shape == (1, *spectrogram.shape)
    assert isinstance(prepared.probe_input, dict)
    assert prepared.was_unbatched


def test_prepared_input_to_backend_payload_has_inputs_targets(spectrogram, response):
    prepared = InputAdapter.prepare(
        mode='fit',
        input=spectrogram,
        target=response,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='torch',
        tf_module=None,
    )
    payload = prepared.to_backend_payload()

    assert payload['mode'] == 'fit'
    assert payload['data_format'] == 'array'
    assert isinstance(payload['inputs'], dict)
    assert isinstance(payload['targets'], dict)
    assert payload['inputs']['input'].shape == (1, *spectrogram.shape)
    assert payload['targets']['target'].shape == (1, *response.shape)


def test_for_fit_array_input_enforces_internal_batch_contract(spectrogram, response):
    adapted = InputAdapter.for_fit(
        input=spectrogram,
        target=response,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='torch',
        tf_module=None,
    )

    x = adapted.data.inputs[adapted.data.input_name]
    y = adapted.data.targets[adapted.data.target_name]
    assert adapted.was_unbatched
    assert not adapted.has_batch_dim
    assert adapted.data.has_samples
    assert x.ndim == 3 and x.shape[0] == 1
    assert y.ndim == 3 and y.shape[0] == 1


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason='TensorFlow not installed')
def test_for_fit_tf_dataset_requires_tf_backend(spectrogram, response):
    import tensorflow as tf

    x = spectrogram[np.newaxis, ...].astype(np.float32)
    y = response[np.newaxis, ...].astype(np.float32)
    dataset = tf.data.Dataset.from_tensor_slices(({'input': x}, y)).batch(1)

    with pytest.raises(ValueError, match="tf.data.Dataset input is only supported with backend='tf'"):
        InputAdapter.for_fit(
            input=dataset,
            target=None,
            target_name=None,
            prediction_name=None,
            eval_kwargs={},
            backend_name='scipy',
            tf_module=tf,
        )


@pytest.mark.skipif(importlib.util.find_spec('tensorflow') is None, reason='TensorFlow not installed')
def test_for_fit_tf_sequence_materializes_for_torch(spectrogram_with_samples, response_with_samples):
    import tensorflow as tf
    from nems.backends.tf.tools import simple_generator

    seq = simple_generator(
        {'input': spectrogram_with_samples.astype(np.float32)},
        response_with_samples.astype(np.float32),
        batch_size=1,
        shuffle=False,
    )
    adapted = InputAdapter.for_fit(
        input=seq,
        target=None,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='torch',
        tf_module=tf,
    )

    assert isinstance(adapted.data, DataSet)
    assert adapted.data.data_format == 'array'
    assert adapted.data.inputs['input'].shape == spectrogram_with_samples.shape
    assert adapted.data.targets[adapted.data.target_name].shape == response_with_samples.shape


def test_broadcasted_data_passthrough(spectrogram, response):
    adapted = InputAdapter.for_fit(
        input=spectrogram[np.newaxis, ...],
        target=response[np.newaxis, ...],
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='scipy',
        tf_module=None,
    )

    broadcasted = adapted.broadcasted_data()
    assert isinstance(broadcasted, DataSet)
    assert broadcasted.has_samples
    assert broadcasted.inputs[broadcasted.input_name].shape[0] == 1


def test_broadcasted_data_prepends_for_unbatched_input(spectrogram, response):
    adapted = InputAdapter.for_fit(
        input=spectrogram,
        target=response,
        target_name=None,
        prediction_name=None,
        eval_kwargs={},
        backend_name='torch',
        tf_module=None,
    )

    broadcasted = adapted.broadcasted_data()
    x = broadcasted.inputs[broadcasted.input_name]
    y = broadcasted.targets[broadcasted.target_name]
    assert x.ndim == 3
    assert y.ndim == 3
    assert x.shape[0] == 1
    assert y.shape[0] == 1
