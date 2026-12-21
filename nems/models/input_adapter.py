from dataclasses import dataclass

import numpy as np

from nems.models.dataset import DataSet
from nems.models.runtime_data import RuntimeData


@dataclass
class AdaptedInput:
    """Normalized representation of fit-time model inputs.

    This is a migration shim that centralizes input normalization while
    preserving the current DataSet-based runtime behavior.
    """

    data: object
    probe_input: object
    data_format: str
    eval_kwargs: dict
    has_batch_dim: bool = False
    was_unbatched: bool = False
    preserve_batch_chunks: bool = False

    def requires_sample_broadcast(self, batch_size):
        """True if fit flow should broadcast singleton samples before backend."""
        if batch_size == 0:
            return False
        if self.preserve_batch_chunks:
            return False
        return hasattr(self.data, 'as_broadcasted_samples')

    def broadcasted_data(self):
        """Return sample-broadcasted data when supported."""
        data = self.data
        if (
            self.was_unbatched
            and hasattr(data, 'prepend_samples')
            and (not getattr(data, 'has_samples', False))
        ):
            # Convert legacy (time, channels) style arrays to
            # (samples, time, channels) before batch-wise operations.
            data = data.prepend_samples()
        if hasattr(data, 'as_broadcasted_samples'):
            return data.as_broadcasted_samples()
        return data


@dataclass
class AdaptedEvaluateInput:
    """Normalized representation of evaluate-time inputs."""

    input: object
    input_name: object
    has_batch_dim: bool
    was_unbatched: bool


@dataclass
class PreparedInput:
    """Canonical normalized payload for fit/predict/evaluate entrypoints."""

    mode: str
    input: object
    eval_kwargs: dict
    input_name: object = None
    data: object = None
    probe_input: object = None
    data_format: str = 'array'
    has_batch_dim: bool = False
    was_unbatched: bool = False
    preserve_batch_chunks: bool = False
    auto_batched: bool = False

    def requires_sample_broadcast(self, batch_size):
        """True if flow should broadcast singleton samples before backend."""
        if batch_size == 0:
            return False
        if self.preserve_batch_chunks:
            return False
        return hasattr(self.data, 'as_broadcasted_samples')

    def broadcasted_data(self):
        """Return sample-broadcasted data when supported."""
        data = self.data
        if (
            self.was_unbatched
            and hasattr(data, 'prepend_samples')
            and (not getattr(data, 'has_samples', False))
        ):
            # Convert legacy (time, channels) style arrays to
            # (samples, time, channels) before batch-wise operations.
            data = data.prepend_samples()
        if hasattr(data, 'as_broadcasted_samples'):
            return data.as_broadcasted_samples()
        return data

    def to_backend_payload(self, data_override=None):
        """Build a backend-facing payload independent of DataSet internals."""
        source = self.data if data_override is None else data_override
        payload = {
            'mode': self.mode,
            'data_format': self.data_format,
            'source': source,
            'inputs': None,
            'targets': None,
            'input_name': self.input_name,
            'eval_kwargs': dict(self.eval_kwargs),
            'has_batch_dim': self.has_batch_dim,
            'was_unbatched': self.was_unbatched,
            'preserve_batch_chunks': self.preserve_batch_chunks,
        }
        if InputAdapter._is_data_container(source):
            payload['data_format'] = source.data_format
            payload['inputs'] = source.inputs
            payload['targets'] = source.targets
            payload['input_name'] = source.input_name
        return payload


class InputAdapter:
    """Input normalization utilities for Model fit/evaluate/predict flows.

    This adapter allows gradual migration away from direct DataSet
    manipulation in model methods, without breaking current behavior.
    """

    TARGET_KEY_HINTS = ('target', 'resp', 'response', 'y', 'output')
    AUX_INPUT_KEY_HINTS = ('state',)

    @staticmethod
    def _is_torch_backend(backend_name):
        return backend_name in ('torch', 'pytorch')

    @staticmethod
    def _is_data_container(payload):
        return isinstance(payload, (DataSet, RuntimeData))

    @staticmethod
    def concatenate_sample_outputs(data_sets):
        if len(data_sets) == 0:
            return {}
        return type(data_sets[0]).concatenate_sample_outputs(data_sets)

    @classmethod
    def infer_input_name(cls, input, input_name=None):
        """Infer input key when user provides a dict without `input_name`."""
        if (input_name is not None) or (not isinstance(input, dict)):
            return input_name

        keys = list(input.keys())
        if 'input' in input:
            return 'input'
        if len(keys) == 1:
            return keys[0]

        candidates = [
            k for k in keys
            if (k not in cls.TARGET_KEY_HINTS) and (k not in cls.AUX_INPUT_KEY_HINTS)
        ]
        if len(candidates) == 1:
            return candidates[0]
        return input_name

    @classmethod
    def _strip_target_like_keys(cls, input_dict):
        """Drop obvious target keys when building predict/eval inputs."""
        non_target = {
            k: v for k, v in input_dict.items()
            if k not in cls.TARGET_KEY_HINTS
        }
        if len(non_target) > 0:
            return non_target
        return input_dict

    @classmethod
    def for_predict(cls, input, eval_kwargs=None, backend_first=True):
        """Normalize predict-time inputs and kwargs."""
        if eval_kwargs is None:
            eval_kwargs = {}
        else:
            eval_kwargs = dict(eval_kwargs)

        input_name = cls.infer_input_name(input, eval_kwargs.get('input_name'))
        if (input_name is not None) and (eval_kwargs.get('input_name') is None):
            eval_kwargs['input_name'] = input_name

        adapted_input = input
        if isinstance(input, dict) and backend_first:
            if (input_name is not None) and (input_name in input):
                adapted_input = {input_name: input[input_name]}
            else:
                adapted_input = cls._strip_target_like_keys(input)

        return adapted_input, eval_kwargs

    @classmethod
    def _prepend_singleton_batch(cls, payload):
        """Prepend a singleton sample axis to unbatched array-like payloads."""
        if payload is None:
            return payload, False

        if isinstance(payload, dict):
            changed = False
            out = {}
            for k, v in payload.items():
                out_v, did = cls._prepend_singleton_batch(v)
                out[k] = out_v
                changed = changed or did
            return out, changed

        if isinstance(payload, list):
            changed = False
            out = []
            for v in payload:
                out_v, did = cls._prepend_singleton_batch(v)
                out.append(out_v)
                changed = changed or did
            return out, changed

        if isinstance(payload, tuple):
            changed = False
            out = []
            for v in payload:
                out_v, did = cls._prepend_singleton_batch(v)
                out.append(out_v)
                changed = changed or did
            return tuple(out), changed

        ndim = getattr(payload, 'ndim', None)
        if ndim is None:
            try:
                ndim = np.asarray(payload).ndim
            except Exception:  # noqa: BLE001
                ndim = None

        if ndim == 2:
            try:
                return payload[None, ...], True
            except Exception:  # noqa: BLE001
                try:
                    return np.asarray(payload)[None, ...], True
                except Exception:  # noqa: BLE001
                    return payload, False

        return payload, False

    @classmethod
    def squeeze_singleton_batch_outputs(cls, payload):
        """Remove a singleton sample axis from backend outputs when present."""
        if payload is None:
            return None

        if isinstance(payload, dict):
            return {k: cls.squeeze_singleton_batch_outputs(v) for k, v in payload.items()}
        if isinstance(payload, list):
            return [cls.squeeze_singleton_batch_outputs(v) for v in payload]
        if isinstance(payload, tuple):
            return tuple(cls.squeeze_singleton_batch_outputs(v) for v in payload)

        ndim = getattr(payload, 'ndim', None)
        shape = getattr(payload, 'shape', None)
        if (
            (ndim is not None)
            and (shape is not None)
            and (ndim >= 1)
            and (len(shape) >= 1)
            and (shape[0] == 1)
        ):
            try:
                return payload[0]
            except Exception:  # noqa: BLE001
                return payload
        return payload

    @classmethod
    def for_evaluate(cls, input, input_name=None):
        """Normalize evaluate-time inputs."""
        return input, cls.infer_input_name(input, input_name)

    @classmethod
    def for_evaluate_with_metadata(cls, input, input_name=None):
        """Normalize evaluate-time inputs plus batch metadata."""
        inferred_input_name = cls.infer_input_name(input, input_name)
        batch_meta = cls.infer_batch_metadata(
            input, input_name=inferred_input_name, preserve_batch_chunks=False
        )
        return AdaptedEvaluateInput(
            input=input,
            input_name=inferred_input_name,
            has_batch_dim=batch_meta['has_batch_dim'],
            was_unbatched=batch_meta['was_unbatched'],
        )

    @classmethod
    def _detect_data_format(cls, payload, tf_module=None):
        if cls._is_data_container(payload):
            return payload.data_format
        if cls._is_tf_dataset(payload, tf_module):
            return 'tf.data.Dataset'
        if cls._is_tf_sequence(payload, tf_module):
            return 'tf.keras.utils.Sequence'
        if isinstance(payload, (dict, np.ndarray)):
            return 'array'
        return 'fn'

    @classmethod
    def prepare(
        cls,
        mode,
        input,
        *,
        eval_kwargs=None,
        backend_name=None,
        tf_module=None,
        target=None,
        target_name=None,
        prediction_name=None,
        backend_first=True,
        input_name=None,
        state=None,
        state_name=None,
        output_name=None,
        dtype=None,
        prefer_dataset=False,
    ):
        """Canonical input adapter entrypoint for fit/predict/evaluate."""
        if eval_kwargs is None:
            eval_kwargs = {}
        else:
            eval_kwargs = dict(eval_kwargs)

        if mode == 'fit':
            adapted = cls.for_fit(
                input=input,
                target=target,
                target_name=target_name,
                prediction_name=prediction_name,
                eval_kwargs=eval_kwargs,
                backend_name=backend_name,
                tf_module=tf_module,
            )
            return PreparedInput(
                mode='fit',
                input=adapted.probe_input,
                input_name=adapted.eval_kwargs.get('input_name'),
                eval_kwargs=adapted.eval_kwargs,
                data=adapted.data,
                probe_input=adapted.probe_input,
                data_format=adapted.data_format,
                has_batch_dim=adapted.has_batch_dim,
                was_unbatched=adapted.was_unbatched,
                preserve_batch_chunks=adapted.preserve_batch_chunks,
            )

        if mode == 'predict':
            adapted_input, adapted_eval_kwargs = cls.for_predict(
                input,
                eval_kwargs=eval_kwargs,
                backend_first=backend_first,
            )
            inferred_input_name = adapted_eval_kwargs.get('input_name')
            data_format = cls._detect_data_format(adapted_input, tf_module=tf_module)
            preserve_batch_chunks = data_format in (
                'tf.data.Dataset', 'tf.keras.utils.Sequence', 'fn'
            )
            batch_meta = cls.infer_batch_metadata(
                adapted_input,
                input_name=inferred_input_name,
                preserve_batch_chunks=preserve_batch_chunks,
            )
            auto_batched = False
            normalized_input = adapted_input
            # Internal contract for backend-first predict mirrors fit: use
            # batch-first payloads for array/dict inputs, while preserving user
            # shape metadata for squeeze-back at the model boundary.
            if (
                backend_first
                and (data_format == 'array')
                and batch_meta['was_unbatched']
                and (not batch_meta['preserve_batch_chunks'])
            ):
                normalized_input, auto_batched = cls._prepend_singleton_batch(adapted_input)
                if auto_batched:
                    adapted_eval_kwargs['_adapter_prebatched'] = True
            return PreparedInput(
                mode='predict',
                input=normalized_input,
                input_name=inferred_input_name,
                eval_kwargs=adapted_eval_kwargs,
                data=None,
                probe_input=normalized_input,
                data_format=data_format,
                has_batch_dim=batch_meta['has_batch_dim'],
                was_unbatched=batch_meta['was_unbatched'],
                preserve_batch_chunks=batch_meta['preserve_batch_chunks'],
                auto_batched=auto_batched,
            )

        if mode == 'evaluate':
            adapted_eval = cls.for_evaluate_with_metadata(input, input_name=input_name)
            normalized_input = adapted_eval.input
            inferred_input_name = adapted_eval.input_name
            if (inferred_input_name is not None) and (eval_kwargs.get('input_name') is None):
                eval_kwargs['input_name'] = inferred_input_name
            data_format = cls._detect_data_format(normalized_input, tf_module=tf_module)
            preserve_batch_chunks = data_format in (
                'tf.data.Dataset', 'tf.keras.utils.Sequence', 'fn'
            )

            data = None
            if cls._is_data_container(normalized_input):
                data = normalized_input
            elif data_format == 'array':
                container_class = DataSet if prefer_dataset else RuntimeData
                data = container_class(
                    input=normalized_input,
                    state=state,
                    input_name=inferred_input_name,
                    state_name=state_name,
                    output_name=output_name,
                    dtype=dtype,
                )
            elif data_format not in ('tf.data.Dataset', 'tf.keras.utils.Sequence'):
                data_dtype = dtype
                if (data_dtype is None) and (data_format == 'fn'):
                    # fn-style payloads may not expose `.dtype`; avoid relying
                    # on DataSet inference in this compatibility path.
                    data_dtype = np.float32
                data = DataSet(
                    input=normalized_input,
                    state=state,
                    input_name=inferred_input_name,
                    state_name=state_name,
                    output_name=output_name,
                    dtype=data_dtype,
                )

            return PreparedInput(
                mode='evaluate',
                input=normalized_input,
                input_name=inferred_input_name,
                eval_kwargs=eval_kwargs,
                data=data,
                probe_input=normalized_input,
                data_format=data_format,
                has_batch_dim=adapted_eval.has_batch_dim,
                was_unbatched=adapted_eval.was_unbatched,
                preserve_batch_chunks=preserve_batch_chunks,
            )

        raise ValueError(
            f"Unknown adapter mode '{mode}'. Expected one of: fit, predict, evaluate."
        )

    @staticmethod
    def _is_tf_dataset(data, tf_module):
        return (tf_module is not None) and isinstance(data, tf_module.data.Dataset)

    @staticmethod
    def _is_tf_sequence(data, tf_module):
        return (
            (tf_module is not None)
            and isinstance(data, tf_module.keras.utils.Sequence)
        )

    @staticmethod
    def _extract_fit_probe_input(data):
        """Get representative input payload for a single batch/sample."""
        input_keys = getattr(data, 'input_keys', None)
        data_iter = iter(data)
        try:
            slice_data = next(data_iter)
        except StopIteration as exc:
            raise ValueError(
                "Received an empty dataset/sequence for `Model.fit`."
            ) from exc

        if isinstance(slice_data, dict):
            if input_keys is None:
                return slice_data
            return {k: slice_data[k] for k in input_keys}
        if isinstance(slice_data, tuple):
            first = slice_data[0]
            if isinstance(first, dict):
                if input_keys is None:
                    return first
                return {k: first[k] for k in input_keys}
            return first
        return slice_data

    @classmethod
    def _resolve_primary_payload(cls, payload, input_name=None):
        """Get one representative input array/tensor from a payload."""
        if cls._is_data_container(payload):
            data = payload.inputs
            resolved_name = getattr(payload, 'input_name', None)
            if resolved_name in data:
                return data[resolved_name]
            if len(data) == 1:
                return next(iter(data.values()))
            return data

        if isinstance(payload, dict):
            if input_name is None:
                input_name = cls.infer_input_name(payload, input_name)
            if (input_name is not None) and (input_name in payload):
                return payload[input_name]
            filtered = cls._strip_target_like_keys(payload)
            if len(filtered) == 1:
                return next(iter(filtered.values()))
            if len(filtered) > 1:
                return next(iter(filtered.values()))
            if len(payload) > 0:
                return next(iter(payload.values()))
            return None

        return payload

    @classmethod
    def infer_batch_metadata(cls, payload, input_name=None, preserve_batch_chunks=False):
        """Infer minimal batch-shape metadata from model input payload."""
        primary = cls._resolve_primary_payload(payload, input_name=input_name)
        ndim = None
        if primary is not None:
            if hasattr(primary, 'ndim'):
                ndim = int(primary.ndim)
            else:
                try:
                    ndim = int(np.asarray(primary).ndim)
                except Exception:  # noqa: BLE001
                    ndim = None

        has_batch_dim = (ndim is not None) and (ndim >= 3)
        was_unbatched = (ndim == 2)
        return {
            'has_batch_dim': has_batch_dim,
            'was_unbatched': was_unbatched,
            'preserve_batch_chunks': preserve_batch_chunks,
        }

    @staticmethod
    def _as_numpy(array):
        """Convert tensor-like values to numpy arrays."""
        if isinstance(array, np.ndarray):
            return array
        if hasattr(array, 'detach') and hasattr(array, 'cpu'):
            return array.detach().cpu().numpy()
        if hasattr(array, 'numpy') and callable(array.numpy):
            try:
                return array.numpy()
            except Exception:  # noqa: BLE001
                pass
        return np.asarray(array)

    @classmethod
    def _merge_array_batches(cls, batches):
        if len(batches) == 0:
            raise ValueError("Cannot merge zero batches.")
        arrays = [cls._as_numpy(batch) for batch in batches]
        if len(arrays) == 1:
            return arrays[0]

        ndims = {a.ndim for a in arrays}
        if len(ndims) != 1:
            return np.concatenate(arrays, axis=0)

        ndim = arrays[0].ndim
        if ndim == 0:
            return np.stack(arrays, axis=0)
        if ndim == 1:
            return np.concatenate(arrays, axis=0)
        if ndim == 2 and all(a.shape == arrays[0].shape for a in arrays):
            # Indexable generators sometimes yield one sample per batch as
            # (time, channels). Stack these into (samples, time, channels).
            return np.stack(arrays, axis=0)
        return np.concatenate(arrays, axis=0)

    @classmethod
    def _merge_dict_batches(cls, batches):
        if len(batches) == 0:
            raise ValueError("Cannot merge zero dictionary batches.")
        keys = list(batches[0].keys())
        merged = {}
        for key in keys:
            merged[key] = cls._merge_array_batches([batch[key] for batch in batches])
        return merged

    @classmethod
    def _split_batch_input_target(cls, batch):
        """Split a batch payload into `(inputs, targets_or_none)`."""
        if isinstance(batch, tuple):
            if len(batch) == 0:
                raise ValueError("Encountered an empty tuple batch.")
            if len(batch) == 1:
                return batch[0], None
            return batch[0], batch[1]

        if isinstance(batch, list):
            if len(batch) == 0:
                raise ValueError("Encountered an empty list batch.")
            if len(batch) == 1:
                return batch[0], None
            return batch[0], batch[1]

        if isinstance(batch, dict):
            target_candidates = [k for k in batch.keys() if k in cls.TARGET_KEY_HINTS]
            if (len(target_candidates) == 1) and (len(batch) > 1):
                key = target_candidates[0]
                targets = batch[key]
                inputs = {k: v for k, v in batch.items() if k != key}
                return inputs, targets
            return batch, None

        return batch, None

    @classmethod
    def _iter_batches(cls, source):
        if hasattr(source, '__len__') and hasattr(source, '__getitem__'):
            for i in range(len(source)):
                yield source[i]
            return

        if hasattr(source, '__getitem__'):
            i = 0
            while True:
                try:
                    batch = source[i]
                except (IndexError, StopIteration):
                    break
                yield batch
                i += 1
            return

        if hasattr(source, '__iter__'):
            for batch in source:
                yield batch
            return

        raise ValueError(
            "Generator-like input must implement '__getitem__' or '__iter__'."
        )

    @classmethod
    def materialize_source(cls, source, include_target=True):
        """Convert batched sources to array-backed inputs (and targets)."""
        input_batches = []
        target_batches = []
        has_target = False
        for batch in cls._iter_batches(source):
            batch_input, batch_target = cls._split_batch_input_target(batch)
            input_batches.append(batch_input)
            target_batches.append(batch_target)
            has_target = has_target or (batch_target is not None)

        if len(input_batches) == 0:
            raise ValueError("Received an empty generator/dataset input.")

        first_input = input_batches[0]
        if isinstance(first_input, dict):
            merged_input = cls._merge_dict_batches(input_batches)
        elif isinstance(first_input, (list, tuple)):
            input_names = getattr(source, 'input_names', None)
            if (input_names is None) or (len(input_names) != len(first_input)):
                input_names = [f'input_{i}' for i in range(len(first_input))]
            dict_batches = [
                {k: v for k, v in zip(input_names, batch)}
                for batch in input_batches
            ]
            merged_input = cls._merge_dict_batches(dict_batches)
        else:
            merged_input = cls._merge_array_batches(input_batches)

        if not include_target:
            return merged_input, None

        if not has_target:
            return merged_input, None
        if any(batch is None for batch in target_batches):
            raise ValueError(
                "Inconsistent generator batches: some include targets and some do not."
            )

        first_target = target_batches[0]
        if isinstance(first_target, dict):
            merged_target = cls._merge_dict_batches(target_batches)
        else:
            merged_target = cls._merge_array_batches(target_batches)
        return merged_input, merged_target

    @classmethod
    def _materialize_to_dataset(
        cls,
        source,
        target,
        target_name,
        prediction_name,
        eval_kwargs,
    ):
        merged_input, merged_target = cls.materialize_source(
            source, include_target=True
        )
        if target is not None:
            merged_target = target
        data = DataSet(
            merged_input,
            target=merged_target,
            target_name=target_name,
            prediction_name=prediction_name,
            dtype=np.float32,
            **eval_kwargs,
        )
        return data, merged_input

    @classmethod
    def for_fit(
        cls,
        input,
        target,
        target_name,
        prediction_name,
        eval_kwargs,
        backend_name,
        tf_module=None,
    ):
        """Normalize fit inputs to a common structure.

        Parameters mirror relevant `Model.fit` arguments.
        """
        if eval_kwargs is None:
            eval_kwargs = {}
        else:
            eval_kwargs = dict(eval_kwargs)

        generator_source = None

        inferred_input_name = cls.infer_input_name(input, eval_kwargs.get('input_name'))
        if (inferred_input_name is not None) and (eval_kwargs.get('input_name') is None):
            eval_kwargs['input_name'] = inferred_input_name

        # Convenience route: allow a combined input/target dict such as
        # {'stim': X, 'resp': Y} when target is not passed separately.
        if isinstance(input, dict) and (target is None):
            protected_keys = set()
            if eval_kwargs.get('input_name') is not None:
                protected_keys.add(eval_kwargs['input_name'])
            target_candidates = [
                k for k in input.keys()
                if (k in cls.TARGET_KEY_HINTS) and (k not in protected_keys)
            ]
            if (len(target_candidates) == 1) and (len(input) > 1):
                key = target_candidates[0]
                target = input[key]
                input = {k: v for k, v in input.items() if k != key}
                if target_name is None:
                    target_name = key

                inferred_input_name = cls.infer_input_name(
                    input, eval_kwargs.get('input_name')
                )
                if (inferred_input_name is not None) and (eval_kwargs.get('input_name') is None):
                    eval_kwargs['input_name'] = inferred_input_name

        if isinstance(input, DataSet):
            data = input
            probe_input = data.inputs
            if data.data_format == 'fn':
                generator_source = data.inputs.get(data.input_name, None)

        elif cls._is_tf_dataset(input, tf_module):
            if backend_name in ('tf', 'tensorflow'):
                data = input
                data.data_format = 'tf.data.Dataset'
                probe_input = cls._extract_fit_probe_input(input)
            elif cls._is_torch_backend(backend_name):
                data, probe_input = cls._materialize_to_dataset(
                    source=input,
                    target=target,
                    target_name=target_name,
                    prediction_name=prediction_name,
                    eval_kwargs=eval_kwargs,
                )
            else:
                raise ValueError(
                    "tf.data.Dataset input is only supported with backend='tf'."
                )

        elif cls._is_tf_sequence(input, tf_module):
            if backend_name in ('tf', 'tensorflow'):
                data = input
                data.data_format = 'tf.keras.utils.Sequence'
                probe_input = cls._extract_fit_probe_input(input)
            elif cls._is_torch_backend(backend_name):
                data, probe_input = cls._materialize_to_dataset(
                    source=input,
                    target=target,
                    target_name=target_name,
                    prediction_name=prediction_name,
                    eval_kwargs=eval_kwargs,
                )
            else:
                raise ValueError(
                    "tf.keras.utils.Sequence input is only supported with backend='tf'."
                )

        else:
            if isinstance(input, (dict, np.ndarray)):
                data = DataSet(
                    input,
                    target=target,
                    target_name=target_name,
                    prediction_name=prediction_name,
                    **eval_kwargs,
                )
            else:
                # DataSet infers dtype from the first input value. For fn-style
                # generator-like inputs there may be no dtype attribute, so
                # provide a concrete fallback dtype.
                data = DataSet(
                    input,
                    target=target,
                    target_name=target_name,
                    prediction_name=prediction_name,
                    dtype=np.float32,
                    **eval_kwargs,
                )
            probe_input = input
            if data.data_format == 'fn':
                generator_source = input

        if getattr(data, 'data_format', None) == 'fn':
            if generator_source is None:
                raise ValueError(
                    "Could not locate generator source for fn-style fit input."
                )
            if cls._is_torch_backend(backend_name):
                data, probe_input = cls._materialize_to_dataset(
                    source=generator_source,
                    target=target,
                    target_name=target_name,
                    prediction_name=prediction_name,
                    eval_kwargs=eval_kwargs,
                )

            if not hasattr(generator_source, '__getitem__'):
                raise ValueError(
                    "Generator-like fit input must support index access for "
                    "legacy fn flow. Prefer tf.data.Dataset or "
                    "tf.keras.utils.Sequence."
                )
            if getattr(data, 'data_format', None) == 'fn':
                first_batch = generator_source[0]
                probe_input = first_batch[0]

        data_format = getattr(data, 'data_format', 'array')
        preserve_batch_chunks = data_format in (
            'tf.data.Dataset',
            'tf.keras.utils.Sequence',
            'fn',
        )
        # Capture metadata from the user-provided shape before any internal
        # singleton-batch normalization.
        batch_meta = cls.infer_batch_metadata(
            probe_input,
            input_name=eval_kwargs.get('input_name'),
            preserve_batch_chunks=preserve_batch_chunks,
        )

        # Internal contract: array-style fit payloads are batch-first.
        # Convert legacy (T, F) / (T, C) inputs to singleton-batch form
        # once here so all backends see consistent shapes.
        if (
            data_format == 'array'
            and batch_meta['was_unbatched']
            and (not batch_meta['preserve_batch_chunks'])
            and hasattr(data, 'prepend_samples')
        ):
            data = data.prepend_samples()
            probe_input = data.inputs

        return AdaptedInput(
            data=data,
            probe_input=probe_input,
            data_format=data_format,
            eval_kwargs=eval_kwargs,
            has_batch_dim=batch_meta['has_batch_dim'],
            was_unbatched=batch_meta['was_unbatched'],
            preserve_batch_chunks=batch_meta['preserve_batch_chunks'],
        )
