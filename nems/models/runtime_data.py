"""Array-focused runtime data container for model evaluation paths.

This container mirrors a subset of `DataSet` behavior used by evaluate/batch
loops, without carrying legacy fn/tensorflow generator concerns.
"""

import numpy as np

from nems.tools.arrays import broadcast_dicts, concatenate_dicts, apply_to_dict


class RuntimeData:
    """Container for array/dict-based model runtime data."""

    default_input = 'input'
    default_output = 'output'
    default_target = 'target'
    default_state = 'state'

    def __init__(
        self,
        input,
        state=None,
        target=None,
        input_name=None,
        state_name=None,
        output_name=None,
        target_name=None,
        prediction_name=None,
        dtype=None,
        has_samples=False,
        debug_memory=False,
        **kwargs,
    ):
        del kwargs
        names = zip(
            ['input', 'state', 'output', 'target'],
            [input_name, state_name, output_name, target_name],
        )
        for attr, name in names:
            if name is None:
                name = getattr(self, f'default_{attr}')
            setattr(self, f'{attr}_name', name)
        if prediction_name is None:
            prediction_name = self.output_name
        self.prediction_name = prediction_name

        self.has_samples = has_samples
        self.debug_memory = debug_memory
        self.data_format = 'array'
        self.initialize_data(input, state, target)
        if dtype is None:
            self.dtype = list(self.inputs.values())[0].dtype
        else:
            self.dtype = dtype

    @property
    def prediction(self):
        return self.outputs[self.prediction_name]

    @property
    def n_samples(self):
        if self.has_samples:
            return len(list(self.inputs.values())[0])
        return None

    def initialize_data(self, input, state=None, target=None):
        if isinstance(input, dict):
            input_dict = input.copy()
        else:
            input_dict = {self.input_name: input}
        if state is not None:
            input_dict[self.state_name] = state

        if target is None:
            target_dict = {}
        elif isinstance(target, dict):
            target_dict = target.copy()
        else:
            target_dict = {self.target_name: target}
        target_dict = apply_to_dict(
            lambda a: a if a.ndim >= 2 else a[..., np.newaxis],
            target_dict,
            allow_copies=False,
        )

        self.inputs = input_dict
        self.outputs = {}
        self.targets = target_dict

    def save_output(self, keys, output):
        if isinstance(output, (list, tuple)):
            self.outputs.update({k: v for k, v in zip(keys, output) if k is not None})
        elif keys[0] is not None:
            self.outputs[keys[0]] = output
        self.outputs['_last_output'] = output

    def finalize_data(self, final_layer):
        final_output = self.outputs['_last_output']
        if final_layer.output is None:
            final_layer.data_map.map_outputs(final_output, self.output_name)
            self.save_output(final_layer.data_map.out, final_output)
        _ = self.outputs.pop('_last_output')

    def as_broadcasted_samples(self):
        inputs, outputs, targets = [
            broadcast_dicts(d1, d1, debug_memory=self.debug_memory)
            for d1 in [self.inputs, self.outputs, self.targets]
        ]
        inputs, outputs, targets = [
            broadcast_dicts(d1, d2, debug_memory=self.debug_memory)
            for d1, d2 in [
                (inputs, {**outputs, **targets}),
                (outputs, {**inputs, **targets}),
                (targets, {**inputs, **outputs}),
            ]
        ]
        data = self.modified_copy(inputs, outputs, targets)
        data.has_samples = True
        return data

    def _arrays_to_batches(self, data, batch_size):
        if (batch_size is None) and (len(data) > 0):
            batch_size = len(list(data.values())[0])
        return {
            k: np.split(v, np.arange(batch_size, len(v), batch_size))
            for k, v in data.items()
        }

    def as_batches(self, batch_size=None, permute=False):
        d = self.as_broadcasted_samples()
        d.has_samples = True
        batched_inputs, batched_outputs, batched_targets = [
            d._arrays_to_batches(_dict, batch_size)
            for _dict in [d.inputs, d.outputs, d.targets]
        ]
        n_batches = len(list(batched_inputs.values())[0])
        indices = np.arange(n_batches)
        if permute:
            np.random.shuffle(indices)
            raise NotImplementedError("Shuffling batches not implemented yet")
        for i in indices:
            inputs = {k: v[i] for k, v in batched_inputs.items()}
            outputs = {k: v[i] for k, v in batched_outputs.items()}
            targets = {k: v[i] for k, v in batched_targets.items()}
            yield d.modified_copy(inputs, outputs, targets)

    def as_samples(self):
        n_samples = len(list(self.inputs.values())[0])
        s_inputs, s_outputs, s_targets = [
            {k: np.split(v, n_samples) for k, v in d.items()}
            for d in [self.inputs, self.outputs, self.targets]
        ]
        for i in range(n_samples):
            inputs = {k: v[i].squeeze(axis=0) for k, v in s_inputs.items()}
            outputs = {k: v[i].squeeze(axis=0) for k, v in s_outputs.items()}
            targets = {k: v[i].squeeze(axis=0) for k, v in s_targets.items()}
            sample = self.modified_copy(inputs, outputs, targets)
            sample.has_samples = False
            yield sample

    def prepend_samples(self):
        data = self.apply(lambda v: v[np.newaxis, ...], allow_copies=False)
        data.has_samples = True
        return data

    def squeeze_samples(self):
        data = self.apply(lambda v: np.squeeze(v, axis=0), allow_copies=False)
        data.has_samples = False
        return data

    @staticmethod
    def concatenate_sample_outputs(data_sets):
        return concatenate_dicts(*[d.outputs for d in data_sets])

    def modified_copy(self, inputs, outputs, targets):
        data = RuntimeData(
            inputs,
            state=None,
            target=targets,
            input_name=self.input_name,
            state_name=self.state_name,
            output_name=self.output_name,
            target_name=self.target_name,
            prediction_name=self.prediction_name,
            dtype=self.dtype,
            has_samples=self.has_samples,
        )
        data.outputs = outputs
        return data

    def copy(self):
        return self.modified_copy(self.inputs, self.outputs, self.targets)

    def apply(self, fn, *args, allow_copies=False, inplace=False, **kwargs):
        inputs, outputs, targets = [
            apply_to_dict(fn, d, *args, allow_copies=allow_copies, **kwargs)
            for d in [self.inputs, self.outputs, self.targets]
        ]
        if inplace:
            self.inputs = inputs
            self.outputs = outputs
            self.targets = targets
        else:
            return self.modified_copy(inputs, outputs, targets)

    def as_dict(self):
        return {**self.inputs, **self.outputs, **self.targets}

    def __getitem__(self, key):
        return self.as_dict()[key]

    def get(self, key, default):
        return self.as_dict().get(key, default)

    def items(self):
        return self.as_dict().items()

    def __iter__(self):
        return self.as_dict().__iter__()

    def __len__(self):
        return len(self.as_dict())
