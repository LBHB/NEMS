"""Utilities for building torch layers from NEMS layers."""

import numpy as np


class NumpyEvaluateTorchLayer:
    """Torch module fallback that delegates forward pass to Layer.evaluate.

    This fallback enables torch-side predict/evaluate for layers that do not
    yet have a native differentiable torch implementation.

    Notes
    -----
    This wrapper is not differentiable because it executes numpy code inside
    `forward`. Backends should reject using it for gradient-based fitting.
    """

    supports_autograd = False
    uses_numpy_fallback = True

    def __new__(cls, nems_layer, device='cpu', dtype=None):
        import torch

        if dtype is None:
            dtype = torch.float32

        class _Wrapped(torch.nn.Module):
            supports_autograd = False
            uses_numpy_fallback = True

            def __init__(self):
                super().__init__()
                self._nems_layer = nems_layer
                self._device = device
                self._dtype = dtype
                self._parameter_names = []
                for parameter in nems_layer.parameters:
                    name = parameter.name
                    self._parameter_names.append(name)
                    value = np.asarray(parameter.values, dtype=np.float32)
                    tensor = torch.tensor(value, dtype=dtype, device=device)
                    if parameter.is_frozen:
                        self.register_buffer(name, tensor)
                    else:
                        setattr(
                            self,
                            name,
                            torch.nn.Parameter(tensor, requires_grad=True),
                        )

            def _to_numpy(self, value):
                if isinstance(value, torch.Tensor):
                    return value.detach().cpu().numpy()
                if isinstance(value, dict):
                    return {k: self._to_numpy(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [self._to_numpy(v) for v in value]
                if isinstance(value, tuple):
                    return tuple(self._to_numpy(v) for v in value)
                return value

            def _to_tensor(self, value):
                if isinstance(value, np.ndarray):
                    return torch.tensor(value, dtype=self._dtype, device=self._device)
                if isinstance(value, list):
                    return [self._to_tensor(v) for v in value]
                if isinstance(value, tuple):
                    return tuple(self._to_tensor(v) for v in value)
                if isinstance(value, (float, int, np.number)):
                    return torch.tensor(value, dtype=self._dtype, device=self._device)
                return value

            def _sync_module_parameters_to_layer(self):
                updated = {}
                for name in self._parameter_names:
                    tensor = getattr(self, name)
                    if isinstance(tensor, torch.Tensor):
                        updated[name] = tensor.detach().cpu().numpy()
                if len(updated) > 0:
                    self._nems_layer.set_parameter_values(updated, ignore_bounds=True)

            def forward(self, *inputs, **kwargs):
                self._sync_module_parameters_to_layer()
                np_inputs = [self._to_numpy(v) for v in inputs]
                np_kwargs = {k: self._to_numpy(v) for k, v in kwargs.items()}
                output = self._nems_layer.evaluate(*np_inputs, **np_kwargs)
                return self._to_tensor(output)

        return _Wrapped()
