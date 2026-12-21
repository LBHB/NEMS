import math

import numpy as np

from ..base import Backend, FitResults
from nems.models.dataset import DataSet
from nems.models.input_adapter import InputAdapter


class TorchBackend(Backend):
    """PyTorch backend that flexibly builds models from NEMS layers."""

    @classmethod
    def is_available(cls):
        try:
            import torch  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return False, f"PyTorch import failed: {exc}"
        return True, ""

    def _build(
        self,
        data,
        eval_kwargs=None,
        prepared_input=None,
        backend_payload=None,
        **backend_options,
    ):
        """Build a torch graph from NEMS layers using as_torch_layer()."""
        del eval_kwargs, prepared_input
        try:
            import torch
        except Exception as exc:  # noqa: BLE001
            raise ImportError(f"PyTorch backend requires torch: {exc}") from exc

        data_format = getattr(data, 'data_format', None)
        payload_inputs = None
        source = data
        if backend_payload is not None:
            data_format = backend_payload.get('data_format', data_format)
            payload_inputs = backend_payload.get('inputs')
            source = backend_payload.get('source', source)
        if data_format != 'array':
            raise NotImplementedError(
                "TorchBackend currently supports only array-based inputs."
            )

        device = backend_options.get('device', 'cpu')
        dtype = torch.float32

        torch_layers = []
        non_autograd_layers = []
        for layer in self.nems_model.layers:
            if not hasattr(layer, 'as_torch_layer'):
                raise NotImplementedError(
                    f"Layer {layer.__class__.__name__} does not implement "
                    "'as_torch_layer()'. Torch backend cannot build this model."
                )
            torch_layer = layer.as_torch_layer(device=device, dtype=dtype)
            torch_layers.append(torch_layer)
            if not bool(getattr(torch_layer, 'supports_autograd', True)):
                layer_name = layer.name if layer.name is not None else layer.__class__.__name__
                non_autograd_layers.append(layer_name)

        graph = torch.nn.ModuleList(torch_layers).to(device)

        default_input_name = getattr(source, 'input_name', None)
        if isinstance(payload_inputs, dict) and (len(payload_inputs) > 0):
            default_input_name = next(iter(payload_inputs.keys()))
        if default_input_name is None:
            default_input_name = DataSet.default_input

        return {
            'torch': torch,
            'device': device,
            'dtype': dtype,
            'torch_model': graph,
            'nems_layers': list(self.nems_model.layers),
            'torch_layers': torch_layers,
            'default_input_name': default_input_name,
            'non_autograd_layers': non_autograd_layers,
        }

    def _coerce_input_dict(self, payload):
        """Normalize payload to a dictionary of named inputs."""
        if isinstance(payload, dict):
            return payload
        if hasattr(payload, 'inputs') and hasattr(payload, 'data_format'):
            return payload.inputs
        key = self.model.get('default_input_name', DataSet.default_input)
        return {key: payload}

    def _to_tensor_inputs(
        self,
        payload,
        *,
        materialize=False,
        add_sample_axis_if_unbatched=False,
    ):
        """Convert array/tensor/dict input payload to torch tensor dict."""
        torch = self.model['torch']
        device = self.model['device']
        dtype = self.model['dtype']

        model_input = payload
        if hasattr(model_input, 'inputs') and hasattr(model_input, 'data_format'):
            model_input = model_input.inputs

        if not isinstance(model_input, (dict, np.ndarray, torch.Tensor)):
            if not materialize:
                raise ValueError(
                    "TorchBackend requires array/tensor/dict payloads unless "
                    "materialization is explicitly enabled."
                )
            model_input, _ = InputAdapter.materialize_source(
                model_input, include_target=False
            )

        input_dict = self._coerce_input_dict(model_input)

        tensors = {}
        original_ndims = []
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                tensor = value.to(device=device, dtype=dtype)
            else:
                array = np.asarray(value, dtype=np.float32)
                tensor = torch.tensor(array, dtype=dtype, device=device)

            original_ndims.append(tensor.ndim)
            if (tensor.ndim == 2) and add_sample_axis_if_unbatched:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim not in (2, 3):
                raise ValueError(
                    "TorchBackend expects input arrays with shape (time, channels) "
                    "or (samples, time, channels)."
                )
            tensors[key] = tensor

        added_sample_axis = (
            add_sample_axis_if_unbatched
            and (len(original_ndims) > 0)
            and all(ndim == 2 for ndim in original_ndims)
        )
        return tensors, added_sample_axis

    def _to_target_tensor(self, targets):
        """Convert target dict to a torch tensor."""
        torch = self.model['torch']
        device = self.model['device']
        dtype = self.model['dtype']

        if (not isinstance(targets, dict)) or (len(targets) == 0):
            raise ValueError("TorchBackend requires dict-like non-empty targets for fit.")

        target_key = next(iter(targets.keys()))
        target_value = targets[target_key]
        if isinstance(target_value, torch.Tensor):
            y = target_value.to(device=device, dtype=dtype)
        else:
            y = torch.tensor(
                np.asarray(target_value, dtype=np.float32),
                dtype=dtype,
                device=device,
            )

        if y.ndim == 2:
            y = y.unsqueeze(0)
        if y.ndim not in (2, 3):
            raise ValueError(
                "TorchBackend expects target arrays with shape (time, channels) "
                "or (samples, time, channels)."
            )
        return y

    def _resolve_layer_inputs(self, nems_layer, data, last_output):
        """Resolve args/kwargs for one layer from current data map."""
        layer_map = nems_layer.data_map
        arg_keys = list(layer_map.args)
        kwarg_map = dict(layer_map.kwargs)

        if (nems_layer.input is None) and (last_output is None):
            arg_keys = [self.model.get('default_input_name', DataSet.default_input)]

        def _lookup(ref):
            if ref is None:
                if last_output is None:
                    raise ValueError(
                        f"Cannot resolve input for layer '{nems_layer.name}': "
                        "no previous output is available."
                    )
                return last_output
            if ref not in data:
                raise KeyError(
                    f"Missing key '{ref}' required by layer '{nems_layer.name}'. "
                    f"Available keys: {sorted(data.keys())}"
                )
            return data[ref]

        args = []
        for ref in arg_keys:
            if isinstance(ref, list):
                args.append([_lookup(r) for r in ref])
            else:
                args.append(_lookup(ref))

        kwargs = {}
        for key, ref in kwarg_map.items():
            if ref == '_state_name':
                state_key = DataSet.default_state
                if state_key not in data:
                    raise KeyError(
                        f"Layer '{nems_layer.name}' requires state input, "
                        f"but key '{state_key}' is missing."
                    )
                kwargs[key] = data[state_key]
            elif isinstance(ref, list):
                kwargs[key] = [_lookup(r) for r in ref]
            else:
                kwargs[key] = _lookup(ref)

        return args, kwargs

    def _save_layer_outputs(self, nems_layer, layer_output, data, raw_outputs=None):
        """Store layer output tensors by mapped output key."""
        outputs = (
            list(layer_output)
            if isinstance(layer_output, (list, tuple))
            else [layer_output]
        )
        keys = list(getattr(nems_layer.data_map, 'out', []))
        if len(keys) == 0:
            keys = [None] * len(outputs)

        for i, value in enumerate(outputs):
            key = keys[i] if i < len(keys) else None
            if key is not None:
                data[key] = value

            if raw_outputs is not None:
                raw_key = key
                if raw_key is None:
                    raw_key = (
                        nems_layer.name
                        if len(outputs) == 1
                        else f'{nems_layer.name}_{i}'
                    )
                raw_outputs[raw_key] = value

    def _select_final_output(self, data, last_output):
        """Select the model output tensor from execution data."""
        output_name = self.nems_model.output_name or DataSet.default_output
        if output_name in data:
            return data[output_name]

        final_layer = self.model['nems_layers'][-1]
        for key in getattr(final_layer.data_map, 'out', []):
            if (key is not None) and (key in data):
                return data[key]

        if isinstance(last_output, (list, tuple)):
            return last_output[-1]
        return last_output

    def _forward(self, x, raw_output=False):
        """Forward pass through layer graph using data_map routing."""
        torch = self.model['torch']
        device = self.model['device']
        dtype = self.model['dtype']

        input_dict = self._coerce_input_dict(x)
        data = {}
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                data[key] = value.to(device=device, dtype=dtype)
            else:
                data[key] = torch.tensor(
                    np.asarray(value, dtype=np.float32),
                    dtype=dtype,
                    device=device,
                )

        raw_outputs = {} if raw_output else None
        last_output = None
        for nems_layer, torch_layer in zip(
            self.model['nems_layers'], self.model['torch_layers']
        ):
            args, kwargs = self._resolve_layer_inputs(nems_layer, data, last_output)
            if (len(args) == 1) and (len(kwargs) == 0):
                out = torch_layer(args[0])
            else:
                out = torch_layer(*args, **kwargs)
            self._save_layer_outputs(
                nems_layer,
                out,
                data,
                raw_outputs=raw_outputs,
            )
            last_output = out

        final_output = self._select_final_output(data, last_output)
        if raw_output:
            output_name = self.nems_model.output_name or DataSet.default_output
            if output_name not in raw_outputs:
                raw_outputs[output_name] = final_output
            return final_output, raw_outputs
        return final_output

    def _sync_parameters_to_nems(self):
        """Synchronize PyTorch parameters back to NEMS layers."""
        import logging

        logger = logging.getLogger(__name__)
        nems_layers = self.model['nems_layers']
        torch_layers = self.model['torch_layers']

        for layer_idx, (nems_layer, torch_layer) in enumerate(
            zip(nems_layers, torch_layers)
        ):
            param_dict = {}
            nems_param_keys = set(nems_layer.parameters.keys())

            for param_name, param in torch_layer.named_parameters():
                values = param.detach().cpu().numpy()
                if param_name in nems_param_keys:
                    orig_dtype = nems_layer.parameters[param_name].values.dtype
                    values = values.astype(orig_dtype, copy=False)
                param_dict[param_name] = values
                logger.debug(
                    "Layer %s (%s): %s synced from torch, shape=%s, min=%.6f, max=%.6f",
                    layer_idx,
                    nems_layer.__class__.__name__,
                    param_name,
                    values.shape,
                    values.min(),
                    values.max(),
                )

            if hasattr(nems_layer, '_sync_torch_to_nems'):
                param_dict = nems_layer._sync_torch_to_nems(param_dict)
                logger.debug(
                    "Layer %s: Applied _sync_torch_to_nems transformation",
                    layer_idx,
                )

            for param_name, values in param_dict.items():
                if param_name in nems_param_keys:
                    try:
                        nems_layer.parameters[param_name].values = values
                    except Exception as exc:  # noqa: BLE001
                        try:
                            nems_layer.set_parameter_values(
                                {param_name: values}, ignore_bounds=True
                            )
                        except Exception as exc2:  # noqa: BLE001
                            raise ValueError(
                                f"Failed to set parameter '{param_name}' on layer "
                                f"{nems_layer.__class__.__name__}: {exc2}"
                            ) from exc2

    def _fit(
        self,
        data,
        eval_kwargs=None,
        prepared_input=None,
        backend_payload=None,
        cost_function='squared_error',
        epochs=100,
        learning_rate=1e-3,
        early_stopping_delay=20,
        early_stopping_patience=20,
        early_stopping_tolerance=1e-5,
        grad_clipnorm=1.0,
        verbose=1,
        **kwargs,
    ):
        del prepared_input, verbose, kwargs, eval_kwargs

        non_autograd_layers = self.model.get('non_autograd_layers', [])
        if len(non_autograd_layers) > 0:
            raise NotImplementedError(
                "Torch fit does not support numpy-fallback layers without "
                f"autograd support: {non_autograd_layers}. "
                "Use backend='tf' for these layers or implement native "
                "as_torch_layer methods."
            )

        if cost_function not in ('squared_error', 'mse'):
            raise NotImplementedError(
                "TorchBackend currently supports cost_function in "
                "{'squared_error', 'mse'}."
            )

        if backend_payload is None:
            inputs = data.inputs
            targets = data.targets
        else:
            inputs = backend_payload.get('inputs')
            targets = backend_payload.get('targets')
            if inputs is None:
                inputs = data.inputs
            if targets is None:
                targets = data.targets

        if not isinstance(inputs, dict):
            raise ValueError("TorchBackend requires dict-like inputs for fit.")

        x, _ = self._to_tensor_inputs(
            inputs,
            materialize=False,
            add_sample_axis_if_unbatched=True,
        )
        y = self._to_target_tensor(targets)

        torch = self.model['torch']
        graph = self.model['torch_model']

        def _masked_loss(prediction, target):
            finite_mask = torch.isfinite(target)
            if not torch.any(finite_mask):
                raise ValueError(
                    "TorchBackend fit target contains no finite values."
                )
            pred_valid = prediction[finite_mask]
            target_valid = target[finite_mask]
            squared_error = torch.mean((pred_valid - target_valid) ** 2)
            if cost_function == 'mse':
                return squared_error

            denom = torch.mean(target_valid ** 2)
            eps = torch.tensor(1e-6, dtype=prediction.dtype, device=prediction.device)
            return squared_error / (eps + denom)

        initial_parameters = self.nems_model.get_parameter_vector()
        with torch.no_grad():
            pred0 = self._forward(x)
            initial_error = float(_masked_loss(pred0, y).detach().cpu().numpy())

        trainable = [p for p in graph.parameters() if p.requires_grad]
        history = []
        if (len(trainable) > 0) and (epochs > 0):
            optimizer = torch.optim.Adam(trainable, lr=learning_rate)
            best_loss = math.inf
            best_state = None
            no_improve = 0
            tol = float(early_stopping_tolerance)

            for epoch in range(int(epochs)):
                optimizer.zero_grad()
                pred = self._forward(x)
                loss = _masked_loss(pred, y)
                loss.backward()
                if (grad_clipnorm is not None) and (grad_clipnorm > 0):
                    torch.nn.utils.clip_grad_norm_(trainable, grad_clipnorm)
                optimizer.step()

                loss_value = float(loss.detach().cpu().numpy())
                history.append(loss_value)

                if epoch >= int(early_stopping_delay):
                    if (best_loss - loss_value) > tol:
                        best_loss = loss_value
                        best_state = [p.detach().clone() for p in trainable]
                        no_improve = 0
                    else:
                        no_improve += 1
                    if no_improve >= int(early_stopping_patience):
                        break

            if best_state is not None:
                for p, best in zip(trainable, best_state):
                    p.data.copy_(best)

        self._sync_parameters_to_nems()

        final_parameters = self.nems_model.get_parameter_vector()
        with torch.no_grad():
            pred1 = self._forward(x)
            final_error = float(_masked_loss(pred1, y).detach().cpu().numpy())

        return FitResults(
            initial_parameters,
            final_parameters,
            initial_error,
            final_error,
            backend_name='PyTorch',
            misc={'torch_history': history},
        )

    def predict(self, input, batch_size=0, raw_output=False, **eval_kwargs):
        adapter_prebatched = bool(eval_kwargs.pop('_adapter_prebatched', False))
        del eval_kwargs
        torch = self.model['torch']

        x, added_sample_axis = self._to_tensor_inputs(
            input,
            materialize=True,
            add_sample_axis_if_unbatched=((batch_size == 0) and (not adapter_prebatched)),
        )

        def _maybe_squeeze(array):
            if (
                added_sample_axis
                and isinstance(array, np.ndarray)
                and (array.ndim > 0)
                and (array.shape[0] == 1)
            ):
                return array[0]
            return array

        with torch.no_grad():
            if raw_output:
                _, raw_tensors = self._forward(x, raw_output=True)
                return {
                    k: _maybe_squeeze(v.detach().cpu().numpy())
                    for k, v in raw_tensors.items()
                }

            y = self._forward(x)
            prediction = y.detach().cpu().numpy()

        return _maybe_squeeze(prediction)
