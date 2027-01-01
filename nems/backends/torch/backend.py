# [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
"""PyTorch backend. Follows `nems.backends.tf.backend` closely, so that both
give similar fits from the same initial parameters and fitter options."""

import copy
import logging
import time

import numpy as np
import torch

from ..base import Backend, FitResults
from .cost import get_cost

log = logging.getLogger(__name__)


def parse_regularizer(reg):
    """Convert Layer.regularizer string to (l1, l2) weights.

    'l2:4' -> l2 = 1e-4, 'l1l2:3:4' -> l1 = 1e-3, l2 = 1e-4. Same syntax and
    defaults as the TF backend. 'l2n:4' etc. return (l1, l2, True): penalty per
    output channel (divided by the size of each weight's last axis).
    """
    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: l2n/l1n/l1l2n -> (l1, l2, True): penalty divided by output channels (last axis), as in the tf backend | date: 2026-12-21]
    kind = reg.split(':')[0]
    if kind in ('l2n', 'l1n', 'l1l2n'):
        l1, l2 = parse_regularizer(kind[:-1] + reg[len(kind):])
        return l1, l2, True
    # [AGENT EDIT END]
    ops = reg.split(':')[1:]
    p, p2 = 0.001, 0.001
    if len(ops) >= 2:
        p2 = 10 ** (-float(ops[1].replace('d', '.')))
    if len(ops) >= 1:
        p = 10 ** (-float(ops[0].replace('d', '.')))
    elif len(reg) > 2 and not reg.startswith('l1l2'):
        p = 10 ** (-float(reg[2:].replace('d', '.')))

    if reg.startswith('l1l2'):
        return p, p2
    elif reg.startswith('l2'):
        return 0., p
    elif reg.startswith('l1'):
        return p, 0.
    raise ValueError(f"Unknown regularizer {reg}")


class Adam:
    """Adam with the same update as Keras (epsilon is added before bias
    correction), and Keras' `clipnorm`: each parameter is clipped separately.

    Used instead of `torch.optim.Adam` because creating any torch.optim
    optimizer imports torch._dynamo and, if installed, triton. That crashes
    python ("free(): invalid pointer") if TensorFlow was imported first.
    """

    def __init__(self, params, learning_rate, clipnorm=None,
                 beta_1=0.9, beta_2=0.999, epsilon=1e-7):
        self.params = [p for p in params if p.requires_grad]
        self.learning_rate = learning_rate
        self.clipnorm = clipnorm
        self.beta_1, self.beta_2, self.epsilon = beta_1, beta_2, epsilon
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self, loss):
        """Update parameters using the gradient of `loss`."""
        if not self.params or not loss.requires_grad:
            return
        with torch.enable_grad():
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
        used = [i for i, g in enumerate(grads) if g is not None]
        if not used:
            return
        grads = [grads[i] for i in used]
        params, m, v = [[x[i] for i in used] for x in (self.params, self.m, self.v)]

        if self.clipnorm:
            norms = torch._foreach_norm(grads)
            grads = torch._foreach_mul(
                grads, [self.clipnorm / n.clamp(min=self.clipnorm) for n in norms])

        self.t += 1
        rate = (self.learning_rate * (1 - self.beta_2 ** self.t) ** 0.5
                / (1 - self.beta_1 ** self.t))
        torch._foreach_lerp_(m, grads, 1 - self.beta_1)
        torch._foreach_mul_(v, self.beta_2)
        torch._foreach_addcmul_(v, grads, grads, 1 - self.beta_2)
        denom = torch._foreach_sqrt(v)
        torch._foreach_add_(denom, self.epsilon)
        torch._foreach_addcdiv_(params, m, denom, -rate)


class TorchModel(torch.nn.Module):
    """Torch equivalent of a NEMS Model, routing data between layers by name."""

    def __init__(self, nems_model, input_names):
        super().__init__()
        self.input_names = list(input_names)
        self.layers = torch.nn.ModuleList()
        self.data_keys = []    # per layer: input names (None: previous output)
        self.output_keys = []  # per layer: output names (None: don't save)
        for layer in nems_model.layers:
            kwargs = {}
            if layer.regularizer is not None:
                kwargs['regularizer'] = parse_regularizer(layer.regularizer)
                log.info(f"Applying regularizer {layer.regularizer} "
                         f"(l1, l2)={kwargs['regularizer']} to {layer.name}")
            self.layers.append(layer.as_torch_layer(**kwargs))
            layer_map = layer.data_map
            keys = []
            for k in layer_map.args + list(layer_map.kwargs.values()):
                keys.extend(k if isinstance(k, (list, tuple)) else [k])
            self.data_keys.append(keys)
            self.output_keys.append(list(layer_map.out))

    def as_input_dict(self, inputs):
        """Label inputs. Lists must be in the same order as `input_names`."""
        if isinstance(inputs, dict):
            return dict(inputs)
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]
        if len(inputs) != len(self.input_names):
            raise ValueError(f"Expected {len(self.input_names)} inputs "
                             f"({self.input_names}), got {len(inputs)}.")
        return dict(zip(self.input_names, inputs))

    def forward(self, inputs, layer_hook=None):
        """Evaluate all layers.

        Parameters
        ----------
        inputs : dict, list or tensor. Shape of each: (batch, time, ...)
        layer_hook : callable; optional.
            Called as `layer_hook(index, output)` after each layer. If it
            returns something, that replaces the layer's output.
        """
        data = self.as_input_dict(inputs)
        last = None
        for i, (layer, keys, out_keys) in enumerate(
                zip(self.layers, self.data_keys, self.output_keys)):
            last = layer(*[last if k is None else data[k] for k in keys])
            if layer_hook is not None:
                replacement = layer_hook(i, last)
                if replacement is not None:
                    last = replacement
            if isinstance(last, (list, tuple)):
                values = last
            else:
                values = [last] * len(out_keys)
            data.update({k: v for k, v in zip(out_keys, values) if k is not None})

        return last[-1] if isinstance(last, (list, tuple)) else last

    def regularization_loss(self):
        """Sum of layer penalties, or None if there aren't any."""
        terms = [layer.regularization_loss() for layer in self.layers]
        terms = [t for t in terms if t is not None]
        return sum(terms) if terms else None

    def apply_constraints(self):
        for layer in self.layers:
            layer.apply_constraints()


class TorchBackend(Backend):

    def __init__(self, nems_model, data, verbose=1, eval_kwargs=None, **backend_options):
        # Same as TF: fit in single precision.
        nems_model.set_dtype(np.float32)
        super().__init__(nems_model, data, verbose=verbose,
                         eval_kwargs=eval_kwargs, **backend_options)

    def _build(self, data, eval_kwargs=None, device=None):
        """Build a torch Module equivalent to `self.nems_model`.

        Parameters
        ----------
        data : DataSet
        eval_kwargs : dict
        device : str or torch.device; optional.
            Default: 'cuda' if available, otherwise 'cpu'.

        Returns
        -------
        TorchModel

        Notes
        -----
        All Layers in the NEMS Model must implement `as_torch_layer`.

        """
        if data.data_format != 'array':
            raise NotImplementedError(
                f"The torch backend only supports array data, not {data.data_format}. "
                "Use batch_size to fit arrays in batches.")
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.dtype = torch.float32

        model = TorchModel(self.nems_model, data.inputs.keys()).to(self.device)
        model.eval()
        if self.verbose:
            log.info(f'Torch model: {self.nems_model.name} (device: {self.device})')
            log.info(f'  {"Layer":<26s} {"Shape":<14s} {"Total":>8s} {"Trainable":>10s} {"Frozen":>8s}')
            log.info(f'  {"=" * 70}')
            for layer, nems_layer in zip(model.layers, self.nems_model.layers):
                trainable = sum(p.numel() for p in layer.parameters())
                frozen = sum(b.numel() for b in layer.buffers())
                log.info(f'  {nems_layer.name:<26s} {str(nems_layer.shape):<14s} '
                         f'{trainable + frozen:>8d} {trainable:>10d} {frozen:>8d}')
            log.info(f'  {"=" * 70}')
        return model

    def _as_tensor(self, x, device=None):
        if not isinstance(x, torch.Tensor):
            # torch can't wrap negative strides or read-only arrays safely.
            x = torch.from_numpy(np.array(x, dtype=np.float32))
        return x.to(device=device or self.device, dtype=self.dtype)

    def _to_device_if_fits(self, *tensor_dicts):
        """Move whole datasets to the GPU if they use < 1/4 of free memory.
        Otherwise they stay in CPU memory and are copied batch by batch."""
        if self.device.type != 'cuda':
            return tensor_dicts
        size = sum(v.element_size() * v.nelement() for d in tensor_dicts for v in d.values())
        free, _ = torch.cuda.mem_get_info(self.device)
        if size > free / 4:
            log.info(f"Data ({size / 1e9:.1f} GB) kept in CPU memory")
            return tensor_dicts
        return tuple({k: v.to(self.device) for k, v in d.items()} for d in tensor_dicts)

    def _batches(self, data, batch_size, shuffle=False):
        """Yield (inputs, target) on `self.device`. data includes '_target'."""
        n = data['_target'].shape[0]
        # numpy RNG, so that np.random.seed gives the same batches as TF.
        idx = np.random.permutation(n) if shuffle else None
        for start in range(0, n, batch_size):
            if shuffle:
                sl = torch.from_numpy(idx[start:start + batch_size]).to(data['_target'].device)
            else:
                sl = slice(start, start + batch_size)
            batch = {k: v[sl].to(self.device) for k, v in data.items()}
            target = batch.pop('_target')
            yield batch, target

    def _fit(self, data, eval_kwargs=None, cost_function='squared_error',
             epochs=1000, learning_rate=0.001, early_stopping_delay=100,
             early_stopping_patience=150, early_stopping_tolerance=5e-4,
             validation_split=0.0, validation_data=None, shuffle=False, verbose=1,
             grad_clipnorm=1.0, fit_algorithm=None, **kwargs):
        """Optimize `TorchBackend.nems_model` with Adam.

        Options and defaults match `TensorFlowBackend._fit`; see there for
        details.

        Parameters
        ----------
        data : DataSet
            Model inputs, outputs and targets.
        eval_kwargs : dict
            Keyword arguments for `nems_model.evaluate`.
        cost_function : str or function; default='squared_error'
            If str, replaced with `nems.backends.torch.cost.get_cost(str)`.
            If function, should accept (response, prediction) tensors and
            return a scalar tensor.
        epochs : int
        learning_rate : float
        early_stopping_delay : int
            Number of epochs before early stopping criteria are used.
        early_stopping_patience : int
            Number of epochs to continue without improvement.
        early_stopping_tolerance : float
            Minimum decrease in error considered an improvement. 0 disables
            early stopping.
        validation_split : float
            Fraction of samples (from the end) held out for early stopping.
        validation_data : tuple of (input, target); optional.
            Overrides `validation_split`.
        shuffle : bool
            Shuffle samples between epochs.
        grad_clipnorm : float or None
            Maximum gradient norm of each parameter array.
        fit_algorithm : None
            Only the default is supported.

        Returns
        -------
        FitResults

        """
        log.info("Starting torch.backend.fit...")
        if fit_algorithm is not None:
            raise ValueError(f"Unknown torch fit_algorithm {fit_algorithm}")
        if kwargs:
            log.warning(f"Torch backend ignoring unrecognized fitter_options: {list(kwargs.keys())}")
        if validation_split > 0 and validation_data is not None:
            log.warning("Both validation_split and validation_data are specified. "
                        "validation_data will be used for early stopping")
        if len(data.targets) != 1:
            raise NotImplementedError("Exactly one target is required.")
        if isinstance(cost_function, str):
            log.info(f"Cost function: {cost_function}")
            cost_function = get_cost(cost_function)

        batch_size = (eval_kwargs or {}).get('batch_size', 0)
        if batch_size == 0:
            data = data.prepend_samples()
            batch_size = None

        def as_dataset(inputs, target):
            if not isinstance(inputs, dict):
                inputs = {self.model.input_names[0]: inputs}
            d = {k: self._as_tensor(v, 'cpu') for k, v in inputs.items()}
            d['_target'] = self._as_tensor(target, 'cpu')
            return d

        train = as_dataset(data.inputs, list(data.targets.values())[0])
        n_samples = train['_target'].shape[0]
        batch_size = min(batch_size or 32, n_samples)
        val = None
        if validation_data is not None:
            val = as_dataset(*validation_data)
        elif validation_split > 0:
            split_idx = int(n_samples * (1 - validation_split))
            if split_idx == 0:
                raise ValueError(f"validation_split={validation_split} leaves no training data: "
                                 f"only {n_samples} sample(s).")
            val = {k: v[split_idx:] for k, v in train.items()}
            train = {k: v[:split_idx] for k, v in train.items()}
        loss_name = 'loss' if val is None else 'val_loss'
        log.info(f"Training: {len(train['_target'])} samples, "
                 f"val: {0 if val is None else len(val['_target'])}, batch_size={batch_size}")
        if val is None:
            train, = self._to_device_if_fits(train)
        else:
            train, val = self._to_device_if_fits(train, val)

        model = self.model
        initial_parameters = self.nems_model.get_parameter_vector()

        def batch_loss(x, y):
            loss = cost_function(y, model(x)).mean()
            reg = model.regularization_loss()
            return loss if reg is None else loss + reg

        def run_epoch(dataset, step=None, shuffle=False):
            """Sample-weighted mean loss. `step(loss)` updates parameters."""
            total, n = 0., 0
            for x, y in self._batches(dataset, batch_size, shuffle):
                loss = batch_loss(x, y)
                if step is not None:
                    step(loss)
                # Accumulate on the GPU: reading each batch would stall it.
                total = total + loss.detach() * y.shape[0]
                n += y.shape[0]
            return float(total) / max(n, 1)

        optimizer = Adam(model.parameters(), learning_rate, clipnorm=grad_clipnorm)

        def train_step(loss):
            optimizer.step(loss)
            model.apply_constraints()

        def get_weights():
            return copy.deepcopy(model.state_dict())

        model.eval()
        with torch.no_grad():
            initial_error = np.array([run_epoch(train)])
        log.info(f"Init loss: {initial_error[0]:.3f}, tol: {early_stopping_tolerance}, "
                 f"learning_rate: {learning_rate}")
        log.info(f"  shuffle: {shuffle}, grad_clipnorm: {grad_clipnorm}, "
                 f"early_stopping_delay: {early_stopping_delay}, "
                 f"early_stopping_patience: {early_stopping_patience}")

        history = {'loss': []}
        if val is not None:
            history['val_loss'] = []
        best_loss = np.inf
        best_weights = get_weights()
        patience_count = 0
        leading_zeros = int(np.log10(max(epochs, 1))) + 1
        start_time = time.time()
        epoch = -1

        for epoch in range(epochs):
            model.train()
            history['loss'].append(run_epoch(train, train_step, shuffle))
            model.eval()
            if val is not None:
                with torch.no_grad():
                    history['val_loss'].append(run_epoch(val))
            monitor = history[loss_name][-1]

            if epoch % 50 == 0:
                info = f"Epoch {epoch:0>{leading_zeros}}/{epochs} T: {time.time() - start_time:.2f} s"
                log.info(info + ''.join(f' - {k}: {v[-1]:.4e}' for k, v in history.items()))

            if not np.isfinite(monitor):
                log.info(f'Epoch {epoch}: NaN/Inf {loss_name}, restoring best weights')
                model.load_state_dict(best_weights)
                break

            # Nothing is tracked during the delay, so the first epoch after it
            # always sets the baseline (as for TF).
            if epoch >= early_stopping_delay and early_stopping_tolerance != 0:
                if monitor < best_loss - early_stopping_tolerance:
                    best_loss = monitor
                    best_weights = get_weights()
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= early_stopping_patience:
                        log.info(f'Early stopping at epoch {epoch}')
                        model.load_state_dict(best_weights)
                        break

        # Save weights back to NEMS model
        for nems_layer, torch_layer in zip(self.nems_model.layers, model.layers):
            nems_layer.set_parameter_values(torch_layer.weights_to_values(),
                                            ignore_bounds=True)

        final_parameters = self.nems_model.get_parameter_vector()
        final_error = np.nanmin(history[loss_name]) if epochs > 0 else initial_error[0]
        elapsed = time.time() - start_time
        log.info(f'Final loss: {final_error:.4f} ({int(elapsed//60)}m {int(elapsed%60)}s, '
                 f'{epoch+1} epochs)')
        return FitResults(
            initial_parameters, final_parameters, initial_error, final_error,
            backend_name='PyTorch', misc={'PyTorch History': history}
        )

    def predict(self, input, batch_size=0, **eval_kwargs):
        """Get output of `TorchBackend.model` given `input`.

        Parameters
        ----------
        input : ndarray, list of ndarray, or dict of ndarray.
        batch_size : int or None; default=0.
            If 0, inputs have no sample dimension, so add one. If None, use
            batches of 32 samples.
        eval_kwargs : dict
            Silently ignored.

        Returns
        -------
        np.ndarray, with a leading sample dimension.

        """
        data = {k: self._as_tensor(v, 'cpu')
                for k, v in self.model.as_input_dict(input).items()}
        if batch_size == 0:
            data = {k: v[None] for k, v in data.items()}
        batch_size = batch_size or 32
        n = len(next(iter(data.values())))
        self.model.eval()
        with torch.no_grad():
            return np.concatenate([
                self.model({k: v[i:i+batch_size].to(self.device) for k, v in data.items()}
                           ).cpu().numpy()
                for i in range(0, n, batch_size)
            ])

    def evaluate_all_layers(self, input):
        """Get outputs of every layer that saves them, as {name: ndarray}."""
        data = {k: self._as_tensor(v) for k, v in self.model.as_input_dict(input).items()}
        if next(iter(data.values())).ndim == 2:
            data = {k: v[None] for k, v in data.items()}
        outputs = {}

        def save(i, output):
            values = output if isinstance(output, (list, tuple)) else [output]
            for k, v in zip(self.model.output_keys[i], values):
                if k is not None:
                    outputs[k] = np.squeeze(v.cpu().numpy())

        self.model.eval()
        with torch.no_grad():
            self.model(data, layer_hook=save)
        return outputs

    def get_jacobian_batch(self, input, out_channels=0, target_layer=None,
                           time_index=-1):
        """Get jacobians for several segments of input and output channels.

        Parameters
        ----------
        input : dict, list, or array. Shape of each: (segments, time, ...)
        out_channels : int or list of int
        target_layer : str; optional.
            Differentiate with respect to the output of this layer instead of
            the inputs.
        time_index : int; default=-1.
            Output time bin to differentiate.

        Returns
        -------
        list of tensor (CPU), one per input (or only one for `target_layer`),
            with shape (out_channels, segments, time, ...)

        """
        inputs = {k: self._as_tensor(v) for k, v in self.model.as_input_dict(input).items()}
        chans = torch.as_tensor(np.atleast_1d(out_channels).astype(np.int64),
                                device=self.device)
        n_chan, n_seg = len(chans), len(next(iter(inputs.values())))

        # One copy of the segments per output channel. Samples are independent,
        # so a single backward pass through the summed outputs gives them all.
        inputs = {k: v.repeat_interleave(n_chan, dim=0).requires_grad_(target_layer is None)
                  for k, v in inputs.items()}
        wrt = list(inputs.values())
        hook = None
        if target_layer is not None:
            names = [layer.nems_name for layer in self.model.layers]
            if target_layer not in names:
                raise ValueError(f"Layer '{target_layer}' not found in model. "
                                 f"Available layers: {names}")
            target_index = names.index(target_layer)
            wrt = []

            def hook(i, output):
                if i == target_index:
                    leaf = output.detach().requires_grad_(True)
                    wrt.append(leaf)
                    return leaf

        self.model.eval()
        with torch.enable_grad():
            out = self.model(inputs, layer_hook=hook)
            if out.ndim >= 3:
                out = out[:, time_index]
            selected = out.gather(1, chans.repeat(n_seg)[:, None])
            grads = torch.autograd.grad(selected.sum(), wrt, allow_unused=True)

        return [(torch.zeros_like(w) if g is None else g)
                .reshape(n_seg, n_chan, *w.shape[1:]).transpose(0, 1).cpu()
                for g, w in zip(grads, wrt)]

    def get_jacobian(self, input, out_channel=0):
        """Jacobian of the last time bin with respect to each input.

        Returns a list with shape (out_channels, 1, time, channels) for each
        input, or without the first axis if `out_channel` is an int.
        """
        return self.get_jacobian_multi(input, out_channel)

    def get_jacobian_multi(self, input, out_channel=0, layer_name=None, time_index=-1):
        """As `get_jacobian`, for any output time bin.

        `layer_name` returns the jacobian of the final output with respect to
        that layer's output.
        """
        res = self.get_jacobian_batch(input, out_channel, target_layer=layer_name,
                                      time_index=time_index)
        return [r[0] for r in res] if np.ndim(out_channel) == 0 else res

    def get_intermediate_jacobian(self, input, out_channel=0, layer_name=None, time_index=-1):
        """Jacobian of the final output with respect to a layer's output."""
        if layer_name is None:
            raise ValueError("layer_name must be specified for intermediate jacobian computation")
        return self.get_jacobian_multi(input, out_channel, layer_name, time_index)[0]

    def get_batch_intermediate_jacobians(self, input_batch, out_channels, layer_name,
                                         time_index=-1):
        """Intermediate jacobians for a list of input segments.

        Returns
        -------
        tensor, shape (segments, out_channels, time, ...)
        """
        segments = [self.model.as_input_dict(s) for s in input_batch]
        input = {k: np.concatenate([s[k] for s in segments]) for k in segments[0]}
        res, = self.get_jacobian_batch(input, list(out_channels), target_layer=layer_name,
                                       time_index=time_index)
        return res.transpose(0, 1)
# [AGENT EDIT END]
