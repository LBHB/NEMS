# [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
"""Base class for PyTorch versions of NEMS Layers."""

import numpy as np
import torch


class NemsTorchLayer(torch.nn.Module):
    """PyTorch counterpart of `nems.backends.tf.NemsKerasLayer`.

    Each `Parameter` of the NEMS Layer becomes an attribute with the same name:
    a `torch.nn.Parameter` if it is fittable, or a buffer if it is frozen.
    Subclasses only need to define `forward(self, *inputs)`, where every input
    has a leading sample dimension: (batch, time, ...). Inputs are passed in
    the order of the Layer's DataMap (args, then kwargs), as for TF.
    """

    def __init__(self, nems_layer, new_values=None, new_bounds=None,
                 regularizer=None):
        """
        Parameters
        ----------
        nems_layer : nems.layers.base.Layer
        new_values : dict; optional.
            {parameter name: ndarray} overrides for `Parameter.values`, for
            layers that rescale parameters internally. Undo any rescaling in
            `weights_to_values`.
        new_bounds : dict; optional.
            {parameter name: (lower, upper)}, on the same scale as new_values.
        regularizer : tuple of float; optional.
            (l1, l2) penalty weights, applied to all fittable parameters.
        """
        super().__init__()
        self.nems_name = nems_layer.name
        self.regularizer = regularizer
        self._parameter_names = []
        self._bounds = {}
        new_values = new_values or {}
        new_bounds = new_bounds or {}
        dtype = torch.from_numpy(np.zeros(0, nems_layer.parameters.dtype)).dtype

        for p in nems_layer.parameters:
            value = new_values.get(p.name, p.values)
            # as_tensor can't handle negative strides, always copy.
            tensor = torch.tensor(np.array(value), dtype=dtype)
            if p.is_frozen:
                self.register_buffer(p.name, tensor)
            else:
                self.register_parameter(p.name, torch.nn.Parameter(tensor))
            self._parameter_names.append(p.name)

            lower, upper = new_bounds.get(p.name, p.bounds)
            if np.any(np.isfinite(lower)) or np.any(np.isfinite(upper)):
                self._bounds[p.name] = (lower, upper)

    @torch.no_grad()
    def apply_constraints(self):
        """Clip fittable parameters to their bounds (after optimizer steps)."""
        for name, (lower, upper) in self._bounds.items():
            p = getattr(self, name)
            if not p.requires_grad:
                continue
            if np.ndim(lower) or np.ndim(upper):
                p.copy_(p.clamp(torch.as_tensor(lower, dtype=p.dtype, device=p.device),
                                torch.as_tensor(upper, dtype=p.dtype, device=p.device)))
            else:
                p.clamp_(lower, upper)

    def regularization_loss(self):
        """Weight penalty + `extra_loss`, or None if there isn't any."""
        terms = []
        if self.regularizer is not None:
            # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: optional 3rd element: normalize by output channels (l2n/l1n/l1l2n) | date: 2026-12-21]
            l1, l2 = self.regularizer[:2]
            normalized = len(self.regularizer) > 2 and self.regularizer[2]
            for p in self.parameters(recurse=False):
                n = p.shape[-1] if (normalized and p.ndim > 0) else 1
                if l1:
                    terms.append(l1 * p.abs().sum() / n)
                if l2:
                    terms.append(l2 * p.square().sum() / n)
            # [AGENT EDIT END]
        extra = self.extra_loss()
        if extra is not None:
            terms.append(extra)
        return sum(terms) if terms else None

    def extra_loss(self):
        """Layer-specific penalty on the parameters. None by default."""
        return None

    @property
    def parameter_values(self):
        """{name: ndarray} of current values, as stored by this module."""
        # .copy() because .numpy() shares memory with CPU tensors.
        return {name: getattr(self, name).detach().cpu().numpy().copy()
                for name in self._parameter_names}

    def weights_to_values(self):
        """Values in NEMS format. Overwrite if parameters were rescaled."""
        return self.parameter_values
# [AGENT EDIT END]
