import numpy as np
import numexpr as ne

from nems.registry import layer
from nems.distributions import Normal
from .base import Layer, Phi, Parameter
from .tools import require_shape, pop_shape
from nems.preprocessing.normalization import log_compress

class StaticNonlinearity(Layer):
    """Apply a nonlinear transformation to input(s).
    
    TODO: Test if current implementations will work with higher dim data.

    Parameters
    ----------
    shape : N-tuple of int (usually N=1)
        Determines the shape of each Parameter in `.parameters`.
        First dimension should match the last dimension of the input.
        Note that higher-dimesional shapes are also allowed, but overall
        Layer design is intended for 1-dimensional shapes.

    Attributes
    ----------
    skip_nonlinearity : bool
        If True, don't apply `nonlinearity` during `evaluate`. Still apply
        `input += shift`, if `'shift' in StaticNonlinearity.parameters`.
    
    """

    def __init__(self, normalize_output=False, **kwargs):
        require_shape(self, kwargs, minimum_ndim=1)
        super().__init__(**kwargs)
        self._skip_nonlinearity = False
        self._unfrozen_parameters = []
        self.normalize_output = normalize_output

    def skip_nonlinearity(self):
        """Don't use `nonlinearity`, freeze nonlinear parameters."""
        self._unfrozen_parameters = [p.name for p in self.parameters
                                     if not p.is_frozen]
        self.freeze_parameters()
        self.unfreeze_parameters('shift')
        self._skip_nonlinearity = True

    def unskip_nonlinearity(self):
        """Use `nonlinearity`, unfreeze nonlinear parameters."""
        # Only unfreeze parameters that were previously unfrozen, but then
        # frozen by `skip_nonlinearity`.
        self.unfreeze_parameters(*self._unfrozen_parameters)
        self._unfrozen_parameters = []
        self._skip_nonlinearity = False

    def evaluate(self, input):
        """Apply `nonlinearity` to input(s). This should not be overwritten."""
        if not self._skip_nonlinearity:
            output = self.nonlinearity(input)
        else:
            # TODO: This works for time on 0-axis and 1-dim parameters,
            #       but need to add option to make this more general.
            # If there's a `shift` parameter for the subclassed nonlinearity,
            # still apply that. Otherwise, pass through inputs.
            output = input + self.parameters.get('shift', 0)

        if self.normalize_output:
            s = np.std(output, axis=0, keepdims=True)
            s[s==0]=1
            output = output / s

        if type(self.output) is list:
            return [output]*len(self.output)
        else:
            return output

    def nonlinearity(self, input):
        """Pass through input(s). Subclasses should overwrite this."""
        return input

    def as_tensorflow_layer(self, **kwargs):
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        norm = self.normalize_output

        class StaticNonlinearityTF(NemsKerasLayer):
            def call(self, inputs):
                # TODO: why identity?
                if norm:
                    s = tf.math.reduce_std(inputs, axis=-1, keepdims=True)
                    s = tf.where(tf.equal(s, 0), 1, s)
                    return tf.identity(inputs + self.shift) / s
                else:
                    return tf.identity(inputs + self.shift)

        return StaticNonlinearityTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of StaticNonlinearity."""
        import torch

        if dtype is None:
            dtype = torch.float32

        has_shift = 'shift' in self.parameters.keys()
        if has_shift:
            shift_values = np.asarray(self.parameters['shift'].values, dtype=np.float32)
            shift_frozen = self.parameters['shift'].is_frozen
        else:
            shift_values = np.zeros((1,), dtype=np.float32)
            shift_frozen = True

        normalize_output = bool(self.normalize_output)

        class StaticNonlinearityTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if has_shift:
                    self.shift = torch.nn.Parameter(
                        torch.tensor(shift_values, dtype=dtype, device=device),
                        requires_grad=not shift_frozen,
                    )
                else:
                    self.register_buffer(
                        'shift', torch.tensor(shift_values, dtype=dtype, device=device)
                    )

            def forward(self, inputs):
                out = inputs + self.shift
                if normalize_output:
                    s = torch.std(out, dim=-1, keepdim=True, unbiased=False)
                    s = torch.where(s == 0, torch.ones_like(s), s)
                    out = out / s
                return out

        return StaticNonlinearityTorch()


class LevelShift(StaticNonlinearity):
    """Applies a scalar shift to each input channels.
    
    Notes
    -----
    While `LevelShift.evaluate` is linear, this Layer is grouped with
    `StaticNonlinearity` because of its close relation to these other layers.
    In short, we have found in the past that it is often helpful to "turn off"
    a nonlinearity during fitting, but still shift the input.
    
    """

    def initial_parameters(self):
        """Get initial values for `StaticNonlinearity.parameters`.
        
        Layer parameters
        ----------------
        shift : scalar or ndarray
            Value(s) that are added to input(s) prior to rectification. Shape
            (N,) must match N channels per input.
            Prior:  TODO
        
        """
        # TODO: explain choice of priors.
        prior = Normal(
            np.zeros(shape=self.shape), 
            np.ones(shape=self.shape)/100
            )

        shift = Parameter('shift', shape=self.shape, prior=prior)
        return Phi(shift)

    def nonlinearity(self, input):
        """constant shift

        Notes
        -----
        Simply add a constant shift to the signal

        """
        shift, = self.get_parameter_values()
        return input + shift

    @layer('lvl')
    def from_keyword(keyword):
        """Construct LevelShift from a keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape; required.

        Returns
        -------
        LevelShift

        See also
        --------
        Layer.from_keyword

        """
        options = keyword.split('.')
        shape = pop_shape(options)

        return LevelShift(shape=shape)

    @property
    def plot_kwargs(self):
        """Add incremented labels to each output channel for plot legend.

        See also
        --------
        Layer.plot

        """
        kwargs = {
            'label': [f'Channel {i}' for i in range(self.shape[0])]
        }
        return kwargs

    @property
    def plot_options(self):
        """Add legend at right of plot, with default formatting.

        Notes
        -----
        The legend will grow quite large if there are many output channels,
        but for common use cases (< 10) this should not be an issue. If needed,
        increase figsize to accomodate the labels.

        See also
        --------
        Layer.plot

        """
        return {'legend': False}


class DoubleExponential(StaticNonlinearity):
    """TODO: doc here? maybe just copy .evaluate?"""

    def initial_parameters(self):
        """Get initial values for `DoubleExponential.parameters`.
        
        Layer parameters
        ----------------
        base : scalar or ndarray
            Y-axis height of the center of the sigmoid.
            Shape (N,) must match N input channels (same for other parameters),
            such that one sigmoid transformation is applied to each channel.
            Prior:  Normal(mean=0, sd=1)
            Bounds: TODO
        amplitude : scalar or ndarray
            Y-axis distance from ymax asymptote to ymin asymptote
            Prior:  Normal(mean=5, sd=1.5)
            Bounds: TODO
        shift : scalar or ndarray
            Centerpoint of the sigmoid along x axis
            Prior:  Normal(mean=0, sd=1)
            Bounds: TODO
        kappa : scalar or ndarray
            Sigmoid curvature. Larger numbers mean steeper slop.
            Prior:  Normal(mean=1, sd=10)
            Bounds: TODO

        Returns
        -------
        nems.layers.base.Phi
        
        """
        # TODO: explain choices for priors.
        zero = np.zeros(shape=self.shape)
        one = np.ones(shape=self.shape)
        phi = Phi(
            Parameter('base', shape=self.shape, prior=Normal(-one/10, one/50)),
            Parameter('amplitude', shape=self.shape, prior=Normal(one/2, one/5)),
            Parameter('shift', shape=self.shape, prior=Normal(zero, one/10)),
            Parameter('kappa', shape=self.shape, prior=Normal(one/5, one/10))
            )
        return phi

    def nonlinearity(self, input):
        """Apply sigmoid transform to input x: $b+a*exp[-exp(-exp(k)(x-s)]$.
        
        See Thorson, Liénard, David (2015).
        
        """
        base, amplitude, shift, kappa = self.get_parameter_values()

        if (input.shape[-1] < base.shape[-1]) or (not self._inplace_ok):
            # First condition means output will be larger than input, so we
            # can't store it in the same array.
            out = None
        else:
            out = input

        output = ne.evaluate(
            "base + amplitude*exp(-exp(-exp(kappa)*(input+shift)))",
            out=out
            )

        return output

    @layer('dexp')
    def from_keyword(keyword):
        """Construct DoubleExponential from keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape; required.

        Returns
        -------
        DoubleExponential

        See also
        --------
        Layer.from_keyword
        
        """
        options = keyword.split('.')
        shape = pop_shape(options)
        
        return DoubleExponential(shape=shape)

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        if self._skip_nonlinearity:
            return super().as_tensorflow_layer(**kwargs)
        else:
            class DoubleExponentialTF(NemsKerasLayer):
                def call(self, inputs):
                    exp = tf.math.exp(-tf.math.exp(
                        -tf.math.exp(self.kappa) * (inputs + self.shift)
                        ))
                    return self.base + self.amplitude * exp

            return DoubleExponentialTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of DoubleExponential."""
        import torch

        if self._skip_nonlinearity:
            return super().as_torch_layer(device=device, dtype=dtype)

        if dtype is None:
            dtype = torch.float32

        base_val = np.asarray(self.parameters['base'].values, dtype=np.float32)
        amplitude_val = np.asarray(self.parameters['amplitude'].values, dtype=np.float32)
        shift_val = np.asarray(self.parameters['shift'].values, dtype=np.float32)
        kappa_val = np.asarray(self.parameters['kappa'].values, dtype=np.float32)

        base_frozen = self.parameters['base'].is_frozen
        amplitude_frozen = self.parameters['amplitude'].is_frozen
        shift_frozen = self.parameters['shift'].is_frozen
        kappa_frozen = self.parameters['kappa'].is_frozen

        class DoubleExponentialTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Parameter(
                    torch.tensor(base_val, dtype=dtype, device=device),
                    requires_grad=not base_frozen,
                )
                self.amplitude = torch.nn.Parameter(
                    torch.tensor(amplitude_val, dtype=dtype, device=device),
                    requires_grad=not amplitude_frozen,
                )
                self.shift = torch.nn.Parameter(
                    torch.tensor(shift_val, dtype=dtype, device=device),
                    requires_grad=not shift_frozen,
                )
                self.kappa = torch.nn.Parameter(
                    torch.tensor(kappa_val, dtype=dtype, device=device),
                    requires_grad=not kappa_frozen,
                )

            def forward(self, inputs):
                exp_term = torch.exp(
                    -torch.exp(-torch.exp(self.kappa) * (inputs + self.shift))
                )
                return self.base + self.amplitude * exp_term

        return DoubleExponentialTorch()


class LogCompress(StaticNonlinearity):
    """
    dlog imported from old NEMS
    
    TODO: doc here? maybe just copy .evaluate?
    """

    def initial_parameters(self):
        """Get initial values for `DoubleExponential.parameters`.
        
        Layer parameters
        ----------------

        shift s : scalar or ndarray
            Centerpoint of the sigmoid along x axis
            Prior:  Normal(mean=1, sd=.02)
            Bounds: TODO

        Returns
        -------
        nems.layers.base.Phi
        
        """
        # TODO: explain choices for priors.
        zero = np.zeros(shape=self.shape)
        one = np.ones(shape=self.shape)
        phi = Phi(
            Parameter('shift', shape=self.shape, prior=Normal(zero, one/50)),
            )
        return phi

    def nonlinearity(self, input):
        """Apply sigmoid transform to input x: $b+a*exp[-exp(-exp(k)(x-s)]$.
        
        See Thorson, Liénard, David (2015).
        
        """
        shift, = self.get_parameter_values()

        # call preprocessing.normalization.log_compress to execute:
        #d = 10.0**shift
        #y = np.log((input + d) / d)
        
        return log_compress(input, offset=shift)
        
    @layer('dlog')
    def from_keyword(keyword):
        """Construct DoubleExponential from keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape; required.

        Returns
        -------
        DoubleExponential

        See also
        --------
        Layer.from_keyword
        
        """
        options = keyword.split('.')
        shape = pop_shape(options)
        
        return LogCompress(shape=shape)

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        if self._skip_nonlinearity:
            return super().as_tensorflow_layer(**kwargs)
        else:
            class LogCompressTF(NemsKerasLayer):
                def call(self, inputs):

                    eb = tf.math.pow(tf.constant(10, dtype='float32'), tf.clip_by_value(self.shift, -2, 2))

                    return tf.math.log((inputs + eb) / eb)

            return LogCompressTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of LogCompress."""
        import torch

        if self._skip_nonlinearity:
            return super().as_torch_layer(device=device, dtype=dtype)

        if dtype is None:
            dtype = torch.float32

        shift_val = np.asarray(self.parameters['shift'].values, dtype=np.float32)
        shift_frozen = self.parameters['shift'].is_frozen

        class LogCompressTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shift = torch.nn.Parameter(
                    torch.tensor(shift_val, dtype=dtype, device=device),
                    requires_grad=not shift_frozen,
                )

            def forward(self, inputs):
                base = torch.pow(
                    torch.tensor(10.0, dtype=inputs.dtype, device=inputs.device),
                    torch.clamp(self.shift, -2.0, 2.0),
                )
                return torch.log((inputs + base) / base)

        return LogCompressTorch()



class Sigmoid(StaticNonlinearity):
    """TODO: doc here? maybe just copy .evaluate?"""

    def __init__(self, no_shift=True, no_offset=True, no_gain=True, **kwargs):
        super().__init__(**kwargs)
        fixed_parameters = {}
        self.no_shift = no_shift
        self.no_offset = no_offset
        self.no_gain = no_gain
        shift, offset, gain = self.get_parameter_values()
        if no_shift: fixed_parameters['shift'] = np.full_like(shift, 0)
        if no_offset: fixed_parameters['offset'] = np.full_like(offset, 0)
        if no_gain: fixed_parameters['gain'] = np.full_like(gain, 1)
        self.set_permanent_values(**fixed_parameters)

    def initial_parameters(self):
        """Get initial values for `RectifiedLinear.parameters`.

        Layer parameters
        ----------------
        shift : scalar or ndarray
            Value(s) that are added to input prior to rectification. Shape
            (N,) must match N channels per input.
            Prior:  Normal(mean=-0.1, sd=1/sqrt(N))
        offset : scalar or ndarray
            Value(s) that are added to input after rectification.
            Prior:  TODO
        gain : scalar or ndarray
            Rectified input(s) will be multiplied by this (i.e. slope of the
            linear portion for each output).
            Prior:  TODO

        """
        # TODO: explain choice of prior.
        zero = np.zeros(shape=self.shape)
        one = np.ones(shape=self.shape)
        shift_prior = {'mean': zero + 0.05, 'sd': one / 100}
        offset_prior = {'mean': zero - 0.05, 'sd': one / 100}
        gain_prior = {'mean': one, 'sd': one / 100}
        phi = Phi(
            Parameter('shift', shape=self.shape, prior=Normal(**shift_prior)),
            Parameter('offset', shape=self.shape, prior=Normal(**offset_prior)),
            Parameter('gain', shape=self.shape, prior=Normal(**gain_prior))
        )

        return phi

    def nonlinearity(self, input):
        """Implements `y = offset + gain * rectify(x - shift)`.

        By default, `offset=0, shift=0, gain=1` and this is equivalent to
        standard linear rectification: `y = 0 if x < 0, else x`.

        Notes
        -----
        The negative of `shift` is used so that its interpretation in
        `StaticNonlinearity.evaluate` is the same as for other subclasses.

        """

        shift, offset, gain = self.get_parameter_values()

        if (input.shape[-1] < shift.shape[-1]) or (not self._inplace_ok):
            # First condition means output will be larger than input, so we
            # can't store it in the same array.
            out = None
        else:
            out = input

        output = gain / (1 + np.exp(-input-shift)) + offset

        return output

    @layer('sig')
    def from_keyword(keyword):
        """Construct RectifiedLinear from a keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape; required.

        Returns
        -------
        RectifiedLinear

        See also
        --------
        Layer.from_keyword

        """
        options = keyword.split('.')
        no_shift = True
        no_offset = True
        no_gain = True
        shape = pop_shape(options)

        for op in options[1:]:
            if op == 's':
                no_shift = False
            elif op == 'o':
                no_offset = False
            elif op == 'os':
                no_shift = False
                no_offset = False
            elif op == 'g':
                no_gain = False

        relu = Sigmoid(
            shape=shape, no_shift=no_shift, no_offset=no_offset,
            no_gain=no_gain
        )

        return relu

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        if self._skip_nonlinearity:
            return super().as_tensorflow_layer(**kwargs)
        elif self.no_shift & self.no_offset & self.no_gain:
            class SigmoidTF(NemsKerasLayer):
                def call(self, inputs):
                    return 1 / (1 + tf.math.exp(-inputs))
        else:
            class SigmoidTF(NemsKerasLayer):
                def call(self, inputs):
                    rectified = 1 / (1 + tf.math.exp(-inputs - self.shift))
                    return self.offset + self.gain * rectified

        return SigmoidTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of Sigmoid."""
        import torch

        if self._skip_nonlinearity:
            return super().as_torch_layer(device=device, dtype=dtype)

        if dtype is None:
            dtype = torch.float32

        shift_val = np.asarray(self.parameters['shift'].values, dtype=np.float32)
        offset_val = np.asarray(self.parameters['offset'].values, dtype=np.float32)
        gain_val = np.asarray(self.parameters['gain'].values, dtype=np.float32)

        shift_frozen = self.parameters['shift'].is_frozen
        offset_frozen = self.parameters['offset'].is_frozen
        gain_frozen = self.parameters['gain'].is_frozen

        no_shift = bool(self.no_shift)
        no_offset = bool(self.no_offset)
        no_gain = bool(self.no_gain)

        class SigmoidTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shift = torch.nn.Parameter(
                    torch.tensor(shift_val, dtype=dtype, device=device),
                    requires_grad=(not shift_frozen) and (not no_shift),
                )
                self.offset = torch.nn.Parameter(
                    torch.tensor(offset_val, dtype=dtype, device=device),
                    requires_grad=(not offset_frozen) and (not no_offset),
                )
                self.gain = torch.nn.Parameter(
                    torch.tensor(gain_val, dtype=dtype, device=device),
                    requires_grad=(not gain_frozen) and (not no_gain),
                )

            def forward(self, inputs):
                if no_shift and no_offset and no_gain:
                    return 1.0 / (1.0 + torch.exp(-inputs))
                rectified = 1.0 / (1.0 + torch.exp(-inputs - self.shift))
                return self.offset + self.gain * rectified

        return SigmoidTorch()


class RectifiedLinear(StaticNonlinearity):
    """TODO: doc here? maybe just copy .evaluate?"""
    def __init__(self, no_shift=True, no_offset=True, no_gain=True, **kwargs):
        super().__init__(**kwargs)
        fixed_parameters = {}
        self.no_shift=no_shift
        self.no_offset=no_offset
        self.no_gain=no_gain
        shift, offset, gain = self.get_parameter_values()
        if no_shift: fixed_parameters['shift'] = np.full_like(shift, 0)
        if no_offset: fixed_parameters['offset'] = np.full_like(offset, 0)
        if no_gain: fixed_parameters['gain'] = np.full_like(gain, 1)
        self.set_permanent_values(**fixed_parameters)

    def initial_parameters(self):
        """Get initial values for `RectifiedLinear.parameters`.
        
        Layer parameters
        ----------------
        shift : scalar or ndarray
            Value(s) that are added to input prior to rectification. Shape
            (N,) must match N channels per input.
            Prior:  Normal(mean=-0.1, sd=1/sqrt(N))
        offset : scalar or ndarray
            Value(s) that are added to input after rectification.
            Prior:  TODO
        gain : scalar or ndarray
            Rectified input(s) will be multiplied by this (i.e. slope of the
            linear portion for each output).
            Prior:  TODO
        
        """
        # TODO: explain choice of prior.
        zero = np.zeros(shape=self.shape)
        one = np.ones(shape=self.shape)
        shift_prior = {'mean': zero+0.05, 'sd': one/100}
        offset_prior = {'mean': zero-0.05, 'sd': one/100}
        gain_prior = {'mean': one, 'sd': one/100}
        phi = Phi(
            Parameter('shift', shape=self.shape, prior=Normal(**shift_prior)),
            Parameter('offset', shape=self.shape, prior=Normal(**offset_prior)),
            Parameter('gain', shape=self.shape, prior=Normal(**gain_prior))
            )

        return phi

    def nonlinearity(self, input):
        """Implements `y = offset + gain * rectify(x - shift)`.
        
        By default, `offset=0, shift=0, gain=1` and this is equivalent to
        standard linear rectification: `y = 0 if x < 0, else x`. 

        Notes
        -----
        The negative of `shift` is used so that its interpretation in
        `StaticNonlinearity.evaluate` is the same as for other subclasses.
        
        """

        shift, offset, gain = self.get_parameter_values()

        if (input.shape[-1] < shift.shape[-1]) or (not self._inplace_ok):
            # First condition means output will be larger than input, so we
            # can't store it in the same array.
            out = None
        else:
            out = input

        output = ne.evaluate('offset + gain*((input + shift)*(input > -shift))')
        return output

    @layer('relu')
    def from_keyword(keyword):
        """Construct RectifiedLinear from a keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape; required.

        Returns
        -------
        RectifiedLinear

        See also
        --------
        Layer.from_keyword

        """
        options = keyword.split('.')
        no_shift = True
        no_offset = True
        no_gain = True
        normalize_output = False
        shape = pop_shape(options)

        for op in options[1:]:
            if op == 's':
                no_shift = False
            elif op == 'o':
                no_offset = False
            elif op == 'os':
                no_shift = False
                no_offset = False
            elif op == 'g':
                no_gain = False
            elif op == 'n':
                normalize_output = True

        relu = RectifiedLinear(
            shape=shape, no_shift=no_shift, no_offset=no_offset,
            no_gain=no_gain
            )

        return relu

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        if type(self.output) is list:
            output_count = len(self.output)
        else:
            output_count = 1

        if self._skip_nonlinearity:
            return super().as_tensorflow_layer(**kwargs)
        elif self.no_shift & self.no_offset & self.no_gain:
            class RectifiedLinearTF(NemsKerasLayer):
                def call(self, inputs):
                    return tf.nn.relu(inputs)
                def compute_output_shape(self, input_shape):
                    return input_shape
        else:
            class RectifiedLinearTF(NemsKerasLayer):
                def call(self, inputs):
                    rectified  = tf.nn.relu(inputs + self.shift)
                    return self.offset + self.gain * rectified
                def compute_output_shape(self, input_shape):
                    return input_shape

        return RectifiedLinearTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a PyTorch layer wrapping RectifiedLinear.
        
        Parameters
        ----------
        device : str; default='cpu'
            PyTorch device ('cpu', 'cuda', etc.)
        dtype : torch.dtype or None; default=torch.float32
            PyTorch data type.
            
        Returns
        -------
        torch.nn.Module
            A PyTorch module that implements the RectifiedLinear operation.
        """
        import torch
        
        if dtype is None:
            dtype = torch.float32
        
        shift_val = np.asarray(self.parameters['shift'].values, dtype=np.float32) if not self.no_shift else None
        offset_val = np.asarray(self.parameters['offset'].values, dtype=np.float32) if not self.no_offset else None
        gain_val = np.asarray(self.parameters['gain'].values, dtype=np.float32) if not self.no_gain else None
        
        shift_frozen = self.parameters['shift'].is_frozen if not self.no_shift else True
        offset_frozen = self.parameters['offset'].is_frozen if not self.no_offset else True
        gain_frozen = self.parameters['gain'].is_frozen if not self.no_gain else True
        
        class RectifiedLinearTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if shift_val is not None:
                    self.shift = torch.nn.Parameter(
                        torch.tensor(shift_val, dtype=dtype, device=device),
                        requires_grad=not shift_frozen
                    )
                else:
                    self.register_buffer('shift', torch.zeros(1, dtype=dtype, device=device))
                
                if offset_val is not None:
                    self.offset = torch.nn.Parameter(
                        torch.tensor(offset_val, dtype=dtype, device=device),
                        requires_grad=not offset_frozen
                    )
                else:
                    self.register_buffer('offset', torch.zeros(1, dtype=dtype, device=device))
                
                if gain_val is not None:
                    self.gain = torch.nn.Parameter(
                        torch.tensor(gain_val, dtype=dtype, device=device),
                        requires_grad=not gain_frozen
                    )
                else:
                    self.register_buffer('gain', torch.ones(1, dtype=dtype, device=device))
            
            def forward(self, x):
                # ReLU(x + shift) * gain + offset
                rectified = torch.relu(x + self.shift)
                return self.offset + self.gain * rectified
        
        return RectifiedLinearTorch()

# Optional alias
class ReLU(RectifiedLinear):
    pass


class Hinge(StaticNonlinearity):
    """
    Hinge nonlinearity
    y(x) = (x+shift)          if x+shift>0
    y(x) = alpha * (x+shift)  if x+shift<0
    """

    def __init__(self, shift=True, **kwargs):
        """
        :param shift: bool (default True) if false, freeze shift parameter at 0
        :param kwargs: pass-through to parent init
        """
        super().__init__(**kwargs)
        fixed_parameters = {}
        self.shift = shift
        pshift, alpha = self.get_parameter_values()
        if shift == False:
            fixed_parameters['shift'] = np.full_like(pshift, 0)
            self.set_permanent_values(**fixed_parameters)

    def initial_parameters(self):
        """
        :return: phi, nems.layer.base.parameter.Parameter with values for shift and alpha
        """
        """Get initial values for `RectifiedLinear.parameters`.

        Layer parameters
        ----------------
        alpha : slope of negative portion

        """
        zero = np.zeros(shape=self.shape)
        one = np.ones(shape=self.shape)
        shift_prior = {'mean': zero+0.05, 'sd': one/100}
        alpha_prior = {'mean': one/10, 'sd': one/20}
        phi = Phi(
            Parameter('shift', shape=self.shape, prior=Normal(**shift_prior)),
            Parameter('alpha', shape=self.shape, prior=Normal(**alpha_prior), bounds=(0,np.inf))
        )

        return phi

    def nonlinearity(self, input):
        """Implements `y = offset + gain * rectify(x - shift)`.

        By default, `offset=0, shift=0, gain=1` and this is equivalent to
        standard linear rectification: `y = 0 if x < 0, else x`.

        Notes
        -----
        The negative of `shift` is used so that its interpretation in
        `StaticNonlinearity.evaluate` is the same as for other subclasses.

        """
        shift, alpha = self.get_parameter_values()
        ins = input+shift
        neg = ins*(ins<0)
        pos = ins*(ins>0)

        return neg*alpha/10 + pos

    @layer('prelu')
    def from_keyword(keyword):
        """Construct RectifiedLinear from a keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape; required.

        Returns
        -------
        Hinge

        See also
        --------
        Layer.from_keyword

        """
        options = keyword.split('.')
        shape = pop_shape(options)

        for op in options[1:]:
            if op == 'z':
                raise NotImplementedError('zero prior not implemented')

        prelu = Hinge(shape=shape)

        return prelu

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        if self._skip_nonlinearity:
            return super().as_tensorflow_layer(**kwargs)
        else:
            class PReLUTF(NemsKerasLayer):
                def call(self, inputs):
                    return tf.maximum(0.0, inputs+self.shift) + self.alpha/10 * tf.minimum(0.0, inputs+self.shift)

        return PReLUTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of Hinge (PReLU-like)."""
        import torch

        if self._skip_nonlinearity:
            return super().as_torch_layer(device=device, dtype=dtype)

        if dtype is None:
            dtype = torch.float32

        shift_val = np.asarray(self.parameters['shift'].values, dtype=np.float32)
        alpha_val = np.asarray(self.parameters['alpha'].values, dtype=np.float32)
        shift_frozen = self.parameters['shift'].is_frozen
        alpha_frozen = self.parameters['alpha'].is_frozen

        class HingeTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shift = torch.nn.Parameter(
                    torch.tensor(shift_val, dtype=dtype, device=device),
                    requires_grad=not shift_frozen,
                )
                self.alpha = torch.nn.Parameter(
                    torch.tensor(alpha_val, dtype=dtype, device=device),
                    requires_grad=not alpha_frozen,
                )

            def forward(self, inputs):
                shifted = inputs + self.shift
                return torch.maximum(shifted, torch.zeros_like(shifted)) + (
                    self.alpha / 10.0
                ) * torch.minimum(shifted, torch.zeros_like(shifted))

        return HingeTorch()

# Optional alias
class PReLU(Hinge):
    pass
