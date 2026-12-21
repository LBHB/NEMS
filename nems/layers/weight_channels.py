import numpy as np

from nems.registry import layer
from nems.distributions import Normal, HalfNormal
from .base import Layer, Phi, Parameter, ShapeError
from .tools import require_shape, pop_shape


# TODO: double check all shape references after dealing w/ data order etc,
#       make sure correct dims are lined up.
class WeightChannels(Layer):
    """Compute linear weighting of input channels, akin to a dense layer.

    Parameters
    ----------
    shape : N-tuple (usually N=2)
        Determines the shape of `WeightChannels.coefficients`.
        First dimension should match the spectral dimension of the input,
        second dimension should match the spectral dimension of the output.
        Note that higher-dimesional shapes are also allowed and should work
        as-is for this base class, but overall Layer design is intended for
        2-dimensional data so subclasses might not support other shapes.

    See also
    --------
    nems.layers.base.Layer

    Examples
    --------
    >>> wc = WeightChannels(shape=(18,4))
    >>> spectrogram = np.random.rand(10000, 18)  # (time, channels)
    >>> out = spectrogram @ wc.coefficients      # wc.evaluate(spectrogram)
    >>> out.shape
    (10000, 1)

    """
    def __init__(self, norm_coefficients=False, **kwargs):
        require_shape(self, kwargs, minimum_ndim=2)
        self.norm_coefficients = norm_coefficients

        super().__init__(**kwargs)

    def initial_parameters(self):
        """Get initial values for `WeightChannels.parameters`.
        
        Layer parameters
        ----------------
        coefficients : ndarray
            Shape matches `WeightChannels.shape`.
            Prior:  TODO, currently using defaults
            Bounds: TODO

        Returns
        -------
        nems.layers.base.Phi

        """
        # Mean and sd for priors were chosen mostly arbitrarily, to start
        # with most weights near zero (but not exactly at 0).
        s = np.prod(self.shape)
        #v = np.linspace(0.00, 0.05, s)
        #mean = np.reshape(v, self.shape)
        #mean[:, ::2] = np.flip(mean[:, ::2], axis=0)
        #if len(self.shape) > 2:
        #    mean[:, :, :2] = np.flip(mean[:, :, :2], axis=0)

        mean = np.full(shape=self.shape, fill_value=0.01)
        # temp comment out
        #sd = np.full(shape=self.shape, fill_value=0.05)
        sd = np.full(shape=self.shape, fill_value=0.1)
        prior = Normal(mean, sd)

        coefficients = Parameter(
            name='coefficients', shape=self.shape, prior=prior
            )
        return Phi(coefficients)

    @property
    def coefficients(self):
        """Weighting matrix that will be applied to input.
        
        Re-parameterized subclasses should overwrite this so that `evaluate`
        doesn't need to change.

        Returns
        -------
        coefficients : ndarray
            coefficients.shape = WeightChannels.shape
        
        """
        return self.parameters['coefficients'].values

    def evaluate(self, input):
        """Multiply input by WeightChannels.coefficients.

        Computes $y = XA$ for input $X$, where $A$ is
        `WeightChannels.coefficients` and $y$ is the output.
        
        Parameters
        ----------
        input : np.ndarray

        Returns
        -------
        np.ndarray
        
        """

        try:
            if self.norm_coefficients:
                s = np.mean(self.coefficients**2) ** 0.5
                if s > 0:
                    c = self.coefficients / s
                else:
                    c = self.coefficients
                output = np.tensordot(input, c, axes=(1, 0))
            else:
                output = np.tensordot(input, self.coefficients, axes=(1, 0))
        except ValueError as e:
            # Check for dimension swap, to give more informative error message.
            if 'shape-mismatch for sum' in str(e):
                raise ShapeError(self, input=input.shape,
                                 coefficients=self.coefficients.shape)
            else:
                # Otherwise let the original error through.
                raise e

        return output

    @layer('wc')
    def from_keyword(keyword):
        """Construct WeightChannels (or subclass) from keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape.
        g : Use gaussian function(s) to determine coefficients.

        See also
        --------
        Layer.from_keyword
        
        """
        wc_class = WeightChannels
        kwargs = {}
        options = keyword.split('.')
        kwargs['shape'] = pop_shape(options)

        for op in options:
            if op == 'g':
                wc_class = WeightChannelsGaussian
            elif op == 'b':
                wc_class = WeightChannelsMulti
            elif op == 'n':
                kwargs['norm_coefficients']=True
            elif op.startswith('l2'):
                kwargs['regularizer'] = op

        wc = wc_class(**kwargs)
        if 'i' in options:
            wc.input = 'input'

        return wc

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs
        
        NOTE: This is currently hard-coded to dot the 2nd dim of the input
        (batch, time, channels, ...) and first dim of coefficients
        (channels, rank, ...).
        
        """
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer
        norm_coefficients = self.norm_coefficients

        class WeightChannelsTF(NemsKerasLayer):
            @tf.function
            def call(self, inputs):
                if norm_coefficients:
                    n = tf.math.reduce_mean(self.coefficients**2)**0.5
                    c = tf.math.divide_no_nan(self.coefficients, n)
                    # Contract over the feature axis regardless of whether
                    # inputs are (T, F) or (B, T, F).
                    out = tf.tensordot(inputs, c, axes=[[-1], [0]])
                else:
                    out = tf.tensordot(inputs, self.coefficients, axes=[[-1], [0]])
                return out
        
        return WeightChannelsTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a PyTorch layer wrapping WeightChannels.
        
        Parameters
        ----------
        device : str; default='cpu'
            PyTorch device ('cpu', 'cuda', etc.)
        dtype : torch.dtype or None; default=torch.float32
            PyTorch data type.
            
        Returns
        -------
        torch.nn.Module
            A PyTorch module that implements the WeightChannels operation.
        """
        import torch
        
        if dtype is None:
            dtype = torch.float32
        
        norm_coefficients = self.norm_coefficients
        coefficients_np = np.asarray(self.coefficients, dtype=np.float32)
        is_frozen = self.parameters['coefficients'].is_frozen
        
        class WeightChannelsTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.coefficients = torch.nn.Parameter(
                    torch.tensor(coefficients_np, dtype=dtype, device=device),
                    requires_grad=not is_frozen
                )
                self.norm_coefficients = norm_coefficients
            
            def forward(self, x):
                # Input: (time, channels) or (batch, time, channels)
                # Coefficients: (in_channels, out_channels)
                # Output: (time, out_channels) or (batch, time, out_channels)
                
                if self.norm_coefficients:
                    n = torch.mean(self.coefficients ** 2) ** 0.5
                    c = self.coefficients / (n + 1e-10)
                else:
                    c = self.coefficients
                
                # Handle both 2D and 3D inputs
                if x.ndim == 2:
                    # (time, channels) -> use matmul
                    # (time, channels) @ (channels, out_channels) = (time, out_channels)
                    return torch.matmul(x, c)
                elif x.ndim == 3:
                    # (batch, time, channels) -> use tensordot over last dimension
                    return torch.tensordot(x, c, dims=([2], [0]))
                else:
                    raise ValueError(f"Expected 2D or 3D input, got {x.ndim}D")
        
        return WeightChannelsTorch()

    @property
    def plot_kwargs(self):
        """Add incremented labels to each output channel for plot legend.
        
        See also
        --------
        Layer.plot
        
        """
        kwargs = {
            'label': [f'Channel {i}' for i in range(self.shape[1])]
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


class WeightChannelsMulti(WeightChannels):
    """WeightChannels specialized for multichannel input (eg, binaural).

    Parameters
    ----------
    shape : N-tuple (usually N=3)

    See also
    --------
    nems.layers.base.Layer
    nems.layers.weight_channels.WeightChannels

    Examples
    --------
    >>> wc = WeightChannelsMulti(shape=(18,4,2))
    >>> spectrogram = np.random.rand(1000, 18, 2)  # (time, spectral_channels, ear)
    >>> # wc.evaluate(spectrogram) equivalent...
    >>> out = np.empty((spectrogram.shape[0], wc.shape[1], wc.shape[2]))
    >>> for i in range(wc.shape[-1]):
            out[:,:,i] = spectrogram[:,:,i] @ wc.coefficients[:,:,i]
    >>> out.shape
    (1000, 4, 2)

    """

    def evaluate(self, input):
        """Multiply `input[...,i]` by `WeightChannels.coefficients[...,i]`."""

        try:
            # hack -- reshape spectral axis to allow using the same weights
            # across multiple tiles, the input, reflecting different dimensions
            # (eg, the stimulus into each ear)
            if input.shape[-1] > self.coefficients.shape[0]:
                input = np.swapaxes(np.reshape(input, [input.shape[0], -1, self.coefficients.shape[0]]), -2, -1)

            output = np.moveaxis(np.matmul(np.moveaxis(input, [0,1], [-2,-1]),
                                           np.moveaxis(self.coefficients, [0,1], [-2,-1])),
                                 [-2,-1], [0, 1])
        except ValueError as e:
            # Check for dimension swap, to give more informative error message.
            if 'mismatch in core dimension' in str(e):
                raise ShapeError(self, input=input.shape,
                                 coefficients=self.coefficients.shape)
            else:
                # Otherwise let the original error through.
                raise e

        return output

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        class WeightChannelsMultiTF(NemsKerasLayer):
            @tf.function
            def call(self, inputs):
                # reshape inputs and coefficients so that mult can happen on last
                # two dimensions. Broadcasting seems to work fine this way
                if inputs.shape[-1] > self.coefficients.shape[0]:
                    d = int(inputs.shape[-1]/self.coefficients.shape[0])
                    inputs_ = tf.experimental.numpy.swapaxes(
                        tf.reshape(tf.convert_to_tensor(inputs), [-1, inputs.shape[1], d, self.coefficients.shape[0]]), -2, -1)
                else:
                    inputs_ = inputs

                out = tf.experimental.numpy.moveaxis(
                    tf.matmul(
                        tf.experimental.numpy.moveaxis(inputs_, [1, 2], [-2, -1]),
                        tf.experimental.numpy.moveaxis(self.coefficients, [0, 1], [-2, -1])
                        ),
                    [-2, -1], [1, 2]
                    )
                return out

        return WeightChannelsMultiTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of WeightChannelsMulti."""
        import torch

        if dtype is None:
            dtype = torch.float32

        coefficients_np = np.asarray(self.coefficients, dtype=np.float32)
        is_frozen = self.parameters['coefficients'].is_frozen

        class WeightChannelsMultiTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.coefficients = torch.nn.Parameter(
                    torch.tensor(coefficients_np, dtype=dtype, device=device),
                    requires_grad=not is_frozen,
                )

            def forward(self, inputs):
                x = inputs
                if x.shape[-1] > self.coefficients.shape[0]:
                    x = torch.movedim(
                        torch.reshape(x, (x.shape[0], -1, self.coefficients.shape[0])),
                        -2,
                        -1,
                    )
                return torch.einsum('...ct,cot->...ot', x, self.coefficients)

        return WeightChannelsMultiTorch()


class WeightChannelsGaussian(WeightChannels):
    """As WeightChannels, but sample coefficients from gaussian functions."""

    def initial_parameters(self):
        """Get initial values for `WeightChannelsGaussian.parameters`.

        Layer parameters
        ----------------
        mean : scalar or ndarray
            Mean of gaussian, shape is `self.shape[1:]`.
            Prior:  TODO  # Currently using defaults
            Bounds: (0, 1)
        sd : scalar or ndarray
            Standard deviation of gaussian, shape is `self.shape[1:]`.
            Prior:  TODO  # Currently using defaults
            Bounds: (0*, np.inf)
            * Actually set to machine epsilon to avoid division by zero.

        Returns
        -------
        nems.layers.base.Phi

        """

        # bounds on parameter values. 0.01 is very skinny for sd, but it seems to help
        mean_bounds = (-0.1, 1.1)
        sd_bounds = (0.05, np.inf)

        shape = self.shape[1:]

        tiled_means = np.zeros(shape)
        total_chans = np.prod(shape)
        channels = np.arange(total_chans + 1)[1:] / (total_chans*2 + 2) + 0.25
        tiled_means = np.reshape(channels, tiled_means.shape)

        mean_prior = Normal(tiled_means, np.full_like(tiled_means, 0.2))
        sd_prior = HalfNormal(np.full_like(tiled_means, 0.4))

        parameters = Phi(
            Parameter(name='mean', shape=shape, bounds=mean_bounds,
                        prior=mean_prior),
            Parameter(name='sd', shape=shape, bounds=sd_bounds,
                        prior=sd_prior, zero_to_epsilon=True)
            )

        return parameters

    @property
    def coefficients(self):
        """Return N discrete gaussians with T bins, where `shape=(T,N)`."""
        mean = self.parameters['mean'].values
        sd = self.parameters['sd'].values
        n_input_channels = self.shape[0]

        x = np.arange(n_input_channels)/n_input_channels
        mean = np.asanyarray(mean)[..., np.newaxis]
        sd = np.asanyarray(sd)[..., np.newaxis]
        coefficients = np.exp(-0.5*((x-mean)/sd)**2)  # (rank, ..., outputs, T)
        reordered = np.moveaxis(coefficients, -1, 0)  # (T, rank, ..., outputs)
        # Normalize by the cumulative sum for each channel
        cumulative_sum = np.sum(reordered, axis=0, keepdims=True)
        # If all coefficients for a channel are 0, skip normalization
        cumulative_sum[cumulative_sum == 0] = 1
        normalized = reordered/cumulative_sum

        return normalized

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        # TODO: Ask SVD about this kludge in old NEMS code. Is this still needed?
        # If so, explain: I think this was to keep gradient from "blowing up"?
        # Scale up sd bound
        sd, = self.get_parameter_values('sd')
        sd_lower, sd_upper = self.parameters['sd'].bounds
        new_values = {'sd': sd*10}
        new_bounds = {'sd': (sd_lower*10, sd_upper*10)}

        class WeightChannelsGaussianTF(NemsKerasLayer):
            def call(self, inputs):
                mean = tf.expand_dims(self.mean, -1)
                sd = tf.expand_dims(self.sd/10, -1)
                input_features = tf.cast(tf.shape(inputs)[-1],
                                         dtype=inputs.dtype)
                temp = tf.range(input_features) / input_features

                # roll channel dim from -1 to 0
                sh = np.roll(np.arange(len(mean.shape)),1)
                temp = tf.transpose((temp-mean)/sd, sh)

                temp = tf.math.exp(-0.5 * tf.math.square(temp))
                norm = tf.math.reduce_sum(temp, axis=0, keepdims=True)
                kernel = temp / norm
                # Contract over the feature axis regardless of whether
                # inputs are (T, F) or (B, T, F).
                return tf.tensordot(inputs, kernel, axes=[[-1], [0]])

            def weights_to_values(self):
                values = self.parameter_values
                # Undo scaling.
                values['sd'] = values['sd'] / 10
                return values

        return WeightChannelsGaussianTF(self, new_values=new_values,
                                        new_bounds=new_bounds, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of WeightChannelsGaussian."""
        import torch

        if dtype is None:
            dtype = torch.float32

        mean_np = np.asarray(self.parameters['mean'].values, dtype=np.float32)
        sd_np = np.asarray(self.parameters['sd'].values, dtype=np.float32)
        mean_frozen = self.parameters['mean'].is_frozen
        sd_frozen = self.parameters['sd'].is_frozen

        class WeightChannelsGaussianTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mean = torch.nn.Parameter(
                    torch.tensor(mean_np, dtype=dtype, device=device),
                    requires_grad=not mean_frozen,
                )
                self.sd = torch.nn.Parameter(
                    torch.tensor(sd_np, dtype=dtype, device=device),
                    requires_grad=not sd_frozen,
                )

            def _coefficients(self, n_input_channels):
                grid = (
                    torch.arange(
                        n_input_channels, dtype=self.mean.dtype, device=self.mean.device
                    )
                    / n_input_channels
                )
                mean = self.mean.unsqueeze(-1)
                sd = self.sd.unsqueeze(-1)
                coeff = torch.exp(-0.5 * ((grid - mean) / sd) ** 2)
                coeff = torch.movedim(coeff, -1, 0)
                norm = torch.sum(coeff, dim=0, keepdim=True)
                norm = torch.where(norm == 0, torch.ones_like(norm), norm)
                return coeff / norm

            def forward(self, inputs):
                kernel = self._coefficients(inputs.shape[-1])
                return torch.tensordot(inputs, kernel, dims=([inputs.ndim - 1], [0]))

        return WeightChannelsGaussianTorch()

    
class WeightChannelsMultiGaussian(WeightChannels):
    """WeightChannels specialized for multichannel input (eg, binaural) and with Gaussian tuning.

    TODO : actually make this work -- current pasted together fomr WeightChannelsMulti and WeightChannelsGaussian, but not tested

    Parameters
    ----------
    shape : N-tuple (usually N=3)

    See also
    --------
    nems.layers.base.Layer
    nems.layers.weight_channels.WeightChannels

    Examples
    --------
    >>> wc = WeightChannelsMultiGaussian(shape=(18,4,2))
    >>> spectrogram = np.random.rand(1000, 18, 2)  # (time, spectral_channels, ear)
    >>> # wc.evaluate(spectrogram) equivalent...
    >>> out = np.empty((spectrogram.shape[0], wc.shape[1], wc.shape[2]))
    >>> for i in range(wc.shape[-1]):
            out[:,:,i] = spectrogram[:,:,i] @ wc.coefficients[:,:,i]
    >>> out.shape
    (1000, 4, 2)

    """

    def initial_parameters(self):
        """Get initial values for `WeightChannelsGaussian.parameters`.

        Layer parameters
        ----------------
        mean : scalar or ndarray
            Mean of gaussian, shape is `self.shape[1:]`.
            Prior:  TODO  # Currently using defaults
            Bounds: (0, 1)
        sd : scalar or ndarray
            Standard deviation of gaussian, shape is `self.shape[1:]`.
            Prior:  TODO  # Currently using defaults
            Bounds: (0*, np.inf)
            * Actually set to machine epsilon to avoid division by zero.

        Returns
        -------
        nems.layers.base.Phi

        """

        mean_bounds = (0, 1)
        sd_bounds = (0, np.inf)

        rank = self.shape[1]
        other_dims = self.shape[2:]
        shape = (rank,) + other_dims
        # Pick means so that the centers of the gaussians are spread across the 
        # available frequencies.
        channels = np.arange(rank + 1)[1:]
        tiled_means = channels / (rank*2 + 2) + 0.25
        for dim in other_dims:
            # Repeat tiled gaussian structure for other dimensions.
            tiled_means = tiled_means[...,np.newaxis].repeat(dim, axis=-1)

        mean_prior = Normal(tiled_means, np.full_like(tiled_means, 0.2))
        sd_prior = HalfNormal(np.full_like(tiled_means, 0.4))
            
        parameters = Phi(
            Parameter(name='mean', shape=shape, bounds=mean_bounds,
                        prior=mean_prior),
            Parameter(name='sd', shape=shape, bounds=sd_bounds,
                        prior=sd_prior, zero_to_epsilon=True)
            )

        return parameters

    @property
    def coefficients(self):
        """Return N discrete gaussians with T bins, where `shape=(T,N)`."""
        mean = self.parameters['mean'].values
        sd = self.parameters['sd'].values
        n_input_channels = self.shape[0]

        x = np.arange(n_input_channels)/n_input_channels
        mean = np.asanyarray(mean)[..., np.newaxis]
        sd = np.asanyarray(sd)[..., np.newaxis]
        coefficients = np.exp(-0.5*((x-mean)/sd)**2)  # (rank, ..., outputs, T)
        reordered = np.moveaxis(coefficients, -1, 0)  # (T, rank, ..., outputs)
        # Normalize by the cumulative sum for each channel
        cumulative_sum = np.sum(reordered, axis=-1, keepdims=True)
        # If all coefficients for a channel are 0, skip normalization
        cumulative_sum[cumulative_sum == 0] = 1
        normalized = reordered/cumulative_sum

        return normalized

    def evaluate(self, input):
        """Multiply `input[...,i]` by `WeightChannels.coefficients[...,i]`."""

        try:
            print(input.shape, self.coefficients.shape)
            #output = np.matmul(input, self.coefficients)
            output = np.moveaxis(
                np.matmul(np.rollaxis(input, 2), np.rollaxis(self.coefficients, 2)),
                [0,1,2],[2,0,1])
        except ValueError as e:
            # Check for dimension swap, to give more informative error message.
            if 'mismatch in core dimension' in str(e):
                raise ShapeError(self, input=input.shape,
                                 coefficients=self.coefficients.shape)
            else:
                # Otherwise let the original error through.
                raise e

        return output

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        class WeightChannelsMultiTF(NemsKerasLayer):
            @tf.function
            def call(self, inputs):
                # reshape inputs and coefficients so that mult can happen on last
                # two dimensions. Broadcasting seems to work fine this way
                #out = tf.matmul(inputs, self.coefficients)
                out = tf.transpose(
                    tf.matmul(
                        tf.transpose(inputs, perm=[0, 3, 1, 2]),
                        tf.transpose(self.coefficients, perm=[2, 0, 1])
                        ),
                    perm=[0, 2, 3, 1]
                    )
                return out

        return WeightChannelsMultiTF(self, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of WeightChannelsMultiGaussian."""
        import torch

        if dtype is None:
            dtype = torch.float32

        mean_np = np.asarray(self.parameters['mean'].values, dtype=np.float32)
        sd_np = np.asarray(self.parameters['sd'].values, dtype=np.float32)
        mean_frozen = self.parameters['mean'].is_frozen
        sd_frozen = self.parameters['sd'].is_frozen

        class WeightChannelsMultiGaussianTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mean = torch.nn.Parameter(
                    torch.tensor(mean_np, dtype=dtype, device=device),
                    requires_grad=not mean_frozen,
                )
                self.sd = torch.nn.Parameter(
                    torch.tensor(sd_np, dtype=dtype, device=device),
                    requires_grad=not sd_frozen,
                )

            def _coefficients(self, n_input_channels):
                grid = (
                    torch.arange(
                        n_input_channels, dtype=self.mean.dtype, device=self.mean.device
                    )
                    / n_input_channels
                )
                mean = self.mean.unsqueeze(-1)
                sd = self.sd.unsqueeze(-1)
                coeff = torch.exp(-0.5 * ((grid - mean) / sd) ** 2)
                coeff = torch.movedim(coeff, -1, 0)
                norm = torch.sum(coeff, dim=-1, keepdim=True)
                norm = torch.where(norm == 0, torch.ones_like(norm), norm)
                return coeff / norm

            def forward(self, inputs):
                coefficients = self._coefficients(inputs.shape[-2])
                return torch.einsum('...ct,cot->...ot', inputs, coefficients)

        return WeightChannelsMultiGaussianTorch()


class WeightGaussianExpand(Layer):
    """As WeightChannels, but sample coefficients from gaussian functions."""

    def initial_parameters(self):
        """Get initial values for `WeightChannelsGaussian.parameters`.

        Layer parameters
        ----------------
        mean : scalar or ndarray
            Mean of gaussian, shape is `self.shape[1:]`.
            Prior:  TODO  # Currently using defaults
            Bounds: (0, 1)
        sd : scalar or ndarray
            Standard deviation of gaussian, shape is `self.shape[1:]`.
            Prior:  TODO  # Currently using defaults
            Bounds: (0*, np.inf)
            * Actually set to machine epsilon to avoid division by zero.

        Returns
        -------
        nems.layers.base.Phi

        """

        mean_bounds = (0, 1.0)
        sd_bounds = (0.2, np.inf)
        amp_bounds = (0.05, np.inf)

        input_channels = self.shape[0]
        output_channels = self.shape[1]
        other_dims = self.shape[2:]
        shape = (input_channels,) + other_dims
        # Pick means so that the centers of the gaussians are spread across the
        # available frequencies.
        channels = np.arange(input_channels + 1)[1:]
        tiled_means = channels / (input_channels*2 + 2) + 0.25
        for dim in other_dims:
            # Repeat tiled gaussian structure for other dimensions.
            tiled_means = tiled_means[...,np.newaxis].repeat(dim, axis=-1)

        mean_prior = Normal(tiled_means, np.full_like(tiled_means, 0.2))
        sd_prior = HalfNormal(np.full_like(tiled_means, 0.4))
        amp_prior = HalfNormal(np.full_like(tiled_means, 0.4))

        parameters = Phi(
            Parameter(name='mean', shape=shape, bounds=mean_bounds,
                        prior=mean_prior),
            Parameter(name='sd', shape=shape, bounds=sd_bounds,
                        prior=sd_prior, zero_to_epsilon=True),
            Parameter(name='amp', shape=shape, bounds=amp_bounds,
                        prior=amp_prior, zero_to_epsilon=True)
            )

        return parameters

    @property
    def coefficients(self):
        """Return N discrete gaussians with T bins, where `shape=(T,N)`."""
        mean = self.parameters['mean'].values
        sd = self.parameters['sd'].values
        amp = self.parameters['amp'].values
        output_channels = self.shape[1]

        x = np.arange(output_channels)/output_channels
        mean = np.asanyarray(mean)[..., np.newaxis]
        sd = np.asanyarray(sd)[..., np.newaxis]
        amp = np.asanyarray(amp)[..., np.newaxis]
        coefficients = np.exp(-0.5*((x-mean)/sd)**2)  # (rank, ..., outputs, T)

        # Normalize by the cumulative sum for each channel
        cumulative_sum = np.sum(coefficients, axis=-1, keepdims=True)
        # If all coefficients for a channel are 0, skip normalization
        cumulative_sum[cumulative_sum == 0] = 1
        normalized = amp * coefficients / cumulative_sum
        #normalized = coefficients*amp # / cumulative_sum

        reordered = np.moveaxis(normalized, -1, 1)  # (T, rank, ..., outputs)
        return reordered

    def evaluate(self, input):
        """Multiply input by self.coefficients.

        Parameters
        ----------
        input : np.ndarray

        Returns
        -------
        np.ndarray

        """

        try:
            c=self.coefficients
            cs = list(c.shape)
            c=np.reshape(c, [c.shape[0],-1])
            output = np.matmul(input, c)
            output = np.reshape(output, [-1]+cs[1:])
            #mm = np.exp(output)
            #nn = np.sum(mm, axis=1, keepdims=True)
            #output = mm/nn
            #output = mm

        except ValueError as e:
            # Check for dimension swap, to give more informative error message.
            if 'shape-mismatch for sum' in str(e):
                raise ShapeError(self, input=input.shape,
                                 coefficients=self.coefficients.shape)
            else:
                # Otherwise let the original error through.
                raise e

        return output

    def as_tensorflow_layer(self, **kwargs):
        """TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        # TODO: Ask SVD about this kludge in old NEMS code. Is this still needed?
        # If so, explain: I think this was to keep gradient from "blowing up"?
        # Scale up sd bound
        sd, = self.get_parameter_values('sd')
        sd_lower, sd_upper = self.parameters['sd'].bounds
        new_values = {'sd': sd*10}
        new_bounds = {'sd': (sd_lower*10, sd_upper*10)}
        output_channels = self.shape[1]
        class WeightGaussianExpandTF(NemsKerasLayer):
            def call(self, inputs):
                mean = tf.expand_dims(self.mean, 0)
                sd = tf.expand_dims(self.sd/10, 0)
                amp = tf.expand_dims(self.amp, 0)
                output_features = tf.cast(output_channels, dtype=inputs.dtype)
                temp = tf.range(output_features) / output_features
                for i in mean.shape[1:]:
                    temp = tf.expand_dims(temp,-1)
                temp = (temp-mean)/sd
                temp = tf.math.exp(-0.5 * tf.math.square(temp))
                norm = tf.math.reduce_sum(temp, axis=0, keepdims=True)
                kernel = temp / norm
                kernel = kernel * amp
                #sci = 1 / (1+tf.math.exp(-inputs))
                #out = tf.matmul(inputs, kernel)
                return tf.tensordot(inputs, kernel, axes=[[2], [1]])

            def weights_to_values(self):
                values = self.parameter_values
                # Undo scaling.
                values['sd'] = values['sd'] / 10
                return values

        return WeightGaussianExpandTF(self, new_values=new_values,
                                        new_bounds=new_bounds, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a torch implementation of WeightGaussianExpand."""
        import torch

        if dtype is None:
            dtype = torch.float32

        mean_np = np.asarray(self.parameters['mean'].values, dtype=np.float32)
        sd_np = np.asarray(self.parameters['sd'].values, dtype=np.float32)
        amp_np = np.asarray(self.parameters['amp'].values, dtype=np.float32)
        mean_frozen = self.parameters['mean'].is_frozen
        sd_frozen = self.parameters['sd'].is_frozen
        amp_frozen = self.parameters['amp'].is_frozen
        output_channels = int(self.shape[1])

        class WeightGaussianExpandTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mean = torch.nn.Parameter(
                    torch.tensor(mean_np, dtype=dtype, device=device),
                    requires_grad=not mean_frozen,
                )
                self.sd = torch.nn.Parameter(
                    torch.tensor(sd_np, dtype=dtype, device=device),
                    requires_grad=not sd_frozen,
                )
                self.amp = torch.nn.Parameter(
                    torch.tensor(amp_np, dtype=dtype, device=device),
                    requires_grad=not amp_frozen,
                )

            def _coefficients(self):
                grid = torch.arange(
                    output_channels, dtype=self.mean.dtype, device=self.mean.device
                ) / output_channels
                mean = self.mean.unsqueeze(-1)
                sd = self.sd.unsqueeze(-1)
                amp = self.amp.unsqueeze(-1)
                temp = torch.exp(-0.5 * torch.square((grid - mean) / sd))
                norm = torch.sum(temp, dim=-1, keepdim=True)
                norm = torch.where(norm == 0, torch.ones_like(norm), norm)
                kernel = amp * temp / norm
                return torch.movedim(kernel, -1, 1)

            def forward(self, inputs):
                coefficients = self._coefficients()
                coeff_shape = list(coefficients.shape)
                flattened = torch.reshape(coefficients, (coefficients.shape[0], -1))
                output = torch.matmul(inputs, flattened)
                return torch.reshape(output, list(inputs.shape[:-1]) + coeff_shape[1:])

        return WeightGaussianExpandTorch()

    def from_keyword(keyword):
        # TODO
        pass

    @property
    def plot_kwargs(self):
        """Add incremented labels to each output channel for plot legend.

        See also
        --------
        Layer.plot

        """
        kwargs = {
            'label': [f'Channel {i}' for i in range(self.shape[1])]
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
