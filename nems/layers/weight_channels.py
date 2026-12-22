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
    def __init__(self, norm_coefficients=False, positive_only=False, **kwargs):
        """
        Linear weighting of input channels, akin to a dense layer.
        :param norm_coefficients: (False) if True, normalize coefficients to have variance 1
        :param positive_only: (False) if True, require coefficients to be >= 0
        :param kwargs: pass-through to Layer.__init__
        """
        require_shape(self, kwargs, minimum_ndim=2)
        self.norm_coefficients = norm_coefficients
        self.positive_only = positive_only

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
        # mean weights slightly greater than zero, but with larger sd to
        # permit some to be negative on random initializations

        # sparsely initialize a few weights to be different from the mean,
        # allows symmetry breaking for mean-intialized models
        m0 = np.zeros(np.prod(self.shape))
        n = self.shape[0]+1
        m0[::(n+1)]=0.01
        mean = np.reshape(m0, self.shape)

        mean += np.full(shape=self.shape, fill_value=0.01)

        # OLD: Smaller sd. Need to confirm this choice at some point
        #sd = np.full(shape=self.shape, fill_value=0.05)
        sd = np.full(shape=self.shape, fill_value=0.1)
        if self.positive_only:
            # coefficients must be >= 0
            prior = HalfNormal(mean)
            coefficients = Parameter(
                name='coefficients', shape=self.shape, prior=prior,
                bounds=(0,np.inf)
            )
        else:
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
        {digit}x{digit}x ... x{digit} : N-dimensional shape
            (input_channels, rank) or higher-dimensional.
        g : Use WeightChannelsGaussian (gaussian parameterization).
        b : Use WeightChannelsMulti (separate weights per output channel).
        n : Normalize coefficients (norm_coefficients=True).
        l2{value} : L2 regularizer, e.g. 'l2e-3'.
        i : Set layer input name to 'input'.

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
                kwargs['norm_coefficients'] = True
            elif op == 'p':
                kwargs['positive_only'] = True
            # [AGENT EDIT START | agent: claude | user: wingertj | reason: enable L1 / elastic-net (l1l2) regularizer on wc layers (backend already supports l1/l1l2); additive, l2 behavior unchanged. Used for sparsity/channel-dropping controls in the headfixed face-motor vs nuisance-channel comparison | date: 2026-07-17]
            elif op.startswith('l2') or op.startswith('l1'):
                kwargs['regularizer'] = op
            # [AGENT EDIT END]

        wc = wc_class(**kwargs)
        if 'i' in options:
            wc.input = 'input'

        return wc

    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: keyword options for Layer.label / long_label | date: 2026-12-20]
    def keyword_options(self, long=False):
        """Options in `wc` keyword form: b, g, p, n (+ regularizer if long)."""
        opts = []
        if isinstance(self, (WeightChannelsMulti, WeightChannelsMultiGaussian)):
            opts.append('b')
        if isinstance(self, (WeightChannelsGaussian, WeightChannelsMultiGaussian)):
            opts.append('g')
        if getattr(self, 'positive_only', False):
            opts.append('p')
        if getattr(self, 'norm_coefficients', False):
            opts.append('n')
        return opts + super().keyword_options(long=long)
    # [AGENT EDIT END]

    def as_tensorflow_layer(self, **kwargs):
        """Return a Keras layer that applies the weighted channel mixing.

        Contracts the 2nd dim of input (batch, time, channels, ...) with the
        first dim of coefficients (channels, rank, ...).
        """
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        norm_coefficients = self.norm_coefficients  # Python bool captured in closure

        class WeightChannelsTF(NemsKerasLayer):
            def call(self, inputs):
                if norm_coefficients:
                    n = tf.math.reduce_mean(self.coefficients**2)**0.5
                    c = tf.math.divide_no_nan(self.coefficients, n)
                    out = tf.tensordot(inputs, c, axes=[[2], [0]])
                else:
                    out = tf.tensordot(inputs, self.coefficients, axes=[[2], [0]])
                return out

        return WeightChannelsTF(self, **kwargs)

    # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
    def as_torch_layer(self, **kwargs):
        """Return an equivalent `NemsTorchLayer`. See `Layer.as_torch_layer`."""
        import torch
        from nems.backends.torch import NemsTorchLayer

        norm_coefficients = self.norm_coefficients

        class WeightChannelsTorch(NemsTorchLayer):
            def forward(self, inputs):
                c = self.coefficients
                if norm_coefficients:
                    s = c.square().mean().sqrt()
                    c = c / torch.where(s > 0, s, torch.ones_like(s))
                return torch.tensordot(inputs, c, dims=([2], [0]))

        return WeightChannelsTorch(self, **kwargs)
    # [AGENT EDIT END]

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
        """Return a Keras layer that applies per-channel weighted mixing."""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        class WeightChannelsMultiTF(NemsKerasLayer):
            def call(self, inputs):
                # Reshape inputs and coefficients so that matmul operates on the
                # last two dimensions. Handles tiled multi-channel inputs.
                if inputs.shape[-1] > self.coefficients.shape[0]:
                    d = int(inputs.shape[-1] / self.coefficients.shape[0])
                    inputs_ = tf.experimental.numpy.swapaxes(
                        tf.reshape(inputs, [-1, inputs.shape[1], d, self.coefficients.shape[0]]), -2, -1)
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

    # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
    def as_torch_layer(self, **kwargs):
        """Return an equivalent `NemsTorchLayer`. See `Layer.as_torch_layer`."""
        import torch
        from nems.backends.torch import NemsTorchLayer

        class WeightChannelsMultiTorch(NemsTorchLayer):
            def forward(self, inputs):
                n = self.coefficients.shape[0]
                if inputs.shape[-1] > n:
                    # Channels of all banks are stacked, apply same weights to each.
                    inputs = inputs.reshape(*inputs.shape[:2], -1, n).transpose(-2, -1)
                out = torch.matmul(torch.movedim(inputs, (1, 2), (-2, -1)),
                                   torch.movedim(self.coefficients, (0, 1), (-2, -1)))
                return torch.movedim(out, (-2, -1), (1, 2))

        return WeightChannelsMultiTorch(self, **kwargs)
    # [AGENT EDIT END]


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
            # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: document the sd bound and its history | date: 2026-11-23]
            Bounds: (0.005, np.inf). 0.005 reproduces 2024 fits: the 2024 TF
            layer left the lower bound unscaled by the x10 internal sd scaling,
            so a nominal 0.05 acted as 0.005. Enforcing 0.05 made fits worse
            (see nems_db .claude/skills/nems_models/references/fit_parity_2024_2026.md).
            Values of exactly 0 are set to machine epsilon (zero_to_epsilon).
            # [AGENT EDIT END]

        Returns
        -------
        nems.layers.base.Phi

        """

        mean_bounds = (-0.1, 1.1)
        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: restore 2024 effective sd lower bound (0.005); the 2024 TF bound left sd_lower unscaled by the x10 sd scaling, and fits rely on it (batch 343 vs 390 CNN gap) | date: 2026-11-23]
        # bounds on parameter values. 0.005 is very skinny for sd, but it seems to help
        sd_bounds = (0.005, np.inf)
        # [AGENT EDIT END]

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
        """Return a Keras layer that applies gaussian-weighted channel mixing.

        sd parameters are scaled by 10 internally to improve gradient stability,
        then divided back in `weights_to_values` when copying back to NEMS.
        """
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        # Scale up sd to improve gradient stability (sd is divided back by 10
        # in weights_to_values).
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
                return tf.tensordot(inputs, kernel, axes=[[2], [0]])

            def weights_to_values(self):
                values = self.parameter_values
                # Undo scaling.
                values['sd'] = values['sd'] / 10
                return values

        return WeightChannelsGaussianTF(self, new_values=new_values,
                                        new_bounds=new_bounds, **kwargs)

    # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
    def as_torch_layer(self, **kwargs):
        """Return an equivalent `NemsTorchLayer`. See `Layer.as_torch_layer`."""
        import torch
        from nems.backends.torch import NemsTorchLayer

        # Fit sd*10, as for TF, so that Adam takes the same relative steps.
        sd_lower, sd_upper = self.parameters['sd'].bounds
        new_values = {'sd': self.parameters['sd'].values * 10}
        new_bounds = {'sd': (sd_lower*10, sd_upper*10)}
        n_channels = self.shape[0]

        class WeightChannelsGaussianTorch(NemsTorchLayer):
            def forward(self, inputs):
                x = torch.arange(n_channels, dtype=inputs.dtype, device=inputs.device) / n_channels
                kernel = torch.exp(-0.5 * ((x - self.mean[..., None]) / (self.sd[..., None] / 10)).square())
                norm = kernel.sum(dim=-1, keepdim=True)
                # Same as numpy if all weights underflow to 0 (would be NaN).
                kernel = kernel / torch.where(norm == 0, torch.ones_like(norm), norm)
                return torch.tensordot(inputs, torch.movedim(kernel, -1, 0), dims=([2], [0]))

            def weights_to_values(self):
                values = self.parameter_values
                values['sd'] = values['sd'] / 10  # Undo scaling.
                return values

        return WeightChannelsGaussianTorch(self, new_values=new_values,
                                           new_bounds=new_bounds, **kwargs)
    # [AGENT EDIT END]

    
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
        """Get initial values for `WeightChannelsMultiGaussian.parameters`.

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
        """Return a Keras layer that applies gaussian-weighted per-channel mixing."""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        class WeightChannelsMultiGaussianTF(NemsKerasLayer):
            def call(self, inputs):
                out = tf.transpose(
                    tf.matmul(
                        tf.transpose(inputs, perm=[0, 3, 1, 2]),
                        tf.transpose(self.coefficients, perm=[2, 0, 1])
                    ),
                    perm=[0, 2, 3, 1]
                )
                return out

        return WeightChannelsMultiGaussianTF(self, **kwargs)

    # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
    def as_torch_layer(self, **kwargs):
        """Return an equivalent `NemsTorchLayer`. See `Layer.as_torch_layer`."""
        import torch
        from nems.backends.torch import NemsTorchLayer

        n_channels = self.shape[0]

        class WeightChannelsMultiGaussianTorch(NemsTorchLayer):
            def forward(self, inputs):
                # Coefficients and normalization match numpy `coefficients`.
                x = torch.arange(n_channels, dtype=inputs.dtype, device=inputs.device) / n_channels
                kernel = torch.exp(-0.5 * ((x - self.mean[..., None]) / self.sd[..., None]).square())
                kernel = torch.movedim(kernel, -1, 0)  # (channels, rank, banks)
                norm = kernel.sum(dim=-1, keepdim=True)
                kernel = kernel / torch.where(norm == 0, torch.ones_like(norm), norm)
                return torch.einsum('btcn,crn->btrn', inputs, kernel)

        return WeightChannelsMultiGaussianTorch(self, **kwargs)
    # [AGENT EDIT END]


class WeightGaussianExpand(Layer):
    """As WeightChannels, but sample coefficients from gaussian functions."""

    def initial_parameters(self):
        """Get initial values for `WeightGaussianExpand.parameters`.

        Layer parameters
        ----------------
        mean : scalar or ndarray
            Mean of gaussian, shape is `(shape[0],) + shape[2:]`.
            Prior:  TODO  # Currently using defaults
            Bounds: (0, 1)
        sd : scalar or ndarray
            Standard deviation of gaussian, same shape as mean.
            Prior:  TODO  # Currently using defaults
            Bounds: (0.2, np.inf)
        amp : scalar or ndarray
            Amplitude scaling of each gaussian, same shape as mean.
            Prior:  TODO  # Currently using defaults
            Bounds: (0.05, np.inf)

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
        """Return a Keras layer that expands inputs via gaussian-weighted channels.

        sd parameters are scaled by 10 internally to improve gradient stability,
        then divided back in `weights_to_values` when copying back to NEMS.
        """
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        # Scale up sd to improve gradient stability (sd is divided back by 10
        # in weights_to_values).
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

    # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
    def as_torch_layer(self, **kwargs):
        """Return an equivalent `NemsTorchLayer`. See `Layer.as_torch_layer`."""
        import torch
        from nems.backends.torch import NemsTorchLayer

        # Fit sd*10, as for TF.
        sd_lower, sd_upper = self.parameters['sd'].bounds
        new_values = {'sd': self.parameters['sd'].values * 10}
        new_bounds = {'sd': (sd_lower*10, sd_upper*10)}
        n_outputs = self.shape[1]

        class WeightGaussianExpandTorch(NemsTorchLayer):
            def forward(self, inputs):
                x = torch.arange(n_outputs, dtype=inputs.dtype, device=inputs.device) / n_outputs
                kernel = torch.exp(-0.5 * ((x - self.mean[..., None]) / (self.sd[..., None] / 10)).square())
                norm = kernel.sum(dim=-1, keepdim=True)
                kernel = self.amp[..., None] * kernel / torch.where(norm == 0, torch.ones_like(norm), norm)
                return torch.tensordot(inputs, torch.movedim(kernel, -1, 1), dims=([2], [0]))

            def weights_to_values(self):
                values = self.parameter_values
                values['sd'] = values['sd'] / 10  # Undo scaling.
                return values

        return WeightGaussianExpandTorch(self, new_values=new_values,
                                         new_bounds=new_bounds, **kwargs)
    # [AGENT EDIT END]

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
