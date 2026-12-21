import logging

import numpy as np
import scipy.signal
from scipy import interpolate

from .base import Layer, Phi, Parameter
from .tools import require_shape, pop_shape
from nems.registry import layer
from nems.distributions import Normal, HalfNormal
from nems.tools.arrays import broadcast_axes

log = logging.getLogger(__name__)


class FiniteImpulseResponse(Layer):

    def __init__(self, stride=1, include_anticausal=False, fshape=None, **kwargs):
        """Convolve linear filter(s) with input.

        Parameters
        ----------
        shape : N-tuple
            Determines the shape of `FIR.coefficients`. Axes should be:
            (T time bins, C input channels (rank),  ..., N output channels)
            where only the first two dimensions are required. Aside from the
            time and filter axes (index 0 and -1, respectively), the size of
            each dimension must match the size of the input's dimensions.

            If only two dimensions are present, a singleton dimension will be
            appended to represent a single output. For higher-dimensional data,
            users are responsible for adding this singleton dimension if needed.

        See also
        --------
        nems.layers.base.Layer

        Examples
        --------
        >>> fir = FiniteImpulseResponse(shape=(15,4))   # (time, input channels)
        >>> weighted_input = np.random.rand(10000, 4)   # (time, channels)
        >>> out = fir.evaluate(weighted_input)
        >>> out.shape
        (10000, 1)

        # strf alias
        >>> fir = STRF(shape=(25, 18))                   # full-rank STRF
        >>> spectrogram = np.random.rand(10000,18)
        >>> out = fir.evaluate(spectrogram)
        >>> out.shape
        (10000, 1)

        # FIR alias                                     
        >>> fir = FIR(shape=(25, 4, 100))               # rank 4, 100 filters
        >>> spectrogram = np.random.rand(10000,4)
        >>> out = fir.evaluate(spectrogram)
        >>> out.shape
        (10000, 1, 100)

        """
        require_shape(self, kwargs, minimum_ndim=2)
        self.stride = stride
        self.include_anticausal = include_anticausal
        try:
            x_ = self.fshape
        except:
            self.fshape = kwargs['shape']

        super().__init__(**kwargs)


    def initial_parameters(self):
        """Get initial values for `FIR.parameters`.
        
        Layer parameters
        ----------------
        coefficients : ndarray
            Shape matches `FIR.shape`.
            Prior:  Normal(mean=0, sd=1/size)
            Bounds: (-np.inf, np.inf)

        Returns
        -------
        nems.layers.base.Phi

        """
        mean = np.full(shape=self.shape, fill_value=0.0)
        #sd = np.full(shape=self.shape, fill_value=1/np.prod(self.shape))
        sd = np.full(shape=self.shape, fill_value=1/self.shape[0])
        # TODO: May be more appropriate to make this a hard requirement, but
        #       for now this should stop tiny filter sizes from causing errors.
        if mean.shape[0] > 2:
            #mean[1, :] = 2/np.prod(self.shape)
            #mean[2, :] = -1/np.prod(self.shape)
            mean[1, :] = 2 / self.shape[0]
            mean[2, :] = -1 / self.shape[0]
        prior = Normal(mean, sd)

        coefficients = Parameter(name='coefficients', shape=self.shape,
                                 prior=prior)
        return Phi(coefficients)

    @property
    def coefficients(self):
        """Filter that will be convolved with input.
        
        Re-parameterized subclasses should overwrite this so that `evaluate`
        doesn't need to change.

        Returns
        -------
        coefficients : ndarray
            coefficients.shape = WeightChannels.shape
        
        """
        return self.parameters['coefficients'].values

    def evaluate(self, input):
        """Convolve `FIR.coefficients` with input."""

        # Flip rank, any other dimensions except time & number of outputs.
        coefficients = self._reshape_coefficients()
        # Match number of outputs in input and coefficients by broadcasting.
        input, coefficients, _ = self._broadcast(input, coefficients)

        # Prepend zeros. (and append, if include_anticausal)
        padding = self._get_filter_padding(input, coefficients)
        input_with_padding = np.pad(input, padding)

        # Convolve each filter with the corresponding input channel.
        outputs = []
        n_filters = coefficients.shape[-1]
        for i in range(n_filters):
            y = scipy.signal.convolve(
                input_with_padding[...,i], coefficients[...,i], mode='valid'
                )
            outputs.append(y)

        # Concatenate on n_outputs axis
        output = np.stack(outputs, axis=-1)
        # Squeeze out rank dimension
        output = np.squeeze(output, axis=1)
        if self.stride > 1:
            output = output[::self.stride, ...]
        return output

    def _reshape_coefficients(self):
        """Get `coefficients` in the format needed for `evaluate`."""
        coefficients = self.coefficients
        if coefficients.ndim == 2:
            # Add a dummy filter/output axis
            coefficients = coefficients[..., np.newaxis]

        # Coefficients are applied "backwards" (convolution) relative to how
        # they are specified (filter), so have to flip all dimensions except
        # time and number of filters/outputs.
        flipped_axes = [1]  # Always flip rank
        other_dims = coefficients.shape[2:-1]
        for i, d in enumerate(other_dims):
            # Also flip any additional dimensions
            flipped_axes.append(i+2)
        coefficients = np.flip(coefficients, axis=flipped_axes)

        return coefficients

    def _broadcast(self, input, coefficients):
        """Internal for `evaluate`."""
        # Add axis for n output channels to input if one doesn't exist.
        # NOTE: This will only catch a missing output dimension for 2D data.
        #       For higher-dimensional data, the output dimension needs to be
        #       specified by users.
        insert_dim = None

        if input.ndim < 3:
            if input.shape[1] == coefficients.shape[2]:
                input = input[:, np.newaxis, :]
                insert_dim = 1
            else:
                input = input[..., np.newaxis]
                insert_dim = -1

        if input.shape[-1] < coefficients.shape[-1]:
            try:
                input = broadcast_axes(input, coefficients, axis=-1)
            except ValueError:
                raise TypeError(
                    "Last dimension of FIR input must match last dimension of "
                    "coefficients, or one must be broadcastable to the other."
                    )
        elif coefficients.shape[-1] < input.shape[-1]:
            try:
                coefficients = broadcast_axes(coefficients, input, axis=-1)
            except ValueError:
                raise TypeError(
                    "Last dimension of FIR input must match last dimension of "
                    "coefficients, or one must be broadcastable to the other."
                    )
        
        return input, coefficients, insert_dim

    def _get_filter_padding(self, input, coefficients):
        """Get zeros of correct shape to prepend to input on time axis."""
        filter_length = coefficients.shape[0]

        if self.include_anticausal:
            pre_length = int(np.floor(filter_length/2)) - 1
            post_length = filter_length - pre_length - 1
            padding = [[pre_length, post_length]] + [[0, 0]]*(input.ndim-1)
        else:
            # Prepend 0s on time axis, no padding on other axes
            padding = [[filter_length-1, 0]] + [[0, 0]]*(input.ndim-1)

        return padding

    @layer('fir')
    def from_keyword(keyword):
        """Construct FIR (or subclass) from keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape.
            (time, input channels a.k.a. rank, ..., output channels) 

        See also
        --------
        Layer.from_keyword
        
        """
        kwargs = {}
        fir_class = FiniteImpulseResponse

        options = keyword.split('.')
        kwargs['shape'] = pop_shape(options)
        for op in options:
            if op.startswith('p') and op[1].isdigit():
                # Pole-zero parameterization
                fir_class = PoleZeroFIR
                fs_idx = op.index('fs')
                zeros_idx = op.index('z')
                kwargs['n_poles'] = int(op[1:zeros_idx])
                kwargs['n_zeros'] = int(op[zeros_idx+1:fs_idx])
                kwargs['fs'] = int(op[fs_idx+2:])
            elif op.startswith('s'):
                kwargs['stride'] = int(op[1:])
            elif op.startswith('l2'):
                kwargs['regularizer'] = op
        fir = fir_class(**kwargs)

        return fir
    
    def as_tensorflow_layer(self, input_shape, **kwargs):
        """Convert FiniteImpulseResponse to a TensorFlow Keras Layer.
        
        Parameters
        ----------
        inputs : tf.Tensor or np.ndarray
            Initial input to Layer, supplied by TensorFlowBackend during model
            building.
        
        Returns
        -------
        FiniteImpulseResponseTF
        
        """

        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        old_c = self.parameters['coefficients']
        coefficients = self.coefficients
        if coefficients.ndim == 2:
            # Add a dummy filter/output axis
            coefficients = coefficients[..., np.newaxis]
        new_c = np.flip(coefficients, axis=0)
        filter_width, rank, _ = new_c.shape
        if new_c.ndim > 3:
            raise NotImplementedError(
                "FIR TF implementation currently only works for 2D data."
                )
        new_values = {'coefficients': new_c}  # override Parameter.values

        # Define broadcasting behavior for inputs and coefficients based on
        # input_shape and new_c.shape.
        broadcast_inputs, broadcast_coefficients, n_outputs = \
            self._define_tf_broadcasting(
                tf, input_shape, new_c
                )
        # Define convolution operation, depends on whether a GPU is available.
        convolve = self._define_tf_convolution(
            tf, filter_width, rank, n_outputs
            )

        class FiniteImpulseResponseTF(NemsKerasLayer):
            def weights_to_values(self):
                c = self.parameter_values['coefficients']
                unflipped = np.flip(c, axis=0)  # Undo flip time
                unshaped = np.reshape(unflipped, old_c.shape)

                return {'coefficients': unshaped}

            def call(self, inputs):
                # This will add an extra dim if there is no output dimension.
                input_width = tf.shape(inputs)[1] # tf.shape(inputs)[1] or inputs.shape[1]
                # Broadcast output shape if needed.
                inputs = broadcast_inputs(inputs)
                coefficients = broadcast_coefficients(self.coefficients)
                # Make None shape explicit
                rank_4 = tf.reshape(inputs, [-1, input_width, rank, n_outputs])
                return convolve(rank_4, coefficients)

            def compute_output_shape(self, input_shape):
                # input_shape: (batch, time, channels) or similar; preserve batch/time
                try:
                    batch = input_shape[0]
                    time = input_shape[1]
                except Exception:
                    # Fallback to unknown dims
                    return (None, None, n_outputs)
                return (batch, time, n_outputs)

        return FiniteImpulseResponseTF(self, new_values=new_values, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a PyTorch layer wrapping FiniteImpulseResponse (FIR).
        
        Parameters
        ----------
        device : str; default='cpu'
            PyTorch device ('cpu', 'cuda', etc.)
        dtype : torch.dtype or None; default=torch.float32
            PyTorch data type.
            
        Returns
        -------
        torch.nn.Module
            A PyTorch module that implements the FIR operation via conv1d.
        """
        import torch
        
        if dtype is None:
            dtype = torch.float32
        
        stride = int(self.stride)
        coefficients = self.coefficients  # (taps, n_channels) or (taps, rank, n_filters)
        
        # Ensure 3D: (taps, in_channels, out_channels)
        if coefficients.ndim == 2:
            coefficients = coefficients[..., np.newaxis]
        
        taps, in_channels, out_channels = coefficients.shape
        
        # Flip time axis (FIR semantics: newest input is at time t=0)
        coefficients_flipped = np.flip(coefficients, axis=0)
        
        # PyTorch conv1d expects kernel shape (out_channels, in_channels, kernel_size)
        # We have (kernel_size, in_channels, out_channels)
        kernel_np = np.transpose(coefficients_flipped, (2, 1, 0))
        kernel_np = np.ascontiguousarray(kernel_np, dtype=np.float32)
        
        is_frozen = self.parameters['coefficients'].is_frozen
        
        class FiniteImpulseResponseTorch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.kernel = torch.nn.Parameter(
                    torch.tensor(kernel_np, dtype=dtype, device=device),
                    requires_grad=not is_frozen
                )
                self.stride = stride
                self.taps = taps
                self.in_channels = in_channels
                self.out_channels = out_channels
            
            def forward(self, x):
                # Input: (batch, time, in_channels) or (time, in_channels)
                # Goal: Output (batch, time, out_channels) or (time, out_channels)
                
                # Handle case without batch dimension
                input_2d = (x.ndim == 2)
                if input_2d:
                    x = x.unsqueeze(0)  # Add batch dim: (time, in_ch) -> (1, time, in_ch)

                pad_amount = self.taps - 1
                if x.ndim == 3:
                    # x: (batch, time, in_channels)
                    _, _, n_in = x.shape
                    if n_in != self.in_channels:
                        raise ValueError(
                            f"FIR expected in_channels={self.in_channels}, got {n_in}."
                        )
                    x_conv = x.transpose(1, 2)
                    x_padded = torch.nn.functional.pad(x_conv, (pad_amount, 0))
                    y = torch.nn.functional.conv1d(
                        x_padded,
                        self.kernel,
                        stride=self.stride,
                    )
                    y = y.transpose(1, 2)
                elif x.ndim == 4:
                    # x: (batch, time, in_channels, n_outputs)
                    batch_size, _, n_in, n_outputs = x.shape
                    if n_in != self.in_channels:
                        raise ValueError(
                            f"FIR expected in_channels={self.in_channels}, got {n_in}."
                        )
                    if n_outputs != self.out_channels:
                        raise ValueError(
                            "FIR grouped mode expects input last dim to match "
                            f"out_channels ({self.out_channels}), got {n_outputs}."
                        )
                    # Group channels by output so each output uses its own filter.
                    x_grouped = x.permute(0, 3, 2, 1).reshape(
                        batch_size,
                        n_outputs * n_in,
                        -1,
                    )
                    x_padded = torch.nn.functional.pad(x_grouped, (pad_amount, 0))
                    y = torch.nn.functional.conv1d(
                        x_padded,
                        self.kernel,
                        stride=self.stride,
                        groups=n_outputs,
                    )
                    y = y.transpose(1, 2)
                else:
                    raise ValueError(
                        "FIR torch layer expects input with 2, 3, or 4 dims "
                        "(time, channels), (samples, time, channels), or "
                        "(samples, time, in_channels, outputs)."
                    )
                
                # Remove batch dim if input was 2D
                if input_2d:
                    y = y.squeeze(0)
                
                return y
        
        torch_layer = FiniteImpulseResponseTorch()
        
        # Store metadata for sync function
        torch_layer._nems_kernel_shape = kernel_np.shape
        torch_layer._original_coeff_shape = coefficients.shape
        torch_layer._taps = taps
        torch_layer._in_channels = in_channels
        torch_layer._out_channels = out_channels
        
        return torch_layer
    
    def _sync_torch_to_nems(self, param_dict):
        """Convert PyTorch 'kernel' parameter back to NEMS 'coefficients'.
        
        The torch layer stores kernel as (out_channels, in_channels, kernel_size),
        but NEMS expects coefficients as (taps, in_channels, out_channels).
        This method undoes the transpose and time flip.
        """
        if 'kernel' not in param_dict:
            return param_dict
        
        kernel = param_dict.pop('kernel')  # (out_channels, in_channels, kernel_size)
        
        # Undo the transpose: (out_channels, in_channels, kernel_size) -> (kernel_size, in_channels, out_channels)
        coefficients = np.transpose(kernel, (2, 1, 0))
        
        # Undo the time flip
        coefficients = np.flip(coefficients, axis=0)
        
        # If original was 2D, squeeze back
        if coefficients.shape[-1] == 1:
            coefficients = coefficients[..., 0]
        
        param_dict['coefficients'] = coefficients
        return param_dict

    def _define_tf_broadcasting(self, tf, input_shape, new_c):
        """Internal for `as_tensorflow_layer`.
        
        Builds `broadcast_inputs` and `broadcast_coefficients` for use inside
        `call` method.

        Parameters
        ----------
        tf : package
            Reference to imported TensorFlow package.
        input_shape : tuple
            Shape of inputs.
        new_c : np.ndarray
            Reshaped coefficients.

        Returns
        -------
        broadcast_inputs : function
        broadcast_coefficients : function
        n_outputs : int
            Number of broadcasted outputs.

        """

        # Fake input to set up correct broadcasting behavior.
        # Only the number of outputs matters, this drops the batch dimension.
        # TODO: This might mess up with multiple batches similar to WC?
        #       Need to check if list?
        fake_shape = []
        for dim in input_shape[1:]:
            if dim is None:
                fake_shape.append(1)
            else:
                fake_shape.append(int(dim))
        fake_inputs = np.empty(shape=tuple(fake_shape))
        new_inputs, broadcast_c, insert_dim = self._broadcast(fake_inputs, new_c)
        new_coefs_shape = list(new_c.shape[:-1]) + [broadcast_c.shape[-1]]
        new_inputs_shape = list(new_inputs.shape)
        n_outputs = new_coefs_shape[-1]

        if new_inputs_shape[-1] > input_shape[-1]:
            # If output dimension increased, then TF needs to broadcast output
            # dimension of input in call function.
            if new_inputs.ndim > fake_inputs.ndim:
                # A singleton output dimension needs to be appended as well.
                @tf.function
                def expand_inputs(inputs):
                    return tf.expand_dims(inputs, axis=-1)
            else:
                @tf.function
                def expand_inputs(inputs):
                    return inputs

            @tf.function()
            def broadcast_inputs(inputs):
                # Convert None batch shape to int, add singleton output dim
                # if needed. Then broadcast outputs.
                batch_size = tf.keras.backend.shape(inputs)[0]
                shape = [batch_size] + new_inputs_shape
                return tf.broadcast_to(expand_inputs(inputs), shape)

        elif new_inputs.ndim > fake_inputs.ndim:
            # print(new_inputs_shape)
            # print(input_shape)

            @tf.function()
            def broadcast_inputs(inputs):
                # Convert None batch shape to int, add singleton output dim
                # if needed. Then broadcast outputs.
                batch_size = tf.keras.backend.shape(inputs)[0]
                shape = [batch_size] + new_inputs_shape
                # insert_dim is where a dummy dimension was added to the inputs
                # so that the summing occurs (or not) across the appropriate dims
                # SVD 2025-08-13 -- special case where insert dim is -1, don't add 1
                if insert_dim>=0:
                    ii = insert_dim+1
                else:
                    ii = insert_dim
                return tf.broadcast_to(tf.expand_dims(inputs, axis=ii), shape)

        else:
            # Otherwise, don't need to do anything to inputs.
            @tf.function
            def broadcast_inputs(inputs):
                # This will still add a singleton output dim if needed.
                #return tf.reshape(inputs, new_inputs_shape)
                return inputs

        if new_coefs_shape[-1] > new_c.shape[-1]:
            # Coefficients outputs increased, need to broadcast coefs in call.
            @tf.function
            def broadcast_coefficients(coefficients):
                return tf.broadcast_to(coefficients, new_coefs_shape)
        else:
            # Otherwise, don't need to do anything to coefficients.
            @tf.function
            def broadcast_coefficients(coefficients): return coefficients
        
        return broadcast_inputs, broadcast_coefficients, n_outputs

    def _define_tf_convolution(self, tf, filter_width, rank, n_outputs):
        """Internal for `as_tensorflow_layer`.
        
        Builds `convolution` function for use in `call` method.

        Parameters
        ----------
        tf : package
            Reference to imported TensorFlow package.
        filter_width, rank, n_outputs : coefficient shape components 

        Returns
        -------
        convolution : function
        
        """

        num_gpus = len(tf.config.list_physical_devices('GPU'))
        stride = self.stride
        if num_gpus == 0:
            # Use CPU-compatible (but slower) version.
            @tf.function
            def convolve(inputs, coefficients):
                # Reorder coefficients to shape (n outputs, time, rank, 1)
                new_coefs = tf.expand_dims(
                    tf.transpose(coefficients, [2, 0, 1]), -1
                    )
                if self.include_anticausal:
                    pre_length = int(np.floor(filter_width / 2)) - 1
                    post_length = filter_width - pre_length - 1
                    padded_input = tf.pad(
                        inputs, [[0, 0], [pre_length, post_length], [0, 0], [0, 0]]
                    )
                else:
                    padded_input = tf.pad(
                        inputs, [[0, 0], [filter_width-1, 0], [0, 0], [0, 0]]
                        )
                # Reorder input to shape (n outputs, batch, time, rank)
                x = tf.transpose(padded_input, [3, 0, 1, 2])
                fn = lambda t: tf.cast(tf.nn.conv1d(  # TODO: don't like forcing dtype here
                    t[0], t[1], stride=stride, padding='VALID'
                    ), tf.float64)
                # Apply convolution for each output
                y = tf.map_fn(
                    fn=fn,
                    elems=(x, new_coefs),
                    fn_output_signature=tf.float64
                    )
                # Reorder output back to (batch, time, n outputs)
                z = tf.transpose(tf.squeeze(y, axis=3), [1, 2, 0])
                return z
        else:
            # Use GPU-only version (grouped convolutions), much faster.
            @tf.function
            def convolve(inputs, coefficients):
                input_width = tf.shape(inputs)[1]
                # Reshape will group by output before rank w/o transpose.
                #print("input shape:", inputs.shape.as_list(), "coef shape:", coefficients.shape.as_list())
                transposed = tf.transpose(inputs, [0, 1, 3, 2])
                # Collapse rank and n_outputs to one dimension.
                # -1 for batch size b/c it can be None.
                reshaped = tf.reshape(
                    transposed, [-1, input_width, rank*n_outputs]
                    )
                if self.include_anticausal:
                    pre_length = int(np.floor(filter_width / 2)) - 1
                    post_length = filter_width - pre_length - 1
                    padded_input = tf.pad(
                        reshaped, [[0, 0], [pre_length, post_length], [0, 0]]
                        )
                else:
                    # Prepend 0's on time axis as initial conditions for filter.
                    padded_input = tf.pad(
                        reshaped, [[0, 0], [filter_width-1, 0], [0, 0]]
                        )
                # Convolve filters with input slices in groups of size `rank`.
                y = tf.nn.conv1d(
                    padded_input, coefficients, stride=stride, padding='VALID'
                    )
                return y

        return convolve

# Alias
class FIR(FiniteImpulseResponse):
    pass
    

class STRF(FiniteImpulseResponse):
    """
    agglomerated WeightChannels + FIR filter for low-rank STRF layer

    TODO: support for activation function?
    """
    def __init__(self, stride=1, include_anticausal=False, activation=None,
                 skip_alpha=0, skip_layer=None,
                 wshape=None, fshape=None, nout=1, **kwargs):
        """
        Spectrotemporal filter

        Parameters
        ----------
        shape : N-tuple
            Determines the shape of `STRF.coefficients`. Axes should be:
            (C, [R,] T, [N]) (C=input channels, R=rank, T=time bins, N=output channels)
            All four dims specified:
               wcoefficients: C x R
               coefficients: R x T x N
            Only Three dimensions: shape=(C,R,T): 1 output
               wcoefficients: C x R
               coefficients: R x T
            Temporal filter will be applied to last dimension of input, and channel
            weighting will be appled to second-to-last dimension [.., C, T]

        See also
        --------
        nems.layers.base.Layer

        Examples
        --------
        >>> strf = STRF(shape=(4,1,15,2))   # (time, input channels)
        >>> weighted_input = np.random.rand(10000, 4)   # (time, channels)
        >>> out = fir.evaluate(weighted_input)
        >>> out.shape
        (10000, 2)

        """
        require_shape(self, kwargs, minimum_ndim=2)
        self.stride = stride
        self.activation = activation
        if skip_layer is not None:
            if skip_layer:
                skip_alpha=1
            else:
                skip_alpha=0
        self.skip_alpha = skip_alpha
        self.include_anticausal = include_anticausal

        # separate shapes for spectral weighting and fir transformations
        shape = list(kwargs['shape'])
        self.wshape = [shape[0], shape[1]]  # compatible with WeightChannels
        self.fshape = [shape[2], shape[1]]  # compatible with FiniteImpulseResponse
        if len(shape)==4:
            self.wshape.append(shape[3])
            self.fshape.append(shape[3])
            if self.fshape[0]>1:
                self.nout=(1,shape[3])
            else:
                self.nout=(1,shape[2])
        else:
            if self.fshape[0]>1:
                self.nout=(1,1)
            else:
                self.nout=(1,shape[1])

        super().__init__(**kwargs)


    def initial_parameters(self):
        """Get initial values for `STRF.parameters`.
        
        Layer parameters
        ----------------
        coefficients : ndarray T x R x N or T x C x N
            Shape matches `STRF.shape[:2]`.
            Prior:  Normal(mean=0, sd=1/T
            Bounds: (-np.inf, np.inf)
        wcoefficients : ndarray C x R or empty
            Shape matches `STRF.shape[2:]`.
            Prior:  Normal(mean=1/(C*2), sd=1/C)
            Bounds: (-np.inf, np.inf)

        Returns
        -------
        tuple (wcoefficients, coefficients) of (nems.layers.base.Phi, nems.layers.base.Phi)

        """
        wshape = self.wshape  # compatible with WeightChannels
        fshape = self.fshape  # compatible with FiniteImpulseResponse
        nout = self.nout
        
        # wmean = np.full(shape=wshape, fill_value=1/wshape[0]/2)
        wmean = np.full(shape=wshape, fill_value=0.01)
        fmean = np.full(shape=fshape, fill_value=0.0)
        if fshape[0]>=10:
            # assume not that many layers with long integration time
            fmean[1] = 2/fshape[0]
            fmean[2] = -1/fshape[0]
        elif fshape[0]>2:
            # assume possibility of short integration time (ie, lag 0)
            # TODO: May be more appropriate to make this a hard requirement, but
            #       for now this should stop tiny filter sizes from causing errors.
            fmean[0] = 0.5/fshape[0]
            fmean[1] = 0.5/fshape[0]
            fmean[2] = -0.5/fshape[0]

        # wsd = np.full(shape=wshape, fill_value=1/wshape[0])
        wsd = np.full(shape=wshape, fill_value=0.05)
        fsd = np.full(shape=fshape, fill_value=1/fshape[0])
            
        wprior = Normal(wmean, wsd)
        fprior = Normal(fmean, fsd)
        shiftprior = Normal(np.zeros(shape=nout), np.ones(shape=nout)/100)
        if np.abs(self.skip_alpha)>0:
            alphaprior = Normal(np.array([np.abs(self.skip_alpha)]), np.array([0.1]))
        else:
            alphaprior = Normal(np.array([0]), np.array([1]))

        wcoefficients = Parameter(name='wcoefficients', shape=wshape, prior=wprior)
        coefficients = Parameter(name='coefficients', shape=fshape, prior=fprior)
        shift = Parameter('shift', shape=nout, prior=shiftprior)
        alpha = Parameter('alpha', shape=(1,), prior=alphaprior)

        return Phi(wcoefficients, coefficients, shift, alpha)

    """ TODO: Make sure simply of to inherit from FiniteImpulseResponse?? """
    # @property
    # def coefficients(self):

    @property
    def wcoefficients(self):
        """Filter that will weight the input into R channels input.
        
        Re-parameterized subclasses should overwrite this so that `evaluate`
        doesn't need to change.

        Returns
        -------
        wcoefficients : ndarray
            wcoefficients.shape = WeightChannels.shape
        
        """
        return self.parameters['wcoefficients'].values

    @property
    def strf(self):
        """
        computes effective STRF for layer by matrix multiplication
        of w and f coefficients
        """
        w = self.parameters['wcoefficients'].values
        f = self.parameters['coefficients'].values
        w = np.moveaxis(w, 2, 0)
        f = np.moveaxis(f, (2, 0), (0, 2))

        return np.moveaxis(w @ f, 0, 2)


    def evaluate(self, input):

        wcoefficients, coefficients, shift, alpha = self.get_parameter_values()
        
        """Weight input with `STRF.wcoefficients`"""
        input1 = np.tensordot(input, wcoefficients, axes=(1, 0))

        """Convolve `FIR.coefficients` with weighted input."""
        if self.fshape[0]>1:
            # Flip rank, any other dimensions except time & number of outputs.
            coefficients = self._reshape_coefficients()
            # Match number of outputs in input and coefficients by broadcasting.
            input1, coefficients, _ = self._broadcast(input1, coefficients)
    
            # Prepend zeros. (and append, if include_anticausal)
            padding = self._get_filter_padding(input1, coefficients)
            input_with_padding = np.pad(input1, padding)
    
            # Convolve each filter with the corresponding input channel.
            outputs = []
            n_filters = coefficients.shape[-1]
            for i in range(n_filters):
                y = scipy.signal.convolve(
                    input_with_padding[...,i], coefficients[...,i], mode='valid'
                    )
                outputs.append(y)
    
            # Concatenate on n_outputs axis
            output = np.stack(outputs, axis=-1)
            # Squeeze out rank dimension
            output = np.squeeze(output, axis=1)
            if self.stride > 1:
                output = output[::self.stride, ...]
        else:
            output = input1

        output += shift

        if self.skip_alpha<0:
            if input.shape[-1]<output.shape[-1]:
                #log.info(f"{input.shape}, {output.shape} {input.shape[-1]}")
                output[:, :input.shape[-1]] = output[:, :input.shape[-1]] + input * alpha
            else:
                #log.info(f"{input.shape}, {output.shape} {output.shape[-1]}")
                output = output + input[:, :output.shape[-1]] * alpha

        if self.activation=='relu':
            output[output<0]=0
            
        if self.skip_alpha>0:
            if input.shape[-1]<output.shape[-1]:
                #log.info(f"{input.shape}, {output.shape} {input.shape[-1]}")
                output[:, :input.shape[-1]] = output[:, :input.shape[-1]] + input * alpha
            else:
                #log.info(f"{input.shape}, {output.shape} {output.shape[-1]}")
                output = output + input[:, :output.shape[-1]] * alpha

        return output

    """ TODO: Make sure simply of to inherit from FiniteImpulseResponse?? """
    #def _reshape_coefficients(self):

    #def _broadcast(self, input, coefficients):

    #def _get_filter_padding(self, input, coefficients):

    @layer('strf')
    def from_keyword(keyword):
        """Construct STRF bank layer from keyword

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape.
            (time, input channels a.k.a. rank, ..., output channels) 

        See also
        --------
        Layer.from_keyword
        
        """
        kwargs = {}

        options = keyword.split('.')
        kwargs['shape'] = pop_shape(options)
        for op in options[1:]:
            if op in ['lvl','dexp','relu']:
                # default is None
                kwargs['activation']=op
            elif op == 'skl':
                kwargs['skip_alpha'] = -0.5
            elif op == 'sk':
                kwargs['skip_alpha'] = 0.5
            elif op.startswith('skl'):
                kwargs['skip_alpha'] = -int(op[2:]) / 100
            elif op.startswith('sk'):
                kwargs['skip_alpha'] = int(op[2:]) / 100
            elif op.startswith('s'):
                kwargs['stride'] = int(op[1:])
            elif op.startswith('l2'):
                kwargs['regularizer'] = op

        strf = STRF(**kwargs)

        return strf
    
    def as_tensorflow_layer(self, input_shape, **kwargs):
        """Convert FiniteImpulseResponse to a TensorFlow Keras Layer.
        
        Parameters
        ----------
        input_shape : tf.Tensor or np.ndarray
            Initial input to Layer, supplied by TensorFlowBackend during model
            building.
        
        Returns
        -------
        STRFTF
        
        """

        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        old_c = self.parameters['coefficients']
        coefficients = self.coefficients
        if coefficients.ndim == 2:
            # Add a dummy filter/output axis
            coefficients = coefficients[..., np.newaxis]
        new_c = np.flip(coefficients, axis=0)
        filter_width, rank, _ = new_c.shape
        if new_c.ndim > 3:
            raise NotImplementedError(
                "FIR TF implementation currently only works for 2D data."
                )
        new_values = {'coefficients': new_c}  # override Parameter.values

        # Define broadcasting behavior for inputs and coefficients based on
        # input_shape and new_c.shape.
        broadcast_inputs, broadcast_coefficients, n_outputs = \
            self._define_tf_broadcasting(
                tf, input_shape, new_c
                )
        # Define convolution operation, depends on whether a GPU is available.
        convolve = self._define_tf_convolution(
            tf, filter_width, rank, n_outputs
            )
        activation = self.activation
        skip_alpha = self.skip_alpha
        fir_len = self.fshape[0]

        class STRFTF(NemsKerasLayer):
            def weights_to_values(self):
                c = self.parameter_values['coefficients']
                unflipped = np.flip(c, axis=0)  # Undo flip time
                unshaped = np.reshape(unflipped, old_c.shape)

                return {'coefficients': unshaped, 
                        'wcoefficients': self.parameter_values['wcoefficients'],
                        'shift': self.parameter_values['shift']}

            def call(self, inputs):
                #print(inputs.shape, self.wcoefficients.shape)
                #inputs1 = inputs
                inputs1 = tf.tensordot(inputs, self.wcoefficients, axes=[[2], [0]])
                #print(inputs1.shape)
                if fir_len>1:
                    # This will add an extra dim if there is no output dimension.
                    input_width = tf.shape(inputs1)[1] # tf.shape(inputs)[1] or inputs.shape[1]
                    #print(input_width)
                    # Broadcast output shape if needed.
                    #inputs1 = broadcast_inputs(inputs1)
                    coefficients = broadcast_coefficients(self.coefficients)
                    # Make None shape explicit
                    #print(inputs1.shape)
                    rank_4 = tf.reshape(inputs1, [-1, input_width, rank, n_outputs])
                    #print(rank_4.shape, coefficients.shape)
                    
                    out = convolve(rank_4, coefficients) + self.shift
                else:
                    out = inputs1
                    
                if skip_alpha < 0:
                    if inputs.shape[-1]<out.shape[-1]:
                        #print(f"{inputs.shape}, {out.shape} {inputs.shape[-1]} alpha={skip_alpha}")
                        #out[:, :, :inputs.shape[-1] = out[:, :, :inputs.shape[-1]] + inputs
                        
                        # Extract the slice
                        slice_out = out[:,:,:inputs.shape[-1]]
                        slice_out_remaining = out[:, :, inputs.shape[-1]:]
                        
                        # Add the inputs to the slice
                        updated_out = slice_out + inputs * self.alpha

                        # Create the updated tensor
                        out = tf.concat([updated_out, slice_out_remaining], axis=2)
                    else:
                        #print(f"{inputs.shape}, {out.shape} {out.shape[-1]} alpha={skip_alpha}")
                        out = out + inputs[:, :, :out.shape[-1]] * self.alpha

                if activation == 'relu':
                    out = tf.nn.relu(out)
                    
                if skip_alpha>0:
                    if inputs.shape[-1]<out.shape[-1]:
                        #print(f"{inputs.shape}, {out.shape} {inputs.shape[-1]} alpha={skip_alpha}")
                        #out[:, :, :inputs.shape[-1] = out[:, :, :inputs.shape[-1]] + inputs
                        
                        # Extract the slice
                        slice_out = out[:, :, :inputs.shape[-1]]
                        slice_out_remaining = out[:, :, inputs.shape[-1]:]
                        
                        # Add the inputs to the slice
                        updated_out = slice_out + inputs * self.alpha

                        # Create the updated tensor
                        out = tf.concat([updated_out, slice_out_remaining], axis=2)
                    else:
                        #print(f"{inputs.shape}, {out.shape} {out.shape[-1]} alpha={skip_alpha}")
                        out = out + inputs[:, :, :out.shape[-1]] * self.alpha

                return out

            def compute_output_shape(self, input_shape):
                try:
                    batch = input_shape[0]
                    time = input_shape[1]
                except Exception:
                    return (None, None, n_outputs)
                return (batch, time, n_outputs)

        return STRFTF(self, new_values=new_values, **kwargs)

    def as_torch_layer(self, device='cpu', dtype=None):
        """Create a native torch implementation for STRF."""
        import torch
        import torch.nn.functional as F

        if dtype is None:
            dtype = torch.float32

        values = {
            'wcoefficients': np.asarray(self.wcoefficients, dtype=np.float32),
            'coefficients': np.asarray(self.coefficients, dtype=np.float32),
            'shift': np.asarray(self.parameters['shift'].values, dtype=np.float32),
            'alpha': np.asarray(self.parameters['alpha'].values, dtype=np.float32),
        }
        frozen = {
            name: self.parameters[name].is_frozen
            for name in ('wcoefficients', 'coefficients', 'shift', 'alpha')
        }

        stride = int(self.stride)
        skip_alpha = float(self.skip_alpha)
        activation = self.activation
        include_anticausal = bool(self.include_anticausal)
        fir_len = int(self.fshape[0])

        class STRFTorch(torch.nn.Module):
            supports_autograd = True

            def __init__(self):
                super().__init__()
                for name in ('wcoefficients', 'coefficients', 'shift', 'alpha'):
                    setattr(
                        self,
                        name,
                        torch.nn.Parameter(
                            torch.tensor(values[name], dtype=dtype, device=device),
                            requires_grad=not frozen[name],
                        ),
                    )

            def _apply_fir(self, weighted):
                # weighted: (batch, time, rank[, n_outputs])
                if weighted.ndim == 3:
                    weighted = weighted.unsqueeze(-1)
                if weighted.ndim != 4:
                    raise ValueError(
                        "STRFTorch weighted input must be 3D or 4D after spectral projection."
                    )

                batch_size, time_steps, rank_dim, n_outputs = weighted.shape
                x = weighted.permute(0, 3, 1, 2)  # (batch, n_outputs, time, rank)

                if include_anticausal:
                    pre_length = int(np.floor(fir_len / 2)) - 1
                    post_length = fir_len - pre_length - 1
                else:
                    pre_length = fir_len - 1
                    post_length = 0

                x = F.pad(x, (0, 0, pre_length, post_length))

                coefficients = self.coefficients
                if coefficients.ndim == 2:
                    coefficients = coefficients.unsqueeze(-1)
                # torch conv is cross-correlation; numpy STRF path is scipy convolution.
                # Net effect of numpy path is time-reversed coefficients.
                coefficients = torch.flip(coefficients, dims=[0])
                kernel = coefficients.permute(2, 0, 1).unsqueeze(1)

                out = F.conv2d(
                    x,
                    kernel,
                    stride=(stride, 1),
                    groups=int(n_outputs),
                )  # (batch, n_outputs, time, 1)
                out = out.squeeze(-1).permute(0, 2, 1)  # (batch, time, n_outputs)
                return out

            def forward(self, inputs):
                input_2d = (inputs.ndim == 2)
                if input_2d:
                    inputs = inputs.unsqueeze(0)
                if inputs.ndim != 3:
                    raise ValueError(
                        "STRFTorch expects (time, channels) or "
                        "(samples, time, channels) input."
                    )

                weighted = torch.tensordot(inputs, self.wcoefficients, dims=([2], [0]))

                if fir_len > 1:
                    out = self._apply_fir(weighted)
                else:
                    # Match numpy path for single-tap FIR.
                    out = weighted
                    if out.ndim == 4 and out.shape[2] == 1:
                        out = out[:, :, 0, :]
                    if out.ndim != 3:
                        raise ValueError(
                            "STRFTorch single-tap mode currently requires rank=1."
                        )

                out = out + self.shift

                if skip_alpha < 0:
                    if inputs.shape[-1] < out.shape[-1]:
                        head = out[..., :inputs.shape[-1]] + (inputs * self.alpha)
                        tail = out[..., inputs.shape[-1]:]
                        out = torch.cat([head, tail], dim=-1)
                    else:
                        out = out + (inputs[..., :out.shape[-1]] * self.alpha)

                if activation == 'relu':
                    out = torch.relu(out)

                if skip_alpha > 0:
                    if inputs.shape[-1] < out.shape[-1]:
                        head = out[..., :inputs.shape[-1]] + (inputs * self.alpha)
                        tail = out[..., inputs.shape[-1]:]
                        out = torch.cat([head, tail], dim=-1)
                    else:
                        out = out + (inputs[..., :out.shape[-1]] * self.alpha)

                if input_2d:
                    out = out.squeeze(0)
                return out

        return STRFTorch()

    """ TODO: Make sure simply of to inherit from FiniteImpulseResponse?? """
    #def _define_tf_broadcasting(self, tf, input_shape, new_c):

    #def _define_tf_convolution(self, tf, filter_width, rank, n_outputs):



class PoleZeroFIR(FiniteImpulseResponse):

    def __init__(self, n_poles, n_zeros, fs, **kwargs):
        """TODO: docs.
        
        TODO: Possible to remove need for sampling rate?
        
        """
        self.n_poles = n_poles
        self.n_zeros = n_zeros
        self.fs = fs
        require_shape(self, kwargs, minimum_ndim=2, maximum_ndim=3)
        super().__init__(**kwargs)

    def initial_parameters(self):
        """TODO: docs."""

        # TODO: explain choice of priors
        rank = self.shape[1]
        if len(self.shape) == 3:
            n_filters = self.shape[2]
        else:
            n_filters = 1
        pole_set = np.array([[[0.8, -0.4, 0.1, 0.0, 0]]])[..., :self.n_poles]
        zero_set = np.array([[[0.1,  0.1, 0.1, 0.1, 0]]])[..., :self.n_zeros]

        poles_prior = Normal(
            mean = pole_set.repeat(rank, 0).repeat(n_filters, 1),
            sd = np.ones((rank, n_filters, self.n_poles))*0.3,
            )
        zeros_prior = Normal(
            mean = zero_set.repeat(rank, 0).repeat(n_filters, 1),
            sd = np.ones((rank, n_filters, self.n_zeros))*0.2,
            )
        delays_prior = HalfNormal(sd = np.ones((rank, n_filters))*0.02)
        gains_prior = Normal(
            mean = np.zeros((rank, n_filters))+0.1,
            sd = np.ones((rank, n_filters))*0.2
            )

        poles = Parameter('poles', shape=(rank, n_filters, self.n_poles),
                          prior=poles_prior, bounds=(-1, 1))
        zeros = Parameter('zeros', shape=(rank, n_filters, self.n_zeros),
                          prior=zeros_prior, bounds=(-1, 1))
        # TODO: what do the delays do exactly?
        delays = Parameter('delays', shape=(rank, n_filters),
                           prior=delays_prior, bounds=(0, np.inf))
        gains = Parameter('gains', shape=(rank, n_filters),
                          prior=gains_prior)

        return Phi(poles, zeros, delays, gains)

    @property
    def coefficients(self):
        """TODO: docs."""
        poles, zeros, delays, gains = self.get_parameter_values()

        n_taps, rank = self.shape[:2]
        if len(self.shape) == 2:
            n_filters = 1
        else:
            n_filters = self.shape[-1]

        coefficients = np.zeros((n_taps, rank, n_filters))

        # TODO: can we do this without fs?
        # TODO: explain why 5*original
        fs2 = 5*self.fs                      

        for i in range(rank):
            for j in range(n_filters):
                # TODO: rename variables, improve documentation.
                #       still don't really know what this is doing.
                t = np.arange(0, n_taps*5 + 1) / fs2
                h = scipy.signal.ZerosPolesGain(
                    zeros[i,j], poles[i,j], gains[i,j], dt=1/fs2
                    )
                tout, ir = scipy.signal.dimpulse(h, t=t)
                f = interpolate.interp1d(tout, ir[0][:,0], bounds_error=False,
                                         fill_value=0)

                tnew = np.arange(0, n_taps)/self.fs - delays[i,j] + 1/self.fs
                coefficients[:, i, j] = f(tnew)

        return coefficients

    # TODO: as_tensorflow_layer
