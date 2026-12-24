import logging  # [AGENT EDIT | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]

import numpy as np
from numba import njit

from nems.registry import layer
from nems.layers.base import Layer, Phi, Parameter
from nems.layers.tools import require_shape, pop_shape
from nems.tools.arrays import one_or_more_negative
from nems.distributions import Normal, HalfNormal, Uniform

log = logging.getLogger(__name__)  # [AGENT EDIT | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]


class ShortTermPlasticity(Layer):

    def __init__(self, quick_eval=True, fs=100.0, crosstalk=0, dep_only=False,
                 chunksize=20, x0=None, reset_signal=None, pad_onsets=100,
                 u_max=0.2, **kwargs):
        """
        Simulate effect of short-term plasticity on neural transmission,
        using the Tsodyks-Markram model

        TODO: additional context. Need @SVD's help filling in all these docs, some parameter renaming
        would likely be helpful as well.
        
        Parameters
        ----------
        shape : tuple.
            TODO: what's the shape syntax? Only one dim, multiple? What do
                  the value(s) represent?
        quick_eval : bool; default=True.
            Determines which implementation of the STP algorithm to use.
            TODO: explain why some one might want to use `quick_eval=False`
            (or if there's no good reason, just get rid of it). I think for now
            it's just b/c faciliatation isn't implemented?
        fs : float; default=100.0.
            Frequency of sampling, in Hz. Used to determine reasonable bounds
            for parameters.
        crosstalk : int; default=0;
            DEPRECATED
            TODO: explain what this does.
            TODO: or remove if this isn't used any more?
        dep_only : bool; default=False.
            DEPRECATED. Only depression is currently supported
            TODO: explain what this does.
        chunksize : int; default=5.
            TODO: explain what this does.
            NOTE: used to be in units of seconds, now it should be specified
                  in units of bins.
        pad_onsets : int; default=100
            pad out pretrial with first value to allow STP to reach stable
            baseline at trial onset. Deals with data where pre-trial activation
            can be >0 instead of a traditional no-depression initial state
        u_max : float; default=0.2.
            Upper bound on u (fraction released per bin) when quick_eval or
            dep_only. Keyword option `u{N}`, with `d` for a decimal point
            (eg `stp.1x120.u1` -> 1.0, `u0d5` -> 0.5).

        """

        require_shape(self, kwargs, minimum_ndim=1)
        self.quick_eval = quick_eval
        self.fs = fs
        self.crosstalk = crosstalk
        self.dep_only = dep_only
        self.chunksize = chunksize
        self.x0 = x0
        self.reset_signal = reset_signal
        self.pad_onsets = pad_onsets
        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: configurable u upper bound (many channels hit the 0.2 cap after the tau fix) | date: 2026-12-17]
        self.u_max = u_max
        # [AGENT EDIT END]

        super().__init__(**kwargs)


    def initial_parameters(self):
        """TODO: docs
        
        Layer parameters
        ----------------
        u : np.ndarray.one per input channel
            release probability at presynaptic terminal, governs rate of adaptation
            Prior: HalfNormal(sd=0.1)
            Bounds: (1e-6, np.inf)
            TODO: should this use epsilon instead?
        tau : np.ndarray.
            time constant of return to baseline when input is zero
            TODO: explain purpose.
            TODO: expected shape?
            Prior: HalfNormal(sd=0.1)
            Bounds: (1e-6, np.inf)     TODO: should this use epsilon instead?
        
        """


        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: tau init was converted to bins twice (seconds_to_bins, then x100 in evaluate) -> 50 s recovery at init, tau never learned | date: 2026-12-17]
        # Parameter units, as used by evaluate() and the TF layer:
        #   u: fraction released per bin; tau: units of 100 bins (tau_bins = tau*100).
        u0 = 0.025                       # 2.5% per bin
        tau0 = 0.5 * self.fs / 100       # 500 ms recovery
        tau_min = 1 / 100                # 1 bin (10 ms at fs=100)
        # [AGENT EDIT END]
        # u0, tau0 = 0.1, 1.0  # 10% rp, 50 ms recovery
        # tau_min = 0.001  #   1 ms

        tau_mn = np.full(shape=self.shape, fill_value=tau0)
        tau_prior = Uniform(tau_mn/2, tau_mn*3/2)
        u_mn = np.full(shape=self.shape, fill_value=u0)
        u_prior = Uniform(u_mn/2, u_mn*3/2)
        #u_prior = HalfNormal(u_sd)

        tau_bounds = (tau_min, np.inf)
        if self.dep_only or self.quick_eval:
            # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: configurable u upper bound | date: 2026-12-17]
            u_bounds = (1e-6, getattr(self, 'u_max', 0.2))
            # [AGENT EDIT END]
        else:
            u_bounds = (-np.inf, np.inf)

        u = Parameter('u', shape=self.shape, prior=u_prior, bounds=u_bounds)
        tau = Parameter('tau', shape=self.shape, prior=tau_prior,
                        bounds=tau_bounds)

        return Phi(u, tau)


    def bins_to_seconds(self, fs, u=None, tau=None):
        """Get parameter values in units of seconds based on sampling rate."""
        
        if u is None: u = self.get_parameter_values('u')
        if tau is None: tau = self.get_parameter_values('tau')
        u_seconds = (u/100)*fs
        tau_seconds = tau/fs

        return u_seconds, tau_seconds

    def seconds_to_bins(self, fs, u, tau):
        """Get parameter values in units of bins based on sampling rate."""
        u_bins = (u/fs)*100
        tau_bins = tau*fs

        return u_bins, tau_bins

    # Authors: SVD, Menoua K.
    # Revision by: JRP.
    def evaluate(self, input):
        """
        Apply closed-form solution of Tsodyks-Markram differential equation
        simulating the effects of short-term depression on a synapse.
        TODO: add back facilitation.

        TODO: is there a succint equation we can put here to represent what
              STP is doing?

        TODO: brief explanation of what the Layer is doing to inputs.

        """
        
        if one_or_more_negative(input):
            raise ValueError(
                "STP only supports inputs with all non-negative values. "
                "We recommend normalizing inputs between 0 and 1, and/or "
                "preceeding STP with a layer that guarantees positive outputs."
            )

        s = input.shape
        if len(s)==2:
            n_times = s[0]
            n_channels = s[1]
            n_banks = 1
            spacer = (1, n_channels)
        elif len(s)==3:
            n_times = s[0]
            n_channels = s[1]
            n_banks = s[2]
            spacer = (1, n_channels, n_banks)

        else:
            raise ValueError(
                "STP supports 2D inputs with shape (T, N) or (T, N, B), where T "
                "is the number of time bins and N is the number of output "
                "channels."
            )

        if self.pad_onsets > 0:
            pad = np.repeat(input[:1, ...], self.pad_onsets, axis=0)
            input = np.concatenate([pad, input], axis=0)
            n_times = input.shape[0]

        u, tau = self.get_parameter_values()
        # TODO: temporary fudge factor to deal with scaling priors, since
        #       half-normal can only specify sd. remove this after implementing
        #       a proper parameter scaling system.
        tau *= 100
        # fudge factor to deal with scaling parameters, since gradient doesn't
        # deal well with params at different scales
        # TODO: remove this after implementing a proper parameter scaling system.
        #tau *= self.fs

        # TODO: Refactor if still using, otherwise remove.
        # if self.crosstalk:
        #     # assumes dim of u is 1 !
        #     tstim = np.mean(input, axis=0, keepdims=True)

        if self.quick_eval:
            a = 1 / tau[np.newaxis, ...]
            x = u[np.newaxis, ...] * input
            nonzero = (x > 0)
            # Values that aren't set get multiplied by 0, so value of empty
            # entries doesn't matter and this is much faster than initializing
            # to ones.
            depression_per_bin = np.zeros_like(input)
            #x0 = x[[0],:]
            #imu0 = (u*x0)**0.5 * 5
            #imu0[imu0<0]=0
            x0, imu0 = x[[0],:],0

            i = 0
            j = self.chunksize
            while i < (n_times - 1):
                # Approximates analytical solution to differential equation:
                # TODO: fill in diffeq (or maybe put this in docstring for
                #       quick_eval kwarg instead).
                xi = x[i:j, :]
                x1 = xi[:1, :]

                ix = self._cumulative_trapezoid(a + xi) + a + (x0 + x1) / 2
                mu = np.exp(ix)
                mu1 = mu[:1, :]
                imu = self._cumulative_trapezoid(mu * xi) \
                        + (x0 + mu1*x1)/2 + imu0

                _nonzero = nonzero[i:j, :]
                depression_per_bin[i:j, :][_nonzero] = 1 - imu[_nonzero] / mu[_nonzero]

                # save initial conditions for next chunk
                x0 = xi[-1:, :]
                imu0 = imu[-1:, :] / mu[-1:, :]

                if np.sum(np.isnan(depression_per_bin))>0:
                    bad_chan = np.argwhere(np.isnan(depression_per_bin).sum(axis=0)>0)
                    print('bad chans', bad_chan)
                    print('hit a nan')

                i += self.chunksize
                j += self.chunksize
                if np.sum(np.isnan(depression_per_bin))>0:
                    print('hit a nan')

            # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: trapezoid approximation gives depression <0 when u*input per bin > ~0.45; clip to the valid range (matches TF) | date: 2026-12-17]
            depression_per_bin = np.clip(depression_per_bin, 0, 1)
            # [AGENT EDIT END]

            # Shift depression forward in time by one to allow STP to kick in
            # after the stimulus changes.
            out = np.multiply(
                input,

                # Oddly enough, zeros + 1 is twice as fast as using ones
                # for this size of array (1-6ish usually)
                #np.concatenate([np.zeros(spacer) + 1, depression_per_bin[:-1, :], ], axis=0),
                depression_per_bin,
                )

        else:
            out = np.empty_like(input)
            for i in range(n_channels):
                depression_per_bin = self._inner_loop(u, tau, input, i)

                # TODO: refactor if still using, otherwise remove
                # if self.crosstalk:
                #     stim_out *= np.expand_dims(td, 0)
                out[:, i] = np.multiply(
                    input[:, i], depression_per_bin,
                    )

        if self.pad_onsets > 0:
            out = out[self.pad_onsets:, ...]

        return out


    @staticmethod
    @njit
    def _inner_loop(u, tau, input, i):
        """TODO: docs.
        
        Internal for `evaluate`.
        
        """

        a = 1 / tau[i]
        ustim = 1.0 / tau[i] + u[i] * input[:, i]
        s = ustim.shape[0]
        td = [1]  # initialize dep state vector

        if u[i] == 0:
            # passthru, no STP, preserve stim_out = tstim
            pass
        else:
            if u[i] > 0:
                depression = True
            else:
                depression = False

            for tt in range(1, s):
                delta = a - td[-1] * ustim[tt - 1]
                next_td = td[-1] + delta

                if depression and next_td < 0:
                    next_td = 0
                elif not depression and next_td > 5:
                    # TODO: Make this a hyperparameter?
                    #       Hard-coded 5 avoids explosions, and it's big enough
                    #       that it's essentially "infinity" in biological terms.
                    next_td = 5
                td.append(next_td)

        return np.array(td)


    @staticmethod
    def _cumulative_trapezoid(y):
        """Cumulative integral of y(x) using the trapezoid method.
        
        Compare to `scipy.integrate.cumulative_integral_trapz`. This method is slightly faster
        due to supporting fewer options, with fixed parameters:
            `x = None`, `dx = 1`, `axis = 0`, `initial = 0`
        
        Parameters
        ----------
        y : np.ndarray.
            Values to integrate.

        Returns
        -------
        np.ndarray
            Integrated values, with the same shape as `y`.
        """
        y = (y[:-1, :] + y[1:, :]) / 2.0
        y = np.concatenate([np.zeros([1]+list(y.shape[1:])), y], axis=0)
        y = np.cumsum(y, axis=0)

        return y

    @layer('stp')
    def from_keyword(keyword):
        """Construct ShortTermPlasticity from keyword.

        Keyword options
        ---------------
        {digit}x{digit}x ... x{digit} : N-dimensional shape; required.

        """
        options = keyword.split('.')
        shape = pop_shape(options)

        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: u{N} keyword option sets u_max | date: 2026-12-17]
        kwargs = {}
        for op in options[1:]:
            if op.startswith('u') and len(op) > 1 and op[1].isdigit():
                kwargs['u_max'] = float(op[1:].replace('d', '.'))
        return ShortTermPlasticity(shape=shape, **kwargs)
        # [AGENT EDIT END]

    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: keyword options for Layer.label / long_label | date: 2026-12-20]
    def keyword_options(self, long=False):
        """Options in `stp` keyword form: u{u_max} when u_max is not the
        default 0.2 (decimals as 'd', eg u0d5)."""
        opts = []
        u_max = getattr(self, 'u_max', 0.2)
        if u_max != 0.2:
            opts.append('u' + f'{u_max:g}'.replace('.', 'd'))
        return opts + super().keyword_options(long=long)
    # [AGENT EDIT END]

    def as_tensorflow_layer(self, **kwargs):

        """
        ported from nems0.tf.layers
        TODO: docs"""
        import tensorflow as tf
        from nems.backends.tf import NemsKerasLayer

        parent_x0 = self.x0
        fs = self.fs
        crosstalk = self.crosstalk
        if crosstalk:
            # TODO: Remove this after implementing crosstalk
            raise NotImplemented(
                'STP(..., crosstalk=True) is not yet supported for the '
                'TensorFlow backend.'
                )
        parent_chunksize = self.chunksize
        reset_signal = self.reset_signal
        pad_onsets = self.pad_onsets

        def _cumulative_trapezoid_tf(x, dx=1., initial=0.):
            x = (x[:, :-1] + x[:, 1:]) / 2.0
            rank = len(x.shape)
            pad_spec = [[0, 0]] * rank
            pad_spec[1] = [1, 0]
            x = tf.pad(x, pad_spec, constant_values=initial)
            return tf.cumsum(x, axis=1) * dx


        class ShortTermPlasticityTF(NemsKerasLayer):
            def call(self, inputs):
                # TODO docs.
                # Implementation developed by Menoua K.

                # TODO: Why are different levels of precision hard-coded in
                #       different places? Ideally should change all dtype=
                #       to inputs.dtype to work with the new consistent-dtype
                #       system.
                _zero = tf.constant(0.0, dtype=self.dtype)
                _nan = tf.constant(0.0, dtype=self.dtype)

                original_inputs = inputs
                if pad_onsets > 0:
                    onset_pad = tf.repeat(inputs[:, :1, :], pad_onsets, axis=1)
                    inputs = tf.concat([onset_pad, inputs], axis=1)

                s = tf.shape(inputs)
                tstim = tf.where(tf.math.is_nan(inputs), _zero, inputs)
                tstim = tf.nn.relu(tstim)

                #if parent_x0 is not None:  # x0 should be tf variable to avoid retraces
                #    # TODO: is this expanding along the right dim? tstim dims: (None, time, chans)
                #    tstim = tstim - tf.expand_dims(parent_x0, axis=1)

                # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: match numpy evaluate(): u per bin, tau*100 bins (was u/fs*100, same only at fs=100); chunksize is in bins (was *fs = 2000 bins -> exp overflow -> NaN) | date: 2026-12-17]
                ui = tf.math.abs(tf.reshape(self.u, (1, -1)))
                taui = tf.math.abs(tf.reshape(self.tau, (1, -1))) * 100

                chunksize = int(parent_chunksize)
                # [AGENT EDIT END]

                #if crosstalk:
                #    # assumes dim of u is 1 !
                #    tstim = tf.math.reduce_mean(tstim, axis=0, keepdims=True)

                ui = tf.expand_dims(ui, axis=0)
                taui = tf.expand_dims(taui, axis=0)

                # Cast to float64 for numerical stability; mu = exp(ix) can
                # overflow float32 when tau or u are large during fitting.
                tstim = tf.cast(tstim, 'float64')
                ui = tf.cast(ui, 'float64')
                taui = tf.cast(taui, 'float64')

                a = 1.0 / taui
                x = ui * tstim

                # TODO: move these outside __call__ similar to revision of scipy
                if reset_signal is None:
                    reset_times = tf.range(0, s[1] + chunksize - 1, chunksize)
                else:
                    reset_times = tf.where(reset_signal[0, :])[:, 0]
                    reset_times = tf.pad(
                        reset_times, ((0, 1),), constant_values=s[1]
                        )

                td = []
                x0 = x[:, :1]
                imu0 = 0.0
                for j in range(reset_times.shape[0] - 1):
                    xi = x[:, reset_times[j]:reset_times[j + 1], :]
                    ix = _cumulative_trapezoid_tf(a + xi, dx=1, initial=0) \
                         + a + (x0 + xi[:, :1]) / 2.0

                    mu = tf.exp(ix)
                    imu = _cumulative_trapezoid_tf(mu * xi, dx=1, initial=0) \
                          + (x0 + mu[:, :1] * xi[:, :1]) / 2.0 + imu0

                    valid = tf.logical_and(mu > 0.0, imu > 0.0)
                    mu = tf.where(valid, mu, 1.0)
                    imu = tf.where(valid, imu, 1.0)
                    _td = 1 - tf.exp(tf.math.log(imu) - tf.math.log(mu))
                    _td = tf.where(valid, _td, 1.0)
                    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: clip depression to [0, 1] (approximation goes <0 at large u*input), matches numpy evaluate | date: 2026-12-17]
                    _td = tf.clip_by_value(_td, 0.0, 1.0)
                    # [AGENT EDIT END]

                    x0 = xi[:, -1:]
                    imu0 = imu[:, -1:] / mu[:, -1:]
                    td.append(_td)
                td = tf.concat(td, axis=1)

                rank = len(td.shape)
                pad_spec = [[0, 0]] * rank
                pad_spec[1] = [1, 0]
                # ret = tstim * tf.pad(
                #         td[:, :-1], pad_spec,
                #         constant_values=1.0
                #         )
                ret = tf.cast(tstim * td, self.dtype)
                if pad_onsets > 0:
                    ret = ret[:, pad_onsets:, :]
                ret = tf.where(tf.math.is_nan(original_inputs), _nan, ret)

                return ret

        return ShortTermPlasticityTF(self, **kwargs)

    # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
    def as_torch_layer(self, **kwargs):
        """Return an equivalent `NemsTorchLayer`. See `Layer.as_torch_layer`."""
        import torch
        from nems.backends.torch import NemsTorchLayer

        if self.crosstalk:
            raise NotImplementedError('STP(..., crosstalk=True) is not supported by the PyTorch backend.')
        if self.reset_signal is not None:
            raise NotImplementedError('STP(..., reset_signal) is not supported by the PyTorch backend.')
        if not self.quick_eval:
            # Same as TF, which always uses the quick_eval approximation.
            log.warning('PyTorch STP uses quick_eval=True, predictions may differ from evaluate().')
        chunksize = int(self.chunksize)
        pad_onsets = self.pad_onsets

        def cumulative_trapezoid(y):
            # y: (batch, chunks, bins, ...), integrate over bins.
            y = torch.cumsum((y[:, :, :-1] + y[:, :, 1:]) / 2, dim=2)
            return torch.cat([torch.zeros_like(y[:, :, :1]), y], dim=2)

        class ShortTermPlasticityTorch(NemsTorchLayer):
            def forward(self, inputs):
                stim = torch.relu(torch.nan_to_num(inputs, nan=0.0))
                if pad_onsets > 0:
                    stim = torch.cat([stim[:, :1].expand(-1, pad_onsets, *stim.shape[2:]), stim], dim=1)
                n_time = stim.shape[1]

                # float64 because exp(ix) can overflow float32.
                stim = stim.double()
                x = self.u.double().abs() * stim
                a = 1 / (self.tau.double().abs() * 100)

                # Split time into chunks: (batch, chunks, bins, ...). Zeros added
                # at the end only affect the last chunk, after the real data.
                n_chunks = -(-n_time // chunksize)
                extra = x.new_zeros(x.shape[0], n_chunks * chunksize - n_time, *x.shape[2:])
                x = torch.cat([x, extra], dim=1).unflatten(1, (n_chunks, chunksize))

                # Everything except the state carried between chunks (imu0) can be
                # computed for all chunks at once.
                first = x[:, :, :1]
                previous = torch.cat([first[:, :1], x[:, :-1, -1:]], dim=1)
                ix = cumulative_trapezoid(a + x) + a + (previous + first) / 2
                mu = torch.exp(ix)
                imu = cumulative_trapezoid(mu * x) + (previous + mu[:, :, :1] * first) / 2
                imu0 = [torch.zeros_like(imu[:, 0, 0])]
                for imu_end, mu_end in zip(imu[:, :-1, -1].unbind(1), mu[:, :-1, -1].unbind(1)):
                    imu0.append((imu_end + imu0[-1]) / mu_end)
                imu = imu + torch.stack(imu0, dim=1).unsqueeze(2)

                depression = (1 - imu / mu).clamp(0, 1).flatten(1, 2)[:, :n_time]
                out = (stim * depression)[:, pad_onsets:]
                return out.to(inputs.dtype)

        return ShortTermPlasticityTorch(self, **kwargs)
    # [AGENT EDIT END]


class STP(ShortTermPlasticity):
    pass
