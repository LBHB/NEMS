import copy
import gc
import textwrap
import itertools
import warnings
import types
import inspect

import numpy as np
import logging
log = logging.getLogger(__name__)

from nems.registry import keyword_lib
from nems.backends import get_backend
from nems.metrics import get_metric
# nems.visualization is imported lazily inside the plot methods below: it
# pulls in nems.preprocessing, which imports back into nems.models, so a
# module-level import here is a circular import whenever nems.models is
# loaded before nems.visualization (e.g. `from nems.visualization import ...`
# as the first nems import, when nems/__init__.py hasn't run).
from nems.tools.lookup import lookup_fn_at
from nems.tools.arrays import one_or_more_nan
from nems.tools.dataset import DataSet
# Temporarily import layers to make sure they're registered in keyword_lib
import nems.layers
del nems.layers


class Model:
    """
    A structured collection of Layers.

    This is the primary class for interacting with NEMS. Conceptually, a
    Model encapsulates all computations needed to transform an input into
    a desired output (or prediction).
..
    Attributes
    ----------
        layers : _LayerDict.
            All model layers in a format that allows both integer and
            string indexing.
        results : FitResults or None.
            A collection of information about the most recent call of
            `Model.fit()`. This will be `None` if `Model.fit()` has never been
            called for this Model.
        backend : Backend or None.
            A container for an equivalent model built using TensorFlow or some
            other supported backend, optionally cached by `Model.fit()`.
            This will be `None` if `Model.fit()` has never been called, or if
            a fit cleared backend state after completion.

    Methods
    -------
        evaluate(input, ...)
            Transform input by applying all Layers in a proscribed order.
        predict(input, ...)
            As `evaluate`, but will only return the output of the final layer
            by default.
            NOTE: Currently this method assumes there is only one model output
                and a single target.
        fit(input, target, ...)
            Produce a copy of this Model with parameters optimized to match
            the output of `Model.evaluate(input)` to `target`.
        plot(input, target=None, ...)
            Visualize the output of each Layer when applied to `input` (or the
            output of a previous Layer). If `target` is also specified, plot
            `target` on the same axes as the output of the final Layer.
            NOTE: Currently this method assumes there is only one model output
                    and a single target.
    """

    def __init__(self, layers=None, name=None, dtype=np.float64, meta=None, output_name=None,
                 fs=None, f_min=200, f_max=20000, primary_ear=0, from_saved=False,
                 seed=None):
        """
        Parameters
        ----------
            layers : list of Layer; optional.
                Layers that will define the Model's data transformations.
            name : str; optional.
                Name for the Model.
            dtype : type; default=np.float64.
                TODO: docs. float64 not supported by all TensorFlow ops.
            meta : dict; optional.
                A general-purpose dictionary for storing additional information
                about the model.
            seed : int or None; default=None.
                Random seed for `sample_from_priors` (and so for the random
                initialization in subclass `fit_LBHB` methods). None: unseeded,
                a new random draw each call. Stored in `meta['seed']`, so it is
                kept by `copy()` and saved/loaded with the model.

        See also
        --------
            nems.layers.base.layer.Layer
            nems.backends.base.Backend
            nems.visualization.model.plot_model

        Examples
        --------
        .. code-block:: python
            :caption: Creating a simple Model

            import numpy as np
            from nems import Model
            # Create some fake data
            input = np.random.rand(1000,18)  # 1000 time points, 18 channels
            target = np.random.rand(1000, 1)
            # Compute the model's output given the input data.
            evaluated_data = model.evaluate(input)
            # Get a fitted model
            fit_model = model.fit(input, target)
            # Plot the fitted model
            fig = fit_model.plot(input, target)

        """
        self._layers = {}  # layer.name : layer obj, increment on clashes

        # TODO: remove warning after fixing issues w/ scipy
        #if dtype != np.float64:
        #    warnings.warn(
        #        "Using `Model(dtype=...)` is currently experimental. For best "
        #        "results, leave dtype as the default. TF Backend will overwrite "
        #        "this setting to np.float32 for the time being."
        #    )
        #self.dtype = dtype
        self.dtype = np.float64

        if layers is not None:
            self.add_layers(*layers)

        self._name = None
        self.name = name if name is not None else 'UnnamedModel'
        self.output_name = output_name

        # Store optional metadata. This is a generic dictionary for information
        # about the model. Any type can be stored here as long as it can be
        # encoded by `json.dumps`.
        if meta is None: meta = {}
        meta['engine'] = 'nems-lite'
        meta['subclass'] = str(self.__class__).split("'")[1]
        if 'fs' not in meta.keys():
            meta['fs'] = fs
        if 'f_max' not in meta.keys():
            meta['f_max'] = f_max
        if 'f_min' not in meta.keys():
            meta['f_min'] = f_min
        if 'primary_ear' not in meta.keys():
            meta['primary_ear'] = primary_ear
        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: integer seed option for sample_from_priors | date: 2026-11-19]
        if 'seed' not in meta.keys():
            meta['seed'] = None if seed is None else int(seed)
        # [AGENT EDIT END]

        self.meta = meta
        self.results = None   # holds FitResults after Model.fit()
        self.backend = None # holds all previous Backends (1 per key)
        self.dstrf_backend = None  # backend for model with output NL removed

    @property
    def shortname(self):
        """Model name abbreviation"""
        s = self.meta.get('shortname',None)
        if s is not None:
            return s
        else:
            return self.name

    @shortname.setter
    def shortname(self, shortname):
        """set shortname in meta"""
        self.meta['shortname'] = shortname

    @property
    def fs(self):
        """Sampling rate of resp"""
        return self.meta.get('fs',None)

    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: integer seed option for sample_from_priors | date: 2026-11-19]
    @property
    def seed(self):
        """Random seed used by `sample_from_priors` (None = unseeded)."""
        return self.meta.get('seed', None)

    @seed.setter
    def seed(self, seed):
        self.meta['seed'] = None if seed is None else int(seed)
    # [AGENT EDIT END]

    @property
    def f_min(self):
        """Low end of input spectrogram"""
        return self.meta.get('f_min',None)

    @property
    def f_max(self):
        """High end of input spectrogram"""
        return self.meta.get('f_max',None)

    @property
    def primary_ear(self):
        """
        Bank of stimulus spectrogram that's stimulating the contralateral ear
        (for binaural experiments)
        """
        return self.meta.get('primary_ear', None)

    @property
    def layers(self):
        """Get all Model Layers. Supports integer or string indexing."""
        return _LayerDict(self._layers)

    @property
    def bounds(self):
        """Get all Model bounds as a dict. See `Layer.bounds`."""
        return {k: v.bounds for k, v in self.layers.items()}

    @property
    def priors(self):
        """Get all Model priors as a dict. See `Layer.priors`."""
        return {k: v.priors for k, v in self.layers.items()}

    @property
    def parameter_count(self):
        """Total size of all Parameters from all Layers.

        Note that this is the total number of all parameter values, *not* the
        number of Parameter objects. I.e. a model with a single Parameter of
        shape (2,3) has a parameter_count of 6.

        TODO: rename this to avoid ambiguity? value_count?

        Returns
        -------
            int

        See also
        --------
            Model.parameter_info
            nems.layers.base.Layer.parameter_count

        """
        return sum([layer.parameter_count for layer in self.layers])

    @property
    def parameter_info(self):
        """Sizes of frozen, unfrozen and permanent parameters.

        Returns
        -------
            dict
                {'layer_name':  # per layer
                    {'total': int, 'unfrozen': int, 'frozen': int, 'permanent': int},
                    ...
                'model':       # model totals
                    {'total': int, unfrozen': int, ... }  # etc.
                    }

        See also
        --------
            Model.parameter_count
            nems.layers.base.Layer.parameter_info

        """
        info = {layer.name: layer.parameter_info for layer in self.layers}
        model_info = {k: sum([d[k] for d in info.values()])
                      for k in list(info.values())[0]}
        info['model'] = model_info

        return info

    def set_dtype(self, dtype):
        """Change dtype of Parameters in-place, set dtype for fit/evaluate."""
        for layer in self.layers:
            layer.set_dtype(dtype)
        self.dtype = dtype

    def add_layers(self, *layers):
        """Add Layers to this Model, stored in `Model._layers` which
        can be retrieved from :py:class:`_LayerDict`

        This will also update `Layer.name` for any layers with a name clash,
        so that each Layer in the Model is guaranteed to have a unique name.

        Parameters
        ----------
            layers : N-tuple of Layers

        See also
        --------
            nems.layers.base.Layer

        """
        # TODO: need to track name, layer lists instead? Apparently dictionaries
        #       aren't guaranteed to keep the same order. Hasn't caused problems
        #       so far, but...

        # Really basic translation for Keyword layer intialization
        if type(layers[0]) is str:
            # Check to see if a single string was sent instead of a list
            if len(layers[0]) <= 1:
                layers = ''.join(layers[:])
                layers = layers.split('-')
            layers = [keyword_lib[k] for k in layers]

        for layer in layers:
            layer.model = self  # each layer gets a reference to parent Model
            key = layer.name
            i = 0
            while key in self._layers:
                # Avoid name clashes
                key = f'{layer.name}{i}'
                i += 1
            self._layers[key] = layer
            # Also update `Layer.name` so that there's no mismatch between
            # a Layer's name and its key in the Model.
            layer._name = key

        self.set_dtype(self.dtype)


    def get_layer_index(self, name):
        """Get integer index for Layer with `.name == name`."""
        return list(self.layers.keys()).index(name)

    def get_layer(self, key):
        """Get one Layer. Key can be int or string (`Layer.name`)."""
        return self.layers[key]

    def insert_layers(self, index, *layers):
        """Insert Layers at integer position to this Model, stored in `Model._layers`.

        This will also update `Layer.name` for any layers with a name clash,
        so that each Layer in the Model is guaranteed to have a unique name.

        Parameters
        ----------
            index: Position to insert new layers at
            layers : N-tuple of Layers

        See also
        --------
            nems.layers.base.Layer

        """

        # Maybe we don't need to implement this? Would require some refactoring of
        # Model.layers.

        # Temp solution: pulled base code from add_layer, convert dict to list,
        # insert key/value pairs, convert back to dict.
        # TODO: Refactor existing code to implement this without entire conversions

        layer_len = len(self._layers)
        # Make sure index location exists and an index was given
        if type(index) == int and index < layer_len:
            if type(layers[0]) is str:
                # Check to see if a single string was sent instead of a list
                if len(layers[0]) <= 1:
                    layers = ''.join(layers[:])
                    layers = layers.split('-')
                layers = [keyword_lib[k] for k in layers]

            for layer in layers:
                layer_list = list(self._layers.items())
                i = 0
                key = layer.name + f'{index}'
                layer.model = self  # each layer gets a reference to parent Model

                while self._layers.get(key) and self._layers[key].name == layer.name:
                    key = layer.name + f'{index + i}'
                    i += 1

                layer_list.insert(index, (key, layer))
                self._layers = dict(layer_list)
                layer_len += 1
                # Also update `Layer.name` so that there's no mismatch between
                # a Layer's name and its key in the Model.
                layer._name = key
            self.set_dtype(self.dtype)
        else:
            if layers:
                raise ValueError("Index value out of range")
            else:
                raise TypeError("An Index integer value must be provided as the first argument")

    def evaluate(self, input, state=None, input_name=None, state_name=None,
                 output_name=None, n=None, return_full_data=True,
                 as_dataset=False, use_existing_maps=False, batch_size=0,
                 permute_batches=False, debug_nans=False):
        """Transform input(s) by invoking `Layer.evaluate` for each Layer.

        TODO: add generator support (input = keras generator)

        * Evaluation encapsulates three steps:
            1) Package data and metadata in a single structured container.
            2) Loop over `Model.layers`, invoking `Layer._evaluate` to
               transform the data.
            3) Clean up no-longer-needed data, possibly re-format.
        * See `DataSet` and `Model.generate_layer_data` for implementation.

        During the evaluation process, `input` (and `state` if provided) will
        be packaged into dictionaries, with the following structure:
            array_name : ndarray.
                If `input` is a dict, each array in `input` will be
                shallow-copied with the same key. Otherwise, arrays `input` and
                `state` will be added to with default keys specified by
                the DataSet class.
            _last_output : ndarray, list, or None
                Return value of the most recently evaluated Layer. This key is
                removed after evaluation is complete.
        These dictionaries are tracked separately within the DataSet object
        for inputs, outputs, and targets.

        Parameters
        ----------
        input : ndarray, dict, or DataSet.
            If ndarray, use this as the input to the first Layer.
            Otherwise, use keys specified by `input_name` or `Layer.input` to
            determine the first input.
        state : ndarray; optional.
            Add this to `DataSet.inputs`. This option can only be used in
            conjunction with an array `input`. If other data is needed,
            use a dictionary input containing all data.
        input_name : str; optional.
            Specifies which array should be provided as input to the
            first layer. Note that priority will be given to `Layer.input` in
            case of a clash. I.e. if `input_name is not None`, but also
            `Layer.input is not None` for the first layer, `Layer.input` will
            be used.
            If None : use `Layer.input` of first layer if specified.
            If str  : a single input array at key `input_name`.
        state_name : str; optional.
            If str, and `state is not None`, then `state_name` will be the key
            for `state`.
        output_name : str; optional.
            Specifies name(s) for output(s) of the final layer if
            `Layer.output is None` (incremented if multiple).
        n : int; optional.
            Evaluate the first `n` Layers (all by defualt).
        return_full_data : bool; default=True
            If True, return a dictionary containing all input data and all
            uniquely-keyed Layer outputs.
        as_dataset : bool; default=False.
            Return data in a DataSet instead of a dictionary.
        use_existing_maps : bool; default=False.
            If True, existing DataMaps will be used rather than generating a
            new one for each Layer. This is disabled by default for direct
            evaluation, but enabled by default when called from `Model.fit` to
            eliminate unnecessary overhead for repeated evaluations of the same
            data.
        batch_size : int; default=0.
            Determines batching behavior.
            If 0 (default) : Data will be interpreted as having no sample
                dimension (i.e. first dimension is time). This is equivalent to
                using batch_size=1 with a single sample.
            If None : First dimension is interpreted as samples instead of time.
                Use a single batch with batch_size equal to the size of the
                sample dimension.
            Else : Form batches by select groups of samples such that each batch
                includes `batch_size` samples. If the number of samples is not
                evenly divisible by `batch_size`, then one batch will have
                fewer samples.
            Each sample within each batch will be evaluated separately, then
            their outputs will be concatenated to match the shape of the input.
        permute_batches : bool; default=False.
            TODO, still WIP. Currently doesn't track how indices are shuffled
            so the outputs won't be concatenated in the right order.
            If True, randomly shuffle batches prior to evaluation. Typically
            used during fitting, to shuffle between epochs.
        debug_nans : bool; default=False.
            If True, raise ValueError if a Layer's output contains NaN values.
            Useful for narrowing down the source of unexpected NaNs in the final
            model output.

        Returns
        -------
        data : ndarray, list, dict or DataSet
            Type depends on `return_full_data` and `as_dataset` options, and the
            return type of the `evaluate` method of the final layer in the model.

        See also
        --------
        nems.layers.base.Layer._evaluate
        nems.tools.dataset.DataSet
        Model.generate_layer_data

        Warnings
        --------
        Since arrays in `data` share memory with `input`, modifying arrays
        arrays in-place is strongly discouraged.

        """

        if not isinstance(input, DataSet):
            # Package arrays and/or dicts in a DataSet
            data = DataSet(
                input=input, state=state, input_name=input_name,
                state_name=state_name, output_name=output_name,
                dtype=self.dtype
            )
        else:
            # Input should already be a properly formatted DataSet
            # (for example, passed by Model.fit)
            data = input

        if batch_size == 0:
            # No reason to do any batching, data should be formatted as
            # (T, ..., N), where T is the number of time bins and N is the
            # number of output channels.
            data_generator = self.generate_layer_data(
                                data, use_existing_maps=use_existing_maps,
                                debug_nans=debug_nans
                                )
            data = self.get_layer_data(data_generator, n, n)[-1]['data']

        elif data.data_format=='array':
            # Data should be formatted as (S, T, ..., N), where S is the number
            # of samples/trials, which are sometimes divided into batches.

            batch_out = list(self.generate_batch_data(
                input, state=state, input_name=input_name, state_name=state_name,
                output_name=output_name, n=n, batch_size=batch_size,
                permute_batches=permute_batches, debug_nans=debug_nans,
                use_existing_maps=use_existing_maps
                ))
            all_outputs = DataSet.concatenate_sample_outputs(batch_out)
            # Inputs (and any targets) should not have changed
            data.outputs = all_outputs

        if not return_full_data:
            out = data.outputs
            # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: outputs that from_keywords named only so each layer is addressable (2026-09-25) made predict() return a dict of every layer's output; leave them out here | date: 2026-12-20]
            auto = {l.output for l in self.layers if getattr(l, '_auto_output', False)}
            if auto and any(k not in auto for k in out):
                out = {k: v for k, v in out.items() if k not in auto}
            # [AGENT EDIT END]
            if len(out) == 1:
                out = list(out.values())[0]
            elif self.output_name is not None:
                out = out[self.output_name]
        else:
            if as_dataset:
                out = data
            else:
                # Default option: return all data in a dictionary
                out = data.as_dict()

        return out

    def generate_batch_data(self, input, n=None, batch_size=0,
                            permute_batches=False, use_existing_maps=False,
                            **eval_kwargs):
        """Generate output of final Layer for one batch at a time.

        See `Model.evaluate` for detailed documentation of parameters.

        Parameters
        ----------
        input : ndarray, dict, or DataSet
        n : int; optional.
        batch_size : int or None; default=0.
        permute_batches : bool; default=False.
        use_existing_maps : bool; default=False.
        eval_kwargs : dict.
            Additional keyword arguments for `Model.evaluate`.

        Yields
        ------
        batch : DataSet
            Contains all inputs and outputs (and targets if present) for a
            single batch.

        """

        if not isinstance(input, DataSet):
            # Package arrays and/or dicts in a DataSet
            data = DataSet(input=input, **eval_kwargs)
        else:
            # Input should already be a properly formatted DataSet
            # (for example, passed by Model.fit)
            data = input

        if n is not None: n -= 1
        else: n = len(self.layers)-1

        batches = data.as_batches(batch_size, permute=permute_batches)
        for batch in batches:
            samples = batch.as_samples()
            sample_out = []
            for sample in samples:
                data_generator = self.generate_layer_data(
                    sample, use_existing_maps=use_existing_maps,
                    **eval_kwargs
                )

                # Get data for the final layer only, to reduce memory use.
                layer_data = self.get_layer_data(data_generator, n, n)[-1]
                sample_out.append(layer_data['data'].prepend_samples())
                # Make sure memory is freed up between loops.
                del data_generator
                del layer_data

            batch_out = DataSet.concatenate_sample_outputs(sample_out)
            batch.outputs = batch_out
            yield batch


    # TODO: possibly move this method and any related subroutines to a separate
    #       module (inside a new `base` directory), with simple wrappers in
    #       Model as the public-facing API.
    def generate_layer_data(self, input, copy_data=False, debug_nans=False,
                            use_existing_maps=False, **eval_kwargs):
        """Generate input and output arrays for each Layer in Model.

        This method serves as the core loop for `Model.evaluate`, but is exposed
        separately for use in plotting, debugging, etc. The loop is implemented
        as a generator to reduce memory overhead when only one Layer at a time
        is needed.


        Parameters
        ----------
        input : dict or ndarray
            See `Model.evaluate`.
        copy_data : bool; default=False.
            If True, a deep copy of data will be stored in `layer_data['data']`
            after each `Layer._evaluate`. This will be very memory intensive
            for large data, and is generally not recommended except for
            debugging.
        use_existing_maps : bool; default=False.
            If True, existing DataMaps will be used rather than generating a
            new one for each Layer. This is disabled by default for direct
            evaluation, but enabled by default when called from `Model.fit` to
            eliminate unnecessary overhead for repeated evaluations of the same
            data.
        eval_kwargs : dict
            Additional keyword arguments for `Model._initialize_data` and
            `Model._finalize_data`. See `Model.evaluate` for documentation.

        Yields
        ------
        layer_data : dict
            `layer_data` has the following structure: {
                'index': int, index of Layer within Model.
                'layer': str, Layer.name.
                'args': list of ndarray, positional arguments
                    for `Layer._evaluate`.
                'kwargs': dict of ndarray, keyword arguments
                    for `Layer._evaluate`
                'out': ndarray or list of ndarray, return value of
                    `Layer._evaluate(*args, **kwargs)`.
                'data' : DataSet.
                    See `Model.evaluate` for details.
                }

        Warnings
        --------
        layer_data['data'], is a reference to a data structure that is
        iteratively updated in-place during evaluation. Modifying this
        structure in-place is strongly discouraged, as it can violate the state
        expectations of not-yet-evaluated Layers. To make modifications safely,
        use `copy_data=True`.
        TODO: I think this is partially untrue now since each DataSet should
              be a shallow copy of the previous one. Modifying the underlying
              arrays is still discouraged, however. Need to test the first
              point.

        See also
        --------
        Model.get_layer_data
        Model.print_layer_data

        Examples
        --------
        Get a list of all outputs in memory simultaneously:
        >>> generator = generate_layer_data(input, **eval_kwargs)
        >>> data_list = [d['out'] for d, _ in generator]

        Get positional arguments for the first layer:
        >>> generator = generate_layer_data(input, **eval_kwargs)
        >>> args = next(generator)['args']

        """

        if not isinstance(input, DataSet):
            data = DataSet(input, **eval_kwargs)
        else:
            data = input

        max_n = len(self.layers)
        previous_output = 'not None'  # Only for setting `inplace_ok` flag.
        for n, layer in enumerate(self.layers):
            if not use_existing_maps:
                layer.reset_map()

            inplace_ok = False
            # If previous output was None, then it will be overwritten after
            # this Layer is evaluated anyway. But also need to make sure input
            # arrays are not overwritten.
            if previous_output is None:       # never True for first layer.
                if layer.input is None:       # so this must point to an output
                    inplace_ok = True
                else:
                    # Need to check if any of the keys in `args` or `kwargs`
                    # points to an input rather than an intermediate output.
                    arg_keys = layer.data_map.args
                    kwarg_keys = list(layer.data_map.kwargs.values())
                    keys = [*arg_keys, *kwarg_keys]
                    if all([k not in data.inputs for k in keys]):
                        inplace_ok = True

            a, k, o = self._evaluate_layer(layer, data, inplace_ok=inplace_ok,
                                           debug_nans=debug_nans)

            # TODO: last thing to consider (I think) on `inplace_ok`: overwriting
            #       previous output would change the reference to `o` in the
            #       already-yielded layer data. This wouldn't hurt anything in
            #       the model.evaluate implementation b/c only the final data
            #       is used anyway. However, that could make debugging confusing.
            layer_data = {
                'index': n, 'layer': layer.name,
                'args': a, 'kwargs': k, 'out': o
                }

            if n < (max_n - 1):
                if copy_data:
                    layer_data['data'] = copy.deepcopy(data)
                else:
                    layer_data['data'] = data
                yield layer_data

            # Track last output for determining `inplace_ok`.
            previous_output = layer.output

        # On final layer, only update data after evaluation
        data.finalize_data(final_layer=layer)
        if copy_data:
            layer_data['data'] = copy.deepcopy(data)
        else:
            layer_data['data'] = data

        yield layer_data

    def _evaluate_layer(self, layer, data, inplace_ok=False, debug_nans=False):
        """Evaluates one Layer. Internal for `Model.generate_layer_data`.

        Returns
        -------
        args : list of ndarray
            Positional arguments for `Layer.evaluate`.
        kwargs : dict of ndarray
            Keyword arguments for `Layer.evaluate`.
        output : ndarray or list of ndarray
            Return value of `Layer.evaluate(*args, **kwargs)`.

        """

        # Get input & output arrays
        args, kwargs, output = layer._evaluate(
            data, inplace_ok=inplace_ok, dtype=self.dtype,
            debug_nans=debug_nans
            )

        # Save output (or don't) based on Layer.DataMap.
        # data_keys is always a list, but output might be a list or one array.
        data_keys = layer.data_map.out
        data.save_output(data_keys, output)

        return args, kwargs, output

    # TODO: maybe remove the data_generator arg and just have this wrap
    #       generate_layer_data?
    def get_layer_data(self, data_generator, first_index=None, last_index=None):
        """Return data for layers between specified indices (inclusive).

        Parameters
        ----------
        data_generator : generator
            Return value of `Model.generate_layer_data`.
        first_index : int; optional.
            Index within Model of the first Layer to get data for.
        last_index : int; optional.
            Index within Model of the last Layer to get data for.

        Returns
        -------
        list of (dict, dict)
            See `Model.generate_layer_data`.

        Examples
        --------
        Get a list of all inputs & outputs in memory simultaneously:
        >>> generator = generate_layer_data(input, **eval_kwargs)
        >>> data_list = get_layer_data(generator)

        Get the keyword arguments for the 3rd Layer:
        >>> generator = generate_layer_data(input, **eval_kwargs)
        >>> kwargs3 = get_layer_data(generator, 3, 3)['kwargs']

        """
        if last_index is not None: last_index += 1
        subset = itertools.islice(data_generator, first_index, last_index)
        return [d for d in subset]

    def print_layer_data(self, input, max_char=79, max_array_length=20,
                         show_full_data=False, **eval_kwargs):
        """Pretty-print the return value of `Model.generate_layer_data`.

        Useful for debugging.

        Parameters
        ----------
        input : ndarray, dict, or DataSet.
            See `Model.evaluate`.
        max_char : int; default=79.
            Maximum number of characters to display on each line.
            TODO: separators currently ignore this.
        max_array_length : int; default=20.
            Show truncated arrays if they contain more than this many entries.
            Equivalent to `np.set_printoptions(threshold=max_array_length)`,
            but the previous threshold will be reset after printing.
            TODO: add precision option?
        show_full_data : bool; default=False.
            If True, print the entire DataSet after for each Layer.

        TODO: option to return string instead of printing?

        """
        def wrap(k, v):
            return textwrap.fill(f'{k}: {str(v)}', max_char) + '\n' + '-'*16

        current_threshold = np.get_printoptions()['threshold']
        np.set_printoptions(threshold=max_array_length)

        for d in self.generate_layer_data(input, **eval_kwargs):
            _data = d.pop('data')

            # Input/output info
            print('_'*36 + f'in/out:' + '_'*36)
            for k, v in d.items():
                if isinstance(v, list):
                    print(f'{k}:')
                    i = 0
                    for val in v:
                        print(wrap(i, val))
                        i += 1
                    if i == 0:
                        print('-'*16)
                elif isinstance(v, dict):
                    print(f'{k}:')
                    j = 0
                    for key, value in v.items():
                        print(wrap(key, value))
                        j += 1
                    if j == 0:
                        print('-'*16)
                else:
                    print(wrap(k, v))
            print('\u203E'*79)

            if show_full_data:
                # Data dictionary
                print('_'*38 + 'data' + '_'*37)
                for k, v in _data.items():
                    print(wrap(k, v))
                print('\u203E'*79 + '\n\n')

        np.set_printoptions(threshold=current_threshold)


    def get_data_maps(self):
        """Get a dictionary of {Layer.name: Layer.DataMap} for all Layers.

        Similar to `Model.layers`, this dictionary is wrapped so that indexing
        with integers, slices, or multiple keys is also possible.

        Returns
        -------
        dict

        See also
        --------
        nems.layers.base.map.DataMap

        """
        return _LayerDict({layer.name: layer.data_map for layer in self.layers})

    def predict(self, input, return_full_data=False, **eval_kwargs):
        """As `Model.evaluate`, but return only the last output by default.

        TODO: This only works for models where the final layer produces the
              only output. Need to think about how to make it work for models
              that produce multiple outputs at different stages.

              Rough idea: return all arrays from data that were not present
              in input.

        """
        return self.evaluate(input, return_full_data=return_full_data, **eval_kwargs)

    def predict_recording(self, rec, input_name='stim', output_name='resp',
                          epoch_name=None):
        """Evaluate this model on `rec[input_name]` and add the result as `rec['pred']`.

        Single-recording, non-jackknifed port of the batching/stitching logic in
        nems_lbhb.xforms.predict_lite (lines ~1109-1164): resolve a batching
        epoch if one isn't given, build per-window (or continuous) input arrays,
        predict, then scatter the flattened prediction back into a full-length
        signal using the recording's mask (or an epoch-derived mask) so gaps
        stay NaN.

        Parameters
        ----------
        rec : nems.tools.recording.Recording
            Must contain `input_name` and `output_name` signals.
        input_name : str
            Signal in `rec` to use as model input (default 'stim').
        output_name : str
            Signal in `rec` used only to determine the target shape/epochs for
            stitching the prediction back together (default 'resp').
        epoch_name : str or None
            Epoch to batch predictions over (e.g. 'REFERENCE', 'WINDOW'). If
            None, autodetect from `rec[input_name].epochs`; if none of those
            epochs are present, prediction is done as one continuous batch.

        Returns
        -------
        rec : nems.tools.recording.Recording
            The same recording, with a 'pred' signal added.
        """
        if rec is None:
            raise ValueError('rec must be provided')

        all_inputs, _ = self.get_io_names()
        existing_inputs = [i for i in all_inputs if i in rec.signals.keys()]
        if ('state' in rec.signals.keys()) and ('state' not in existing_inputs):
            existing_inputs.append('state')

        if epoch_name is None:
            if (rec[input_name].epochs.name == "WINDOW").sum() > 0:
                epoch_name = "WINDOW"
            elif (rec[input_name].epochs.name == "REFERENCE").sum() > 0:
                epoch_name = "REFERENCE"
            elif (rec[input_name].epochs.name == "EST_STIM").sum() > 0:
                epoch_name = "EST_STIM"
            elif (rec[input_name].epochs.name == "VAL_STIM").sum() > 0:
                epoch_name = "VAL_STIM"
            else:
                epoch_name = ""
            #log.info(f"predict_recording: found epoch_name {epoch_name!r} for batching")

        batched = len(epoch_name) > 0
        rr = rec.apply_mask()
        if batched:
            # (n_windows, T, C) — Model.evaluate expects a leading sample dim.
            insig = rr[input_name].rasterize()
            X = {'input': np.moveaxis(insig.extract_epoch(epoch_name), -1, 1)}
            for i in existing_inputs:
                X[i] = np.moveaxis(rr[i].rasterize().extract_epoch(epoch_name), -1, 1)
            batch_size = X['input'].shape[0]
        else:
            # (T, C) — no sample dim; batch_size=0 tells evaluate() not to expect one.
            X = {'input': np.moveaxis(rr[input_name].as_continuous(), -1, 0)}
            for i in existing_inputs:
                X[i] = np.moveaxis(rr[i].as_continuous(), -1, 0)
            batch_size = 0

        prediction = self.predict(X, batch_size=batch_size)
        if type(prediction) is dict:
            prediction = prediction['output']

        if batched:
            prediction = np.reshape(
                prediction, (prediction.shape[0] * prediction.shape[1], -1)
            )

        pdata = np.zeros(rec[output_name].shape) * np.nan
        if 'mask' in rec.signals.keys():
            m = rec.get_mask_vector(match_signal=output_name)
            pdata[:, m] = prediction.T
        elif len(epoch_name) > 0:
            m = rec[output_name].generate_epoch_mask(epoch_name).flatten().astype(bool)
            pdata[:, m] = prediction.T
        else:
            pdata = prediction.T

        rec['pred'] = rec[output_name]._modified_copy(data=pdata)
        return rec

    def fit(self, input, target, target_name=None, prediction_name=None,
            backend='scipy', fitter_options=None, backend_options=None,
            verbose=1, in_place=False, freeze_layers=None, progress_fun=None,
            retain_backend=False, **eval_kwargs):
        """Optimize model parameters to match `Model.evaluate(input)` to target.

        TODO: where do jackknife indices fit in? possibly use segmentor idea
              from old NEMS that never really got implemented, as an alternative
              to requiring jackknifing to be set up ahead of time.

              simplest solution: don't deal with it here at all. can have a
              separate method/function that just loops through calls to .fit
              and sets indices in between.

        TODO: want to add explicit support for multiple targets,
              E.g. fit to two types of data simultaneously.

        Parameters
        ----------
        input : np.ndarray or dict.
            See `Model.evaluate`.
        target : np.ndarray or dict of np.ndarray.
            TODO: support dict
            If ndarray, this will be the fitter's target data (i.e. try to
            match the model prediction to this). If dict, ...
            TODO: dict version is more complicated than I was thinking of.
            Would need to also specify a mapping of output -> target.
        target_name : str; optional.
            Key to assign to target, if target is an ndarray.
        prediction_name : str; optional.
            TODO support dict for multiple predictions to multiple targets.
            Name of model output to compare to target. If not specified,
            the last Layer output will be used.
        backend : str; default='scipy'.
            Determines how the Model will be fit.
            If 'scipy' : Use `scipy.optimize.minimize(method='L-BFGS-B')`.
            If 'tf'    : Use TensorFlow. Also aliased as 'tensorflow'.
            If 'torch' : Use PyTorch. Also aliased as 'pytorch'.
            TODO: any other options we want to support?
            See `nems.backends`.
        fitter_options : dict; optional.
            Keyword arguments to pass on to the fitter. For a list of valid
            options, see documentation for `Backend._fit` in the relevant
            Backend subclass.
        backend_options : dict; optional.
            Keyword arguments to pass to the Backend constructor.
        progress_fun : function, None
            Evaluate after fit is complete
        retain_backend : bool; default=False.
            If True, keep the instantiated Backend object on the returned
            Model after fitting. This is mainly relevant for TensorFlow fits,
            where the default behavior is to clear backend state after a
            non-`in_place` fit to limit graph and optimizer memory growth.
        eval_kwargs : dict
            Keyword arguments to supply to `Model.evaluate`.

        Returns
        -------
        new_model : Model
            A copy of this Model with updated parameters. The Backend object
            used during the fit may be saved in `Model.backend` if
            `retain_backend=True` or if the fit is run `in_place`; otherwise
            TensorFlow backend state may be cleared after fitting to reduce
            memory use. A FitResults object will be saved in `Model.results`.

        """

        if backend == 'tf':
            import tensorflow as tf

        if fitter_options is None: fitter_options = {}
        if backend_options is None: backend_options = {}

        # Initialize DataSet unless input is generator
        if isinstance(input, DataSet):
            input, target = (input['input'], input['target'])
            data=DataSet

        elif backend == 'tf' and isinstance(input, tf.data.Dataset):
            data=input
            data.data_format = 'tf.data.Dataset'

        elif backend == 'tf' and isinstance(input, tf.keras.utils.Sequence):
            data=input
            data.data_format = 'tf.keras.utils.Sequence'

        else:
            data = DataSet(
                input, target=target, target_name=target_name,
                prediction_name=prediction_name, **eval_kwargs
                )
        if data.data_format == 'array':
            tdata = data
            tinput = input

        # elif type(input) is nems.backends.tf.tools.simple_generator:
        #     data_iter = iter(input)
        #     slice_data = next(data_iter)
        #
        #     tinput = {'input': slice_data[0]}

        elif data.data_format == 'tf.keras.utils.Sequence':
            # Sequence supports random access — peek first batch without consuming.
            slice_data = input[0]
            input_keys = list(slice_data[0].keys())
            tinput = {k: slice_data[0][k] for k in input_keys}

        elif data.data_format == 'tf.data.Dataset':
            # Dataset is re-iterable — fresh iterator just for peeking so the
            # dataset passed to the backend is not advanced/consumed.
            slice_data = next(iter(input))
            input_keys = list(slice_data[0].keys())
            tinput = {k: slice_data[0][k] for k in input_keys}

        else:
            tdata = DataSet(input[0][0], target=input[0][1], target_name=target_name,
                            prediction_name=prediction_name, **eval_kwargs)
            tinput = input[0][0]
        batch_size = eval_kwargs.get('batch_size', None)
        if (batch_size is not None) and (data.data_format != 'tf.data.Dataset') and (data.data_format != 'tf.keras.utils.Sequence'):
            # Broadcast prior to passing to Backend so that those details
            # only have to be tracked once.
            data = data.as_broadcasted_samples()

        # Evaluate once prior to fetching backend, to ensure all DataMaps are
        # up to date and include outputs.
        _ = self.evaluate(tinput, use_existing_maps=False, **eval_kwargs)

        # Update parameters of a copy, not the original model.
        if in_place:
            new_model = self
        else:
            new_model = self.copy()

        # Initialize Backend subclass if not running in place on the same backend
        # note that for TF models, frozen parameters have to be labeled as such before the
        # backend is initialized. Is this actually true???
        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: py3.12+ upgrade -- `~` on a bool is deprecated (removed in Python 3.16), and `~in_place | ...` was always truthy (~True == -2, ~False == -1), so the backend was rebuilt on every fit (bug). Fixed to the intended test: reuse the existing backend for in-place fits | date: 2026-10-19]
        backend_class = get_backend(name=backend)
        # [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: in-place fits only reuse an existing backend of the requested kind (eg a scipy fit after a tf fit rebuilds); new backend_options still need in_place=False | date: 2026-10-19]
        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: freeze_layers was accepted but never applied, so FL/prefit freezes were no-ops. Freeze the listed layers' parameters (indices into Model.layers) before the backend is built (tf/torch read Parameter.is_frozen at build time); restored after the fit | date: 2026-12-22]
        _fit_frozen = []
        if freeze_layers is not None and len(freeze_layers) > 0:
            _layers = list(new_model.layers)
            for i in freeze_layers:
                layer = _layers[int(i)]
                keys = [k for k, p in layer.parameters._dict.items() if not p.is_frozen]
                if keys:
                    layer.freeze_parameters(*keys)
                    _fit_frozen.append((int(i), keys))
            log.info(f'Freezing layers {[int(i) for i in freeze_layers]} for this fit')
        # [AGENT EDIT END]
        if (not in_place) or (new_model.backend is None) or bool(_fit_frozen) or \
                not isinstance(new_model.backend, backend_class):   # [AGENT EDIT 2026-12-22] rebuild when freezing
            # Build backend model.
            backend_obj = backend_class(
                new_model, data, verbose=verbose, eval_kwargs=eval_kwargs,
                **backend_options
                )
            new_model.backend = backend_obj
        else:
            log.info('Using in-place backend')
        # [AGENT EDIT END]
        # Fit backend, save results.
        fit_results = new_model.backend._fit(
            data, verbose=verbose, eval_kwargs=eval_kwargs, **fitter_options
            )
        new_model.results = fit_results
        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: undo the freeze_layers freeze (see above) so the returned model keeps its original frozen state | date: 2026-12-22]
        if _fit_frozen:
            _layers = list(new_model.layers)
            for i, keys in _fit_frozen:
                _layers[i].unfreeze_parameters(*keys)
        # [AGENT EDIT END]

        if backend != 'scipy' and data.data_format == 'array':
            # test whether model predictions are numerically consistent between the numpy
            # evaluator and current backend (if not using scipy to fit)
            numpy_out = new_model.evaluate(tinput, **eval_kwargs)
            numpy_pred = numpy_out['output']
            if isinstance(tinput, dict):
                x = {
                    k: (v[np.newaxis, ...] if isinstance(v, np.ndarray) and v.ndim == 2 else v)
                    for k, v in tinput.items()
                }
                log.info(f"tinput shapes { {k: v.shape for k, v in x.items()} }")
            else:
                x = tinput
                if len(x.shape) == 2:
                    x = x[np.newaxis]
                log.info(f"tinput shape {x.shape}")
            backend_pred = new_model.backend.predict(x, batch_size=None)
            max_diff = np.nanmax(np.abs(numpy_pred - backend_pred))
            diff_eps = 1e-3
            if max_diff > diff_eps:
                log.warning(
                    f'Backend ({backend}) prediction differs from numpy by'
                    f' max={max_diff:.4e} — parameter copy from backend may be incorrect.'
                )
                tf_layer_outputs = new_model.backend.evaluate_all_layers(tinput)
                for out_key, tf_pred in tf_layer_outputs.items():
                    np_pred = numpy_out[out_key]
                    _layer_diff = np.nanmax(np.abs(np_pred.flatten() - tf_pred.flatten()))
                    log.warning(f'  output {out_key}: max_diff={_layer_diff:.4e}')
            else:
                log.info(f'Backend/numpy prediction match (max diff={max_diff:.4e})')

        # Free TF backend resources (Keras model, graph traces, optimizer
        # state) after parameters have been saved back to the NEMS model.
        # Prevents GPU/CPU memory from accumulating across repeated fits
        # (e.g. jackknife iterations). Skip cleanup when the caller intends
        # to reuse the backend explicitly.
        if (not in_place) and (not retain_backend) and backend in ('tf', 'tensorflow'):
            new_model.backend = None
            import tensorflow as tf
            tf.keras.backend.clear_session()
            gc.collect()
        # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
        elif (not in_place) and (not retain_backend) and backend in ('torch', 'pytorch'):
            new_model.backend = None
            gc.collect()
        # [AGENT EDIT END]

        if progress_fun is not None:
            progress_fun()

        return new_model

    # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
    def _get_dstrf_backend_name(self, backend=None):
        """Choose a backend for dSTRFs, which require autodiff ('tf' or 'torch').

        If `backend` is None: keep using the current `dstrf_backend`, if any.
        Otherwise use the backend the model was fit with. If that's unknown (or
        SciPy), prefer 'tf' if it is installed.
        """
        from importlib.util import find_spec
        if backend is not None:
            return backend
        for b in (self.dstrf_backend, self.results):
            name = getattr(b, 'backend', type(b).__name__)
            if name in ('TorchBackend', 'PyTorch') and find_spec('torch'):
                return 'torch'
            elif name in ('TensorFlowBackend', 'TensorFlow') and find_spec('tensorflow'):
                return 'tf'
        return 'tf' if find_spec('tensorflow') or not find_spec('torch') else 'torch'
    # [AGENT EDIT END]

    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: dstrf warmup: evaluate D+W bins of real history, keep the last D lags (stateful layers such as stp otherwise start each slice from an onset pad) | date: 2026-12-18]
    def dstrf(self, stim, D=25, out_channels=None, t_indexes=None,
              backend=None, reset_backend=False, method='jacobian', backend_options=None,
              remove_nl=False, verbose=1, warmup=0, **eval_kwargs):
    # [AGENT EDIT END]
        """
        :param stim: input stimulus used to compute jacobian --> dSTRF
        :param D: memory of dSTRF (in time bins)
        :param out_channels: list of output channels to use to generate dSTRF
        :param t_indexes: time samples to use
        :param backend: 'tf', 'torch' or None. None picks one, see `_get_dstrf_backend_name`
        :param reset_backend: if True, force new initialization of backend
        :param method: {'jacobian', 'delta'}
        :param backend_options: pass-through options for backend initialization
        :param verbose: future support for verbosity control
        :param warmup: extra bins of stimulus history evaluated before the D-lag window (default 0). The model
            is run on D + warmup bins ending at each t_index and only the last D lags of the jacobian are kept.
            Use it for layers with state that outlasts D (eg stp): without it, the oldest lag stands in for all
            earlier history (stp pads each slice with copies of its first bin). Every t_index must be
            >= D + warmup - 1.
        :param eval_kwargs: pass-through options for model evaluation (req'd for backend init)
        :return:  dstrf : dict, each k,v pair is a [unit X t_index X lag X input_channel] array
                          typically dstrf['input'][cellid, t_index, :, :] is the spectro-temporal filter
                          for one cell at one time. other keys exist for models with multiple inputs.
        """
        if out_channels is None: out_channels=[0]
        if t_indexes is None: t_indexes = np.arange(D,D*10,D) + int(warmup)  # [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: dstrf warmup | date: 2026-12-18]
        if backend_options is None: backend_options = {}
        if not isinstance(stim, dict):
            stim = {'input': stim}
        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: dstrf warmup: evaluate D+W bins of real history, keep the last D lags (stateful layers such as stp otherwise start each slice from an onset pad) | date: 2026-12-18]
        L = D + int(warmup)                                   # bins evaluated per t_index
        t_indexes = np.asarray(t_indexes)
        if (t_indexes < L - 1).any():
            raise ValueError(f'dstrf: t_indexes must be >= D + warmup - 1 = {L - 1} (min {t_indexes.min()})')
        input = {key: stim[key][np.newaxis, :L, :] for key in stim.keys()}
        if getattr(self, '_dstrf_backend_len', None) not in (None, L):
            reset_backend = True                              # backend was built for another slice length
        # [AGENT EDIT END]

        # Get Backend subclass if not running in place on the same backend
        # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
        backend = self._get_dstrf_backend_name(backend)
        if self.dstrf_backend is not None and not isinstance(self.dstrf_backend, get_backend(backend)):
            reset_backend = True  # switching backends
        # [AGENT EDIT END]
        if reset_backend | (self.dstrf_backend is None):
            # Initialize DataSet
            eval_kwargs['batch_size'] = None
            data = DataSet(input, target=None, **eval_kwargs)
            data = data.as_broadcasted_samples()

            if remove_nl & self.layers[-1].is_nonlinearity:
                #ll = dstrf_model.layers.pop()
                layers = list(self.layers.values())
                log.info(f"Removing last layer for dstrf: {layers[-1].name}")
                dstrf_model = Model(layers=layers[:-1], dtype=self.dtype)
                #print(dstrf_model.layers.keys())
            else:
                dstrf_model = self.copy()

            # Evaluate once prior to fetching backend, to ensure all DataMaps are
            # up to date and include outputs.
            _ = dstrf_model.evaluate(input, use_existing_maps=False, **eval_kwargs)

            backend_class = get_backend(name=backend)
            # Build backend model.
            self.dstrf_backend = backend_class(
                dstrf_model, data, verbose=verbose, eval_kwargs=eval_kwargs,
                **backend_options )
            self._dstrf_backend_len = L  # [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: dstrf warmup | date: 2026-12-18]

        dstrf = {key: np.zeros((len(out_channels), len(t_indexes), data.shape[2], D)) for key, data in input.items()}
        log.info(f"dSTRF for {len(out_channels)} out channels" + (f", warmup {warmup} bins" if warmup else ""))

        # SVD 2024-03-10 - Vectorized out_channels loop. Duh. Unclear why this wasn't happening before!
        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: dstrf warmup: evaluate D+W bins of real history, keep the last D lags (stateful layers such as stp otherwise start each slice from an onset pad) | date: 2026-12-18]
        # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
        if hasattr(self.dstrf_backend, 'get_jacobian_batch'):
            # Several time points per backward pass (~2000 slices at once).
            n = max(1, 2000 // max(1, len(out_channels)))
            for i in range(0, len(t_indexes), n):
                s = {key: np.stack([stim[key][(t - L + 1):(t + 1), :] for t in t_indexes[i:(i+n)]])
                     for key in stim.keys()}
                jacobian = self.dstrf_backend.get_jacobian_batch(s, out_channels)
                for key, j in zip(self.dstrf_backend.model.input_names, jacobian):
                    # (out, t_index, L, chan) -> (out, t_index, chan, D)
                    dstrf[key][:, i:(i+n)] = np.swapaxes(j[:, :, -D:].numpy(), 2, 3)
            return dstrf
        # [AGENT EDIT END]
        for timeidx, time in enumerate(t_indexes):
            s = [stim[key][np.newaxis, (time - L + 1):(time+1), :].astype('float32') for key in stim.keys()]
            jacobian_matrix = self.dstrf_backend.get_jacobian(s, out_channels)
            for idx, key in enumerate(dstrf.keys()):
                # jacobian (out, 1, L, chan) -> keep the last D lags -> (out, chan, D)
                dstrf[key][:, timeidx, :, :] = np.moveaxis(jacobian_matrix[idx][:, 0, -D:, :].numpy(), [1,2], [2,1])
        # [AGENT EDIT END]

        #for outidx, out_channel in enumerate(out_channels):
        #    if ('cellids' in self.meta.keys()) & ('r_test' in self.meta.keys()):
        #        log.info(f"dSTRF for {self.meta['cellids'][out_channel]}, predxc={self.meta['r_test'][out_channel, 0]:.3f}")
        #    elif ('cellids' in self.meta.keys()):
        #        log.info(f"dSTRF for {self.meta['cellids'][out_channel]}")
        #    else:
        #        log.info(f'dSTRF for out channel {out_channel}')

        #    for timeidx, time in enumerate(t_indexes):
        #        s = [stim[key][np.newaxis, (time - D + 1):(time+1), :] for key in stim.keys()]
        #        jacobian_matrix = self.dstrf_backend.get_jacobian(s, out_channel)
        #        for idx, key in enumerate(dstrf.keys()):
        #            dstrf[key][outidx, timeidx, :, :] = jacobian_matrix[idx][0, :, :].numpy().T

        return dstrf

    def dstrf_multi(self, stim, D=25, out_channels=None, t_indexes=None,
                   backend=None, reset_backend=False, method='jacobian', backend_options=None,
                   remove_nl=False, verbose=1, target_layer=None, **eval_kwargs):
        """
        Multi-input compatible dSTRF computation with intermediate layer analysis.

        :param stim: dict of input stimuli used to compute jacobian --> dSTRF
        :param D: memory of dSTRF (in time bins)
        :param out_channels: list of output channels to use to generate dSTRF
        :param t_indexes: time samples to use
        :param backend: 'tf', 'torch' or None. None picks one, see `_get_dstrf_backend_name`
        :param reset_backend: if True, force new initialization of backend
        :param method: {'jacobian', 'delta'}
        :param backend_options: pass-through options for backend initialization
        :param verbose: future support for verbosity control
        :param target_layer: str, name of intermediate layer to analyze (e.g., 'concatenate')
        :param eval_kwargs: pass-through options for model evaluation
        :return: dstrf : dict, each k,v pair is a [unit X t_index X lag X input_channel] array
        """
        # Try to import tqdm for progress bar, fall back to enumerate if not available
        try:
            from tqdm import tqdm
            progress_wrapper = lambda x: tqdm(x, desc="Computing dSTRF")
        except ImportError:
            progress_wrapper = lambda x: x
        if out_channels is None:
            out_channels = [0]
        if t_indexes is None:
            t_indexes = np.arange(D, D*10, D)
        if backend_options is None:
            backend_options = {}
        if not isinstance(stim, dict):
            stim = {'input': stim}

        input = {key: stim[key][np.newaxis, :D, :] for key in stim.keys()}

        # Get Backend subclass if not running in place on the same backend
        # [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
        backend = self._get_dstrf_backend_name(backend)
        if self.dstrf_backend is not None and not isinstance(self.dstrf_backend, get_backend(backend)):
            reset_backend = True  # switching backends
        # [AGENT EDIT END]
        if reset_backend | (self.dstrf_backend is None):
            # Initialize DataSet
            eval_kwargs['batch_size'] = None
            data = DataSet(input, target=None, **eval_kwargs)
            data = data.as_broadcasted_samples()

            if remove_nl & self.layers[-1].is_nonlinearity:
                layers = list(self.layers.values())
                log.info(f"Removing last layer for dstrf: {layers[-1].name}")
                dstrf_model = Model(layers=layers[:-1], dtype=self.dtype)
            else:
                dstrf_model = self.copy()

            # Evaluate once prior to fetching backend
            _ = dstrf_model.evaluate(input, use_existing_maps=False, **eval_kwargs)

            backend_class = get_backend(name=backend)
            # Build backend model.
            self.dstrf_backend = backend_class(
                dstrf_model, data, verbose=verbose, eval_kwargs=eval_kwargs,
                **backend_options)

        if target_layer is not None:
            # get intermediate output shape
            for l in dstrf_model.layers:
                if l.name == target_layer:
                    l_out = l.output
                    break

            intermediate_shape = _[l_out].shape  # Remove batch dimension

            # Initialize dstrf with target layer name and correct shape
            dstrf = {target_layer: np.zeros((len(out_channels), len(t_indexes), intermediate_shape[2], D))}
            log.info(f"Multi-input dSTRF for {len(out_channels)} out channels (target_layer={target_layer})")
        else:
            # Standard initialization for original inputs
            dstrf = {key: np.zeros((len(out_channels), len(t_indexes), data.shape[2], D)) for key, data in input.items()}
            log.info(f"Multi-input dSTRF for {len(out_channels)} out channels (target_layer={target_layer})")

        # Check if backend supports optimized batch intermediate jacobian
        if hasattr(self.dstrf_backend, 'get_batch_intermediate_jacobians') and target_layer is not None:

            # Use optimized batch intermediate jacobian method
            log.info(f'Using optimized batch intermediate jacobian for {len(t_indexes)} time points, {len(out_channels)} channels')

            # Prepare all input batches at once
            input_batch = []
            for time in t_indexes:
                s = [stim[key][np.newaxis, (time - D + 1):(time+1), :].astype('float32') for key in stim.keys()]
                input_batch.append(s)

            # Compute all jacobians in one optimized call
            jacobian_batch = self.dstrf_backend.get_batch_intermediate_jacobians(
                input_batch, out_channels, target_layer, time_index=-1
            )

            # Reshape and assign results
            for timeidx, time in enumerate(t_indexes):
                for outidx, out_channel in enumerate(out_channels):
                    # jacobian_batch shape: [time_points, out_channels, intermediate_features...]
                    jacobian_matrix = jacobian_batch[timeidx, outidx, :, :]
                    dstrf[target_layer][outidx, timeidx, :, :] = np.moveaxis(jacobian_matrix.numpy(), [0,1], [1,0])

        # Fall back to single-call intermediate jacobian if batch method not available
        elif hasattr(self.dstrf_backend, 'get_intermediate_jacobian') and target_layer is not None:

            # Use intermediate jacobian method (slower, but compatible)
            log.warning("Backend doesn't support batch intermediate jacobians, using slower method")
            for timeidx, time in progress_wrapper(enumerate(t_indexes)):
                s = [stim[key][np.newaxis, (time - D + 1):(time+1), :].astype('float32') for key in stim.keys()]
                if verbose:
                    log.info(f'Computing intermediate jacobian for t_index={time}')
                for outidx, out_channel in enumerate(out_channels):
                    jacobian_matrix = self.dstrf_backend.get_intermediate_jacobian(
                        s, out_channel=out_channel, layer_name=target_layer, time_index=-1
                    )

                    # For intermediate jacobian, we have a single result with the target layer name
                    dstrf[target_layer][outidx, timeidx, :, :] = np.moveaxis(jacobian_matrix[0, :, :].numpy(), [0,1], [1,0])

        elif hasattr(self.dstrf_backend, 'get_jacobian_multi'):
            # Use standard multi-input jacobian method
            for timeidx, time in progress_wrapper(enumerate(t_indexes)):
                s = [stim[key][np.newaxis, (time - D + 1):(time+1), :].astype('float32') for key in stim.keys()]
                jacobian_matrix = self.dstrf_backend.get_jacobian_multi(s, out_channels)
                for idx, key in enumerate(dstrf.keys()):
                    dstrf[key][:, timeidx, :, :] = np.moveaxis(jacobian_matrix[idx][:, 0, :, :].numpy(), [1,2], [2,1])
        else:
            # Fall back to standard jacobian method
            log.warning("Backend doesn't support get_jacobian_multi, falling back to standard method")
            for timeidx, time in progress_wrapper(enumerate(t_indexes)):
                s = [stim[key][np.newaxis, (time - D + 1):(time+1), :].astype('float32') for key in stim.keys()]
                jacobian_matrix = self.dstrf_backend.get_jacobian(s, out_channels)
                for idx, key in enumerate(dstrf.keys()):
                    dstrf[key][:, timeidx, :, :] = np.moveaxis(jacobian_matrix[idx][:, 0, :, :].numpy(), [1,2], [2,1])

        return dstrf


    def score(self, input, target, metric='correlation', metric_kwargs=None,
              prediction_name=None, **eval_kwargs):
        """Score model performance using post-fit metrics like correlation.

        This only supports metrics that expect a model output as a first
        argument, a target as a second argument, and no other positional
        arguments.

        Parameters
        ----------
        input : ndarray, dict, or DataSet.
            See `Model.evaluate`.
        target : ndarray or dict of ndarray.
            Dict option still TODO. Target data for optimization.
        metric : str or callable; default='correlation'.
            Scores model performance. If `str`, will be replaced with
            `get_metric(metric)`.
        metric_kwargs : dict; optional.
            Additional keyword arguments for `metric`.
        prediction_name : str; optional.
            TODO support dict for multiple predictions to multiple targets.
            Name of model output to compare to target. If not specified,
            the last Layer output will be used.

        Returns
        -------
        numeric.
            Specifically, `metric(prediction, target, **metric_kwargs)`.
            No specific return format is enforced, but in general metrics should
            return a numeric value, typically a float or ndarray.

        """

        if metric_kwargs is None: metric_kwargs = {}
        if prediction_name is None:
            output = eval_kwargs.get('output_name', DataSet.default_output)
            prediction_name = output

        prediction = self.predict(input, **eval_kwargs)
        if isinstance(prediction, dict):
            # TODO: Compare multiple predictions and targets
            prediction = prediction[prediction_name]
        if isinstance(metric, str):
            metric = get_metric(metric)

        return metric(prediction, target, **metric_kwargs)

    def get_io_names(self):
        """generate lists of """
        all_inputs = []
        all_outputs = []
        for l in self.layers:
            if type(l.input) is list:
                all_inputs.extend(l.input)
            elif l.input is not None:
                all_inputs.append(l.input)
            if l.output is not None:
                all_outputs.append(l.output)
        all_inputs = ['input'] + list(set(all_inputs) - set(all_outputs) - set(['input']))
        all_outputs = list(set(all_outputs))

        return all_inputs, all_outputs

    def get_bounds_vector(self, none_for_inf=True):
        """Get all parameter bounds, formatted as a list of 2-tuples.

        Parameters
        ----------
        none_for_inf : bool
            If True, +/- np.inf is replaced with None
            (for scipy-compatible bounds).

        Returns
        -------
        model_bounds : list of 2-tuple

        See also
        --------
        nems.layers.base.Layer.get_bounds_vector

        """
        # collect all bounds, flatten the intermediate bounds lists
        bounds = [b for layer in self.layers for b in
                  layer.get_bounds_vector(none_for_inf=none_for_inf)]
        return bounds

    def get_parameter_vector(self, as_list=True):
        """Get all parameter values, formatted as a single vector.

        Parameters
        ----------
        as_list : bool
            If True, returns a list instead of ndarray
            (for scipy compatibility)

        Returns
        -------
        model_vector : list or ndarray

        See also
        --------
        nems.layers.base.Layer.get_parameter_vector

        """
        # collect all layer vectors
        vectors = []
        for layer in self.layers:
            vector = layer.get_parameter_vector(as_list=as_list)
            vectors.append(vector)

        # flatten list
        if as_list:
            model_vector = [v for vector in vectors for v in vector]
        else:
            model_vector = np.concatenate(vectors)

        return model_vector

    def get_parameter_from_index(self, *indices):
        """Get reference(s) to Parameter(s) from index in parameter vector.

        Parameters
        ----------
        indices : N-tuple of int.
            Indices corresponding to result of `Model.get_parameter_vector()`.

        Returns
        -------
        dict of nems.layers.base.Parameter
            With structure {Layer.name : Parameter}

        """
        # collect all layer vectors
        layer_counts = {}
        for layer in self.layers:
            layer_counts[layer.parameter_count] = layer

        parameters = {}
        for i in indices:
            j = 0
            for count, layer in layer_counts.items():
                j += count
                if i >= j:
                    # Parameter is not in this layer
                    continue
                else:
                    # Parameter is in this layer
                    parameters[layer.name] = layer.get_parameter_from_index(
                        i-(j-count)
                        )
                    break

        return parameters

    def set_parameter_vector(self, vector, ignore_checks=False):
        """Set all parameter values with a single vector.

        Parameters
        ----------
        vector : ndarray or list
            New parameter vector. Size must match the total number of flattened
            parameter values.
        ignore_checks : bool
            If True, set new values without checking size or bounds.
            (intended as a minor optimization for the scipy fitter).

        See also
        --------
        nems.layers.base.Layer.set_parameter_vector

        """

        first_index = 0
        for layer in self.layers:
            parameter_size = layer.parameters.unfrozen_size
            last_index = first_index + parameter_size
            layer.set_parameter_vector(vector[first_index:last_index],
                                       ignore_checks=ignore_checks)
            first_index = last_index

    def get_parameter_values(self, *layer_keys):
        """Get all parameter values, formatted as a dict.

        Parameters
        ----------
        layer_keys : N-tuple of strings
            Keys indicating which Layers to get parameter values for. If no keys
            are specified, get values for all layers.

        Returns
        -------
        all_values : dict

        See also
        --------
        nems.layers.base.Layer.get_parameter_values

        """
        if layer_keys == ():
            layer_keys = self._layers.keys()
        all_values = {}
        for k in layer_keys:
            values = self.layers[k].get_parameter_values(as_dict=True)
            all_values[k] = values
        return all_values

    def set_parameter_values(self, layer_dict):
        """Set new parameter values from key, value pairs.

        See also
        --------
        nems.layers.base.Layer.set_parameter_values

        """
        for k, v in layer_dict.items():
            self.layers[k].set_parameter_values(v)

    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: one shared fit_LBHB for all prebuilt models (was copied into LN_STRF, LN_pop, CNN_pop, LN/CNN_reconstruction, binary) | date: 2026-11-19]
    # Default options for fit_LBHB. Subclasses override individual entries with
    # a class-level dict, eg fit_LBHB_defaults = {'early_stopping_tolerance': 5e-4}
    fit_LBHB_defaults = {}
    _fit_LBHB_base_defaults = {
        'cost_function': 'nmse', 'learning_rate': 1e-3, 'epochs': 8000,
        'early_stopping_tolerance': 1e-4, 'two_stage': True, 'stage1_epochs': None,
    }

    def fit_LBHB(self, X, Y, cost_function=None, fitter='tf', learning_rate=None,
                 epochs=None, early_stopping_tolerance=None, init_from_priors=True,
                 seed=None, two_stage=None, stage1_epochs=None, **fitter_kwargs):
        """LBHB standard fit: optional random init, then a 2-stage fit.

        Stage 1 fits with the output nonlinearity (last layer) skipped, using
        10x the learning rate and early-stopping tolerance and `stage1_epochs`
        epochs. Stage 2 unskips it and fits with `learning_rate`,
        `early_stopping_tolerance` and `epochs`. With `two_stage=False`, or if
        the last layer has no nonlinearity to skip, only stage 2 runs.

        Options left as None take the class defaults: `fit_LBHB_defaults`
        (set per subclass) on top of `_fit_LBHB_base_defaults`.

        Parameters
        ----------
        X, Y : ndarray
            Input and target, (S, T, N): fits use batch_size=None, so axis 0
            is samples. Add a leading axis to (T, N) data.
        cost_function : str; default 'nmse'.
        fitter : str; default 'tf'. Backend name.
        learning_rate : float; default 1e-3 (stage 2; stage 1 uses 10x).
        epochs : int; default 8000 (stage 2).
        early_stopping_tolerance : float; default 1e-4 (stage 2; stage 1 10x).
        init_from_priors : bool; default True.
            True: start from a fresh sample of the parameter priors (discards
            current values). False: start from the current parameters, eg to
            continue a previous fit.
        seed : int or None.
            Seed for sample_from_priors (None: use self.seed; unseeded if that
            is None too). Ignored if init_from_priors=False.
        two_stage : bool; default True.
        stage1_epochs : int or None; default None = epochs // 2.
        fitter_kwargs :
            Extra backend fitter options (eg validation_split), used in both
            stages.

        Returns
        -------
        Model : fitted copy, with `out_range` set to the target range +-10%.

        """
        opts = {**self._fit_LBHB_base_defaults, **self.fit_LBHB_defaults}
        given = {'cost_function': cost_function, 'learning_rate': learning_rate,
                 'epochs': epochs, 'early_stopping_tolerance': early_stopping_tolerance,
                 'two_stage': two_stage, 'stage1_epochs': stage1_epochs}
        opts.update({k: v for k, v in given.items() if v is not None})
        if opts['stage1_epochs'] is None:
            opts['stage1_epochs'] = int(opts['epochs'] / 2)

        fitter_options2 = {'cost_function': opts['cost_function'],
                           'early_stopping_tolerance': opts['early_stopping_tolerance'],
                           'validation_split': 0,
                           'learning_rate': opts['learning_rate'],
                           'epochs': opts['epochs']}
        fitter_options2.update(fitter_kwargs)
        fitter_options = {**fitter_options2,
                          'early_stopping_tolerance': opts['early_stopping_tolerance'] * 10,
                          'learning_rate': opts['learning_rate'] * 10,
                          'epochs': opts['stage1_epochs']}

        if init_from_priors:
            model = self.sample_from_priors(seed=seed)
        else:
            model = self.copy()

        nl_layer = model.layers[-1]
        if opts['two_stage'] and hasattr(nl_layer, 'skip_nonlinearity'):
            log.info('Fit stage 1: without static output nonlinearity')
            nl_layer.skip_nonlinearity()
            model = model.fit(input=X, target=Y, backend=fitter,
                              fitter_options=fitter_options, batch_size=None)
            model.layers[-1].unskip_nonlinearity()
            log.info('Fit stage 2: with static output nonlinearity')
        model = model.fit(input=X, target=Y, backend=fitter, verbose=0,
                          fitter_options=fitter_options2, batch_size=None)

        ymin, ymax = Y.min(axis=tuple(range(Y.ndim - 1))), Y.max(axis=tuple(range(Y.ndim - 1)))
        ydelta = (ymax - ymin) * 0.1
        model.out_range = [ymin - ydelta, ymax + ydelta]

        return model
    # [AGENT EDIT END]

    def sample_from_priors(self, n=1, seed=None):
        """Get a copy of `Model` with new parameter values sampled from priors.

        Parameters
        ----------
        n : int; default=1.
            For `n > 1`, a list of `n` Model copies will be returned. This
            option is ignored if `inplace=True`.
        seed : int or None; default=None.
            Random seed for the draw. None: use `self.seed` (set at init);
            if that is also None the draw is unseeded. Seeding reproduces the
            same sample(s); with `n > 1` the copies still differ from each
            other. numpy's global random state is restored afterwards.

        Returns
        -------
        Model, list of Model.

        See also
        --------
        nems.layers.base.Layer.sample_from_priors

        """

        # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: integer seed option for sample_from_priors | date: 2026-11-19]
        # Priors draw with scipy rvs(random_state=None), ie numpy's global
        # RandomState: seed it for the draw, then restore the caller's state.
        if seed is None:
            seed = self.seed
        if seed is not None:
            saved_state = np.random.get_state()
            np.random.seed(int(seed))
        try:
            m = self
            model_copies = []
            for i in range(n):
                # Can't copy all from self, otherwise samples will be the same.
                m = m.copy()
                for layer in m.layers:
                    layer.sample_from_priors(inplace=True)
                model_copies.append(m)
        finally:
            if seed is not None:
                np.random.set_state(saved_state)
        # [AGENT EDIT END]
        if n == 1:
            # Remove singleton list wrapper
            model_copies = model_copies[0]

        return model_copies

    def mean_of_priors(self, n=1):
        """Get a copy of `Model` with parameters set to mean of priors..

        Parameters
        ----------
        n : int; default=1.
            For `n > 1`, a list of `n` Model copies will be returned. This
            option is ignored if `inplace=True`.

        Returns
        -------
        Model, list of Model.

        See also
        --------
        nems.layers.base.Layer.mean_of_priors

        """

        model_copies = [self.copy() for i in range(n)]
        for m in model_copies:
            for layer in m.layers:
                layer.mean_of_priors(inplace=True)
        if n == 1:
            # Remove singleton list wrapper
            model_copies = model_copies[0]

        return model_copies

    def set_index(self, index, new_index='initial'):
        """Change which set of parameter values is referenced.

        Intended for use with jackknifing or other procedures that fit multiple
        iterations of a single model. Rather than using many copies of a full
        Model object, each layer tracks copies of its parameter values.

        Parameters
        ----------
        i : int
            New index for parameter copies. If `i-1` exceeds the number of
            existing copies, then new copies will be added until `i` is a
            valid index.
        new_index : str or None, default='initial'
            Determines how new values are generated if `i` is out of range.
            If `'sample'`   : sample from priors.
            Elif `'mean'`   : mean of priors.
            Elif `'initial'`: initial value of each parameter.
            Elif `'copy'`   : copy of current values.
            Elif `None`     : raise IndexError instead of adding new vectors.

        See also
        --------
        nems.layers.base.Layer.set_index

        """
        for layer in self.layers:
            layer.set_index(index, new_index=new_index)

    def freeze_layers(self, *layer_keys):
        """Invoke `Layer.freeze_parameters()` for each keyed layer.

        See also
        --------
        nems.layers.base.Layer.freeze_parameters

        """
        for layer in self.layers.get(*layer_keys):
            layer.freeze_parameters()

    def unfreeze_layers(self, *layer_keys):
        """Invoke `Layer.unfreeze_parameters()` for each keyed layer.

        See also
        --------
        nems.layers.base.Layer.unfreeze_parameters

        """
        for layer in self.layers.get(*layer_keys):
            layer.unfreeze_parameters()

    def plot(self, input, target=None, **kwargs):
        """Alias for `nems.visualization.model.plot_model`.

        By default, the result of each `Layer.evaluate` will be shown.
        """
        from nems.visualization import plot_model
        return plot_model(self, input, target, **kwargs)

    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: block diagram of the model's layers | date: 2026-12-19]
    def plot_diagram(self, ax=None, **kwargs):
        """Block diagram of the layers, box height ~ number of channels.

        Alias for `nems.visualization.model.plot_model_diagram`. Draws in `ax`
        if given, otherwise in a new figure; returns the axes.
        """
        from nems.visualization import plot_model_diagram
        return plot_model_diagram(self, ax=ax, **kwargs)
    # [AGENT EDIT END]

    # added .summary() to mirror tensorflow models, for intuitive comparisons.
    def summary(self):
        """Prints long-form model description (alias for `print(Model)`)."""
        print(self)

    def __str__(self):
        header, tilde_break  = self._repr_helper()
        string = header
        string += tilde_break
        string += ".layers:\n\n"
        # Extra equal_break above first layer, so that its heading looks the
        # same as subsequent layers.
        string += "="*32 + "\n"
        for i, layer in enumerate(self.layers):
            #string += str(layer)
            string += f"{layer.name} {layer.shape}\n"
        string += tilde_break

        return string

    def __repr__(self):
        header, tilde_break = self._repr_helper()
        string = header
        string += tilde_break
        for i, layer in enumerate(self.layers):
            if i != 0:
                string += "\n\n" # break between layers
            string += layer.__repr__()
        string += "\n" + tilde_break

        return string

    def _repr_helper(self):
        # Get important args/kwargs and string-format as call to constructor.
        # (also attrs, TODO)
        args = []    # TODO  --  what should be here?
        kwargs = {}  # TODO  --  what should be here?
        args_string = ", ".join([f"{a}" for a in args])
        kwargs_string = ", ".join([f"{k}={v}" for k, v in kwargs.items()])
        header = f"{type(self).__name__}({args_string}{kwargs_string})\n"
        tilde_break = "~"*64 + "\n"

        return header, tilde_break


    @classmethod
    def from_keywords(cls, *keywords):
        """Construct a Model from a list of keywords or a model string.

        Parameters
        ----------
        keywords : N-tuple of strings
            If first string contains hyphens, it will be interpreted as a
            "model string" where each hyphen separates two keywords.

        Returns
        -------
        Model

        See also
        --------
        nems.layers.base.Layer.from_keyword
        nems.scripts.keywords

        """
        # Check for kw1-kw2-... (mode; string) format.
        # If so, split into list of keywords
        split = keywords[0].split('-')
        if len(split) > 1:
            keywords = split
        # Get Layer instances by invoking `Layer.from_keyword` through registry.
        layers = [keyword_lib[kw] for kw in keywords]

        inheritance_list = inspect.getmro(type(layers[0]))
        if any([cls.__name__.split('.')[-1] == 'Model' for cls in inheritance_list]):
            return layers[0]
        else:
            kwdict = {}
            for i, kw in enumerate(keywords):
                k = kw.split(".")[0]
                if k in kwdict.keys():
                    kwdict[k] += 1
                else:
                    kwdict[k] = 1
                if kwdict[k] > 1:
                    # Only rename layers past the first occurrence of a given
                    # keyword, so a unique keyword keeps its plain kw_head name
                    # (already set by the registry) instead of always getting
                    # a numeric suffix.
                    layers[i]._name = f"{k}{kwdict[k]}"
                # [AGENT EDIT START | agent: claude | user: svd | reason: name every intermediate layer's output (not just ones renamed above for a keyword clash), so each layer is individually addressable by name -- e.g. by TensorFlowBackend.evaluate_all_layers(), which looks up each layer's saved output by this key and silently skipped layers where it was still None | date: 2026-09-25]
                if (layers[i].output is None) & (i < len(keywords) - 1):
                    layers[i].output = layers[i].name
                    layers[i]._auto_output = True  # [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: predict() skips auto-named outputs; saved with the layer's attributes | date: 2026-12-20]
                # [AGENT EDIT END]
            return cls(layers=layers)

    # Add compatibility for saving to json
    def to_json(self):
        """Encode a Model as a dictionary.

        TODO: after specifying some built-in Models (e.g. subclasses), determine
              if `Model.<to/from>_json` need to be updated to support those.
              As long as they're just adding specific Layers the base versions
              should work, but not sure exactly how that's going to work yet.

        Returns
        -------
        data : dict

        See also
        --------
        `nems.tools.json`

        """

        data = {
            'layers': list(self._layers.values()),
            'name': self.name,
            'dtype': self.dtype.__name__,
            'meta': self.meta,
            'results': self.results
        }

        return data

    @classmethod
    def from_json(cls, json):
        """Decode a Model from a dictionary.

        Returns
        -------
        Model

        See also
        --------
        `nems.tools.json`

        """
        if 'subclass' in json['meta']:
            #print("INITIALIZING AS" , json['meta']['subclass'])
            fn = lookup_fn_at(json['meta']['subclass'])
            model = fn(from_saved=True, layers=json['layers'], name=json['name'],
                       dtype=getattr(np, json['dtype']), meta=json['meta'])
        else:
            model = cls(layers=json['layers'], name=json['name'],
                        dtype=getattr(np, json['dtype']), meta=json['meta'])
        model.results = json['results']
        return model

    def copy(self, name=None):
        """Returns a deep copy of Model without a backend or fit results.

        Notes
        -----
        FitResults and Backend objects are removed because they may contain
        state-dependent objects from other packages that cannot copy correctly.

        """
        backend_save = self.backend
        dstrf_backend_save = self.dstrf_backend
        self.backend = None
        self.dstrf_backend = None
        copied_model = copy.deepcopy(self)
        self.backend = backend_save
        self.dstrf_backend = dstrf_backend_save
        if name is not None:
            copied_model.name = name
        return copied_model

    def __eq__(self, other):
        if isinstance(other, Model):
            # Layer names don't need to match, but their content does.
            return all([one == two for one, two in
                        zip(self._layers.values(), other._layers.values())])
        else:
            return NotImplemented


class _LayerDict:
    """Wrapper for Layer._layers to enable fancy-indexed gets.

    Supports: integer and string indexing, multi-indexing (one type at a time).
    Note that index assignment is not supported. To change a Model's Layers,
    use `Model.add_layers`, `Model.remove_layers`, etc.

    Examples
    --------
    >>> layers = _LayerDict({'one': 1, 'two': 2, 'three': 3})
    >>> layers
    {'one': 1, 'two': 2, 'three': 3}
    >>> layers[0]
    1
    >>> layers['one']
    1
    >>> layers['one', 'three']
    1, 3
    >>> layers['one', 0]
    KeyError: 0
    >>> layers['two'] = 22
    TypeError: '_LayerDict' object does not support item assignment

    """
    def __init__(self, _dict):
        self._dict = _dict
        self._values = list(_dict.values())

    def __getitem__(self, keys):
        # tuple([]) wrapper to enable multiple keys with Model.layers[] syntax.
        if isinstance(keys, (str, int, slice)):
            keys = tuple([keys])
        value = self.get(*keys, default=None)

        # Raise KeyError if any keys returned None
        if value is None:
            raise KeyError(keys)
        elif isinstance(value, list):
            none_in_list = [x is None for x in value]
            if np.any(none_in_list):
                raise KeyError(keys)

        return value

    def get(self, *keys, default=None):
        # no keys, get all layers
        if keys == ():
            layers = self._values
        elif isinstance(keys[0], slice):
            layers = self._values[keys[0]]
        else:
            # Require all keys str or all int, mixing not allowed.
            # This is meant to discourage hard-to-read code.
            if isinstance(keys[0], int):
                container = self._values
            else:
                container = self._dict
            layers = []
            for key in keys:
                try:
                    layer = container[key]
                except (IndexError, KeyError):
                    layer = default
                layers.append(layer)

        # List wrapper (to replace tuple) is just for output consistency should
        # be no practical difference in most cases.
        # Unwrap instead if it's a singleton list, *unless* keys was slice.
        if isinstance(layers, (tuple, list)):
            if (len(layers) == 1) and not isinstance(keys[0], slice):
                layers = layers[0]
            elif isinstance(layers, tuple):
                layers = list(layers)

        return layers

    def __iter__(self):
        """Iterate over Layers (not keys)."""
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def keys(self):
        return self._dict.keys()

    def items(self):
        return self._dict.items()

    def values(self):
        return self._values

    def pop(self, n=1):
        key_list = list(self._dict.keys())
        return _LayerDict({k: self._dict[k] for k in key_list[:-n]})

    def __repr__(self):
        return self._dict.__repr__()

# TODO: Define general range of use cases.
#       Maybe move this somewhere else?
#       Creative ways to utilize this? Examples?

class Model_List:
    """
    A python list of Model objects

    This is a supporting class to our base Model class. Providing
    a variety of different methods to support visualization, iterations,
    and processesing of groups of models. Supports existing lists of models
    or creating new lists of models from scratch

    ..

        Methods
        -------
        fit_models(self, input, ...): List of models
            Iterates over our list of models, performs fits to each, updates
            our fit_list and returns a list of fitted models
        plot_models(self)

        predict_models(self, input, ...): List of models
            Iterates over our list of models, performs predictions to each,
             updates our pred_list and returns a list of predicted models
        test_models(self)

        compare_models(self)
            Compares all models within a given list, returns the best model
            determined via error rate of completed fits

        function_to_models(self)

        Attributes
        ----------
        model_list: List of model objects

        model_base: Base model object

    Examples
    --------


    """
    def __init__(self, model_list=None, model=None, samples=5):
        """
        Create a Model_List object using an existing list, or by
        creating it's own list via sample_from_priors and a provided model

        Parameters
        ----------
            model: Model
                A base model that would be used to create a model_list from scratch
                if needed.
            model_list: List of Models
                An existing list of models to integrate into the class itself,
                base model in this case is first model in list
        """
        if model_list and model_list[0]:
            self.model_base = model_list[0]
            self.model_list = model_list
        elif model:
            self.model_base = model
            if samples > 1:
                self.model_list = model.sample_from_priors(samples)
            else:
                self.model_list = [model.sample_from_priors(samples)]
        else:
            raise ValueError("A Model or list of Models needs to be provided.")
        self.best_fit = None
        self.fit_list = None
        self.pred_list = None

    @property
    def get_list(self):
        """ Returns model list """
        return self.model_list
    @property
    def get_fit_list(self):
        """ Returns list of last fitted models """
        return self.fit_list
    @property
    def get_pred_list(self):
        """ Returns list of last predicted models """
    @property
    def get_model(self):
        """ Returns the base model """
        return self.model_base
    @property
    def get_best_fit(self):
        """ Returns the current best fit in the list, or None """
        return self.best_fit

    def fit(self, input, target=None, target_name=None, prediction_name=None,
            backend='scipy', fitter_options=None, backend_options=None,
            verbose=1, in_place=False, freeze_layers=None,
            retain_backend=False, **eval_kwargs):
        """
        Fits all models in list, updates our fit_list, and returns a list of
        fitted models

        Returns
        -------
        List of models
        """
        fit_list = self.model_list
        for id, model in enumerate(fit_list):
            fit_list[id] = model.fit(input, target, target_name,
            prediction_name, backend, fitter_options, backend_options,
            verbose, in_place, freeze_layers,
            retain_backend=retain_backend, **eval_kwargs)
            if self.best_fit == None or self.best_fit.results.final_error < fit_list[id].results.final_error:
                self.best_fit = fit_list[id]
        self.fit_list = fit_list
        return fit_list

    def predict(self, input, return_full_data=False, **eval_kwargs):
        """
        Predicts all models in list, updates our pred_list, and returns a list of
        predicted models

        parameters
        ----------
        See Model.predict(self, input, ...)

        Returns
        -------
        List of models

        """
        pred_list = self.model_list
        for id, model in enumerate(pred_list):
            pred_list[id] = model.predict(input, return_full_data=False, **eval_kwargs)
        self.pred_list = pred_list
        return pred_list

    def plot(self, input, target, plot_comparitive=True, plot_full=False, correlation=False):
        """
        Wrapper function for plot_model_list

        Plots all models in one of several views, or multiple views from a list
        of fitted models.

        parameters
        ----------
        See nems.visualization.plot_model_list(self, input, ...)

        Returns
        -------
        Figure
        """
        from nems.visualization import plot_model_list
        return plot_model_list(self.model_list, input, target, plot_comparitive, plot_full, correlation=correlation)


    def score(self, input, target, metric='correlation', metric_kwargs=None,
              prediction_name=None, **eval_kwargs):
        """
        Wrapper for Model() function with the same name, iterated over model_list

        parameters
        ----------
        See Model.score(self, input, ...)

        Returns
        -------
        Metric result value
        """
        model_list = self.model_list
        score_list = []
        for model in model_list:
            score = model.score(input, target, metric, metric_kwargs,
              prediction_name, **eval_kwargs)
            score_list.append(score)
        return score_list

    def compare_models(self):
        """
        Compares all models within a given list and returns the model with the lowest fitted error rate

        Returns
        -------
        Model object
        """
        if self.fit_list:
            for index, model in enumerate(self.model_list):
                if not self.best or self.best_fit.results.final_error < model.results.final_error:
                    self.best_fit = model
        else:
            raise AttributeError("Fit_list does not exist, please run a fit on your models")
        return self.best_fit

    def insert_model(self, model, index=0):
        """
        Inserts a model at given index value into the list, or 0 if none is provided
        """
        if self.model_list[index-1]:
            self.model_list.insert(index, model)
        else:
            raise IndexError("Provided index is out of range")

    def function_to_model(self, *kwargs):
        """
        TODO: Implement this function
        Allows you to run any base model function on all models in list
        through keyword arguments. This serves as a way to apply functions
        that have not been officially implemented...

        !!! Very basic, avoid if possible.

        NOTE: (For Implementation) getatter? dictionary of functions?

        Parameters
        ---------
            test: test
                test

        Example
        ------
            test
            test
            test
            test
        """
        return
