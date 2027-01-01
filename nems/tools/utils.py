# [AGENT EDIT START | agent: claude | user: svd | reason: new module - shared get_joblib_memory helper, factored out of nems.models.LN so it can also back caching in nems.preprocessing.spectrogram | date: 2026-07-16]
"""Miscellaneous utilities shared across the nems package."""
import contextlib
import functools
import logging
import os
import tempfile
from pathlib import Path

import joblib

log = logging.getLogger(__name__)

# [AGENT EDIT START | agent: claude | user: svd | reason: expose a directly-settable override so downstream packages (e.g. nems_db) can point caching at a shared location without needing an env var set before nems is imported | date: 2026-07-16]
# Highest-priority override for get_joblib_memory()'s cache location. Leave as
# None to fall back to NEMS_CACHE_DIR / the package defaults. Downstream code
# can set this directly, e.g.:
#     import nems.tools.utils as nems_utils
#     nems_utils.cache_path = '/auto/data/tmp/tstim'
# Checked fresh on every get_joblib_memory() call, so it takes effect for any
# subsequent cached call even if set after nems has already been imported.
cache_path = None
# [AGENT EDIT END]


# [AGENT EDIT START | agent: claude | user: wingertj | reason: joblib cache dirs were being created at the ambient umask (022 by default), so whichever user populated a cache first owned it 0755 and locked every other user out - observed as PermissionError creating .../gammatone/c_chunked_gtgram on batch 365 fits. The shared cache is meant to be multi-user; this applies the codebase's existing os.umask(0) + mode=0o777 convention (cf. nems_lbhb/baphy_io.py, nems/tools/recording.py) to every joblib dir-creating path instead of relying on an unrestored umask(0) leaking in from an unrelated earlier call in the same process | date: 2026-08-19]
@contextlib.contextmanager
def _shared_cache_umask():
    """Temporarily clear the umask so joblib cache dirs are group-writable.

    joblib creates its cache directories with `os.makedirs(d)` / `mkdir()`,
    whose 0o777 default mode is masked by the process umask. Under the usual
    022 default that yields 0755 dirs owned by whoever ran first, which blocks
    every other user from writing into a cache that is meant to be shared.

    Unlike the `os.umask(0)` calls elsewhere in the codebase, this restores the
    previous umask on exit, so it cannot leak into unrelated writes later in
    the same process.

    Note: `os.umask` is process-global and not thread-safe -- files created by
    other threads during this (short) window will also be created 0o777.

    """
    old_umask = os.umask(0)
    try:
        yield
    finally:
        os.umask(old_umask)
# [AGENT EDIT END]


def get_joblib_memory():
    """Get a joblib.Memory cache for on-disk memoization.

    Cache location is chosen in order of preference:
    1. `nems.tools.utils.cache_path`, if set (see module docstring/comment).
    2. `NEMS_CACHE_DIR` environment variable, if set.
    3. `~/.cache/nems`.
    4. The system temp directory (`nems-cache` subdirectory).

    Note: candidates are built as `pathlib.Path` objects, not `str`. Passing a
    `str` to `joblib.Memory(location)` makes joblib append an extra `joblib`
    subdirectory (`Memory.__init__`: `if isinstance(location, str): location
    = os.path.join(location, 'joblib')`); passing a `Path` skips that, so a
    cached function's files land directly at
    `<cache_dir>/<module>/<qualname>/`, e.g.
    `/auto/data/tmp/tstim/nems_lbhb/analysis/dstrf/load_dstrf_subspace/` --
    no `joblib/` in the path. Don't "fix" this by passing strings instead;
    it's deliberate. (A stale `.../joblib/nems_lbhb/runclass/c_gtgram/` tree
    exists on disk from before the 2026-07-16 migration, when
    `nems_lbhb.runclass` built its own `joblib.Memory(<str path>)` directly --
    that's dead, unrelated to this function, and safe to delete.)

    If none of these directories are writable, caching is disabled (calls to
    `@memory.cache`-decorated functions run normally, without memoization).

    Re-evaluated on every call (rather than cached in a module-level
    singleton) so that setting `cache_path` at runtime takes effect on the
    next call, regardless of when it's set relative to import order.

    Returns
    -------
    joblib.Memory

    """
    candidates = []

    if cache_path is not None:
        candidates.append(Path(cache_path).expanduser())
    else:
        env_cache = os.environ.get('NEMS_CACHE_DIR')
        if env_cache:
            candidates.append(Path(env_cache).expanduser())

    candidates.extend([
        Path.home() / '.cache' / 'nems',
        Path(tempfile.gettempdir()) / 'nems-cache',
    ])

    for cache_dir in candidates:
        try:
            # [AGENT EDIT START | agent: claude | user: wingertj | reason: create the base cache dir 0o777 so a second user can populate a cache a first user created | date: 2026-08-19]
            with _shared_cache_umask():
                cache_dir.mkdir(parents=True, exist_ok=True, mode=0o777)
                return joblib.Memory(cache_dir, verbose=False)
            # [AGENT EDIT END]
        except OSError:
            log.warning("Unable to use cache directory %s", cache_dir)

    log.warning("No writable cache directory found; disabling joblib cache.")
    return joblib.Memory(location=None, verbose=False)
# [AGENT EDIT END]


# [AGENT EDIT START | agent: claude | user: svd | reason: decorator-factory form of get_joblib_memory, so callers can write @joblib_memory(...) directly on the function to cache instead of manually wrapping calls | date: 2026-07-16]
def joblib_memory(location=None):
    """Decorator factory: memoize a function's results to disk via joblib.

    Parameters
    ----------
    location : str or Path; optional.
        Fixed cache directory, resolved once at decoration time -- equivalent
        to `joblib.Memory(location).cache`. Use this when the cache location
        is a known constant (e.g. a project-specific shared directory).
        If omitted, the cache directory is instead re-resolved via
        `get_joblib_memory()` on *every call* to the decorated function, so a
        later change to `nems.tools.utils.cache_path` (or `NEMS_CACHE_DIR`)
        takes effect on the next call, regardless of when it's set relative
        to import order. Use this for library-level functions that should
        respect the shared, overridable default.

    Examples
    --------
    Fixed, project-specific cache location:
    >>> @joblib_memory('/auto/data/tmp/mouse_io')
    ... def my_cached_fn(x):
    ...     ...

    Shared, runtime-overridable default:
    >>> @joblib_memory()
    ... def my_cached_fn(x):
    ...     ...

    """
    # [AGENT EDIT START | agent: claude | user: wingertj | reason: the umask has to span .cache(func) and the call itself, not just get_joblib_memory() - joblib creates the per-function dir chain in store_cached_func_code (at .cache() time) and the per-hash result dir at call time, and it was the former that raised PermissionError on batch 365 | date: 2026-08-19]
    if location is not None:
        with _shared_cache_umask():
            fixed_memory = joblib.Memory(Path(location).expanduser(), verbose=False)

        def fixed_decorator(func):
            # Wraps only the decoration, so this still returns joblib's
            # MemorizedFunc rather than a plain function -- callers keep
            # `.clear()` / `.call_and_shelve()` / `.check_call_in_cache()`.
            # That is enough to fix sharing: the dir chain that blocks other
            # users is created here, in store_cached_func_code. Per-hash result
            # dirs created later at call time may still be 0755, but those only
            # ever need to be *read* by another user, which 0755 allows.
            with _shared_cache_umask():
                return fixed_memory.cache(func)
        return fixed_decorator

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with _shared_cache_umask():
                return get_joblib_memory().cache(func)(*args, **kwargs)
        return wrapper
    return decorator
    # [AGENT EDIT END]
# [AGENT EDIT END]