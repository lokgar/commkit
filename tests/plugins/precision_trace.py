"""pytest plugin: find 64-bit sample-rate work inside commkit (audit tool).

    uv run pytest --device=cpu -p tests.plugins.precision_trace \
        --ignore=tests/test_examples.py

Two kinds of site are reported in the terminal summary, with their commkit
source line:

- ``PROMOTE``: an operation (a ufunc or ``astype``) on single-precision,
  integer or bool data that came through ``dispatch`` (or, in
  ``commkit.coding``, through ``validate_array``; and through any
  ``commkit._fft`` transform after it) produced a float64/complex128 array
  of at least 512 elements (the NEP 50 trap, a float64 operand, a double
  reference, bits or hard decisions turned into double LLRs);
- ``FRESH``: a NumPy function (exp, cos, sin, sqrt, log, cumsum, angle,
  unwrap, ..., and the constructors zeros, ones, arange, linspace, fftfreq)
  or a SciPy filter or spectrum called directly by commkit returned such an
  array (a double phasor, grid or response built and cast afterwards).

The tag survives NumPy's array functions (``concatenate``, ``pad``,
``where``, ``clip``, ``reshape``, ``roll``, ``fftshift``, ...) as well as
ufuncs, so a promotion after any of them is still seen.

Every site is either a bug or one of the deliberate float64 uses listed in
AGENTS.md (phases before unwrap, phase walks, recursion state, IIR sections,
small host arrays, and complex128 input passed on purpose).  The test suite
passes under the plugin.  The report never fails a run: read it after a
numeric change.  NumPy only; CuPy and the compiled kernels are not traced.
"""

import collections
import functools
import importlib
import importlib.util
import os
import pkgutil
import sys
import traceback
from typing import Any

import numpy as np

_MIN = 512
_DOUBLE = (np.dtype(np.float64), np.dtype(np.complex128))
_SINGLE = (np.dtype(np.float32), np.dtype(np.complex64))


def _traced(dtype: np.dtype) -> bool:
    """Single-precision data, and the integer or bool data (bits, hard
    decisions, indices) that becomes floating point inside commkit."""
    return dtype in _SINGLE or dtype.kind in "biu"


def _package_dir() -> str:
    """The directory of the commkit package, found without importing it.

    Sites are matched against it, not against a ``commkit/commkit/`` path
    fragment, so the audit works in a checkout of any name (a worktree).
    """
    spec = importlib.util.find_spec("commkit")
    assert spec is not None and spec.origin is not None, "commkit is not importable"
    return os.path.dirname(os.path.realpath(spec.origin)).replace("\\", "/") + "/"


_PKG = _package_dir()


def _relative(path: str) -> str | None:
    """``path`` relative to the commkit package, or None outside it."""
    path = path.replace("\\", "/")
    return path[len(_PKG) :] if path.startswith(_PKG) else None


_HITS: collections.Counter[str] = collections.Counter()


def _site(depth: int = 3) -> str | None:
    """The innermost commkit line, ``depth`` frames above this call."""
    for f in reversed(traceback.extract_stack()[:-depth]):
        rel = _relative(f.filename)
        if rel is not None and not rel.startswith("plotting/"):
            line = (f.line or "").strip()[:90]
            return f"{rel}:{f.lineno}: {line}"
    return None


def _untag(a: Any) -> Any:
    """``a`` with every ``_Tagged`` array (also in lists, tuples and dicts)
    viewed as a plain array."""
    if isinstance(a, _Tagged):
        return a.view(np.ndarray)
    if isinstance(a, list | tuple):
        return type(a)(_untag(v) for v in a)
    if isinstance(a, dict):
        return {k: _untag(v) for k, v in a.items()}
    return a


def _tag(out: Any, name: str) -> Any:
    """Record a large 64-bit result made from tagged data; keep tagging
    single-precision and integer results."""
    if isinstance(out, tuple):
        return tuple(_tag(o, name) for o in out)
    if not isinstance(out, np.ndarray) or type(out) not in (np.ndarray, _Tagged):
        return out
    if out.dtype in _DOUBLE and out.size >= _MIN:
        # Past _site, _tag and __array_ufunc__ / __array_function__; the extra
        # _tag frame of a tuple result is the plugin's, which _site skips.
        site = _site(3)
        if site:
            _HITS[f"PROMOTE {site} [{name} -> {out.dtype}]"] += 1
        return out.view(np.ndarray)
    return out.view(_Tagged) if _traced(out.dtype) else out.view(np.ndarray)


class _Tagged(np.ndarray):
    """Single-precision data seen by commkit; reports as a NumPy array."""

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kw: Any) -> Any:
        out = getattr(ufunc, method)(*_untag(inputs), **_untag(kw))
        return _tag(out, ufunc.__name__)

    def __array_function__(
        self, func: Any, types: Any, args: Any, kwargs: dict[str, Any]
    ) -> Any:
        return _tag(func(*_untag(args), **_untag(kwargs)), func.__name__)

    def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> Any:
        out = np.asarray(self).astype(dtype, *args, **kwargs)
        if out.dtype in _DOUBLE and out.size >= _MIN:
            site = _site(2)
            if site:
                _HITS[f"PROMOTE {site} [astype {self.dtype} -> {out.dtype}]"] += 1
            return out
        return out.view(_Tagged) if _traced(out.dtype) else out


_Tagged.__module__ = "numpy"  # callers (and the contract tests) see NumPy


class _Watched:
    """A NumPy/SciPy function that records large 64-bit results returned to
    commkit; every other attribute (``nin``, ``reduce``, ...) is the
    function's own."""

    def __init__(self, f: Any, name: str) -> None:
        self._f, self._name = f, name
        functools.update_wrapper(self, f)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        r = self._f(*args, **kwargs)
        # Only calls made by commkit itself: NumPy and SciPy call these too,
        # and walking the stack on each of those calls would be slow and
        # blame commkit for the library's internals.
        caller = sys._getframe(1)
        rel = _relative(caller.f_code.co_filename)
        if rel is None or rel.startswith("plotting/"):
            return r
        for a in r if isinstance(r, tuple) else (r,):
            if isinstance(a, np.ndarray) and a.dtype in _DOUBLE and a.size >= _MIN:
                site = f"{rel}:{caller.f_lineno}"
                _HITS[f"FRESH {site} [{self._name} -> {a.dtype}]"] += 1
        return r

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._f, attr)


def _install() -> None:
    import scipy.signal

    import commkit
    import commkit.backend as backend

    for info in pkgutil.walk_packages(commkit.__path__, "commkit."):
        if "plotting" not in info.name:
            importlib.import_module(info.name)
    original = backend.dispatch

    @functools.wraps(original)
    def dispatch(data: Any, *args: Any, **kwargs: Any) -> Any:
        x, xp, sp = original(data, *args, **kwargs)
        if xp is np and type(x) is np.ndarray and _traced(x.dtype):
            x = x.view(_Tagged)
        return x, xp, sp

    for name, module in list(sys.modules.items()):
        if name.startswith("commkit") and getattr(module, "dispatch", None) is original:
            module.dispatch = dispatch  # type: ignore[attr-defined]

    # The coding verbs validate their input instead of dispatching it (and
    # store nothing of it, so the tag does not leak into results).
    import commkit._array as array_module

    validate = array_module.validate_array

    @functools.wraps(validate)
    def validate_array(*args: Any, **kwargs: Any) -> Any:
        x = validate(*args, **kwargs)
        if type(x) is np.ndarray and _traced(x.dtype):
            x = x.view(_Tagged)
        return x

    for name, module in list(sys.modules.items()):
        if (
            name.startswith("commkit.coding")
            and getattr(module, "validate_array", None) is validate
        ):
            module.validate_array = validate_array  # type: ignore[attr-defined]

    # Results leave as plain NumPy arrays (callers check the exact type).
    from commkit.core._signal_input import SignalInput

    wrap = SignalInput.wrap

    @functools.wraps(wrap)
    def wrap_untagged(self: Any, arr: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(arr, _Tagged):
            arr = arr.view(np.ndarray)
        return wrap(self, arr, *args, **kwargs)

    SignalInput.wrap = wrap_untagged  # type: ignore[method-assign]

    # SciPy's FFTs return plain arrays: keep single-precision data tagged
    # through commkit._fft, so the work after a transform is traced too.
    import commkit._fft as fft_module

    call = fft_module._call

    @functools.wraps(call)
    def fft_call(name: str, x: Any, *args: Any, **kwargs: Any) -> Any:
        tagged = isinstance(x, _Tagged)
        r = call(name, x.view(np.ndarray) if tagged else x, *args, **kwargs)
        if tagged and isinstance(r, np.ndarray):
            if r.dtype in _SINGLE:
                return r.view(_Tagged)
            if r.dtype in _DOUBLE and r.size >= _MIN:
                site = _site()
                if site:
                    _HITS[f"PROMOTE {site} [{name} -> {r.dtype}]"] += 1
        return r

    fft_module._call = fft_call

    # Numba builds its ufunc table from the numpy module on first use and
    # types np.<name> at compile time: build the table first, and give it the
    # real functions back while it compiles.
    import numba.core.dispatcher
    from numba.np import npyimpl, ufunc_db  # noqa: F401  (builds the table)

    ufunc_db.get_ufuncs()
    originals: dict[tuple[Any, str], Any] = {}

    def watch(owner: Any, name: str) -> None:
        f = getattr(owner, name)
        originals[(owner, name)] = f
        setattr(owner, name, _Watched(f, name))

    for name in ("exp", "cos", "sin", "sqrt", "log", "log1p", "cumsum", "angle",
                 "unwrap", "arctan2", "convolve", "correlate", "interp", "einsum",
                 "zeros", "ones", "full", "empty", "arange", "linspace"):  # fmt: skip
        watch(np, name)
    for name in ("fftfreq", "rfftfreq"):
        watch(np.fft, name)
    for name in ("sosfilt", "sosfiltfilt", "fftconvolve", "upfirdn",
                 "resample_poly", "lfilter", "filtfilt", "welch", "spectrogram",
                 "hilbert"):  # fmt: skip
        watch(scipy.signal, name)

    compile_ = numba.core.dispatcher.Dispatcher._compile_for_args

    def compile_with_originals(self: Any, *args: Any, **kwargs: Any) -> Any:
        patched = {key: getattr(*key) for key in originals}
        for (owner, name), f in originals.items():
            setattr(owner, name, f)
        try:
            return compile_(self, *args, **kwargs)
        finally:
            for (owner, name), w in patched.items():
                setattr(owner, name, w)

    numba.core.dispatcher.Dispatcher._compile_for_args = compile_with_originals


def pytest_configure(config: Any) -> None:
    _install()


def pytest_terminal_summary(terminalreporter: Any) -> None:
    terminalreporter.section("64-bit sample-rate work in commkit")
    if not _HITS:
        terminalreporter.write_line("none")
    for key, count in sorted(_HITS.items()):
        terminalreporter.write_line(f"{count:6d}  {key}")
