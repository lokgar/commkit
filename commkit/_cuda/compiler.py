"""Lazy CUDA kernel compilation with in-process caching (private).

Also :func:`check_arrays`, the argument check of the launch wrappers, and
:func:`null`, their placeholder for unused pointer arguments.

Kernel sources are ``.cu`` files under ``commkit/_cuda/src/`` (shipped as
package data), compiled through :class:`cupy.RawModule` with C++17 and
templates for mode and dtype specialization; ``name_expressions`` resolves
the mangled names of the template instantiations.

Nothing here imports CuPy or touches NVRTC until :func:`get_raw_kernel` is
called.  Compiled kernels are cached per ``(source_name, options,
name_expression)`` for the life of the process; cross-process reuse comes
from CuPy's on-disk NVRTC cache.
"""

from importlib import resources
from typing import Any

import numpy as np

# No --use_fast_math by default: it changed neither the output nor the speed
# of bps_min_d2 or cs_block (measured), and a kernel that gains from it
# opts in through ``options`` after an accuracy check.
DEFAULT_OPTIONS: tuple[str, ...] = ("-std=c++17",)

_SOURCE_CACHE: dict[str, str] = {}
# (source_name, options, name_expression) -> (RawModule, RawKernel).
# The module is cached alongside the kernel to keep the loaded CUmodule
# alive for the process lifetime.
_KERNEL_CACHE: dict[tuple[str, tuple[str, ...], str], tuple[Any, Any]] = {}


def read_source(source_name: str) -> str:
    """Load a CUDA C++ source file from the package's ``src/`` directory.

    Parameters
    ----------
    source_name : str
        Base name of the source file, without the ``.cu`` extension
        (e.g. ``"bps_min_d2"``).

    Returns
    -------
    str
        The file contents.
    """
    src = _SOURCE_CACHE.get(source_name)
    if src is None:
        src = (
            resources.files("commkit._cuda")
            .joinpath(f"src/{source_name}.cu")
            .read_text(encoding="utf-8")
        )
        _SOURCE_CACHE[source_name] = src
    return src


def get_raw_kernel(
    source_name: str,
    name_expression: str,
    options: tuple[str, ...] = DEFAULT_OPTIONS,
) -> Any:
    """Compile (or retrieves from cache) one kernel specialization.

    Parameters
    ----------
    source_name : str
        Base name of the ``.cu`` file under ``src/``.
    name_expression : str
        C++ name expression for the kernel instantiation,
        e.g. ``"bps_min_d2<TABLE>"``.
    options : tuple of str, default ``DEFAULT_OPTIONS``
        NVRTC compile options.

    Returns
    -------
    cupy.RawKernel
        The launchable kernel for `name_expression`.
    """
    key = (source_name, options, name_expression)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import cupy as cp

    module = cp.RawModule(
        code=read_source(source_name),
        options=options,
        name_expressions=[name_expression],
    )
    kernel = module.get_function(name_expression)
    _KERNEL_CACHE[key] = (module, kernel)
    return kernel


# (device id, dtype) -> zero-size array.
_NULLS: dict[tuple[int, str], Any] = {}


def null(dtype: Any) -> Any:
    """A zero-size CuPy array of ``dtype`` on the current device.

    The argument of a kernel pointer that a specialization never
    dereferences, allocated once per device instead of on every launch.
    """
    import cupy as cp

    key = (int(cp.cuda.Device().id), np.dtype(dtype).str)
    arr = _NULLS.get(key)
    if arr is None:
        arr = _NULLS.setdefault(key, cp.empty(0, dtype=dtype))
    return arr


def check_arrays(*arrays: tuple[str, Any, Any, tuple[int | None, ...]]) -> None:
    """Check kernel arguments given as ``(label, array, dtype, shape)``.

    A wrong dtype raises ``TypeError``; a wrong shape (``None`` matches any
    size along its axis) or a non-C-contiguous array raises ``ValueError``.
    Wrappers check rather than copy, as kernels write into some arguments.
    """
    for label, arr, dtype, shape in arrays:
        if arr.dtype != dtype:
            raise TypeError(f"{label} must be {np.dtype(dtype)}, got {arr.dtype}")
        # The tuple compare settles exact shapes; the per-axis walk, several
        # times slower and run on every launch, only shapes with ``None``.
        if arr.shape != shape and (
            arr.ndim != len(shape)
            or any(
                want is not None and want != got
                for want, got in zip(shape, arr.shape, strict=False)
            )
        ):
            dims = ", ".join("n" if s is None else str(s) for s in shape)
            dims += "," if len(shape) == 1 else ""
            raise ValueError(f"{label} must have shape ({dims}), got {arr.shape}")
        if not arr.flags.c_contiguous:
            raise ValueError(f"{label} must be C-contiguous")
