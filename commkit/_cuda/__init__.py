"""Hand-written CUDA kernels for CuPy input (private).

Raw CUDA C++ kernels (under ``src/``) and their lazy compilation through
:class:`cupy.RawModule`.  :func:`get_kernel` is the one entry point: it
returns a launchable wrapper for a kernel, and callers use it only on CuPy
input, so CuPy already works.  A kernel that fails to compile or load
raises: there is no slower path to fall back to, since the kernels are
tested on a GPU before every release.

The launch wrappers live by family in :mod:`.bps`, :mod:`.llr`,
:mod:`.coding`, :mod:`.filters` and :mod:`.selftest` and check their
arguments with :func:`.compiler.check_arrays`; this module holds the
registry.

Importing this package (or ``commkit``) never touches NVRTC: kernel sources
are read and compiled on the first ``get_kernel()`` call for a given
specialization and cached in-process afterwards, and each wrapper is built
once per specialization.  Cross-process reuse comes
from CuPy's on-disk kernel cache (``~/.cupy/kernel_cache``).
"""

import functools
from collections.abc import Callable
from typing import Any

lazy from .bps import _bps_anchor_factory, _bps_min_d2_factory, _cs_block_factory
lazy from .coding import _algebraic_correct_factory, _ldpc_layered_factory
lazy from .filters import _iir_factory, _interpolate_factory
lazy from .llr import (
    _llr_factory,
    _llr_separable_factory,
    _llr_separable_maxlog_factory,
)
lazy from .selftest import _selftest_scale_factory

#: Registered kernel names.
_KNOWN_KERNELS = frozenset(
    {
        "selftest_scale",
        "bps_min_d2",
        "cs_block",
        "bps_anchor",
        "llr",
        "llr_separable",
        "llr_separable_maxlog",
        "iir",
        "ldpc_layered",
        "algebraic_correct",
        "interpolate",
    }
)


def get_kernel(name: str, **spec: Any) -> Callable[..., Any]:
    """Return a launchable kernel wrapper.

    Parameters
    ----------
    name : str
        Registered kernel name (see ``_KNOWN_KERNELS``).
    **spec
        Kernel-specific specialization options (e.g. mode or dtype),
        forwarded to the kernel's wrapper factory.

    Returns
    -------
    callable
        A wrapper that handles grid/block computation and input
        validation. Call sites pass CuPy arrays and plain Python scalars
        only.

    Raises
    ------
    KeyError
        If `name` is not a registered kernel.
    ValueError
        If ``spec`` is not a valid specialization of the kernel.
    """
    if name not in _KNOWN_KERNELS:
        raise KeyError(
            f"Unknown CUDA kernel {name!r}; registered: {sorted(_KNOWN_KERNELS)}"
        )
    return _wrapper(name, tuple(sorted(spec.items())))


@functools.cache
def _wrapper(name: str, spec: tuple[tuple[str, Any], ...]) -> Callable[..., Any]:
    """The wrapper of ``get_kernel(name, **dict(spec))``, built once.

    Wrappers hold no device state of their own (CuPy loads a compiled kernel
    on each device it runs on, and placeholders come from
    :func:`.compiler.null` per device), so one serves every device.
    """
    factory: Callable[..., Callable[..., Any]]
    match name:
        case "selftest_scale":
            factory = _selftest_scale_factory
        case "bps_min_d2":
            factory = _bps_min_d2_factory
        case "cs_block":
            factory = _cs_block_factory
        case "bps_anchor":
            factory = _bps_anchor_factory
        case "llr":
            factory = _llr_factory
        case "llr_separable":
            factory = _llr_separable_factory
        case "llr_separable_maxlog":
            factory = _llr_separable_maxlog_factory
        case "iir":
            factory = _iir_factory
        case "ldpc_layered":
            factory = _ldpc_layered_factory
        case "algebraic_correct":
            factory = _algebraic_correct_factory
        case "interpolate":
            factory = _interpolate_factory
        case _:  # pragma: no cover - guarded by get_kernel
            raise KeyError(name)
    return factory(**dict(spec))
