"""Self-test kernel of the CUDA infrastructure (private).

``selftest_scale`` exercises compiling, specializing and launching; no DSP
code uses it.
"""

from collections.abc import Callable
from typing import Any

lazy import cupy as cp

lazy from . import compiler


def _selftest_scale_factory(dtype: str = "float32") -> Callable[..., Any]:
    """Wrapper factory for the infrastructure self-test kernel.

    Exercises the whole path of compiling, specializing and launching; no
    DSP code uses it.
    """
    ctypes = {"float32": "float", "float64": "double"}
    if dtype not in ctypes:
        raise ValueError(
            f"selftest_scale: dtype must be 'float32' or 'float64', got {dtype!r}."
        )
    ctype = ctypes[dtype]
    kern = compiler.get_raw_kernel("selftest", f"selftest_scale<{ctype}>")
    np_dtype = cp.dtype(dtype)
    block = 256

    def launch(x: Any, alpha: float) -> Any:
        """``alpha * x`` elementwise, in the factory's dtype."""
        x = cp.ascontiguousarray(x)
        compiler.check_arrays(("x", x, np_dtype, (None,) * x.ndim))
        y = cp.empty_like(x)
        n = x.size
        if n == 0:
            return y
        grid = (n + block - 1) // block
        kern((grid,), (block,), (x, y, np_dtype.type(alpha), cp.int64(n)))
        return y

    return launch
