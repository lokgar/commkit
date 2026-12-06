"""Numba loop of the second-order-section filter (private).

The CPU kernel of :func:`commkit.filtering.iir_filter`, also run by
``filtering.linear._iir_transitions`` to build the state transitions of the
GPU ``iir`` kernel.  Imported on first use through ``filtering.linear._numba()``,
so ``import commkit`` does not load Numba.
"""

import numba


# No fastmath: without reassociation, double-precision input gives SciPy's
# sosfilt result bit for bit.
@numba.njit(cache=True, nogil=True, parallel=True)
def sos_loop(sos, x, zi, y):
    """Filter each row of ``x`` through the sections ``sos``.

    ``x`` is ``(C, N)``, ``sos`` ``(S, 6)`` float64, in transposed direct
    form II (the form of ``scipy.signal.sosfilt``).  The state ``zi``
    (``(C, S, 2)``, float64 or complex128) is updated in place and sets the
    working precision; ``y`` takes the output in the dtype of ``x``.
    """
    C, N = x.shape
    S = sos.shape[0]
    for c in numba.prange(C):
        for n in range(N):
            # Promote the sample to the state's precision (float64 or
            # complex128): adding the zero of a state element.
            v = zi[c, 0, 0] * 0.0 + x[c, n]
            for k in range(S):
                out = sos[k, 0] * v + zi[c, k, 0]
                zi[c, k, 0] = sos[k, 1] * v - sos[k, 4] * out + zi[c, k, 1]
                zi[c, k, 1] = sos[k, 2] * v - sos[k, 5] * out
                v = out
            y[c, n] = v
