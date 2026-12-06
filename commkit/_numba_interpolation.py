"""Numba windowed-sinc interpolation (private).

The CPU kernels of :mod:`commkit._interpolation`, imported on first use
through its ``_numba()``, and the inline helper
:func:`interp` that the Gardner loop (``timing/_numba_loops.py``) calls with
its own half-width.  Numba caches a kernel against its own source file
only: after editing :func:`interp`, clear the ``__pycache__`` of
``commkit/timing`` too.

Taps and sums are float64 scalars; samples outside ``0 .. N - 1`` count as
zero.  The window's cosine advances by a rotation per tap, so an instant
costs one sine and one sine-cosine pair besides the multiply-adds, and the
kernels compute the taps of an instant once for every row that shares it.
"""

import numba
import numpy as np

# 4-term Blackman-Harris window w(u) = a0 - a1 cos φ + a2 cos 2φ - a3 cos 3φ,
# φ = π(u / half + 1) for a tap at distance u from the instant.  The CUDA
# kernel (_cuda/src/interpolate.cu) repeats the coefficients.
_A0, _A1, _A2, _A3 = 0.35875, 0.48829, 0.14128, 0.01168


# Instants per prange task of the CPU kernels: amortizes the tap scratch.
_TASK = 256
_inline = numba.njit(inline="always", nogil=True)


@_inline
def _locate(n, p, half):
    """``(i, mu, kind)`` of the position ``p`` in a record of ``n`` samples.

    ``kind`` 0: every tap outside the record (the value is 0); 1: ``p`` is
    the sample ``i``; 2: taps around ``i`` with the fraction ``mu`` in
    ``(0, 1)``.
    """
    i = int(np.floor(p))
    if i < -half or i >= n + half - 1:
        return 0, 0.0, 0
    mu = p - i
    if mu >= 1.0:
        i += 1
        mu = 0.0
    if mu == 0.0:
        return i, 0.0, 1 if 0 <= i < n else 0
    return i, mu, 2


@_inline
def _first_tap(mu, half):
    """``(s, sign, cw, sw, cd, sd)``: the state of the tap recursion at
    ``t = 1 - half``, advanced per tap by :func:`_tap` and a rotation."""
    # sin(π(t - μ)) = -(-1)^t sin(πμ), and sin(πμ) on the nearer side of 1
    s = np.sin(np.pi * min(mu, 1.0 - mu))
    # window phase φ_t = π((t - μ) / half + 1), advanced by π / half per tap
    phi = np.pi * ((1.0 - half - mu) / half + 1.0)
    sign = 1.0 if (half - 1) % 2 == 0 else -1.0  # (-1)^t at t = 1 - half
    return s, sign, np.cos(phi), np.sin(phi), np.cos(np.pi / half), np.sin(np.pi / half)


@_inline
def _tap(t, mu, s, sign, cw):
    """The tap at distance ``t - mu`` from the instant (window cosine ``cw``)."""
    window = (
        (_A0 - _A2) - (_A1 - 3.0 * _A3) * cw + cw * cw * (2.0 * _A2 - 4.0 * _A3 * cw)
    )
    return -sign * s / (np.pi * (t - mu)) * window


@_inline
def interp(x, c, p, half):
    """Row ``c`` of ``x`` at the position ``p`` (float64): ``(re, im)``.

    Taps in registers, for a caller that interpolates one row per instant
    (the Gardner detector).
    """
    n = x.shape[1]
    i, mu, kind = _locate(n, p, half)
    if kind == 0:
        return 0.0, 0.0
    if kind == 1:
        return float(x[c, i].real), float(x[c, i].imag)
    s, sign, cw, sw, cd, sd = _first_tap(mu, half)
    first = i - half + 1
    inside = first >= 0 and first <= n - 2 * half
    re = 0.0
    im = 0.0
    for t in range(1 - half, half + 1):
        h = _tap(t, mu, s, sign, cw)
        k = i + t
        if inside or 0 <= k < n:
            v = x[c, k]
            re += h * v.real
            im += h * v.imag
        sign = -sign
        cw, sw = cw * cd - sw * sd, sw * cd + cw * sd
    return re, im


@_inline
def _rows_at(x, c0, c1, p, half, h, out_re, out_im, m, write_imag):
    """Rows ``c0 .. c1 - 1`` of ``x`` at the position ``p`` into column ``m``.

    For several rows the taps are computed once into the scratch ``h``
    (``2 · half``) and shared, the sums clipped to the record.
    """
    if c1 - c0 == 1:  # one row: taps in registers are faster
        re, im = interp(x, c0, p, half)
        out_re[c0, m] = re
        if write_imag:
            out_im[c0, m] = im
        return
    n = x.shape[1]
    i, mu, kind = _locate(n, p, half)
    if kind != 2:
        for c in range(c0, c1):
            v = x[c, i] if kind == 1 else x[c, 0] * 0
            out_re[c, m] = v.real
            if write_imag:
                out_im[c, m] = v.imag
        return
    s, sign, cw, sw, cd, sd = _first_tap(mu, half)
    for j in range(2 * half):
        h[j] = _tap(j + 1 - half, mu, s, sign, cw)
        sign = -sign
        cw, sw = cw * cd - sw * sd, sw * cd + cw * sd
    first = i - half + 1
    lo = max(0, -first)
    hi = min(2 * half, n - first)
    for c in range(c0, c1):
        re = 0.0
        im = 0.0
        for j in range(lo, hi):
            v = x[c, first + j]
            re += h[j] * v.real
            im += h[j] * v.imag
        out_re[c, m] = re
        if write_imag:
            out_im[c, m] = im


@numba.njit(cache=True, fastmath=True, nogil=True, parallel=True)
def interp_at(x, base, frac, half, out_re, out_im, write_imag):
    """Every row of ``x`` at ``base[m] + frac[m]``, into ``out_re`` (and
    ``out_im`` when ``write_imag``), ``(C, M)``."""
    C = x.shape[0]
    M = base.shape[0]
    for task in numba.prange((M + _TASK - 1) // _TASK):
        h = np.empty(2 * half)
        for m in range(task * _TASK, min(M, (task + 1) * _TASK)):
            p = float(base[m]) + float(frac[m])
            _rows_at(x, 0, C, p, half, h, out_re, out_im, m, write_imag)


@numba.njit(cache=True, fastmath=True, nogil=True, parallel=True)
def interp_piecewise(x, knots, sub, half, out_re, out_im, write_imag):
    """Row ``c`` of ``x`` at ``knots[r, k] + j · (knots[r, k+1] - knots[r, k]) / sub``
    for output ``m = k · sub + j``, with ``r = c`` (or 0 for one knot row,
    whose taps the rows share)."""
    C = x.shape[0]
    M = out_re.shape[1]
    rows = knots.shape[0]
    for task in numba.prange((M + _TASK - 1) // _TASK):
        h = np.empty(2 * half)
        for m in range(task * _TASK, min(M, (task + 1) * _TASK)):
            k = m // sub
            j = m - k * sub
            for r in range(rows):
                a = knots[r, k]
                p = a + j * ((knots[r, k + 1] - a) / sub)
                c1 = C if rows == 1 else r + 1
                _rows_at(x, r, c1, p, half, h, out_re, out_im, m, write_imag)
