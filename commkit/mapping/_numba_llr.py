"""Numba kernels of :func:`commkit.mapping.compute_llr` (private).

The CPU LLR kernels, parallel over blocks of symbols, in float32 as the GPU
paths: :func:`llr_kernel` computes per symbol the M metrics
``m = -|x - s|^2 / sigma^2 + log P(s)``, :func:`llr_separable_kernel` the
sqrt(M) metrics of each axis of a separable constellation, and
:func:`llr_separable_maxlog_kernel` the closed-form max-log LLRs of a
uniform separable constellation (see ``commkit.mapping._demap``), 2k
metrics per axis.

Every metric is taken relative to the point ``r`` nearest to ``x`` (a
constant that cancels from each LLR), factored so that no square of the
distance is formed::

    -(|x - s|^2 - |x - r|^2) = Re[D * conj(2 (x - r) - D)],  D = s - r

The metric of ``r`` is exactly 0, so every LLR has a finite half and is
never ``-inf - (-inf)``, and the metrics grow as ``|x|`` instead of
``|x|^2``: a symbol far outside the constellation (a clipped burst, a
tiny ``noise_var``) neither overflows float32 nor rounds its LLRs away,
and near a decision boundary the factors are as accurate as the squares.

The first two kernels take each bit's LLR from the metrics of the points
whose bit is 0 and of those whose bit is 1:

- max-log: the max over the first minus the max over the second;
- exact: sums of ``e = exp(m - peak)``, computed once per point with the
  symbol's peak metric (which cancels in the difference), so one
  exponential per point instead of one per point and bit.

Imported on first use through the ``_numba()`` of ``commkit.mapping._demap``,
so ``import commkit`` does not load Numba; at module level, so Numba's disk
cache holds the kernels, which call each other's helpers.
"""

import numba
import numpy as np

# Exact LLRs sum exp(m - P) with one peak P per symbol; a half-sum below this
# (its largest term under about e^-60 relative to P) is redone relative to its
# own max, so float32 underflow never costs more than ~1e-9 relative error.
_EXACT_FLOOR = np.float32(1e-26)
# Symbols per prange task: amortizes the scratch buffers of the CPU kernels.
_LLR_TASK = 256
# A step shared by the kernels, inlined into each before it is compiled.
# Selective fastmath keeps signed zeros/FMA/reciprocals without ninf/nnan so
# -inf log priors for excluded points stay well-defined.
_FASTMATH = {"nsz", "arcp", "contract", "afn"}
_NEG_INF = np.float32(-np.inf)
_inline = numba.njit(cache=True, fastmath=_FASTMATH, nogil=True, inline="always")


@_inline
def prepare_exp(metric, e):
    """``e = exp(metric - peak)`` with the largest metric ``peak``."""
    peak = metric[0]
    for m in range(1, metric.shape[0]):
        if metric[m] > peak:
            peak = metric[m]
    for m in range(metric.shape[0]):
        e[m] = np.exp(metric[m] - peak) if metric[m] > _NEG_INF else np.float32(0.0)
    return peak


@_inline
def log_half_sum(metric, e, idx, v, b, peak):
    """``log sum_j exp(metric[idx[v, b, j]] - peak)`` of one half.

    Summed from ``e``, or relative to the half's own maximum where
    it underflows in ``e``.
    """
    half = idx.shape[2]
    s = np.float32(0.0)
    for j in range(half):
        s += e[idx[v, b, j]]
    if s >= _EXACT_FLOOR:
        return np.log(s)
    p = metric[idx[v, b, 0]]
    for j in range(1, half):
        p = max(p, metric[idx[v, b, j]])
    if np.isneginf(p):
        return _NEG_INF
    s = np.float32(0.0)
    for j in range(half):
        val = metric[idx[v, b, j]]
        if val > _NEG_INF:
            s += np.exp(val - p)
    return np.log(s) + (p - peak)


@_inline
def bit_llr(metric, e, idx, b, peak, exact):
    """LLR of bit ``b``; ``idx[v, b]`` are the points with bit ``v``."""
    if exact:
        return log_half_sum(metric, e, idx, 0, b, peak) - log_half_sum(
            metric, e, idx, 1, b, peak
        )
    p0 = metric[idx[0, b, 0]]
    p1 = metric[idx[1, b, 0]]
    for j in range(1, idx.shape[2]):
        p0 = max(p0, metric[idx[0, b, j]])
        p1 = max(p1, metric[idx[1, b, j]])
    return p0 - p1


@_inline
def nearest_level(x, lev):
    """Index of the level of a uniform ascending axis nearest to ``x``.

    Compared through ``|x - level|``, which rounding keeps ordered, so the
    metric of every other level relative to it is exactly ``<= 0`` (squares
    could tie and pick the farther level).
    """
    L = lev.shape[0]
    if L == 1:
        return 0
    # Clamp the level quotient before the integer cast: a huge |x| would
    # otherwise wrap int64 (to INT64_MIN on x86) instead of saturating.
    q = (x - lev[0]) / (lev[1] - lev[0])
    q = min(max(q, np.float32(0.0)), np.float32(L - 1))
    s = int(np.rint(q))
    t = x - lev[s]
    # Near a midpoint the rounded quotient can land one level off.
    s2 = s + 1 if t > 0 else s - 1
    if 0 <= s2 < L and abs(x - lev[s2]) < abs(t):
        s = s2
    return s


@_inline
def axis_llrs(x, lev, logp, idx, bits, inv_s2, exact, metric, e, out, i):
    """LLRs of one axis's bits into ``out[i, bits]``."""
    lr = lev[nearest_level(x, lev)]
    t2 = np.float32(2.0) * (x - lr)
    for m in range(lev.shape[0]):
        lp = logp[m]
        if np.isneginf(lp):
            metric[m] = _NEG_INF
        else:
            d = lev[m] - lr
            metric[m] = d * (t2 - d) * inv_s2 + lp
    peak = prepare_exp(metric, e) if exact else np.float32(0.0)
    for b in range(bits.shape[0]):
        out[i, bits[b]] = bit_llr(metric, e, idx, b, peak, exact)


@numba.njit(cache=True, fastmath=_FASTMATH, nogil=True, parallel=True)
def llr_kernel(
    x_re: np.ndarray,
    x_im: np.ndarray,
    c_re: np.ndarray,
    c_im: np.ndarray,
    log_pmf: np.ndarray,
    idx: np.ndarray,
    inv_s2: np.float32,
    exact: bool,
    out: np.ndarray,
) -> None:
    """LLRs from the metrics of every point (see the module docstring)."""
    n = x_re.shape[0]
    M = c_re.shape[0]
    k = idx.shape[1]
    for t in numba.prange((n + _LLR_TASK - 1) // _LLR_TASK):  # type: ignore[attr-defined,no-untyped-call]
        metric = np.empty(M, dtype=np.float32)
        e = np.empty(M, dtype=np.float32)
        for i in range(t * _LLR_TASK, min(n, (t + 1) * _LLR_TASK)):
            # Loaded once: the symbols may be strided views, whose loads
            # inside the loop keep it from vectorizing.
            xr, xi = x_re[i], x_im[i]
            r = 0
            best = np.float32(np.inf)
            for m in range(M):
                dr = xr - c_re[m]
                di = xi - c_im[m]
                d2 = dr * dr + di * di
                if d2 < best:
                    best = d2
                    r = m
            rr, ri = c_re[r], c_im[r]
            tr = np.float32(2.0) * (xr - rr)
            ti = np.float32(2.0) * (xi - ri)
            for m in range(M):
                lp = log_pmf[m]
                if np.isneginf(lp):
                    metric[m] = _NEG_INF
                else:
                    dr = c_re[m] - rr
                    di = c_im[m] - ri
                    metric[m] = (dr * (tr - dr) + di * (ti - di)) * inv_s2 + lp
            peak = prepare_exp(metric, e) if exact else np.float32(0.0)
            for b in range(k):
                out[i, b] = bit_llr(metric, e, idx, b, peak, exact)


@numba.njit(cache=True, fastmath=_FASTMATH, nogil=True, parallel=True)
def llr_separable_kernel(
    x_re: np.ndarray,
    x_im: np.ndarray,
    lev_re: np.ndarray,
    lev_im: np.ndarray,
    logp_re: np.ndarray,
    logp_im: np.ndarray,
    idx_re: np.ndarray,
    idx_im: np.ndarray,
    bits_re: np.ndarray,
    bits_im: np.ndarray,
    inv_s2: np.float32,
    exact: bool,
    out: np.ndarray,
) -> None:
    """LLRs from the metrics of the levels of each axis."""
    n = x_re.shape[0]
    for t in numba.prange((n + _LLR_TASK - 1) // _LLR_TASK):  # type: ignore[attr-defined,no-untyped-call]
        m_re = np.empty(lev_re.shape[0], dtype=np.float32)
        e_re = np.empty(lev_re.shape[0], dtype=np.float32)
        m_im = np.empty(lev_im.shape[0], dtype=np.float32)
        e_im = np.empty(lev_im.shape[0], dtype=np.float32)
        for i in range(t * _LLR_TASK, min(n, (t + 1) * _LLR_TASK)):
            axis_llrs(
                x_re[i],
                lev_re,
                logp_re,
                idx_re,
                bits_re,
                inv_s2,
                exact,
                m_re,
                e_re,
                out,
                i,
            )
            axis_llrs(
                x_im[i],
                lev_im,
                logp_im,
                idx_im,
                bits_im,
                inv_s2,
                exact,
                m_im,
                e_im,
                out,
                i,
            )


@_inline
def axis_maxlog(x, lev, lab, lo, hi, pos, inv_s2, out, i):
    """Closed-form max-log LLRs of one axis's bits into ``out[i, pos]``.

    The nearest level's metric is 0, so each LLR is the better metric of the
    two levels just outside its run of equal bits, signed by the bit, with
    the expressions of :func:`axis_llrs` (bit for bit the same LLRs).
    """
    s = nearest_level(x, lev)
    t2 = np.float32(2.0) * (x - lev[s])
    kb = pos.shape[0]
    for b in range(kb):
        # Both halves are never empty: one of lo, hi is a level.
        m_other = _NEG_INF
        j = lo[b, s]
        if j >= 0:
            d = lev[j] - lev[s]
            m_other = max(m_other, d * (t2 - d) * inv_s2)
        j = hi[b, s]
        if j >= 0:
            d = lev[j] - lev[s]
            m_other = max(m_other, d * (t2 - d) * inv_s2)
        if (lab[s] >> (kb - 1 - b)) & 1:
            out[i, pos[b]] = m_other
        else:
            out[i, pos[b]] = -m_other


@numba.njit(cache=True, fastmath=_FASTMATH, nogil=True, parallel=True)
def llr_separable_maxlog_kernel(
    x_re: np.ndarray,
    x_im: np.ndarray,
    lev_re: np.ndarray,
    lab_re: np.ndarray,
    lo_re: np.ndarray,
    hi_re: np.ndarray,
    pos_re: np.ndarray,
    lev_im: np.ndarray,
    lab_im: np.ndarray,
    lo_im: np.ndarray,
    hi_im: np.ndarray,
    pos_im: np.ndarray,
    inv_s2: np.float32,
    out: np.ndarray,
) -> None:
    """Closed-form max-log LLRs of a uniform separable constellation."""
    n = x_re.shape[0]
    for t in numba.prange((n + _LLR_TASK - 1) // _LLR_TASK):  # type: ignore[attr-defined,no-untyped-call]
        for i in range(t * _LLR_TASK, min(n, (t + 1) * _LLR_TASK)):
            axis_maxlog(x_re[i], lev_re, lab_re, lo_re, hi_re, pos_re, inv_s2, out, i)
            axis_maxlog(x_im[i], lev_im, lab_im, lo_im, hi_im, pos_im, inv_s2, out, i)
