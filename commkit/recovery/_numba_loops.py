"""Numba loops of carrier-phase recovery (private).

The compiled CPU kernels of :mod:`commkit.recovery`: the decision-directed
PLL (one loop per channel, or one shared by the channels), the block
metrics of :class:`~commkit.recovery.BPS` (a search over the table, or the
O(1) slicer of square QAM), the Rauch-Tung-Striebel smoother of
:class:`~commkit.recovery.Tikhonov` and the cycle-slip repair of
:func:`~commkit.recovery.correct_cycle_slips`.  Imported lazily via PEP 810 in
each recovery module, so ``import commkit`` does not load Numba.

Phases, loop state and smoother state are float64; symbols are read in
their own precision and widened as they are read.
"""

import numba
import numpy as np

_strict = numba.njit(cache=True, nogil=True)
_fast = numba.njit(cache=True, fastmath=True, nogil=True)
_parallel = numba.njit(cache=True, fastmath=True, nogil=True, parallel=True)
# A step shared by the kernels, inlined into each before it is compiled.
_step = numba.njit(inline="always", nogil=True)


@_step
def nearest_level(v, lev_min, step, side):
    """Index of the nearest of ``side`` uniform levels ``lev_min + i * step``
    to ``v``, clipped to the outer ones: the per-axis square-lattice slicer
    of the compiled loops (``mapping._lattice.level_index`` on arrays)."""
    i = int(round((v - lev_min) / step))
    return min(max(i, 0), side - 1)


@_step
def _pll_error(
    sr, si, cos_phi, sin_phi, is_sq_qam, levels, const_r, const_i, d_grid, lev_min, side
):
    """Phase error ``Im(y · d*)`` of the symbol ``sr + j si`` derotated by φ.

    ``y = s · exp(-jφ)`` and ``d`` its hard decision: the nearest point,
    rounded per axis on a square QAM grid, O(1), else found by a search.
    """
    yr = sr * cos_phi + si * sin_phi
    yi = -sr * sin_phi + si * cos_phi
    if is_sq_qam:
        d_r = levels[nearest_level(yr, lev_min, d_grid, side)]
        d_i = levels[nearest_level(yi, lev_min, d_grid, side)]
    else:
        min_d2 = (yr - const_r[0]) ** 2 + (yi - const_i[0]) ** 2
        d_r = const_r[0]
        d_i = const_i[0]
        for k in range(1, len(const_r)):
            d2 = (yr - const_r[k]) ** 2 + (yi - const_i[k]) ** 2
            if d2 < min_d2:
                min_d2 = d2
                d_r = const_r[k]
                d_i = const_i[k]
    return yi * d_r - yr * d_i


@_parallel
def dd_pll(
    sym,
    joint,
    const_r,
    const_i,
    mu,
    beta,
    phi0,
    freq0,
    is_sq_qam,
    levels,
    d_grid,
    lev_min,
    side,
):
    """Run decision-directed PLLs over the symbols (Numba).

    One loop per channel, in parallel, or with ``joint`` one loop shared by
    all of them, which averages their phase errors at each symbol (the
    minimum-variance joint estimator for a shared LO).  Both run the step
    :func:`_pll_error`.  A channel range ``c0 .. c1`` per loop, as in the
    Gardner loop, ran this light loop body 14 to 30 % slower: the inner
    loop of one channel, and the parallel lowering of the joint loop.

    Parameters
    ----------
    sym : numpy.ndarray
        Received symbols, complex64 or complex128, ``(C, N)``; each is
        widened to float64 as it is read.
    joint : bool
        One loop for all channels instead of one per channel.
    const_r, const_i : numpy.ndarray
        Real and imaginary parts of the constellation, float64, ``(M,)``.
    mu : float
        Proportional (phase) gain: corrects the instantaneous phase error.
    beta : float
        Integral (frequency) gain: tracks a residual frequency drift; 0 for
        a first-order loop.
    phi0 : float
        Initial phase in radians.
    freq0 : float
        Initial frequency correction in radians per symbol.
    is_sq_qam : bool
        The constellation is a square QAM grid: decide by rounding, O(1),
        instead of the O(M) search.
    levels : numpy.ndarray
        Sorted distinct axis levels of the square grid, float64, ``(side,)``;
        unused otherwise.
    d_grid : float
        Grid spacing, ``levels[1] - levels[0]``.
    lev_min : float
        Smallest level, ``levels[0]``.
    side : int
        Points per axis, ``sqrt(M)``.

    Returns
    -------
    numpy.ndarray
        Per-symbol phase ``φ[r, n]`` of each loop, float64, ``(C, N)``, or
        ``(1, N)`` with ``joint``.
    """
    C = sym.shape[0]
    N = sym.shape[1]
    if joint:
        phase_est = np.empty((1, N), dtype=np.float64)
        phi = phi0
        freq = freq0
        for n in range(N):
            cos_phi = np.cos(phi)
            sin_phi = np.sin(phi)
            e_sum = 0.0
            for c in range(C):
                e_sum += _pll_error(
                    np.float64(sym[c, n].real), np.float64(sym[c, n].imag),
                    cos_phi, sin_phi,
                    is_sq_qam, levels, const_r, const_i, d_grid, lev_min, side,
                )  # fmt: skip
            e = e_sum / float(C)
            phase_est[0, n] = phi
            phi = phi + mu * e + freq
            freq = freq + beta * e
        return phase_est

    phase_est = np.empty((C, N), dtype=np.float64)
    for c in numba.prange(C):
        phi = phi0
        freq = freq0
        for n in range(N):
            e = _pll_error(
                np.float64(sym[c, n].real), np.float64(sym[c, n].imag),
                np.cos(phi), np.sin(phi),
                is_sq_qam, levels, const_r, const_i, d_grid, lev_min, side,
            )  # fmt: skip
            # Record the phase used to derotate symbol n - before the update.
            phase_est[c, n] = phi
            # 2nd-order loop filter (reduces to 1st order when beta=0):
            #   φ[n+1] = φ[n] + μ·e[n] + ν[n]
            #   ν[n]   = ν[n-1] + β·e[n]
            phi = phi + mu * e + freq
            freq = freq + beta * e
    return phase_est


@_parallel
def bps_table(x_re, x_im, ph_re, ph_im, c_re, c_im, block_size, out):
    """Per block and test phase, the summed distance to the nearest point.

    ``out[c, b, k] = sum_{n in block b} min_m |x[c, n] e^{-j theta_k} - s_m|^2``
    for block ``b`` of channel ``c`` rotated by phase ``k``, the nearest
    point found by a search over the table, in parallel over channels and
    blocks.  Distances are float32 for complex64 input, the block sums
    float64.
    """
    C = x_re.shape[0]
    n_blocks = out.shape[1]
    B = ph_re.shape[0]
    M = c_re.shape[0]
    for job in numba.prange(C * n_blocks):
        c = job // n_blocks
        b = job - c * n_blocks
        for k in range(B):
            acc = 0.0
            for n in range(b * block_size, (b + 1) * block_size):
                xr = x_re[c, n] * ph_re[k] - x_im[c, n] * ph_im[k]
                xi = x_re[c, n] * ph_im[k] + x_im[c, n] * ph_re[k]
                best = (xr - c_re[0]) ** 2 + (xi - c_im[0]) ** 2
                for m in range(1, M):
                    d = (xr - c_re[m]) ** 2 + (xi - c_im[m]) ** 2
                    if d < best:
                        best = d
                acc += best
            out[c, b, k] = acc


@_parallel
def bps_grid(x_re, x_im, ph_re, ph_im, lev_min, d_grid, side, block_size, out):
    """Per block and test phase, the summed distance to the nearest point.

    As ``bps_table``, the nearest point found in O(1) by snapping each axis
    to the grid of ``side`` levels from ``lev_min`` in steps of ``d_grid``.
    """
    C = x_re.shape[0]
    n_blocks = out.shape[1]
    B = ph_re.shape[0]
    for job in numba.prange(C * n_blocks):
        c = job // n_blocks
        b = job - c * n_blocks
        for k in range(B):
            acc = 0.0
            for n in range(b * block_size, (b + 1) * block_size):
                xr = x_re[c, n] * ph_re[k] - x_im[c, n] * ph_im[k]
                xi = x_re[c, n] * ph_im[k] + x_im[c, n] * ph_re[k]
                ir = nearest_level(xr, lev_min, d_grid, side)
                ii = nearest_level(xi, lev_min, d_grid, side)
                dr = xr - (lev_min + ir * d_grid)
                di = xi - (lev_min + ii * d_grid)
                acc += dr * dr + di * di
            out[c, b, k] = acc


@_fast
def rts_smoother(phi_obs, sigma_p2, sigma_v2):
    """Run the Rauch-Tung-Striebel smoother over the block phases (Numba).

    State model: ``x[k+1] = x[k] + w[k]``, ``w ~ N(0, sigma_p2)`` (the Wiener
    phase increment per block).  Observation: ``y[k] = x[k] + v[k]``,
    ``v ~ N(0, sigma_v2)`` (the Viterbi-Viterbi estimator variance).

    Parameters
    ----------
    phi_obs : numpy.ndarray
        Observed block phases, float64, ``(B,)``.
    sigma_p2 : float
        Process noise variance per block.
    sigma_v2 : float
        Observation noise variance per block.

    Returns
    -------
    numpy.ndarray
        Smoothed phases, float64, ``(B,)``.
    """
    B = len(phi_obs)
    x_filt = np.empty(B, dtype=np.float64)
    P_filt = np.empty(B, dtype=np.float64)
    x_pred = np.empty(B, dtype=np.float64)
    P_pred = np.empty(B, dtype=np.float64)

    x_filt[0] = phi_obs[0]
    P_filt[0] = sigma_v2

    for k in range(1, B):
        x_pred[k] = x_filt[k - 1]
        P_pred[k] = P_filt[k - 1] + sigma_p2
        K = P_pred[k] / (P_pred[k] + sigma_v2)
        x_filt[k] = x_pred[k] + K * (phi_obs[k] - x_pred[k])
        P_filt[k] = (1.0 - K) * P_pred[k]

    x_smooth = x_filt.copy()
    for k in range(B - 2, -1, -1):
        G = P_filt[k] / P_pred[k + 1]
        x_smooth[k] = x_filt[k] + G * (x_smooth[k + 1] - x_pred[k + 1])

    return x_smooth


# -----------------------------------------------------------------------------
# Cycle-slip repair: the steps shared with the equalizers' inline repair
# (``equalization/_numba_loops.py``), inlined into each caller and compiled
# with its flags.  They take and return scalars only: an array argument to
# an inlined step is reference-counted once per call, which costs the
# per-symbol loops of the equalizers.  The callers keep the window of past
# repaired values in a circular buffer of ``H`` slots and its running sums
# ``Sy = sum y_j`` and ``Sxy = sum j y_j`` in relative coordinates
# ``j = 0 .. n-1`` (oldest first), so ``Sx`` and ``Sxx`` are closed forms of
# ``n`` and never grow.  The CUDA kernel ``cs_block.cu`` speculates the same
# recursion in parallel.
# -----------------------------------------------------------------------------


@_step
def cs_window(n):
    """``(Sx, D)`` of a window of ``n`` values at ``j = 0 .. n-1``.

    ``Sx = sum j`` and ``D = n·Sxx - Sx² = n²(n² - 1)/12``, the constants of
    the least-squares line.
    """
    n_f = np.float64(n)
    Sx = n_f * (n_f - 1.0) / 2.0
    Sxx = n_f * (n_f - 1.0) * (2.0 * n_f - 1.0) / 6.0
    return Sx, n_f * Sxx - Sx * Sx


@_step
def cs_repair(y, n, H, Sy, Sxy, last, quantum, threshold):
    """``y`` repaired against its prediction from the ``n <= H`` past values.

    The prediction is the least-squares line through the window (its sums
    ``Sy`` and ``Sxy``), evaluated one step past its newest value, or the
    newest value ``last`` during the warmup, while ``n < min(10, H)`` (a
    line through a few noisy values would cement a false slip); the first
    value (``n = 0``) is kept as it is.  A deviation beyond ``threshold`` is snapped back by
    the nearest multiple of ``quantum``.
    """
    if n == 0:
        return y
    if n < min(10, H):
        predicted = last
    else:
        # The full window's constants as a separate branch: LLVM hoists
        # them out of the caller's loop (computed per step from n, the
        # standalone scan ran 20 % slower; behind a branch of the caller
        # that keeps them, three times slower).
        if n < H:
            Sx, D = cs_window(n)
        else:
            Sx, D = cs_window(H)
        n_f = np.float64(n)
        if D > 1e-30:
            slope = (n_f * Sxy - Sx * Sy) / D
            intercept = (Sy - slope * Sx) / n_f
        else:
            slope = 0.0
            intercept = Sy / n_f
        predicted = slope * n_f + intercept
    diff = y - predicted
    k = np.round(diff / quantum)
    if np.abs(diff) > threshold and k != 0.0:
        y = y - k * quantum
    return y


@_step
def cs_push(n, H, Sy, Sxy, y_old, y):
    """The sums ``(Sy, Sxy)`` once ``y`` joins the window of ``n`` values.

    A full window (``n == H``) evicts its oldest value ``y_old`` and every
    other value moves down one position:
    ``Sxy' = Sxy - Sy + y_old + (H - 1) y``.
    """
    if n == H:
        return Sy - y_old + y, Sxy - Sy + y_old + np.float64(H - 1) * y
    return Sy + y, Sxy + np.float64(n) * y


@_step
def cs_refresh(buf):
    """The sums ``(Sy, Sxy)`` of a full window, recomputed from its values.

    ``buf`` holds the window oldest first (the circular buffer just after
    its write position wraps to 0).  The callers refresh there, once every
    ``H`` pushes: the rolling updates of :func:`cs_push` accumulate the
    rounding of an ever-growing phase (a frequency offset), which put the
    prediction 0.28 rad off after 1e7 values against a π/4 slip threshold.
    The array argument costs only on these calls.
    """
    Sy = 0.0
    Sxy = 0.0
    for j in range(buf.shape[0]):
        Sy += buf[j]
        Sxy += np.float64(j) * buf[j]
    return Sy, Sxy


@_strict
def cycle_slip(phi_u, symmetry, history_length, threshold):
    """Detect and correct cycle slips by linear extrapolation (Numba).

    Scans each row of block phases ``phi_u`` in order.  Each block is
    predicted by :func:`cs_repair` from up to ``history_length`` past
    corrected blocks, by the newest one for the first ``min(10,
    history_length)``; a deviation beyond ``threshold`` is corrected by a
    multiple of ``2π/symmetry``.

    Parameters
    ----------
    phi_u : numpy.ndarray
        Block phases after the M-fold unwrap, float64, ``(R, B)``;
        modified in place.
    symmetry : int
        Rotational symmetry; the correction quantum is ``2π/symmetry``.
    history_length : int
        Largest number of past corrected blocks in the fit; block ``b`` uses
        ``min(b, history_length)``.
    threshold : float
        Deviation from the extrapolated value, in radians, that declares a
        slip (``π/4`` by default in the callers).

    Returns
    -------
    numpy.ndarray
        The corrected block phases, ``phi_u`` itself.
    """
    quantum = 2.0 * np.pi / float(symmetry)
    R, B = phi_u.shape
    H = history_length
    buf = np.zeros(H, dtype=np.float64)

    # Rows (channels, usually one or two) in series: under prange the scan
    # ran at half speed per row (two rows of 2^16 values: 0.41 ms in
    # parallel, 0.40 ms in series), a gain only from four rows on.
    for r in range(R):
        slot = 0  # next slot of the circular buffer
        last = 0.0  # newest value
        n = 0  # values in the window
        Sy = 0.0
        Sxy = 0.0
        for b in range(B):
            y = cs_repair(phi_u[r, b], n, H, Sy, Sxy, last, quantum, threshold)
            phi_u[r, b] = y
            Sy, Sxy = cs_push(n, H, Sy, Sxy, buf[slot], y)
            buf[slot] = y
            last = y
            slot += 1
            if n < H:
                n += 1
            if slot == H:
                slot = 0
                if n == H:
                    Sy, Sxy = cs_refresh(buf)

    return phi_u
