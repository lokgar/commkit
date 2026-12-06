"""Blind maximum-likelihood gain and noise of symbols on a constellation (private).

The symbols are modelled as ``r = g s + n`` with ``s`` drawn from the
constellation under its pmf and Gaussian noise ``n`` of variance ``σ²``
(circular complex for complex symbols, real for real ones).  ``g`` and
``σ²`` maximize the likelihood of this mixture, found by expectation
maximization (EM): unbiased at every SNR, unlike decisions, which miss the
noise beyond the decision boundaries at low SNR, and unlike the moment
(M2M4) estimate, whose noise term vanishes into the spread of the fourth
moment at high SNR for QAM.

The likelihood depends on the data only through their distribution, so EM
runs on a histogram built in one pass on the device: per axis (two 1-D
histograms) for a square lattice whose pmf factors, as Gray QAM shaped or
not, one 1-D histogram for real symbols, and a 2-D histogram otherwise.
The bin width adds ``w²/12`` of variance per dimension, removed at the end
(Sheppard's correction).  EM converges slowly where the clusters overlap
(low SNR, high order), so it is accelerated by SQUAREM (Varadhan and
Roland, 2008) on ``(log g, log σ²)``, keeping the plain EM step
whenever the extrapolated step lowers the likelihood.

Where the clusters overlap, the constellation plus noise looks Gaussian
(above all a shaped one) and a smaller gain with more noise explains the
data almost as well: the likelihood is flat along that ridge and no blind
estimate can tell the two apart.  EM then converges slowly (its rate is the
fraction of missing information), so the fit stops once the likelihood
stops improving.  Two checks then judge the result, and a WARNING reports
either failing: the curvature of the likelihood at the fit gives the
standard error of the SNR (above ``_MAX_STANDARD_ERROR_DB``), and the
likelihood ratio against Gaussian noise alone tells whether the symbols
show the constellation at all (below ``_MIN_LOGLIK_RATIO``).  The second
catches what the first cannot: for a near-Gaussian (shaped) constellation
the ridge runs from no signal to a larger noise-free constellation, and a
fit at its end can look sharply curved while lying anywhere along it.  The bins only need to be fine against the
noise, so they are sized to the moment estimate of the noise, which is
accurate exactly where the noise is large: few bins at low SNR, where the
fit is slow, and the full count at high SNR.
"""

import logging
from typing import Any

import numpy as np

from .._array import as_2d
from ..backend import ArrayType, to_device
from ..logger import logger
from ..mapping import Constellation
from ..math import _moment_gain, _moments

# Bins per axis: 1-D histograms (separable and real constellations) and the
# 2-D histogram of other constellations, of which only the occupied bins
# enter the fit.  A bin of width w adds w²/12 of variance per dimension,
# which is removed; noise below that (an SNR above about 70 dB for 1-D, 50 dB
# for 2-D histograms) cannot be resolved and reads as no error.
_BINS_1D = 4096
_BINS_2D = 512
# Fewest bins per axis, and bins per noise standard deviation (per axis):
# Sheppard's correction leaves an error of order (w/σ)⁴.  The 2-D fit costs
# its occupied bins, about 40 per σ² per cluster at 4 bins per σ (5 to 15
# times faster than 16, the same SNR within 0.002 dB for 8- and 16-PSK);
# 1-D bins cost next to nothing, and finer ones help shaped QAM where its
# clusters overlap (0.023 against 0.045 dB rms, 64-QAM, H = 5, at 10 dB).
_MIN_BINS = 64
_BINS_PER_SIGMA_1D = 16
_BINS_PER_SIGMA_2D = 4
_MAX_CYCLES = 500
_TOLERANCE = 1e-9
# Likelihood gain per cycle (nats) below which the fit has stopped improving:
# a likelihood ratio of e^0.001, statistically nothing.
_LOGLIK_TOLERANCE = 1e-3
# Standard error of the blind SNR beyond which a WARNING is logged.
_MAX_STANDARD_ERROR_DB = 0.5
# Log-likelihood ratio (nats) of the fit against Gaussian noise alone below
# which the symbols do not show the constellation: e^10 is decisive evidence,
# and the margin covers the few nats the histogram approximation moves the
# likelihood along a flat ridge (measured up to 4 nats, 256-QAM, H = 6 bits).
_MIN_LOGLIK_RATIO = 10.0
# Step in (log g, log σ²) of the finite-difference curvature.
_CURVATURE_STEP = 1e-2
# Smallest noise variance relative to the signal power (an SNR of 150 dB).
_NOISE_FLOOR = 1e-15


# EM inputs: atoms, counts, points per axis, log prior, noise scale, dims.
_Args = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]


def _separable(c: Constellation) -> tuple[np.ndarray, np.ndarray] | None:
    """``(levels (L,), pmf (2, L))`` of a square lattice whose pmf factors.

    The pmf rows are the marginal priors of the real and imaginary axes.
    ``None`` for any other constellation.
    """
    grid = c._square_grid
    if grid is None:
        return None
    lev_min, step, side, lut = grid
    levels = lev_min + step * np.arange(side, dtype=np.float64)
    if c.pmf is None:
        return levels, np.full((2, side), 1.0 / side)
    joint = c.pmf[lut].reshape(side, side)  # [real level, imaginary level]
    marginals = np.stack([joint.sum(axis=1), joint.sum(axis=0)])
    if not np.allclose(joint, np.outer(*marginals), rtol=1e-9, atol=1e-15):
        return None
    return levels, marginals


def _em_step(
    theta: np.ndarray,
    atoms: np.ndarray,
    counts: np.ndarray,
    points: np.ndarray,
    log_prior: np.ndarray,
    noise_scale: float,
    dims: int,
) -> tuple[np.ndarray, float]:
    """One EM update of ``theta = (log g, log σ²)`` and the log-likelihood at
    ``theta``.

    ``atoms`` ``(A, K)`` are the bin centres of ``A`` axes (or one complex
    axis), ``counts`` their counts, ``points`` ``(A, L)`` the model points
    per axis and ``log_prior`` their log pmf.  The exponent of the noise is
    ``|z - g p|² / (noise_scale σ²)``: ``noise_scale = 1`` for complex
    noise, per axis or on the plane, 2 for real noise.  ``dims`` real
    dimensions per atom enter the normalizer.
    """
    g, var = np.exp(theta)
    scale = noise_scale * var
    diff = atoms[..., None] - g * points[:, None, :]  # (A, K, L)
    dist = np.abs(diff) ** 2
    logit = log_prior[:, None, :] - dist / scale
    peak = logit.max(axis=-1, keepdims=True)
    weight = np.exp(logit - peak)
    total = weight.sum(axis=-1, keepdims=True)
    weight *= counts[..., None] / total
    num_symbols = counts[0].sum()
    loglik = float(
        np.sum(counts * (peak[..., 0] + np.log(total[..., 0])))
        - 0.5 * dims * counts.sum() * np.log(np.pi * scale)
    )
    corr = np.sum(weight * np.real(atoms[..., None] * np.conj(points[:, None, :])))
    energy = np.sum(weight * np.abs(points[:, None, :]) ** 2)
    g_new = max(corr / energy, 1e-300)
    resid = np.abs(atoms[..., None] - g_new * points[:, None, :]) ** 2
    var_new = max(float(np.sum(weight * resid)) / num_symbols, 1e-300)
    return np.log([g_new, var_new]), loglik


def _fit(
    atoms: np.ndarray,
    counts: np.ndarray,
    points: np.ndarray,
    log_prior: np.ndarray,
    noise_scale: float,
    dims: int,
    theta: np.ndarray,
) -> tuple[np.ndarray, bool, int]:
    """SQUAREM-accelerated EM from ``theta``: ``(theta, converged, cycles)``.

    Converged when the parameters stop moving or the likelihood stops
    improving.
    """
    args = (atoms, counts, points, log_prior, noise_scale, dims)
    previous = -np.inf
    for cycle in range(1, _MAX_CYCLES + 1):
        t1, _ = _em_step(theta, *args)
        t2, _ = _em_step(t1, *args)
        r = t1 - theta
        v = t2 - t1 - r
        nv = float(np.linalg.norm(v))
        alpha = -1.0 if nv == 0.0 else min(-float(np.linalg.norm(r)) / nv, -1.0)
        jump = theta - 2.0 * alpha * r + alpha**2 * v
        t_jump, ll_jump = _em_step(jump, *args)
        t3, ll_plain = _em_step(t2, *args)
        jumped = bool(np.all(np.isfinite(t_jump)) and ll_jump >= ll_plain)
        new, loglik = (t_jump, ll_jump) if jumped else (t3, ll_plain)
        done = bool(np.max(np.abs(new - theta)) < _TOLERANCE) or (
            loglik - previous < _LOGLIK_TOLERANCE
        )
        theta, previous = new, loglik
        if done:
            return theta, True, cycle
    return theta, False, _MAX_CYCLES


def _standard_error_db(theta: np.ndarray, args: _Args) -> float:
    """Standard error in dB of the SNR ``g² Es / σ²`` at the fit ``theta``.

    The observed information is the negative curvature of the log-likelihood
    in ``(log g, log σ²)`` by central differences; the SNR in dB is
    ``(10 / ln 10)·(2 log g - log σ²)`` plus a constant.  Infinite where the
    curvature is not negative definite (a flat or saddle likelihood).
    """
    h = _CURVATURE_STEP

    def loglik(d0: float, d1: float) -> float:
        return _em_step(theta + np.array([d0, d1]), *args)[1]

    f0 = loglik(0.0, 0.0)
    h00 = (loglik(h, 0.0) - 2.0 * f0 + loglik(-h, 0.0)) / h**2
    h11 = (loglik(0.0, h) - 2.0 * f0 + loglik(0.0, -h)) / h**2
    h01 = (loglik(h, h) - loglik(h, -h) - loglik(-h, h) + loglik(-h, -h)) / (4.0 * h**2)
    info = -np.array([[h00, h01], [h01, h11]])
    det = info[0, 0] * info[1, 1] - info[0, 1] ** 2
    if not (info[0, 0] > 0.0 and det > 0.0):
        return float("inf")
    a = np.array([2.0, -1.0])
    variance = float(a @ np.linalg.solve(info, a))
    return float(10.0 / np.log(10.0) * np.sqrt(max(variance, 0.0)))


def _noise_alone_margin(theta: np.ndarray, args: _Args) -> float:
    """Log-likelihood of the fit ``theta`` minus that of Gaussian noise alone.

    The noise-only model is the mixture with a vanishing gain, whose EM
    update gives the maximum-likelihood variance, the mean power.
    """
    tiny = np.log(1e-12)
    var = _em_step(np.array([tiny, 0.0]), *args)[0][1]
    return _em_step(theta, *args)[1] - _em_step(np.array([tiny, var]), *args)[1]


def _histogram(
    values: ArrayType,
    lo: np.ndarray,
    width: np.ndarray,
    bins: int,
    joint: bool,
    xp: Any,
) -> np.ndarray:
    """Host histograms of ``values`` ``(C, A, N)`` from host ``lo`` and
    ``width`` ``(C,)``.

    ``A`` 1-D histograms per channel, ``(C, A, bins)``, or with ``joint`` one
    2-D histogram of the two axes, ``(C, bins²)``, built in one device pass
    and moved to the host in one copy whose size does not depend on ``N``.
    """
    num_ch, num_axes = values.shape[:2]
    # Bin indices in the samples' precision: single precision places a value
    # among 4096 bins exactly but at a bin edge, and the record is never
    # promoted to float64 (the centres and widths stay float64 on the host).
    lo_x = xp.asarray(lo.astype(values.dtype))
    width_x = xp.asarray(width.astype(values.dtype))
    idx = xp.clip(
        ((values - lo_x[:, None, None]) / width_x[:, None, None]).astype(xp.int64),
        0,
        bins - 1,
    )
    if joint:
        flat = (idx[:, 0] * bins + idx[:, 1]) + bins * bins * xp.arange(num_ch)[:, None]
        shape: tuple[int, ...] = (num_ch, bins * bins)
    else:
        flat = idx + bins * (
            xp.arange(num_axes)[None, :, None]
            + num_axes * xp.arange(num_ch)[:, None, None]
        )
        shape = (num_ch, num_axes, bins)
    hist = xp.bincount(flat.ravel(), minlength=int(np.prod(shape))).reshape(shape)
    return to_device(hist, "cpu")


def _blind_relative_error(
    rx: ArrayType, c: Constellation, xp: Any, name: str
) -> np.ndarray:
    """``σ² / (g² E|s|²)`` per channel, ``(C,)`` host float64, of the
    maximum-likelihood fit of ``rx`` ``(N,)`` or ``(C, N)``: the relative
    error power the data-aided metrics measure with a reference."""
    x2, _ = as_2d(rx, name="symbols")
    num_ch, n = x2.shape
    real = not xp.iscomplexobj(x2)
    if real and c.is_complex:
        raise ValueError(
            f"{name}: real symbols cannot be fitted with a complex constellation."
        )
    es = c.power()
    axes = None if real else _separable(c)
    joint = axes is None and not real
    max_bins = _BINS_2D if joint else _BINS_1D

    # Initial gain from the moments, unbiased at low SNR where EM is slow.
    m2, m4 = _moments(x2, xp)
    g0 = _moment_gain(m2, m4, xp, c._kurtosis, es, not real)[:, 0]
    m2 = m2[:, 0]
    values = xp.stack([x2.real, x2.imag], axis=1) if not real else x2[:, None]
    lo = xp.min(values, axis=(1, 2)).astype(xp.float64)
    hi = xp.max(values, axis=(1, 2)).astype(xp.float64)
    # One small host copy of the per-channel statistics.
    g0, m2, lo_h, hi_h = to_device(xp.stack([g0, m2, lo, hi]), "cpu")
    if axes is not None:
        levels, pmf = axes
        sep_points = np.broadcast_to(levels, (2, levels.size))
        with np.errstate(divide="ignore"):
            sep_prior = np.log(pmf)
    else:
        pmf_m = np.full(c.order, 1.0 / c.order) if c.pmf is None else c.pmf
        with np.errstate(divide="ignore"):
            prior = np.log(pmf_m)[None]
        points = c.points.astype(np.float64 if real else np.complex128)[None]

    def fit(
        hist: np.ndarray, width: np.ndarray, bins: int, ch: int, start: Any
    ) -> tuple[np.ndarray, bool, int, _Args]:
        """EM on channel ``ch`` of a histogram, from ``start`` or the moments."""
        centres = lo_h[ch] + (np.arange(bins) + 0.5) * width[ch]
        if axes is not None:
            args: _Args = (
                np.broadcast_to(centres, (2, bins)),
                hist[ch].astype(np.float64),
                sep_points,
                sep_prior,
                1.0,
                1,
            )
        elif real:
            args = (centres[None], hist[ch].astype(np.float64), points, prior, 2.0, 1)
        else:
            keep = np.flatnonzero(hist[ch])
            atoms = (centres[keep // bins] + 1j * centres[keep % bins])[None]
            args = (
                atoms,
                hist[ch][keep].astype(np.float64)[None],
                points,
                prior,
                1.0,
                2,
            )
        if start is None:
            # The moment estimate of the noise, unbiased at low SNR, or the
            # error to the nearest point, accurate at high SNR (the larger).
            atoms, counts, pts = args[0], args[1], args[2]
            g = float(g0[ch])
            nearest = np.min(np.abs(atoms[..., None] - g * pts[:, None, :]) ** 2, -1)
            decided = float(np.sum(counts * nearest)) / n
            var = max(float(m2[ch]) - g**2 * es, decided, _NOISE_FLOOR * g**2 * es)
            start = np.log([g, var])
        return (*_fit(*args, start), args)

    # A coarse pass measures the noise; a finer histogram follows where the
    # bins are not fine against it (at high SNR), starting from the coarse fit.
    def widths(bins: int) -> np.ndarray:
        width = (hi_h - lo_h) / bins
        return np.where(width > 0, width, 1.0)

    bins = _MIN_BINS
    width = widths(bins)
    hist = _histogram(values, lo_h, width, bins, joint, xp)
    coarse = [fit(hist, width, bins, ch, None) for ch in range(num_ch)]
    # The coarse variance includes the bins' w²/12, so it is never zero.
    var_axis = np.array([np.exp(f[0][1]) for f in coarse]) / (1 if real else 2)
    per_sigma = _BINS_PER_SIGMA_2D if joint else _BINS_PER_SIGMA_1D
    needed = np.ceil(per_sigma * (hi_h - lo_h) / np.sqrt(var_axis))
    fine_bins = int(np.clip(np.max(needed), _MIN_BINS, max_bins))
    if fine_bins > bins:
        bins = fine_bins
        width = widths(bins)
        hist = _histogram(values, lo_h, width, bins, joint, xp)
        results = [fit(hist, width, bins, ch, coarse[ch][0]) for ch in range(num_ch)]
    else:
        results = coarse

    out = np.empty(num_ch)
    for ch, (theta, converged, cycles, args) in enumerate(results):
        g, var = np.exp(theta)
        # Sheppard's correction: the bins add w²/12 per real dimension.
        var = max(var - (1 if real else 2) * width[ch] ** 2 / 12.0, 0.0)
        out[ch] = var / (g**2 * es)
        if var == 0.0:
            # Noise below the resolution of the bins: the symbols lie on the
            # constellation, and the likelihood's curvature is not finite.
            continue
        error_db = _standard_error_db(theta, args)
        margin = _noise_alone_margin(theta, args)
        if (
            not converged
            or error_db > _MAX_STANDARD_ERROR_DB
            or margin < _MIN_LOGLIK_RATIO
        ):
            logger.warning(
                "%s: the blind SNR of channel %d is unreliable (standard error "
                "%.2f dB; Gaussian noise alone explains the symbols within %.1f "
                "nats of the fit; %s after %d cycles): the clusters overlap so "
                "far that a smaller gain with more noise explains them almost as "
                "well, as near or below 0 dB, or for a shaped constellation below "
                "its operating point.  Measure against a reference, or take the "
                "channel's Es/N0 from the spectrum (metrics.esn0).",
                name,
                ch,
                error_db,
                margin,
                "converged" if converged else "stopped",
                cycles,
            )
        elif logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "%s: blind fit of channel %d on %d bins in %d cycles, standard "
                "error %.3f dB, %.0f nats above noise alone.",
                name,
                ch,
                bins,
                cycles,
                error_db,
                margin,
            )
    return out
