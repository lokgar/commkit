"""Power, normalization and decibel conversions on NumPy/CuPy arrays.

:func:`rms`, :func:`normalize`, :func:`db_to_linear` and
:func:`linear_to_db`.  Also the private helpers shared by the DSP modules:
the FFT size ``_next_pow2``, the data-aided gain ``_data_aided_gain`` of
the metrics and :func:`~commkit.equalization.estimate_gain`, the linear trend (``_linear_trend_slope``,
``_remove_linear_trend``) and the
phase rotations ``_unit_phasor`` (``exp(j·phase)`` in a chosen precision),
``_phasor`` and ``_derotate`` (``x·exp(-j·phase)`` in the precision of
``x``).
"""

import functools
from typing import Any, overload

import numpy as np
lazy import cupy as cp

from . import _fft
from .backend import ArrayType, dispatch
from .logger import logger

__all__ = ["db_to_linear", "linear_to_db", "normalize", "rms"]

# ---------------------------------------------------------------------------
# Power / normalization
# ---------------------------------------------------------------------------


def rms(x: ArrayType, *, axis: int | None = None, keepdims: bool = False) -> ArrayType:
    """Root-mean-square value ``sqrt(E[|x|²])`` of an array.

    Parameters
    ----------
    x : array_like
        Input array.
    axis : int, optional
        Axis to reduce; ``None`` reduces the whole array.
    keepdims : bool, default False
        Keep the reduced axis as a dimension of size one.

    Returns
    -------
    ndarray
        The RMS in the real precision of ``x``, on its device (0-d without
        ``axis``).
    """
    x, xp, _ = dispatch(x)
    # RMS = ||x||₂ / √N  ->  linalg.norm routes through BLAS (DZNRM2/SNRM2),
    # eliminating the abs(x)**2 and mean() intermediate allocations.
    n = x.size if axis is None else x.shape[axis]
    # xp.sqrt(Python int) returns float64; cast n to x's real dtype so that
    # float32 norms are not silently promoted to float64.
    return xp.linalg.norm(x, axis=axis, keepdims=keepdims) / xp.sqrt(
        xp.asarray(n, dtype=x.real.dtype)
    )


def normalize(
    x: ArrayType,
    *,
    mode: str = "unity_gain",
    axis: int | None = None,
    sps: float = 1,
) -> ArrayType:
    """Scale an array to unit gain, energy, peak or power.

    Parameters
    ----------
    x : array_like
        Signal or filter taps.
    mode : {"unity_gain", "unit_energy", "peak", "average_power", "symbol_power", "dac_peak"}, default "unity_gain"
        Quantity set to 1:

        - ``"unity_gain"``: the sum of the elements, the DC gain of filter
          taps.  A filter normalized this way keeps signal levels.
        - ``"unit_energy"``: the energy ``sum(|x|²)``, as for pulse-shaping
          and matched-filter taps, which then keep the noise power.
        - ``"peak"``: the largest magnitude ``max |x[n]|``.  The bound is
          invariant under unit-magnitude operations (frequency shifts, phase
          rotations), so it survives the rest of a DSP chain.
        - ``"average_power"``: the mean sample power ``E[|x|²]``, for symbols
          at one sample per symbol.  Do not use it on an oversampled
          waveform: with unit-energy pulse taps its natural sample power is
          ``1/sps``, and this mode would scale it up by ``√sps``.
        - ``"symbol_power"``: the symbol energy ``sps·E[|x|²]``, the library's
          invariant ``E[|x|²] = 1/sps``.  Every pulse shape then ends at the
          same power, and ``apply_awgn`` can take ``Es = 1``.  Equal to
          ``"average_power"`` at ``sps=1``.
        - ``"dac_peak"``: the larger of the I and Q peaks,
          ``max(max |Re x|, max |Im x|)``.  It keeps the I/Q ratio and uses
          the full DAC range whatever the constellation's orientation; with
          ``"peak"``, square QAM, whose largest points sit at 45°, reaches only
          ``1/√2`` on each axis.  Normalize frame sections (preamble, body)
          separately to give each the full range.
    axis : int, optional
        Axis along which the factor is computed, so each slice is normalized
        separately.  By default the whole array shares one factor.
    sps : float, default 1
        Samples per symbol, used by ``"symbol_power"`` only.

    Returns
    -------
    ndarray
        The normalized array, same dtype and device.  An all-zero slice stays
        zero.
    """
    logger.debug("Normalizing array (mode: %s, axis=%s, sps=%s).", mode, axis, sps)
    x, xp, _ = dispatch(x)

    keepdims = axis is not None

    if mode == "unity_gain":
        norm_factor = xp.sum(x, axis=axis, keepdims=keepdims)

    elif mode == "unit_energy":
        # BLAS (D/DZNRM2, cuBLAS) scales against overflow and allocates no |x|².
        norm_factor = xp.linalg.norm(x, axis=axis, keepdims=keepdims)

    elif mode == "peak":
        # The magnitude, not the I/Q components: the bound then survives
        # rotations and frequency shifts, where per-component peaks reach √2.
        norm_factor = xp.max(xp.abs(x), axis=axis, keepdims=keepdims)

    elif mode == "average_power":
        norm_factor = rms(x, axis=axis, keepdims=keepdims)

    elif mode == "symbol_power":
        # A Python float would do, but sps may be a NumPy scalar (NEP 50).
        norm_factor = rms(x, axis=axis, keepdims=keepdims) * xp.asarray(
            sps**0.5, dtype=x.real.dtype
        )

    elif mode == "dac_peak":
        norm_factor = xp.maximum(
            xp.max(xp.abs(x.real), axis=axis, keepdims=keepdims),
            xp.max(xp.abs(x.imag), axis=axis, keepdims=keepdims),
        )

    else:
        raise ValueError(f"Unknown normalization mode: {mode}")

    # Masked on device (no data-dependent branch, no sync); ones_like keeps
    # the factor's precision.
    is_zero = norm_factor == 0
    result = x / xp.where(is_zero, xp.ones_like(norm_factor), norm_factor)
    # A zero factor means an all-zero slice, which 0 / 1 keeps at zero, except
    # for "unity_gain", where a non-zero slice can sum to zero.
    if mode == "unity_gain":
        result = xp.where(is_zero, xp.zeros((), dtype=x.dtype), result)
    return result


# ---------------------------------------------------------------------------
# dB <-> linear ratio conversion
# ---------------------------------------------------------------------------


@overload
def db_to_linear(db: float, *, power: bool = True) -> float: ...
@overload
def db_to_linear(db: ArrayType, *, power: bool = True) -> ArrayType: ...
def db_to_linear(db: ArrayType | float, *, power: bool = True) -> ArrayType | float:
    """Convert decibels to a linear ratio.

    ``power=True`` uses the power convention ``10**(db/10)``, for Es/N0 or
    an SNR.  ``power=False`` uses the amplitude convention ``10**(db/20)``,
    for a gain applied to field samples, such as an I/Q gain imbalance or a
    pilot-tone gain.  The wrong convention squares or square-roots the
    result, so check which quantity a ``_db`` parameter describes.

    Parameters
    ----------
    db : array_like or float
        Value in decibels.
    power : bool, default True
        Power (``10**(db/10)``) or amplitude (``10**(db/20)``) convention.

    Returns
    -------
    ndarray or float
        The linear ratio, same type as ``db``.
    """
    exponent = 10.0 if power else 20.0
    if isinstance(db, int | float | np.integer | np.floating):
        return float(10.0 ** (float(db) / exponent))
    x, _, _ = dispatch(db)
    return 10.0 ** (x / exponent)


def linear_to_db(x: ArrayType, *, power: bool = True) -> ArrayType:
    """Convert a linear ratio to decibels, the inverse of :func:`db_to_linear`.

    ``power=True`` uses the power convention ``10·log10(x)``, for an SNR.
    ``power=False`` uses the amplitude convention ``20·log10(x)``, for an
    amplitude ratio such as the EVM.  Zero maps to ``-inf`` and negative
    values to ``nan``, without a RuntimeWarning; guard the input if another
    policy is needed.

    Parameters
    ----------
    x : array_like
        Linear ratio.
    power : bool, default True
        Power (10·log10) or amplitude (20·log10) convention.

    Returns
    -------
    ndarray
        Value in decibels, same shape and device as ``x``.
    """
    x, xp, _ = dispatch(x)
    factor = 10.0 if power else 20.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return factor * xp.log10(x)


# ---------------------------------------------------------------------------
# Data-aided gain, shared by the metrics and equalization.estimate_gain
# ---------------------------------------------------------------------------


def _data_aided_gain(
    rx: ArrayType,
    tx: ArrayType,
    xp: Any,
    tx_power: ArrayType | None = None,
    *,
    correlation: ArrayType | None = None,
    dtype: Any = None,
) -> ArrayType:
    """The data-aided gain ``g = |<r s*>| / <|s|^2>`` per channel, ``(..., 1)``.

    ``g`` is the amplitude of the symbols in ``rx`` relative to ``tx`` (the
    transmittance), so ``rx / g`` is on the scale of ``tx`` whatever the
    noise: AWGN is uncorrelated with ``s`` and leaves ``<r s*>`` unbiased,
    while normalizing to unit total power shrinks the symbols by
    ``1/sqrt(1 + 1/SNR)``.  Only the magnitude is used: a rotation, ``pi``
    included, stays visible.  A channel without reference power or
    correlation gets ``g = 1``.  ``tx_power`` is ``<|s|^2>`` and
    ``correlation`` ``<r s*>`` (complex128), both ``(..., 1)``, when the
    caller has them.  Accumulated in double precision, returned in ``dtype``
    (default: the real precision of ``rx``).
    """
    if correlation is None:
        correlation = xp.mean(
            rx * xp.conj(tx), axis=-1, keepdims=True, dtype=xp.complex128
        )
    num = xp.abs(correlation)
    den = (
        xp.mean(xp.abs(tx) ** 2, axis=-1, keepdims=True, dtype=xp.float64)
        if tx_power is None
        else tx_power
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        g = num / den
    out = rx.real.dtype if dtype is None else dtype
    return xp.where((den > 0) & (g > 0), g, 1.0).astype(out)


# Smallest kurtosis gap between the noise and the constellation for which the
# moment estimate of the signal power is used: its spread grows as 1/gap,
# about 6x that of uniform QAM (gap 0.6-0.7) at this limit.
_MOMENT_GAP = 0.1


# Samples per segment of the two-stage moment reduction on the GPU.
_MOMENT_SEGMENT = 4096


@functools.cache
def _cupy_moment_sums(complex_input: bool) -> Any:
    """Fused CuPy reduction of ``(Σ|x|², Σ|x|⁴)`` in one pass.

    The two float64 sums travel as the real and imaginary parts of one
    ``complex<double>`` accumulator, since a reduction has one output: one
    read of the record, no ``|x|²`` temporary and no float64 copy of it.
    """
    # The input is named z: CuPy substitutes parameter names textually, and
    # x would also match inside "complex".
    power = "(double)norm(z)" if complex_input else "(double)z * (double)z"
    return cp.ReductionKernel(
        "T z",
        "complex128 y",
        f"complex<double>({power}, {power} * {power})",
        "a + b",
        "y = a",
        "complex<double>(0, 0)",
        "commkit_moment_sums",
    )


def _moments(x: ArrayType, xp: Any) -> tuple[ArrayType, ArrayType]:
    """``(M2, M4) = (<|x|²>, <|x|⁴>)`` per channel, ``(..., 1)`` float64 on
    the device of ``x``, accumulated in double precision."""
    if xp is not np:
        kernel = _cupy_moment_sums(bool(xp.iscomplexobj(x)))
        n = x.shape[-1]
        # A reduction runs one thread block per output, so one long channel
        # would reduce almost serially (2.2 ms for 2 x 2^20 samples): reduce
        # segments of about _MOMENT_SEGMENT samples first, then their sums
        # (0.14 ms), the remainder separately.
        segments = n // _MOMENT_SEGMENT
        if segments < 2:
            sums = kernel(x, axis=-1, keepdims=True)
        else:
            length = n // segments
            head = x[..., : segments * length].reshape(*x.shape[:-1], segments, length)
            sums = kernel(head, axis=-1).sum(axis=-1, keepdims=True)
            if segments * length < n:
                sums = sums + kernel(
                    x[..., segments * length :], axis=-1, keepdims=True
                )
        return sums.real / n, sums.imag / n
    p = xp.abs(x) ** 2
    m2 = xp.mean(p, axis=-1, keepdims=True, dtype=xp.float64)
    return m2, xp.mean(p * p, axis=-1, keepdims=True, dtype=xp.float64)


@functools.cache
def _cupy_moment_gain() -> Any:
    """Fused CuPy kernel of :func:`_moment_gain`: one launch instead of about
    eight on a ``(C, 1)`` array, which dominate on short records."""
    return cp.ElementwiseKernel(
        "float64 m2, float64 m4, float64 noise_kurtosis, float64 gap, "
        "float64 power, bool moments",
        "G g",
        """
        double s = m2;
        if (moments) {
            double v = noise_kurtosis * m2 * m2 - m4;
            double est = v > 0.0 ? sqrt(v / gap) : 0.0;
            s = est > 0.0 ? min(est, m2) : m2;
        }
        double gain = sqrt(s / power);
        g = gain > 0.0 ? (G)gain : (G)1.0;
        """,
        "commkit_moment_gain",
    )


def _moment_gain(
    m2: ArrayType,
    m4: ArrayType,
    xp: Any,
    kurtosis: float,
    power: float,
    complex_input: bool,
    dtype: Any = np.float64,
) -> ArrayType:
    """The blind gain per channel, in ``dtype``, from the moments ``M2``,
    ``M4`` (float64): see :func:`_blind_gain`."""
    noise_kurtosis = 2.0 if complex_input else 3.0
    gap = noise_kurtosis - kurtosis
    moments = gap >= _MOMENT_GAP
    if xp is not np:
        out = xp.empty(m2.shape, dtype=dtype)
        return _cupy_moment_gain()(
            m2, m4, noise_kurtosis, gap, float(power), moments, out
        )
    s = m2
    if moments:
        s = xp.sqrt(xp.maximum(noise_kurtosis * m2**2 - m4, 0.0) / gap)
        s = xp.where(s > 0, xp.minimum(s, m2), m2)
    g = xp.sqrt(s / power)
    return xp.where(g > 0, g, 1.0).astype(dtype)


def _blind_gain(
    x: ArrayType,
    xp: Any,
    kurtosis: float,
    power: float,
    *,
    dtype: Any = None,
) -> ArrayType:
    """The blind gain ``g`` per channel, ``(..., 1)``: ``x / g`` is on the
    scale of a constellation of ``kurtosis = E|s|^4 / E^2|s|^2`` and
    ``power = E|s|^2``.

    The moment (M2M4) estimate of the signal power ``S = g^2 power``: with
    ``M_k = <|x|^k>`` and Gaussian noise of kurtosis ``k_n`` (2 complex, 3
    real), ``k_n M2^2 - M4 = (k_n - kurtosis) S^2`` whatever the noise power.
    It needs no decision and no phase, so it holds before carrier recovery
    and under a frequency offset, and is unbiased at any SNR; normalizing to
    unit power instead counts the noise as signal and shrinks the symbols by
    ``1/sqrt(1 + 1/SNR)``.  Near-Gaussian constellations (shaped QAM at
    middle entropies, ``kurtosis`` within ``_MOMENT_GAP`` of ``k_n``) carry
    no moment contrast and get the power normalization's gain.  ``S`` is
    clipped to ``[0, M2]``; a channel whose estimate is 0 (no detectable
    signal) or that has no power keeps the power normalization's gain, or
    ``g = 1``.  Accumulated in double precision in one pass over ``x`` (a
    fused reduction on the GPU), returned in ``dtype`` (default: the real
    precision of ``x``).
    """
    m2, m4 = _moments(x, xp)
    out = x.real.dtype if dtype is None else dtype
    return _moment_gain(m2, m4, xp, kurtosis, power, bool(xp.iscomplexobj(x)), out)


# ---------------------------------------------------------------------------
# Linear trend (least-squares slope), shared by frequency, recovery and analysis
# ---------------------------------------------------------------------------


def _next_pow2(n: int) -> int:
    """Smallest power of two ``>= n``, for an integer ``n >= 1`` (exact)."""
    return 1 << (n - 1).bit_length()


def _centered_axis(n: int, x: Any, xp: Any) -> tuple[ArrayType, ArrayType]:
    """Mean-removed abscissa and its sum of squares, as device arrays."""
    if x is None:
        # Analytic form for x = arange(n): Σ(i - (n-1)/2)² = n(n²-1)/12, which
        # avoids a reduction and is exact in float64 for realistic record
        # lengths (n < 2⁵², well inside the mantissa).
        xc = xp.arange(n, dtype=xp.float64) - 0.5 * (n - 1)
        denom = xp.asarray(n * (n * n - 1.0) / 12.0, dtype=xp.float64)
    else:
        x_arr = xp.asarray(x, dtype=xp.float64)
        xc = x_arr - xp.mean(x_arr)
        denom = xp.sum(xc * xc)
    # Guard n == 1 (or a degenerate axis) without a host sync on the value.
    return xc, xp.where(denom > 0.0, denom, xp.ones_like(denom))


def _linear_trend_slope(y: ArrayType, *, x: Any = None, xp: Any = None) -> ArrayType:
    r"""Per-channel least-squares slope of a phase (or any) record.

    Ordinary least squares on the centered normal equations,

    .. math:: \hat{a} = \frac{\sum_k (x_k - \bar{x})(y_k - \bar{y})}
                             {\sum_k (x_k - \bar{x})^2},

    evaluated for every channel in one vectorized pass and returned on the
    input's device, without host synchronization, so the caller decides when
    (and whether) to transfer.

    Parameters
    ----------
    y : array_like
        Record to fit, ``(C, N)`` with the fit axis last (promote SISO with
        :func:`as_2d` first).
    x : array_like, optional
        Abscissa, ``(N,)``.  Defaults to the sample index ``arange(N)``, so the
        slope is then in *units of y per sample*.  Pass a time axis in seconds
        to get a slope per second, for example at non-uniform pilot positions.
    xp : module, optional
        Array module; inferred from ``y`` when omitted.

    Returns
    -------
    ndarray
        Slope per channel, ``(C,)``, ``float64``, on the input's device.
    """
    if xp is None:
        y, xp, _ = dispatch(y)
    n = y.shape[-1]
    xc, denom = _centered_axis(n, x, xp)
    # Subtracting the per-channel mean is mathematically redundant (xc is
    # already centered) but keeps the products small when the record carries a
    # large constant offset - phase trajectories routinely do.
    yc = y - xp.mean(y, axis=-1, keepdims=True)
    return xp.sum(yc * xc, axis=-1) / denom


def _remove_linear_trend(y: ArrayType, *, x: Any = None) -> tuple[ArrayType, ArrayType]:
    r"""Remove the per-channel least-squares linear trend, preserving the mean.

    On an unwrapped phase record the linear term *is* the mean frequency
    offset, so this is the canonical "strip the residual FOE, keep the phase
    fluctuation" step shared by the pilot-tone recovery and the DSH
    fine-frequency stage.  Only the slope term is subtracted, so the mean phase
    (and hence any constant offset) survives.

    Parameters
    ----------
    y : array_like
        Record to detrend, ``(C, N)`` with time on the last axis.
    x : array_like, optional
        Abscissa, ``(N,)``; defaults to the sample index (slope per sample).

    Returns
    -------
    detrended : ndarray
        ``y`` minus the fitted slope term, ``float64``, on the input's device.
    slope : ndarray
        Fitted slope per channel, ``(C,)``, in units of ``y`` per unit of
        ``x`` (per sample by default).
    """
    y, xp, _ = dispatch(y)
    slope = _linear_trend_slope(y, x=x, xp=xp)
    xc, _ = _centered_axis(y.shape[-1], x, xp)
    return y - slope[..., None] * xc[None, :], slope


# ---------------------------------------------------------------------------
# Phase rotation (private, shared)
# ---------------------------------------------------------------------------


def _unit_phasor(phase: ArrayType, dtype: Any, xp: Any) -> ArrayType:
    """``exp(j·phase)`` as ``dtype``, from a real cos and sin.

    Several times faster than a complex exponential on the CPU; on the GPU
    the complex exponential is one kernel and gives the same values.
    ``phase`` keeps its own precision for the cos and sin; wrap large phases
    first if that is float32.
    """
    if xp is not np:
        return xp.exp(1j * phase).astype(dtype, copy=False)
    h = xp.empty(phase.shape, dtype=dtype)
    h.real = xp.cos(phase)
    h.imag = xp.sin(phase)
    return h


def _phasor(phase: ArrayType, dtype: Any, xp: Any) -> ArrayType:
    """``exp(j·phase)`` as complex ``dtype`` for a float64 ``phase`` of any size.

    The phase is wrapped to ``[-π, π]`` in float64, then the cos and sin run
    in the real precision of ``dtype`` (no float64 trigonometry for a
    complex64 result).
    """
    two_pi = 2.0 * np.pi
    wrapped = phase - xp.round(phase / two_pi) * two_pi
    real = np.empty(0, dtype).real.dtype
    return _unit_phasor(wrapped.astype(real, copy=False), dtype, xp)


@functools.cache
def _cupy_derotate() -> Any:
    """Fused CuPy kernel of ``s · exp(-j·wrap(φ))``.

    The float64 wrap, the float32 sin and cos and the complex product in one
    pass, instead of about 7 ufunc passes.
    """
    return cp.ElementwiseKernel(
        "complex64 s, float64 phi",
        "complex64 out",
        """
        double w = phi - rint(phi * 0.15915494309189535) * 6.283185307179586;
        float sw, cw;
        sincosf((float)w, &sw, &cw);
        out = s * complex<float>(cw, -sw);
        """,
        "commkit_phase_rotate",
    )


def _fractional_delay(x: ArrayType, delay: Any) -> ArrayType:
    """``x(n - delay)`` along the last axis by a linear phase on its spectrum.

    Circular (one period), ``delay`` in samples, any real value, broadcasting
    against ``x`` without its last axis (a scalar, or ``(C, 1)`` per
    channel).  Real ``x`` stays real through the half spectrum; the phase is
    float64 and the data keeps the FFT's precision of ``x``.
    """
    x, xp, _ = dispatch(x)
    n = x.shape[-1]
    if x.dtype.kind == "c":
        phase = 2.0 * np.pi * xp.fft.fftfreq(n, d=1.0) * delay
        return _fft.ifft(_derotate(_fft.fft(x, axis=-1), phase), axis=-1)
    phase = 2.0 * np.pi * xp.fft.rfftfreq(n, d=1.0) * delay
    return _fft.irfft(_derotate(_fft.rfft(x, axis=-1), phase), n=n, axis=-1)


def _derotate(x: ArrayType, phase: Any) -> ArrayType:
    """``x · exp(-j·phase)`` in the precision of ``x``.

    ``phase`` (radians, broadcasting against ``x``, unbounded) is wrapped to
    ``[-π, π]`` in float64, then the phasor is built in the real precision
    of ``x``: complex64 data is never promoted, complex128 keeps double
    precision.  Real ``x`` gives the matching complex type.
    """
    x, xp, _ = dispatch(x)
    phi = xp.asarray(phase, dtype=xp.float64)
    if xp is not np and x.dtype == xp.complex64:
        return _cupy_derotate()(x, phi)
    return x * _phasor(-phi, np.result_type(x.dtype, np.complex64), xp)
