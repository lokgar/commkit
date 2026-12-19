"""Carrier frequency offset estimation and correction.

:func:`estimate_frequency_offset` measures the offset with the estimator its
method object chooses: :class:`MthPower` (blind, the spectral peak of the
M-th power), :class:`MengaliMorelli` (blind, multi-lag autocorrelation),
:class:`PilotSlope` (the phase slope of known symbols) or
:class:`SpectralPeak` (a CW pilot tone).  A ``block_size`` on any method but
``PilotSlope`` tracks a time-varying offset.  The estimate is a
:class:`FrequencyOffsetEstimate`, as the subclass holding the method's
diagnostics (:class:`MthPowerEstimate`, :class:`MengaliMorelliEstimate`,
:class:`PilotSlopeEstimate`, :class:`BlockwiseFrequencyEstimate`);
:func:`correct_frequency_offset` removes an estimate, an offset in Hz, or
what a method estimates.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
lazy import cupyx.scipy.interpolate
lazy import scipy.interpolate

from . import _fft
from ._array import (
    as_2d,
    broadcast_channels,
    freeze_host,
    require_finite,
    require_int,
    require_integer_sps,
    restore_1d,
)
from ._peaks import parabolic_peak_offset
from ._value import _Record, _Value
from .backend import ArrayType, _to_host, dispatch, to_device
from .core._signal_input import S, SignalInput
from .core.signal import Signal
from .logger import logger
from .math import _derotate, _linear_trend_slope, _next_pow2
lazy from . import _numba_frequency

__all__ = [
    "BlockwiseFrequencyEstimate",
    "FrequencyOffsetEstimate",
    "MengaliMorelli",
    "MengaliMorelliEstimate",
    "MthPower",
    "MthPowerEstimate",
    "PilotSlope",
    "PilotSlopeEstimate",
    "SpectralPeak",
    "correct_frequency_offset",
    "estimate_frequency_offset",
]


# -----------------------------------------------------------------------------
# METHOD OBJECTS
# -----------------------------------------------------------------------------
# One frozen object per estimation method.  ``block_size`` turns any of
# the blind methods into a blockwise tracker: every block of every channel is
# estimated in one batched call, and ``correct_frequency_offset`` interpolates
# the block estimates (PCHIP) into a phase trajectory.


def _check_blocks(block_size: int | None, overlap: float) -> None:
    if block_size is not None:
        require_int(block_size, "block_size", low=4)
    if not 0.0 <= require_finite(overlap, "overlap") < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}.")


@dataclass(frozen=True)
class MthPower:
    """Blind M-th power spectral estimator.

    Raising the samples to the power ``M`` removes the modulation and leaves a
    tone at ``M·Δf``; its spectral peak is refined by sub-bin interpolation.
    Lock range ``±fs/(2M)``.

    Parameters
    ----------
    power : int, optional
        ``M``.  Defaults to the constellation's rotational symmetry (4 for
        QAM, M for M-PSK, 2 for bipolar PAM).
    search_range : (float, float), optional
        ``(f_min, f_max)`` in Hz to search, mapped to ``[M·f_min, M·f_max]``.
    nfft : int, optional
        FFT size; defaults to the next power of 2 of the record (or block).
    interpolation : {"jacobsen", "parabolic"}, default "jacobsen"
        Sub-bin interpolation: Jacobsen's complex three-bin estimator (unbiased
        for a rectangular window) or a parabola through the magnitudes.
    block_size : int, optional
        Estimate per block of this many samples (blockwise tracking).
    overlap : float, default 0.5
        Fractional overlap of consecutive blocks, in ``[0, 1)``.

    Notes
    -----
    For a ``(C, N)`` record the channel magnitude spectra are summed to find
    one shared peak bin, then each channel is refined at that bin.  With
    ``block_size`` every block and channel is searched on its own.
    """

    power: int | None = None
    search_range: tuple[float, float] | None = None
    nfft: int | None = None
    interpolation: str = "jacobsen"
    block_size: int | None = None
    overlap: float = 0.5

    def __post_init__(self) -> None:
        if self.power is not None:
            require_int(self.power, "power", low=1)
        if self.nfft is not None:
            require_int(self.nfft, "nfft", low=1)
        if self.search_range is not None:
            if len(self.search_range) != 2:
                raise ValueError(
                    f"search_range must be a (low, high) pair, got {self.search_range!r}."
                )
            lo = require_finite(self.search_range[0], "search_range[0]")
            hi = require_finite(self.search_range[1], "search_range[1]")
            if not lo < hi:
                raise ValueError(
                    f"search_range must satisfy low < high, got {self.search_range!r}."
                )
        if self.interpolation not in ("jacobsen", "parabolic"):
            raise ValueError(
                f"interpolation must be 'jacobsen' or 'parabolic', got "
                f"{self.interpolation!r}."
            )
        _check_blocks(self.block_size, self.overlap)


@dataclass(frozen=True)
class MengaliMorelli:
    """Mengali-Morelli multi-lag autocorrelation estimator.

    Combines the autocorrelation phase at lags ``1 .. L`` with MVUE weights
    ``m²|R[m]|²`` after bootstrapping the phase from lag 1; Cramér-Rao
    efficient with a lock range of ``±fs/(2M)``.

    Parameters
    ----------
    power : int, optional
        ``M`` for blind pre-processing ``x^M``.  Defaults to the
        constellation's rotational symmetry, or 1 (a constant-envelope or
        already derotated signal) when there is no constellation.  For the
        data-aided form, pass ``x * conj(known)`` with ``power=1``.
    max_lag : int, optional
        ``L``; defaults to ``N // 4``, clamped to ``[1, N // 2]``.
    block_size : int, optional
        Estimate per block of this many samples (blockwise tracking).
    overlap : float, default 0.5
        Fractional overlap of consecutive blocks, in ``[0, 1)``.

    Notes
    -----
    The autocorrelation is computed on the samples' device.  The bootstrap
    over the lags is a sequential recursion (each lag is unwrapped against
    the estimate of the lags before it), run by a Numba kernel on the
    host: GPU input copies the ``(R, L)`` autocorrelation, one row per
    channel (and per block with ``block_size``), to the host once per call.
    """

    power: int | None = None
    max_lag: int | None = None
    block_size: int | None = None
    overlap: float = 0.5

    def __post_init__(self) -> None:
        if self.power is not None:
            require_int(self.power, "power", low=1)
        if self.max_lag is not None:
            require_int(self.max_lag, "max_lag", low=1)
        _check_blocks(self.block_size, self.overlap)


@dataclass(frozen=True, eq=False)
class PilotSlope(_Value):
    """Least-squares phase slope of known pilot symbols.

    The pilot phase ``angle(r · conj(s))`` is unwrapped and fitted with a
    line (optionally weighted by ``|r|²``); its slope is ``2π·Δf``.  Lock
    range ``±fs/(2·max_gap)`` for the largest gap between pilot indices.

    Parameters
    ----------
    indices : array_like of int
        Sample indices of the pilots, increasing, ``(P,)``.
    values : array_like
        Transmitted pilot symbols, ``(P,)`` shared or ``(C, P)`` per channel.
    snr_weighted : bool, default True
        Weight each pilot by its received power (WLSQ) instead of plain OLS.
    """

    indices: np.ndarray
    values: np.ndarray
    snr_weighted: bool = True

    def __post_init__(self) -> None:
        indices = freeze_host(self, "indices", self.indices, np.intp)
        values = freeze_host(self, "values", self.values)
        if indices.ndim != 1 or indices.size < 2:
            raise ValueError("indices must be 1-D with at least two pilots.")
        if np.any(np.diff(indices) <= 0):
            raise ValueError("indices must be strictly increasing.")
        if values.shape[-1] != indices.size or values.ndim not in (1, 2):
            raise ValueError(
                f"values must have shape (P,) or (C, P) with P={indices.size}, "
                f"got {values.shape}."
            )

    @classmethod
    def from_frame(
        cls,
        frame: Any,
        *,
        sps: int = 1,
        include_preamble: bool = True,
        snr_weighted: bool = True,
    ) -> PilotSlope:
        """The pilots of a ``SingleCarrierFrame``.

        Parameters
        ----------
        frame : SingleCarrierFrame
            A frame with pilots.
        sps : int, default 1
            Samples per symbol of the record to estimate on: the pilot of
            symbol ``k`` is sample ``k * sps``, the symbol-centered phase of
            a matched-filtered, timing-corrected record.
        include_preamble : bool, default True
            Count from the frame start (the preamble's first symbol, as after
            ``correct_timing(mode="slice")``); ``False`` counts from the end
            of the preamble.
        snr_weighted : bool, default True
            As for the constructor.

        Returns
        -------
        PilotSlope

        Raises
        ------
        ValueError
            If the frame has no pilots.
        """
        sps = require_integer_sps(sps, "PilotSlope.from_frame()")
        if frame.pilot_symbols is None:
            raise ValueError("PilotSlope.from_frame(): the frame has no pilots.")
        indices = frame.pilot_indices(include_preamble=include_preamble)
        return cls(indices * sps, np.asarray(frame.pilot_symbols), snr_weighted)


@dataclass(frozen=True)
class SpectralPeak:
    """Frequency of the spectral peak: a CW pilot (bias) tone, no nonlinearity.

    Finds the spectral peak, optionally inside ``target_frequency ±
    search_band``, and refines it by a log-parabolic fit of the three bins
    around it.  No nonlinearity is applied, so the result is independent of
    the modulation.

    Parameters
    ----------
    target_frequency : float, optional
        Center of the search window in Hz; give it with ``search_band``.
    search_band : float, optional
        Half-width of the search window in Hz.
    block_size : int, optional
        Estimate per block of this many samples (blockwise tracking).
    overlap : float, default 0.5
        Fractional overlap of consecutive blocks, in ``[0, 1)``.
    """

    target_frequency: float | None = None
    search_band: float | None = None
    block_size: int | None = None
    overlap: float = 0.5

    def __post_init__(self) -> None:
        for name in ("target_frequency", "search_band"):
            value = getattr(self, name)
            if value is not None:
                require_finite(value, name)
        if (self.target_frequency is None) != (self.search_band is None):
            raise ValueError(
                "target_frequency and search_band must both be given or both omitted."
            )
        if self.search_band is not None:
            require_finite(self.search_band, "search_band", low=0.0)
        _check_blocks(self.block_size, self.overlap)


FrequencyMethod = MthPower | MengaliMorelli | PilotSlope | SpectralPeak


# -----------------------------------------------------------------------------
# ESTIMATE
# -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FrequencyOffsetEstimate(_Record):
    """Result of :func:`estimate_frequency_offset`: the result of
    ``SpectralPeak``, and the fields every method gives.

    The constructor takes the same fields.  The other methods return a
    subclass with their diagnostics: :class:`MthPowerEstimate`,
    :class:`MengaliMorelliEstimate`, :class:`PilotSlopeEstimate`, and
    :class:`BlockwiseFrequencyEstimate` for any method with a
    ``block_size``.  Per-channel fields follow the rank rule (0-d for
    ``(N,)`` input, ``(C,)`` for ``(C, N)``) and stay on the input's device.

    Attributes
    ----------
    value : ndarray
        Frequency offset in Hz (the mean of the block estimates for a
        blockwise method).
    weights : ndarray
        Per-channel reliability weights used by :meth:`combined` (peak
        magnitude, autocorrelation energy or pilot power).
    sampling_rate : float
        Sampling rate in Hz of the samples the estimate was made from (the
        axis of its diagnostics; the correction reads the rate of the
        samples it corrects).
    """

    value: ArrayType
    weights: ArrayType
    sampling_rate: float

    def combined(self) -> FrequencyOffsetEstimate:
        """One estimate for all channels: the weighted mean over channels.

        For channels that share one laser (polarization diversity).  The
        result is 0-d and is applied to every channel by
        :func:`correct_frequency_offset`; the per-channel diagnostics are
        dropped (a blockwise estimate keeps its combined blocks).
        """
        _, xp, _ = dispatch(self.value)
        if self.value.ndim == 0:
            return self
        w = self.weights / xp.sum(self.weights)
        return FrequencyOffsetEstimate(
            value=xp.sum(w * self.value),
            weights=xp.sum(self.weights),
            sampling_rate=self.sampling_rate,
        )


@dataclass(frozen=True, eq=False)
class MthPowerEstimate(FrequencyOffsetEstimate):
    """Result of :class:`MthPower`.

    The constructor takes the same fields: those of
    :class:`FrequencyOffsetEstimate`, then the attributes below.

    Attributes
    ----------
    power : int
        Exponent ``M`` used.
    spectrum : ndarray
        ``|FFT((s x)^M)|`` over the bins of the search range (all ``nfft``
        bins without one), in ascending frequency, ``(K,)`` or ``(C, K)``;
        ``s`` is the power of two bringing the record's RMS nearest to 1
        (1 for a unit-power record), so ``x^M`` cannot overflow.
    spectrum_frequencies : numpy.ndarray
        The frequencies of ``spectrum``'s bins in Hz, ``(K,)``, ascending and
        evenly spaced (divide by ``power`` for ``Δf``).
    """

    power: int
    spectrum: ArrayType
    spectrum_frequencies: np.ndarray


@dataclass(frozen=True, eq=False)
class MengaliMorelliEstimate(FrequencyOffsetEstimate):
    """Result of :class:`MengaliMorelli`.

    The constructor takes the same fields: those of
    :class:`FrequencyOffsetEstimate`, then the attributes below.

    Attributes
    ----------
    power : int
        Exponent ``M`` used.
    autocorrelation : ndarray
        Unbiased autocorrelation at lags ``1 .. L`` (of ``(s x)^M`` for
        ``M > 1``, with the power-of-two ``s`` of ``MthPowerEstimate``).
    """

    power: int
    autocorrelation: ArrayType


@dataclass(frozen=True, eq=False)
class PilotSlopeEstimate(FrequencyOffsetEstimate):
    """Result of :class:`PilotSlope`.

    The constructor takes the same fields: those of
    :class:`FrequencyOffsetEstimate`, then the attributes below.

    Attributes
    ----------
    pilot_phase : ndarray
        Unwrapped pilot phase in radians, ``(P,)`` or ``(C, P)``.
    pilot_indices : numpy.ndarray
        The pilot sample indices.
    """

    pilot_phase: ArrayType
    pilot_indices: np.ndarray


@dataclass(frozen=True, eq=False)
class BlockwiseFrequencyEstimate(FrequencyOffsetEstimate):
    """Result of a method with a ``block_size``: a time-varying offset.

    The constructor takes the same fields: those of
    :class:`FrequencyOffsetEstimate`, then the attributes below.
    :func:`correct_frequency_offset` interpolates the blocks.

    Attributes
    ----------
    block_centers : numpy.ndarray
        Block center sample indices, ``(B,)``.
    block_values : ndarray
        Estimate per block in Hz, ``(B,)`` or ``(C, B)``.
    num_samples : int
        Length of the record the estimate was made from.
    """

    block_centers: np.ndarray
    block_values: ArrayType
    num_samples: int

    def combined(self) -> BlockwiseFrequencyEstimate:
        """One estimate for all channels, weighted over them.

        The weighted mean over channels of the value and of each block
        (``(B,)``).
        """
        _, xp, _ = dispatch(self.value)
        if self.value.ndim == 0:
            return self
        w = self.weights / xp.sum(self.weights)
        return BlockwiseFrequencyEstimate(
            value=xp.sum(w * self.value),
            weights=xp.sum(self.weights),
            sampling_rate=self.sampling_rate,
            block_centers=self.block_centers,
            block_values=xp.sum(w[:, None] * self.block_values, axis=0),
            num_samples=self.num_samples,
        )


# -----------------------------------------------------------------------------
# ESTIMATORS (rows of a (R, N) array; R = channels or blocks)
# -----------------------------------------------------------------------------
#
# Each takes ``(x, fs, method, constellation, shared_rows, was_1d)`` and returns
# its estimate.  ``shared_rows`` marks the channels of one record (static
# estimate: the method's subclass with its diagnostics, ``restore_1d`` applied);
# without it the rows are independent blocks and only the base class's value
# and weights are built, which the blockwise path reshapes.


def _resolve_power(power: int | None, constellation: Any, default: int | None) -> int:
    if power is not None:
        return int(power)
    if constellation is not None:
        m = int(constellation.rotational_symmetry)
        if m > 4:
            logger.debug(
                "M=%s-th power raises the noise variance by M²; prefer pilot-"
                "aided estimation for constellations with this symmetry.",
                m,
            )
        return m
    if default is None:
        raise ValueError(
            "The M-th power method needs power= or a constellation (from the "
            "Signal or constellation=)."
        )
    return default


def _unit_scaled(x: ArrayType, xp: Any) -> ArrayType:
    """``x`` times the power of two that brings its RMS nearest to 1.

    The M-th power of ADC counts or of a weak record overflows or underflows
    float32 (``1e10**4``, ``1e-12**4``); scaling by a power of two first is
    exact, common to all rows (the channel weights keep their ratios) and
    1 for a unit-power record, and stays on the device.
    """
    rms = xp.sqrt(xp.mean(xp.abs(x) ** 2))
    tiny = xp.finfo(x.real.dtype).tiny
    exponent = xp.round(xp.log2(xp.maximum(rms, tiny)))
    return x * xp.exp2(-exponent).astype(x.real.dtype)


def _mth_power(
    x: ArrayType,
    fs: float,
    method: MthPower,
    constellation: Any,
    shared_rows: bool,
    was_1d: bool,
) -> FrequencyOffsetEstimate:
    """M-th power estimate per row; rows share one peak bin if ``shared_rows``."""
    xp = dispatch(x)[1]
    R, N = x.shape
    if N < 8:
        raise ValueError(
            f"Signal too short for spectral FOE (N={N}). Minimum 8 samples required."
        )
    M = _resolve_power(method.power, constellation, None)
    nfft = method.nfft or _next_pow2(N)

    # In the samples' precision: complex128 changed no estimate by more than
    # 0.005 Hz (16-QAM, 2^16 symbols, 15 dB; the error itself is 726 Hz rms).
    x_m = _unit_scaled(x, xp) ** M

    X_m = _fft.fft(x_m, n=nfft, axis=-1)  # (R, nfft)
    mag = xp.abs(X_m)
    tone_lo = tone_hi = 0.0
    if method.search_range is not None:
        tone_lo = M * min(method.search_range)
        tone_hi = M * max(method.search_range)
        freqs = xp.fft.fftfreq(nfft, d=1.0 / fs)
        mask = (freqs >= tone_lo) & (freqs <= tone_hi)
        if not bool(xp.any(mask)):
            raise ValueError(
                f"search_range {method.search_range} Hz produces an empty search "
                f"window in the M={M} scaled spectrum."
            )
        mag = xp.where(mask[None, :], mag, xp.zeros_like(mag))

    if shared_rows:
        k_peak = xp.broadcast_to(xp.argmax(xp.sum(mag, axis=0)), (R,))
    else:
        k_peak = xp.argmax(mag, axis=-1)
    k_prev = (k_peak - 1) % nfft  # circular: correct at the Nyquist edge
    k_next = (k_peak + 1) % nfft
    rows = xp.arange(R)
    if method.interpolation == "jacobsen":
        L = min(N, nfft)
        X_km1 = X_m[rows, k_prev].astype(xp.complex128)
        X_k0 = X_m[rows, k_peak].astype(xp.complex128)
        X_kp1 = X_m[rows, k_next].astype(xp.complex128)
        if nfft <= 2:
            mu = xp.zeros(R, dtype=xp.float64)
        else:
            # Generalized zero-padded Candan-Jacobsen 3-bin estimator (arbitrary L <= nfft).
            c = np.exp(1j * np.pi * (L - 1) / nfft)
            Ym = X_km1 * np.conj(c)
            Y0 = X_k0
            Yp = X_kp1 * c
            num = math.sin(math.pi / nfft) * (Yp - Ym)
            den = (
                math.cos(math.pi / nfft) * (Ym + Yp)
                - 2.0 * math.cos(math.pi * L / nfft) * Y0
            )
            ok = xp.abs(den) > 1e-30
            safe_den = xp.where(ok, den, xp.ones_like(den))
            mu_raw = (nfft / math.pi) * xp.arctan((num / safe_den).real)
            mu = xp.clip(xp.where(ok, mu_raw, xp.zeros_like(mu_raw)), -0.5, 0.5)
    else:
        mu = parabolic_peak_offset(
            mag[rows, k_prev], mag[rows, k_peak], mag[rows, k_next], xp, log=False
        )
    # The peak bin's frequency, as fftfreq computes it: signed bin times fs/nfft.
    k_signed = xp.where(k_peak > (nfft - 1) // 2, k_peak - nfft, k_peak)
    f_bin = k_signed.astype(xp.float64) * (1.0 / (nfft * (1.0 / fs)))
    values = ((f_bin + mu * (fs / nfft)) / M).astype(xp.float64)
    weights = mag[rows, k_peak].astype(xp.float64)
    if not shared_rows:
        return FrequencyOffsetEstimate(values, weights, fs)
    # The diagnostic spectrum in ascending frequency, cut to the search range
    # (the mask zeroed every other bin), gathered on the device.
    f_sorted = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    lo, hi = 0, nfft
    if method.search_range is not None:
        lo = int(np.searchsorted(f_sorted, tone_lo, side="left"))
        hi = int(np.searchsorted(f_sorted, tone_hi, side="right"))
    bins = (xp.arange(lo, hi) + (nfft + 1) // 2) % nfft  # fftshift order
    values, weights, spectrum = restore_1d(was_1d, values, weights, mag[:, bins])
    return MthPowerEstimate(values, weights, fs, M, spectrum, f_sorted[lo:hi])


def _mengali_morelli(
    x: ArrayType,
    fs: float,
    method: MengaliMorelli,
    constellation: Any,
    shared_rows: bool,
    was_1d: bool,
) -> FrequencyOffsetEstimate:
    xp = dispatch(x)[1]
    R, N = x.shape
    if N < 2:
        raise ValueError(
            f"MengaliMorelli needs at least 2 samples for a lag-1 "
            f"autocorrelation, got N={N}."
        )
    M = _resolve_power(method.power, constellation, 1)
    y = _unit_scaled(x, xp) ** M if M > 1 else x
    L = method.max_lag if method.max_lag is not None else N // 4
    L = max(1, min(L, N // 2))

    # Autocorrelation at all lags 1..L via Wiener-Khinchin (2 FFTs), linear
    # because of the zero-padding to nfft >= N + L.
    nfft_r = _next_pow2(N + L)
    Y_r = _fft.fft(y, n=nfft_r, axis=-1)
    R_all = _fft.ifft(Y_r * xp.conj(Y_r), axis=-1)
    # Lags in the data's precision: a float64 array would promote the
    # quarter-record autocorrelation to complex128 (NEP 50).
    lags = xp.arange(1, L + 1, dtype=R_all.real.dtype)
    R_rows = R_all[:, 1 : L + 1] / (N - lags[None, :])  # unbiased, (R, L)

    # The bootstrap is a sequential scan over the lags; one transfer, then one
    # Numba call over all rows.
    R_np = _to_host(R_rows)
    amp = np.abs(R_np)
    values = _numba_frequency.mm_bootstrap(np.angle(R_np), amp, float(M), float(fs))
    values, weights = xp.asarray(values), xp.asarray(np.sum(amp**2, axis=-1))
    if not shared_rows:
        return FrequencyOffsetEstimate(values, weights, fs)
    values, weights, R_rows = restore_1d(was_1d, values, weights, R_rows)
    return MengaliMorelliEstimate(values, weights, fs, M, R_rows)


def _pilot_slope(
    x: ArrayType,
    fs: float,
    method: PilotSlope,
    constellation: Any,
    shared_rows: bool,
    was_1d: bool,
) -> PilotSlopeEstimate:
    xp = dispatch(x)[1]
    C, N = x.shape
    idx_np = method.indices
    if idx_np[-1] >= N:
        raise ValueError(
            f"Pilot index {int(idx_np[-1])} is outside the record (N={N})."
        )
    values = broadcast_channels(xp.asarray(method.values), C, xp, name="values")

    # Demodulated pilot phase: angle(r · conj(s)) = 2π·Δf·t + φ₀ + noise.
    r_pilots = x[:, xp.asarray(idx_np)]  # (C, P)
    phi = xp.angle(r_pilots * xp.conj(values))
    # Unwrap in float64: float32 rounding causes spurious slips.
    phi_u = xp.unwrap(phi.astype(xp.float64), axis=-1)
    t = xp.asarray(idx_np.astype(np.float64)) / fs  # (P,)

    pwr = xp.abs(r_pilots) ** 2  # (C, P)
    if method.snr_weighted:
        # WLSQ with per-channel weights |r|² (normalized to unit mean).
        v = pwr / (xp.mean(pwr, axis=-1, keepdims=True) + 1e-30)
        v_sum = xp.sum(v, axis=-1, keepdims=True)
        t_c = t[None, :] - xp.sum(v * t[None, :], axis=-1, keepdims=True) / v_sum
        phi_c = phi_u - xp.sum(v * phi_u, axis=-1, keepdims=True) / v_sum
        t_var = xp.sum(v * t_c**2, axis=-1)
        safe = xp.where(xp.abs(t_var) > 1e-30, t_var, xp.ones_like(t_var))
        slopes = xp.sum(v * phi_c * t_c, axis=-1) / safe
    else:
        slopes = _linear_trend_slope(phi_u, x=t, xp=xp)  # rad/s, centered OLS

    max_gap = int(np.max(np.diff(idx_np)))
    logger.debug(
        "FOE (pilots, %s): P=%s, max_gap=%s samples, lock range ±%.1f Hz",
        "WLSQ" if method.snr_weighted else "OLS",
        idx_np.size,
        max_gap,
        fs / (2 * max_gap),
    )
    values, weights, phi_u = restore_1d(
        was_1d,
        slopes / (2.0 * np.pi),
        xp.mean(pwr, axis=-1).astype(xp.float64),
        phi_u,
    )
    return PilotSlopeEstimate(values, weights, fs, phi_u, idx_np)


def _spectral_peak(
    x: ArrayType,
    fs: float,
    method: SpectralPeak,
    constellation: Any,
    shared_rows: bool,
    was_1d: bool,
) -> FrequencyOffsetEstimate:
    xp = dispatch(x)[1]
    R, N = x.shape
    if N < 4:
        raise ValueError(
            f"Segment too short for bias tone search (N={N}). Minimum 4 samples required."
        )
    nfft = _next_pow2(N)
    mag = xp.abs(_fft.fft(x, n=nfft, axis=-1))  # (R, nfft)
    freqs = xp.fft.fftfreq(nfft, d=1.0 / fs)
    search = mag
    if method.target_frequency is not None:
        assert method.search_band is not None
        lo = method.target_frequency - abs(method.search_band)
        hi = method.target_frequency + abs(method.search_band)
        mask = (freqs >= lo) & (freqs <= hi)
        if not bool(xp.any(mask)):
            raise ValueError(
                f"target_frequency={method.target_frequency} ± search_band="
                f"{method.search_band} produces an empty search window for "
                f"fs={fs} Hz, nfft={nfft}."
            )
        search = xp.where(mask[None, :], mag, xp.zeros_like(mag))
    k = xp.argmax(search, axis=-1)
    rows = xp.arange(R)
    # The peak and its neighbours in float64, not the whole spectrum.
    left, peak, right = (
        mag[rows, j].astype(xp.float64) for j in ((k - 1) % nfft, k, (k + 1) % nfft)
    )
    delta = parabolic_peak_offset(left, peak, right, xp, log=True)
    values = freqs[k] + delta * (fs / nfft)
    values, peak = restore_1d(was_1d, values, peak)
    return FrequencyOffsetEstimate(values, peak, fs)


#: Estimator per method type.
_ESTIMATORS: frozendict[type, Callable[..., FrequencyOffsetEstimate]] = frozendict(
    {
        MthPower: _mth_power,
        MengaliMorelli: _mengali_morelli,
        PilotSlope: _pilot_slope,
        SpectralPeak: _spectral_peak,
    }
)


def _block_starts(n: int, block_size: int, overlap: float) -> tuple[list[int], int]:
    """Block start samples and block length (the whole record if too short)."""
    step = max(1, round(block_size * (1.0 - overlap)))
    starts = list(range(0, n - block_size + 1, step))
    if not starts:
        return [0], n
    return starts, block_size


# -----------------------------------------------------------------------------
# FREQUENCY OFFSET ESTIMATION AND CORRECTION (Signal-aware)
# -----------------------------------------------------------------------------


def estimate_frequency_offset(
    samples: ArrayType | Signal,
    method: FrequencyMethod,
    *,
    sampling_rate: float | None = None,
    constellation: Any = None,
) -> FrequencyOffsetEstimate:
    """Estimate the carrier frequency offset.

    Parameters
    ----------
    samples : array_like or Signal
        Complex samples, ``(N,)`` or ``(C, N)``.
    method : MthPower, MengaliMorelli, PilotSlope or SpectralPeak
        Estimation method; its ``block_size`` (blind methods) makes the
        estimate blockwise.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.  A value that disagrees with the Signal raises.
    constellation : Constellation, optional
        Sets the M-th power exponent when the method has no ``power``.
        Defaults to the Signal's ``constellation``.

    Returns
    -------
    FrequencyOffsetEstimate
        Offset per channel in Hz, as the subclass holding the method's
        diagnostics: :class:`MthPowerEstimate`,
        :class:`MengaliMorelliEstimate` or :class:`PilotSlopeEstimate`, and
        :class:`BlockwiseFrequencyEstimate` for any method with a
        ``block_size``; the base for ``SpectralPeak``.

    Examples
    --------
    >>> est = estimate_frequency_offset(sig, MthPower(search_range=(-1e9, 1e9)))
    >>> sig = correct_frequency_offset(sig, est)
    >>> sig = correct_frequency_offset(sig, MengaliMorelli(block_size=4096))
    """
    if not isinstance(method, FrequencyMethod):
        raise TypeError(
            "estimate_frequency_offset(): method must be MthPower, MengaliMorelli, "
            f"PilotSlope or SpectralPeak, got {type(method).__name__}."
        )
    inp = SignalInput(samples, "estimate_frequency_offset()")
    fs = inp.sampling_rate(sampling_rate)
    constellation = inp.constellation(constellation)
    return _estimate_frequency_offset(inp.samples, method, fs, constellation)


def _estimate_frequency_offset(
    samples: ArrayType, method: FrequencyMethod, fs: float, constellation: Any
) -> FrequencyOffsetEstimate:
    """:func:`estimate_frequency_offset` on an array with resolved properties."""
    x, xp, _ = dispatch(samples)
    x, was_1d = as_2d(x, name="samples")
    C, N = x.shape

    estimator = _ESTIMATORS[type(method)]
    if isinstance(method, PilotSlope) or method.block_size is None:
        est = estimator(x, fs, method, constellation, True, was_1d)
    else:
        if N < method.block_size:
            B, length, step = 1, N, 1
            blocks = x[:, None, :]
        else:
            step = max(1, round(method.block_size * (1.0 - method.overlap)))
            length = method.block_size
            B = (N - length) // step + 1
            s0, s1 = x.strides
            blocks = xp.lib.stride_tricks.as_strided(
                x, shape=(C, B, length), strides=(s0, step * s1, s1)
            )
        # Zero-copy 2-D view for SISO; single batched call for all channels.
        rows_in = blocks[0] if C == 1 else blocks.reshape(C * B, length)
        rows = estimator(rows_in, fs, method, constellation, False, False)
        block_values = rows.value.reshape(C, B)
        block_weights = rows.weights.reshape(C, B)
        values, weights, block_values = restore_1d(
            was_1d,
            xp.mean(block_values, axis=-1),
            xp.mean(block_weights, axis=-1),
            block_values,
        )
        est = BlockwiseFrequencyEstimate(
            value=values,
            weights=weights,
            sampling_rate=fs,
            block_centers=np.arange(B, dtype=np.float64) * step + (length - 1) / 2.0,
            block_values=block_values,
            num_samples=N,
        )

    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "FOE (%s): %s Hz",
            type(method).__name__,
            np.round(np.atleast_1d(to_device(est.value, "cpu")), 2).tolist(),
        )
    return est


def correct_frequency_offset(
    samples: S,
    how: FrequencyOffsetEstimate | FrequencyMethod | float | ArrayType,
    *,
    sampling_rate: float | None = None,
) -> S:
    """Remove a carrier frequency offset by complex mixing.

    A constant offset is removed exactly, ``y[n] = x[n]·exp(-j2πΔf·n/fs)``
    with ``n = 0`` at the first sample and no bin quantization.  A blockwise
    estimate is interpolated with PCHIP between block centers (held constant
    outside them), integrated into a phase trajectory and removed.

    Parameters
    ----------
    samples : array_like or Signal
        Samples, ``(N,)`` or ``(C, N)``.
    how : FrequencyOffsetEstimate, method object, float or array_like
        An estimate, a method (estimated first, with the Signal's
        constellation), or the offset in Hz: scalar for all channels or
        ``(C,)`` per channel.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.  A value that disagrees with the Signal raises.

    Returns
    -------
    ndarray or Signal
        Corrected samples, same shape, dtype and device (complex for real
        input).

    Notes
    -----
    A constant correction restarts its phasor at ``n = 0``; correcting
    sub-blocks separately breaks phase continuity.
    """
    inp = SignalInput(samples, "correct_frequency_offset()")
    fs = inp.sampling_rate(sampling_rate)
    x, xp, _ = dispatch(inp.samples)
    if isinstance(how, FrequencyMethod):
        constellation = inp.constellation()
        how = _estimate_frequency_offset(x, how, fs, constellation)

    if isinstance(how, BlockwiseFrequencyEstimate):
        result = _correct_blockwise(x, fs, how.block_centers, how.block_values, xp)
        return inp.wrap(result)

    offset = how.value if isinstance(how, FrequencyOffsetEstimate) else how
    return inp.wrap(_correct_static(x, fs, offset, xp))


def _correct_static(x: ArrayType, fs: float, offset: Any, xp: Any) -> ArrayType:
    x2, was_1d = as_2d(x, name="samples")
    C, n = x2.shape
    offset_arr = xp.asarray(offset, dtype=xp.float64).reshape(-1)
    if offset_arr.size not in (1, C):
        raise ValueError(
            f"correct_frequency_offset(): offset has {offset_arr.size} values for "
            f"{C} channel(s); give one, or one per channel."
        )
    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "Removing frequency offset: %s Hz.",
            to_device(offset_arr, "cpu").tolist(),
        )
    # Phase step per sample, kept on the device (no sync for a device
    # scalar): (C, 1) per channel, (1, 1) otherwise.
    step = offset_arr[:, None] * (2.0 * np.pi / fs)
    # float64 ramp, exact for any N; wrapped in float64, rotated in the
    # samples' precision.
    return restore_1d(was_1d, _derotate(x2, step * xp.arange(n, dtype=xp.float64)))


def _correct_blockwise(
    x: ArrayType,
    fs: float,
    block_centers: np.ndarray,
    block_values: ArrayType,
    xp: Any,
) -> ArrayType:
    """Remove a blockwise frequency estimate, interpolated to every sample.

    The block values are interpolated (PCHIP, held constant outside the
    block centers) and integrated into a float64 phase trajectory on the
    samples' device: SciPy's interpolator on the CPU, CuPy's on the GPU.
    """
    x2, was_1d = as_2d(x, name="samples")
    C, N = x2.shape
    df = xp.asarray(block_values, dtype=xp.float64)
    df = df[None, :] if df.ndim == 1 else df  # (C_interp, B); 1 row is shared
    if df.shape[0] not in (1, C):
        raise ValueError(
            f"correct_frequency_offset(): block_values has {df.shape[0]} channel(s) "
            f"for {C} input channel(s)."
        )
    B = df.shape[-1]
    if B == 1:
        df_dense = xp.broadcast_to(df, (df.shape[0], N))
    else:
        PchipInterpolator = (
            scipy.interpolate.PchipInterpolator
            if xp is np
            else cupyx.scipy.interpolate.PchipInterpolator
        )
        centers = xp.asarray(block_centers, dtype=xp.float64)
        n_grid = xp.arange(N, dtype=xp.float64)
        n_clamped = xp.clip(n_grid, float(block_centers[0]), float(block_centers[-1]))
        df_dense = PchipInterpolator(centers, df, axis=-1)(n_clamped)  # (C_interp, N)
    theta = (2.0 * np.pi / fs) * xp.cumsum(df_dense, axis=-1)
    if N > 0:
        theta = theta - theta[:, :1]
    if theta.shape[0] == 1 and C > 1:
        theta = xp.broadcast_to(theta, (C, N))

    corrected = _derotate(x2, theta)
    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "Removed blockwise frequency offset (%d channels, %d blocks).", C, B
        )
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "correct_frequency_offset (blockwise): C=%s, B=%s blocks, total phase "
            "drift=%.3f rad",
            C,
            B,
            float(theta[0, -1]),
        )
    return restore_1d(was_1d, corrected)
