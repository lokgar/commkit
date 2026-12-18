"""Chromatic dispersion estimation: :func:`estimate_chromatic_dispersion`.

The blind scans :class:`ClockToneScan` (the clock tone, Godard) and
:class:`FourthMomentScan` (the fourth moment of the compensated field), and
the data-aided :class:`QuadraticPhaseFit` (the phase of the channel's
response against known symbols), each give a
:class:`ChromaticDispersionEstimate` of the accumulated dispersion ``D·L``
in ps/nm, which :func:`~commkit.equalization.correct_chromatic_dispersion`
takes as ``how``: a :class:`DispersionScanEstimate` from the scans, a
:class:`QuadraticPhaseFitEstimate` from the fit.
"""

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ... import _fft
from ..._array import (
    as_2d,
    broadcast_channels,
    freeze_host,
    require_finite,
    require_integer_sps,
    restore_1d,
)
from ..._constants import SPEED_OF_LIGHT as _SPEED_OF_LIGHT
from ..._dispersion import (
    beta2_length,
    spread_samples,
)
from ..._peaks import parabolic_peak_offset
from ..._value import _Record, _Value
from ...backend import ArrayType, _to_host, dispatch, to_device
from ...core._signal_input import SignalInput
from ...core.signal import Signal
from ...logger import logger
from ...math import _derotate, _next_pow2, _phasor

__all__ = [
    "ChromaticDispersionEstimate",
    "ClockToneScan",
    "QuadraticPhaseFitEstimate",
    "DispersionScanEstimate",
    "FourthMomentScan",
    "QuadraticPhaseFit",
    "estimate_chromatic_dispersion",
]

# -----------------------------------------------------------------------------
# CHROMATIC DISPERSION ESTIMATION
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ClockToneScan:
    """Blind chromatic-dispersion estimation from the clock tone (Godard).

    A linearly modulated signal is cyclostationary at its symbol rate: the
    spectral correlation ``P(f) = E[Y(f) Y*(f - R_s)]`` is non-zero where
    the spectrum and its copy shifted by ``R_s`` overlap (the excess band of
    the pulse) and carries the clock tone.  Dispersion multiplies it by
    ``exp(-j β₂L Ω ω)`` (``Ω = 2π R_s``), a phase linear in frequency, which
    a compensation of ``β₂L`` removes, maximizing ``|Σ_f P(f)|``.  As a
    function of the trial ``β₂L`` that sum is a Fourier transform of
    ``P(f)``, so all candidates are scanned by one zero-padded inverse FFT,
    whose estimate is the centroid of the peak's lobe above half its
    maximum.  The channels add in power, so the tone's fading on one
    polarization (PMD) is covered by the other.

    Parameters
    ----------
    search_range : (float, float), default (-40000.0, 40000.0)
        Candidates of the accumulated dispersion ``D·L`` in ps/nm, as
        ``(start, stop)``.  The default spans about ±2350 km of standard
        fiber.  The FFT blocks are sized from it: a power of two of at least
        eight times the dispersion spread of its larger end, and 1024
        samples, so a wider range needs a longer record.

    Notes
    -----
    **Accuracy.**  The peak's width is about ``1 / (rolloff · R_s · Ω)`` in
    ``β₂L``, some 1200 ps/nm at 32 GBd with rolloff 0.1, so the estimate
    is the centre of the peak, not its maximum.  Measured on 2^17 samples of
    dual-polarization 16-QAM at 32 GBd, 2 samples per symbol, 8500 ps/nm,
    15 dB Es/N0, over 12 noise realizations: a standard deviation of
    5 ps/nm (largest error 12) at rolloff 0.1 and 1 ps/nm at rolloff 0.35,
    without bias.  With 12 dB Es/N0, 10 ps of DGD and a 1 GHz frequency
    offset, from 0 to ±34000 ps/nm: within 62 ps/nm at rolloff 0.1 and
    7 ps/nm at rolloff 0.35 (CPU and GPU noise realizations).  That is a few
    km of standard fiber at most, a residual a short adaptive equalizer
    absorbs.

    **Limitations.**

    * The signal must have an excess band: the sampled band must hold
      ``(1 + rolloff) · R_s`` and the rolloff must be above zero.
    * A differential group delay near half a symbol at 45° fades the tone
      on both polarizations; the scan then finds no clear peak.
    * The frequency offset and the laser phase noise do not matter (the
      correlation is formed within each block), so the estimate can run
      before frequency and carrier recovery, as CDC does.
    """

    search_range: tuple[float, float] = (-40000.0, 40000.0)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "search_range", _search_range(self.search_range, "ClockToneScan")
        )


def _search_range(search_range: Any, owner: str) -> tuple[float, float]:
    """``search_range`` as a float pair; raise, naming ``owner``, unless it is
    finite and increasing."""
    lo, hi = (float(v) for v in search_range)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(
            f"{owner}: search_range must be a finite (start, stop) pair with "
            f"start < stop, got {search_range!r}."
        )
    return lo, hi


@dataclass(frozen=True)
class FourthMomentScan:
    """Blind chromatic-dispersion estimation by the fourth moment of the field.

    A dispersed signal is a sum of many neighbouring symbols, so its samples
    are near Gaussian, with a normalized fourth moment
    ``E|y|⁴ / (E|y|²)²`` near 2; compensated with the right dispersion, the
    modulation's own, smaller moment returns.  Each candidate compensates a
    few FFT blocks of the record (the whole band, exact response), and the
    moment is taken away from the blocks' circular edges: a coarse grid of
    about ``1 / (π f_s R_s)`` in ``β₂L`` (about 120 ps/nm at 32 GBd and
    64 GS/s, finer than the dip), a grid ten times finer around its minimum,
    and a parabola through the best three.

    Unlike :class:`ClockToneScan` it needs no excess band, so it works on
    Nyquist pulses (rolloff 0), and it is blind to the carrier phase and
    frequency offset (``|y|`` only); it costs one inverse FFT of the blocks
    per candidate, hundreds of them over the default range.

    Parameters
    ----------
    search_range : (float, float), default (-40000.0, 40000.0)
        Candidates of the accumulated dispersion ``D·L`` in ps/nm, as
        ``(start, stop)``.  The FFT blocks are a power of two of at least
        eight times the dispersion spread of its larger end and 4096
        samples; up to eight blocks are used.

    Notes
    -----
    Measured on 2^17 samples of dual-polarization 16-QAM at 32 GBd, 2
    samples per symbol, 12 dB Es/N0, 10 ps of DGD, 100 kHz of laser
    linewidth, at rolloff 0 and 0.1, from -8500 to 34000 ps/nm (CPU and GPU
    noise realizations): within 11 ps/nm.  Over the default range it takes
    about a second on the CPU and 0.05 s on the GPU.
    """

    search_range: tuple[float, float] = (-40000.0, 40000.0)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "search_range", _search_range(self.search_range, "FourthMomentScan")
        )


@dataclass(frozen=True, eq=False)
class QuadraticPhaseFit(_Value):
    """Data-aided chromatic-dispersion estimation from known symbols.

    The channel's frequency response is estimated against the known
    transmitted symbols, ``H(f) ∝ Σ_b Y_b(f) D_b*(f)`` over FFT blocks
    ``b`` of the record (``D`` the symbols at the sampling rate, zeros
    between them), each block first rotated onto the others by its common
    phase, so laser phase noise does not cancel the average.  A frequency
    offset shifts ``Y`` against ``D`` and decorrelates them from about a
    tenth of a bin; it is found first, within ``search_band``, as the bin
    shift at which the products of neighbouring bins, ``Y(f) Y*(f - Δf)``
    against ``D(f) D*(f - Δf)`` (free of the blocks' common phase), add up
    over the blocks, refined between bins, and removed.  Dispersion makes the phase of ``H`` quadratic,
    ``-β₂L ω²/2``, so the phase between neighbouring bins,
    ``∠ H(f + Δf) H*(f)``, is linear in frequency with slope ``-β₂L·Δω``:
    a weighted line fit gives ``β₂L``, with no phase unwrapping.  The pulse
    (real, zero phase) and a timing offset (a constant in that phase) do
    not enter.

    It needs the symbols aligned to the samples (the Signal's reference, or
    ``symbols``): a calibration with a known sequence, or a frame's
    preamble and pilots after synchronization.  It needs no excess band and
    is the most precise of the three estimators.

    Parameters
    ----------
    symbols : array_like, optional
        Known transmitted symbols aligned to the samples' symbol periods,
        ``(K,)`` (shared) or ``(C, K)``.  Defaults to the Signal's
        ``reference`` symbols.
    max_dispersion_ps_nm : float, default 40000.0
        Largest accumulated dispersion expected, in ps/nm: it sizes the FFT
        blocks of a first pass, so that the phase step between neighbouring
        bins, ``β₂L·ω·Δω``, stays below 0.8π over the whole band; a second
        pass uses the smallest blocks that keep it so over the signal's band
        at the first estimate, which average the most blocks.
    search_band : float, default 5e9
        Half-width in Hz of the search for the frequency offset between the
        signal and the known symbols (transmitter laser against local
        oscillator: ±2.5 GHz each in ITU-T G.698.2); 0 skips it, for a
        record whose offset is already removed.

    Notes
    -----
    With dual polarization, received channel ``c`` is compared with known
    channel ``c`` only: the cross terms of polarization mixing change sign
    across the band (``sin(πfτ)`` for a DGD ``τ``) and would bias the fit.
    Measured on 2^17 samples of dual-polarization 16-QAM at 32 GBd, 2
    samples per symbol, 10 ps of DGD, 100 kHz of laser linewidth, at
    rolloff 0 and 0.1 (CPU and GPU noise realizations): within 12 ps/nm
    from -8500 to 34000 ps/nm at 12 and 6 dB Es/N0, and within 55 ps/nm
    (0.07 %) at 80000 ps/nm.
    """

    symbols: np.ndarray | None = None
    max_dispersion_ps_nm: float = 40000.0
    search_band: float = 5e9

    def __post_init__(self) -> None:
        require_finite(
            self.max_dispersion_ps_nm,
            "QuadraticPhaseFit: max_dispersion_ps_nm",
            low=0.0,
        )
        require_finite(
            self.search_band, "QuadraticPhaseFit: search_band", low=0.0, inclusive=True
        )
        if self.symbols is not None:
            symbols = freeze_host(self, "symbols", self.symbols)
            if symbols.ndim not in (1, 2):
                raise ValueError(
                    "QuadraticPhaseFit: symbols must have shape (K,) or (C, K), "
                    f"got {symbols.shape}."
                )


@dataclass(frozen=True, eq=False)
class ChromaticDispersionEstimate(_Record):
    """Result of :func:`estimate_chromatic_dispersion`, the fields every
    method gives.

    The constructor takes the same fields.  Each method returns a subclass
    with its diagnostics: :class:`DispersionScanEstimate` for the scans,
    :class:`QuadraticPhaseFitEstimate` for :class:`QuadraticPhaseFit`.

    Attributes
    ----------
    value : ndarray
        Accumulated dispersion ``D·L`` in ps/nm, on the input's device: 0-d
        for ``(N,)`` input, ``(C,)`` for ``(C, N)``, every channel holding the
        same joint estimate (the channels share the fiber).
    method : ClockToneScan, FourthMomentScan or QuadraticPhaseFit
        The method that produced the estimate.
    """

    value: ArrayType
    method: ClockToneScan | FourthMomentScan | QuadraticPhaseFit


@dataclass(frozen=True, eq=False)
class DispersionScanEstimate(ChromaticDispersionEstimate):
    """Result of a scan, :class:`ClockToneScan` or :class:`FourthMomentScan`.

    The constructor takes the same fields.

    Attributes
    ----------
    value : ndarray
        Accumulated dispersion ``D·L`` in ps/nm, as in
        :class:`ChromaticDispersionEstimate`.
    method : ClockToneScan or FourthMomentScan
        The method that produced the estimate.
    candidates : numpy.ndarray
        Candidate accumulated dispersions in ps/nm, ascending, ``(K,)``.
    metric : numpy.ndarray
        The metric at ``candidates``, the best candidate 1
        (``ClockToneScan``: the clock-tone power over its peak;
        ``FourthMomentScan``: the smallest fourth moment over each one's).
    """

    candidates: np.ndarray
    metric: np.ndarray


@dataclass(frozen=True, eq=False)
class QuadraticPhaseFitEstimate(ChromaticDispersionEstimate):
    """Result of :class:`QuadraticPhaseFit`.

    The constructor takes the same fields.

    Attributes
    ----------
    value : ndarray
        Accumulated dispersion ``D·L`` in ps/nm, as in
        :class:`ChromaticDispersionEstimate`.
    method : QuadraticPhaseFit
        The method that produced the estimate.
    frequencies : numpy.ndarray
        Frequencies of ``group_delay`` in Hz.
    group_delay : numpy.ndarray
        The measured group delay of the channel in seconds,
        ``-∠ H(f + Δf) H*(f) / Δω`` (NaN outside the signal band), whose
        slope against ``ω`` the fit reads as ``β₂L``.
    """

    frequencies: np.ndarray
    group_delay: np.ndarray


#: Smallest FFT block of the clock-tone scan, and the scan's zero padding.
_MIN_SCAN_BLOCK = 1024
_SCAN_PADDING = 16


def _beta2_length_to_ps_nm(b2l: Any, wavelength_nm: float) -> Any:
    lam = wavelength_nm * 1e-9
    return -b2l * 2.0 * np.pi * _SPEED_OF_LIGHT / lam**2 / 1e-3


def _scan_block(method: Any, wavelength_nm: float, fs: float, minimum: int) -> int:
    """FFT block of a scan: a power of two of eight spreads of the range's
    larger end, at least ``minimum``."""
    lo, hi = method.search_range
    b_max = max(
        abs(beta2_length(dispersion_ps_nm=v, center_wavelength_nm=wavelength_nm))
        for v in (lo, hi)
    )
    spread = spread_samples(b_max, sampling_rate=fs, bandwidth=fs)
    return max(minimum, _next_pow2(max(math.ceil(8.0 * spread), 2)))


def _clock_tone(
    x: ArrayType,
    method: ClockToneScan,
    *,
    sampling_rate: float,
    symbol_rate: float,
    wavelength_nm: float,
    reference: Any = None,
) -> DispersionScanEstimate:
    """The clock-tone scan of ``(C, N)`` samples (``value`` a host float)."""
    x, xp, _ = dispatch(x)
    num_ch, n = x.shape
    lo, hi = method.search_range
    nfft = _scan_block(method, wavelength_nm, sampling_rate, _MIN_SCAN_BLOCK)
    if n < nfft:
        raise ValueError(
            f"estimate_chromatic_dispersion(): ClockToneScan needs blocks of {nfft} "
            f"samples for search_range={method.search_range!r}; the record has "
            f"{n}.  Narrow the range or pass a longer record."
        )
    m = int(round(symbol_rate / sampling_rate * nfft))
    if not 0 < m < nfft:
        raise ValueError(
            "estimate_chromatic_dispersion(): ClockToneScan needs a symbol rate "
            f"below the sampling rate; got symbol_rate={symbol_rate!r}, "
            f"sampling_rate={sampling_rate!r}."
        )
    num_blocks = n // nfft
    blocks = x[:, : num_blocks * nfft].reshape(num_ch, num_blocks, nfft)
    Y = xp.fft.fftshift(_fft.fft(blocks, axis=-1), axes=-1)
    # Coherently align each block's clock-tone phase (exp(j 2π b · nfft · R_s / f_s))
    # before summing across blocks, so non-dyadic f_s / R_s do not cancel.
    b = xp.arange(num_blocks, dtype=xp.float64)
    turns = b * (nfft * (symbol_rate / sampling_rate))
    rot = _phasor(-2.0 * np.pi * (turns - xp.round(turns)), Y.dtype, xp)[None, :, None]
    # Correlate unwrapped +R_s bin pairs only (a circular shift would fold in
    # the conjugate frequency, whose scan peaks at the opposite dispersion).
    plus = xp.sum(Y[..., m:] * xp.conj(Y[..., :-m]) * rot, axis=1)
    size = nfft * _SCAN_PADDING
    scan = _fft.ifft(plus, n=size, axis=-1)
    metric = xp.sum(xp.abs(scan) ** 2, axis=0)
    metric_cpu = _to_host(metric, np.float64)
    lag = np.arange(size)
    lag[lag >= size // 2] -= size
    tau = lag * nfft / (size * sampling_rate)  # s: β₂L·Ω
    omega_s = 2.0 * np.pi * symbol_rate
    beta = tau / omega_s
    lam = wavelength_nm * 1e-9
    ps_nm = -beta * 2.0 * np.pi * _SPEED_OF_LIGHT / lam**2 / 1e-3
    order = np.argsort(ps_nm)
    ps_nm, metric_cpu = ps_nm[order], metric_cpu[order]
    inside = np.flatnonzero((ps_nm >= lo) & (ps_nm <= hi))
    if inside.size < 3:
        raise ValueError(
            f"estimate_chromatic_dispersion(): search_range={method.search_range!r} "
            "holds fewer than 3 candidates; widen it."
        )
    candidates, values = ps_nm[inside], metric_cpu[inside]
    # The centroid of the main lobe above half its maximum: the peak is
    # broad (about 1 / (rolloff R_s Ω) in β₂L) and noise ripples its top, so
    # its centre of mass is far steadier than its maximum (measured at
    # rolloff 0.1: ±5 ps/nm against ±66 for the maximum).
    i = int(np.argmax(values))
    half = 0.5 * values[i]
    a, b = i, i
    while a > 0 and values[a - 1] > half:
        a -= 1
    while b < values.size - 1 and values[b + 1] > half:
        b += 1
    weight = values[a : b + 1] - half
    estimate = float(
        np.sum(candidates[a : b + 1] * weight) / np.sum(weight)
        if np.sum(weight) > 0
        else candidates[i]
    )
    strongest = float(ps_nm[int(np.argmax(metric_cpu))])
    if not lo <= strongest <= hi:
        logger.warning(
            "estimate_chromatic_dispersion(): the strongest clock-tone peak, at "
            "%.0f ps/nm, lies outside search_range=%s; the estimate %.0f ps/nm "
            "is a side lobe. Widen the range.",
            strongest,
            method.search_range,
            estimate,
        )
    peak = float(values.max())
    metric = values / peak if peak > 0 else values
    return DispersionScanEstimate(estimate, method, candidates, metric)


#: Candidates compensated per batch by the fourth-moment scan.
_MOMENT_BATCH = 16


def _fourth_moment(
    x: ArrayType,
    method: FourthMomentScan,
    *,
    sampling_rate: float,
    symbol_rate: float,
    wavelength_nm: float,
    reference: Any = None,
) -> DispersionScanEstimate:
    """The fourth-moment scan of ``(C, N)`` samples."""
    x, xp, _ = dispatch(x)
    num_ch, n = x.shape
    nfft = _scan_block(method, wavelength_nm, sampling_rate, 4096)
    if n < nfft:
        raise ValueError(
            f"estimate_chromatic_dispersion(): FourthMomentScan needs blocks of "
            f"{nfft} samples for search_range={method.search_range!r}; the record "
            f"has {n}.  Narrow the range or pass a longer record."
        )
    num_blocks = min(8, n // nfft)
    spectra = _fft.fft(x[:, : num_blocks * nfft].reshape(num_ch, num_blocks, nfft))
    omega2 = (2.0 * np.pi * xp.fft.fftfreq(nfft, d=1.0 / sampling_rate)) ** 2
    guard = nfft // 8  # beyond half the largest spread: the circular edges

    def moments(ps_nm: np.ndarray) -> np.ndarray:
        out = np.empty(ps_nm.size)
        for start in range(0, ps_nm.size, _MOMENT_BATCH):
            chunk = ps_nm[start : start + _MOMENT_BATCH]
            b2l = xp.asarray(
                [
                    beta2_length(dispersion_ps_nm=v, center_wavelength_nm=wavelength_nm)
                    for v in chunk
                ]
            )
            response = _phasor(0.5 * b2l[:, None] * omega2[None, :], spectra.dtype, xp)
            z = _fft.ifft(spectra[None] * response[:, None, None, :])
            power = xp.abs(z[..., guard:-guard]) ** 2
            p = power.reshape(chunk.size, -1)
            kappa = xp.mean(p * p, axis=-1) / xp.mean(p, axis=-1) ** 2
            out[start : start + chunk.size] = to_device(kappa, "cpu")
        return out

    lo, hi = method.search_range
    step_b2l = 1.0 / (np.pi * sampling_rate * symbol_rate)
    step = abs(_beta2_length_to_ps_nm(step_b2l, wavelength_nm))  # ps/nm per coarse step
    coarse = np.arange(lo, hi + 0.5 * step, step)
    if coarse.size < 3:
        coarse = np.linspace(lo, hi, 3)
        step = float(coarse[1] - coarse[0])
    k_coarse = moments(coarse)
    centre = float(coarse[int(np.argmin(k_coarse))])
    fine = np.clip(centre + np.arange(-15, 16) * step / 10.0, lo, hi)
    fine = np.unique(fine)
    k_fine = moments(fine)
    i = int(np.argmin(k_fine))
    estimate = float(fine[i])
    if 0 < i < fine.size - 1:
        y0, y1, y2 = k_fine[i - 1 : i + 2]
        den = y0 - 2.0 * y1 + y2
        if den > 0:
            estimate += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) * float(
                fine[i + 1] - fine[i]
            )
    candidates = np.concatenate([coarse, fine])
    kappa = np.concatenate([k_coarse, k_fine])
    order = np.argsort(candidates)
    candidates, kappa = candidates[order], kappa[order]
    return DispersionScanEstimate(
        estimate, method, candidates, float(kappa.min()) / kappa
    )


def _frequency_offset(
    x: ArrayType,
    known: ArrayType,
    nfft: int,
    sampling_rate: float,
    search_band: float,
    xp: Any,
) -> float:
    """Frequency offset of ``x`` against the known samples, in Hz.

    The bin shift ``k`` within ``search_band`` maximizing
    ``Σ_f |Σ_b U_b(f + k) V_b*(f)|`` over all channels, with
    ``U(f) = Y(f) Y*(f - 1)`` and ``V(f) = D(f) D*(f - 1)``: their product
    is ``|D(f) D(f - 1)|²`` times the slowly turning dispersion phase step
    at the right shift (the blocks' common phase cancels), a sum of random
    phases at any other.  Refined between bins by a parabola through the
    peak and its neighbours.
    """
    num_ch, n = x.shape
    num_blocks = n // nfft
    shape = (num_ch, num_blocks, nfft)
    Y = _fft.fft(x[:, : num_blocks * nfft].reshape(shape))
    D = _fft.fft(known[:, : num_blocks * nfft].reshape(shape))
    U = Y * xp.conj(xp.roll(Y, 1, axis=-1))
    V_conj = xp.conj(D * xp.conj(xp.roll(D, 1, axis=-1)))
    bin_hz = sampling_rate / nfft
    k_max = min(math.ceil(search_band / bin_hz) + 1, nfft // 2 - 1)
    shifts = range(-k_max, k_max + 1)
    metric = xp.stack(
        [
            xp.sum(xp.abs(xp.sum(xp.roll(U, -k, axis=-1) * V_conj, axis=1)))
            for k in shifts
        ]
    )
    metric = _to_host(metric, np.float64)
    i = int(np.argmax(metric))
    delta = 0.0
    if 0 < i < metric.size - 1:
        delta = float(
            parabolic_peak_offset(metric[i - 1], metric[i], metric[i + 1], np)
        )
    return (shifts[i] + delta) * bin_hz


def _quadratic_phase_pass(
    x: ArrayType, known: ArrayType, nfft: int, sampling_rate: float, xp: Any
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """One pass of the data-aided fit: ``β₂L``, the highest angular frequency
    of the signal band, and the measured group delay."""
    num_ch, n = x.shape
    num_blocks = n // nfft
    shape = (num_ch, num_blocks, nfft)
    Y = _fft.fft(x[:, : num_blocks * nfft].reshape(shape))
    D = _fft.fft(known[:, : num_blocks * nfft].reshape(shape))
    cross = Y * xp.conj(D)  # (C, B, nfft)
    power = xp.sum(xp.abs(D) ** 2, axis=1)  # (C, nfft)
    average = xp.sum(cross, axis=1)
    for _ in range(2):  # rotate each block onto the average by its common phase
        phase = xp.angle(xp.sum(cross * xp.conj(average[:, None, :]), axis=-1))
        average = xp.sum(cross * xp.exp(-1j * phase)[..., None], axis=1)
    response = average / xp.maximum(power, xp.finfo(power.dtype).tiny)
    diff = xp.sum(response[:, 1:] * xp.conj(response[:, :-1]) * power[:, 1:], axis=0)
    diff = _to_host(diff, np.complex128)
    f = np.fft.fftfreq(nfft, d=1.0 / sampling_rate)
    d_omega = 2.0 * np.pi * sampling_rate / nfft
    omega = 2.0 * np.pi * f[:-1] + d_omega / 2.0
    weight = np.abs(diff)
    # Neighbours across the FFT wrap (+fs/2 to -fs/2) are not neighbours.
    w_max = float(weight.max()) if weight.size else 0.0
    keep = (np.arange(nfft - 1) != nfft // 2 - 1) & (weight > 0.05 * w_max)
    if w_max == 0.0 or int(keep.sum()) < 2:
        raise ValueError(
            "QuadraticPhaseFit: signal or reference has no spectral power for "
            "a phase fit."
        )
    w = np.sqrt(weight[keep])
    design = np.stack([np.ones(int(keep.sum())), omega[keep]], axis=1)
    coef = np.linalg.lstsq(design * w[:, None], np.angle(diff[keep]) * w, rcond=None)[0]
    delay = np.where(keep, -np.angle(diff) / d_omega, np.nan)
    order = np.argsort(f[:-1])
    band_edge = float(np.max(np.abs(omega[keep])))
    freq = (f[:-1] + 0.5 * sampling_rate / nfft)[order]
    return float(-coef[1] / d_omega), band_edge, freq, delay[order]


def _quadratic_phase(
    x: ArrayType,
    method: QuadraticPhaseFit,
    *,
    sampling_rate: float,
    symbol_rate: float,
    wavelength_nm: float,
    reference: Any = None,
) -> QuadraticPhaseFitEstimate:
    """The data-aided quadratic-phase fit of ``(C, N)`` samples."""
    name = "estimate_chromatic_dispersion()"
    symbols = method.symbols if method.symbols is not None else reference
    if symbols is None:
        raise ValueError(
            f"{name}: QuadraticPhaseFit needs known symbols (pass "
            "QuadraticPhaseFit(symbols=...) or a Signal with a reference)."
        )
    sps = require_integer_sps(sampling_rate / symbol_rate, name)
    x, xp, _ = dispatch(x)
    num_ch = x.shape[0]
    ref = broadcast_channels(xp.asarray(symbols), num_ch, xp, name="symbols")
    known = xp.zeros((num_ch, ref.shape[-1] * sps), dtype=x.dtype)
    known[:, ::sps] = ref
    n = min(x.shape[-1], known.shape[-1])
    x, known = x[:, :n], known[:, :n]

    def block(b2l: float, omega_max: float) -> int:
        # The phase step between neighbouring bins, β₂L·ω·Δω, stays below
        # 0.8 π up to omega_max (the band edge, where the weights are
        # smallest); smaller blocks average more of them.
        need = 2.5 * abs(b2l) * omega_max * sampling_rate
        return max(1024, _next_pow2(max(math.ceil(need), 2)))

    b2l_max = beta2_length(
        dispersion_ps_nm=method.max_dispersion_ps_nm, center_wavelength_nm=wavelength_nm
    )
    nfft = block(b2l_max, np.pi * sampling_rate)  # the whole band, first
    if n < 2 * nfft:
        raise ValueError(
            f"{name}: QuadraticPhaseFit needs two blocks of {nfft} samples with "
            f"known symbols for max_dispersion_ps_nm={method.max_dispersion_ps_nm!r}; "
            f"there are {n}."
        )
    if method.search_band > 0.0:
        offset = _frequency_offset(
            x, known, nfft, sampling_rate, method.search_band, xp
        )
        logger.debug("QuadraticPhaseFit: frequency offset %.4g Hz", offset)
        ramp = (2.0 * np.pi * offset / sampling_rate) * xp.arange(n, dtype=xp.float64)
        x = _derotate(x, ramp)
    b2l, band_edge, freq, delay = _quadratic_phase_pass(
        x, known, nfft, sampling_rate, xp
    )
    refined = block(b2l, band_edge)  # the signal's band, at the first estimate
    if refined < nfft and n >= 2 * refined:
        b2l, _, freq, delay = _quadratic_phase_pass(
            x, known, refined, sampling_rate, xp
        )
    return QuadraticPhaseFitEstimate(
        float(_beta2_length_to_ps_nm(b2l, wavelength_nm)), method, freq, delay
    )


_ESTIMATORS: frozendict[type, Callable[..., ChromaticDispersionEstimate]] = frozendict(
    {
        ClockToneScan: _clock_tone,
        FourthMomentScan: _fourth_moment,
        QuadraticPhaseFit: _quadratic_phase,
    }
)


def estimate_chromatic_dispersion(
    samples: ArrayType | Signal,
    method: ClockToneScan | FourthMomentScan | QuadraticPhaseFit,
    *,
    center_wavelength_nm: float | None = None,
    sampling_rate: float | None = None,
    symbol_rate: float | None = None,
) -> ChromaticDispersionEstimate:
    """Estimate the accumulated chromatic dispersion of a received signal.

    The estimate is the link's accumulated dispersion ``D·L`` in ps/nm, the
    value :func:`correct_chromatic_dispersion` takes (pass the estimate
    itself as its ``how``).  All channels are used jointly, since they share
    the fiber.  The method chooses the estimator (see Notes).

    Parameters
    ----------
    samples : array_like or Signal
        Complex baseband samples, ``(N,)`` or ``(C, N)``, at two or more
        samples per symbol in practice (the band must hold the pulse's
        excess band).
    method : ClockToneScan, FourthMomentScan or QuadraticPhaseFit
        The estimator.
    center_wavelength_nm : float, optional
        Carrier wavelength in nm.  Taken from an optical Signal's carrier;
        required for array input and Signals of another domain.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.  A value that disagrees with the Signal raises.
    symbol_rate : float, optional
        Symbol rate in Hz.  Taken from the Signal; required for array input.
        A value that disagrees with the Signal raises.

    Returns
    -------
    ChromaticDispersionEstimate
        The estimate in ps/nm: a :class:`DispersionScanEstimate` with the scan
        (candidates and metric) or a :class:`QuadraticPhaseFitEstimate` with the
        measured group delay.

    Raises
    ------
    TypeError
        If ``method`` is not one of the three method objects.
    ValueError
        If the record is too short for the method's blocks, the search range
        holds too few candidates, or ``QuadraticPhaseFit`` has no known
        symbols or a fractional number of samples per symbol.

    Notes
    -----
    **Choosing an estimator.**

    * :class:`ClockToneScan`: blind and fast (one inverse FFT for every
      candidate), before frequency and carrier recovery; needs an excess
      band (rolloff above zero), and a DGD near half a symbol fades it.
    * :class:`FourthMomentScan`: blind, also for Nyquist pulses (rolloff
      0), insensitive to the carrier; one compensation per candidate, about
      a second on the CPU over the default range.
    * :class:`QuadraticPhaseFit`: data-aided, the most precise and robust
      (any rolloff, low SNR), for a calibration with known symbols or a
      synchronized frame.

    Examples
    --------
    >>> est = estimate_chromatic_dispersion(capture, ClockToneScan())
    >>> y = correct_chromatic_dispersion(capture, est)
    >>> taps = dispersion_compensation_taps(  # the filter it applied
    ...     dispersion_ps_nm=float(est.value), center_wavelength_nm=1550.0,
    ...     sampling_rate=64e9)
    """
    inp = SignalInput(samples, "estimate_chromatic_dispersion()")
    return _estimate_chromatic_dispersion(
        inp,
        method,
        center_wavelength_nm=center_wavelength_nm,
        sampling_rate=sampling_rate,
        symbol_rate=symbol_rate,
    )


def _estimate_chromatic_dispersion(
    inp: SignalInput[Any],
    method: ClockToneScan | FourthMomentScan | QuadraticPhaseFit,
    *,
    center_wavelength_nm: float | None,
    sampling_rate: float | None,
    symbol_rate: float | None,
) -> ChromaticDispersionEstimate:
    """:func:`estimate_chromatic_dispersion` on an adapted input."""
    estimator = _ESTIMATORS.get(type(method))
    if estimator is None:
        raise TypeError(
            "estimate_chromatic_dispersion(): method must be a ClockToneScan, "
            f"FourthMomentScan or QuadraticPhaseFit, got {type(method).__name__}."
        )
    fs = inp.sampling_rate(sampling_rate)
    rs = inp.symbol_rate(symbol_rate)
    lam = inp.wavelength_nm(center_wavelength_nm)
    x, xp, _ = dispatch(inp.samples)
    x2, was_1d = as_2d(x, name="samples")
    reference = inp.reference_symbols()
    est = estimator(
        x2,
        method,
        sampling_rate=fs,
        symbol_rate=rs,
        wavelength_nm=lam,
        reference=reference,
    )
    value = est.value
    rolloff = getattr(inp.pulse(), "rolloff", None)
    if isinstance(method, ClockToneScan) and rolloff is not None and rolloff < 0.05:
        logger.warning(
            "estimate_chromatic_dispersion(): ClockToneScan needs an excess band, "
            "but the Signal's pulse has rolloff %s; the clock tone is too weak "
            "and the estimate unreliable. Use FourthMomentScan or "
            "QuadraticPhaseFit.",
            rolloff,
        )
    logger.info(
        "Estimated chromatic dispersion: %.1f ps/nm (%s, λ=%s nm).",
        value,
        type(method).__name__,
        lam,
    )
    out = xp.full((x2.shape[0],), value, dtype=xp.float64)
    return dataclasses.replace(est, value=restore_1d(was_1d, out))
