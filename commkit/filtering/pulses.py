"""Pulse shapes as value objects.

The pulses :class:`RRC`, :class:`RC`, :class:`Gaussian`, :class:`Rect` and
:class:`SmoothRect`, subclasses of :class:`Pulse`, build their taps with
``pulse.taps(sps)``, from parameters alone, as host NumPy arrays.  They are
the one entry point: every function that shapes or matches a pulse takes a
pulse object (or raw taps).
"""

from dataclasses import dataclass

import numpy as np
lazy import scipy.special

from .._array import require_finite, require_int, require_integer_sps
from ..math import normalize

__all__ = [
    "Gaussian",
    "Pulse",
    "RC",
    "RRC",
    "Rect",
    "SmoothRect",
]

# -----------------------------------------------------------------------------
# TAP GRID
# -----------------------------------------------------------------------------


def _symbol_grid(sps: float, span: float) -> np.ndarray:
    """Tap times of a pulse, in symbols.

    An odd count, centered on 0, spaced exactly ``1/sps``, covering at most
    ``span`` symbols.

    ``int(span * sps)`` taps, plus one when that is even, so the taps sit on
    the sample grid of the signal (a symmetric pulse has its peak on a
    sample and its Nyquist zeros on the other symbols' samples).
    """
    sps = require_finite(sps, "sps", low=0.0)
    num_taps = int(span * sps)
    num_taps += 1 - num_taps % 2
    return (np.arange(num_taps) - num_taps // 2) / sps


# -----------------------------------------------------------------------------
# PULSE VALUE OBJECTS
# -----------------------------------------------------------------------------
# A pulse describes a transmit pulse shape independently of the sampling rate;
# ``pulse.taps(sps)`` builds the taps.  Wherever a pulse is accepted, a raw
# taps array is accepted too.


@dataclass(frozen=True)
class Pulse:
    """Base class of the pulse value objects.

    The pulses are ``RRC``, ``RC``, ``Gaussian``, ``Rect`` and
    ``SmoothRect``.
    """

    def taps(self, sps: float) -> np.ndarray:
        """Pulse taps at ``sps`` samples per symbol (host ``float64``)."""
        raise NotImplementedError


def _check_span(span: int) -> None:
    require_int(span, "span", low=1)


def _check_rolloff(rolloff: float) -> None:
    if require_finite(rolloff, "rolloff", low=0.0, inclusive=True) > 1.0:
        raise ValueError(f"rolloff must be in [0, 1], got {rolloff}.")


def _check_duty_cycle(duty_cycle: float) -> None:
    if require_finite(duty_cycle, "duty_cycle", low=0.0) > 1.0:
        raise ValueError(f"duty_cycle must be in (0, 1], got {duty_cycle}.")


@dataclass(frozen=True)
class RRC(Pulse):
    """Root-raised-cosine pulse.

    An RRC at the transmitter (pulse shaping) and at the receiver (matched
    filter) together make a raised cosine, which meets the Nyquist ISI
    criterion.

    Parameters
    ----------
    rolloff : float
        Roll-off factor in ``[0, 1]``.
    span : int, default 32
        Length in symbols; ``int(span * sps)`` taps made odd, spaced
        ``1/sps``.  Unit energy.  Truncation limits the matched-filter SNR
        (RRC on both ends, measured): at 32 symbols about 37 dB for
        roll-off 0.05, 44 dB for 0.1, 52 dB for 0.2; at 10 symbols only
        20, 25 and 44 dB.  Roll-offs below 0.05 need a longer span.
    """

    rolloff: float
    span: int = 32

    def __post_init__(self) -> None:
        _check_rolloff(self.rolloff)
        _check_span(self.span)

    def taps(self, sps: float) -> np.ndarray:
        """RRC taps at ``sps`` samples per symbol (host ``float64``)."""
        t, rolloff = _symbol_grid(sps, self.span), self.rolloff
        # The general formula, then its two removable singularities: t = 0
        # and |t| = 1/(4·rolloff).
        with np.errstate(divide="ignore", invalid="ignore"):
            h = (
                np.sin(np.pi * t * (1 - rolloff))
                + 4 * rolloff * t * np.cos(np.pi * t * (1 + rolloff))
            ) / (np.pi * t * (1 - (4 * rolloff * t) ** 2))
        h[np.isclose(t, 0)] = 1.0 - rolloff + (4 * rolloff / np.pi)
        if rolloff > 0:
            h[np.isclose(np.abs(t), 1 / (4 * rolloff))] = (rolloff / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * rolloff))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * rolloff))
            )
        return normalize(h, mode="unit_energy")


@dataclass(frozen=True)
class RC(Pulse):
    """Raised-cosine (Nyquist) pulse; zero ISI at the symbol instants.

    Parameters are those of :class:`RRC`.
    """

    rolloff: float
    span: int = 32

    def __post_init__(self) -> None:
        _check_rolloff(self.rolloff)
        _check_span(self.span)

    def taps(self, sps: float) -> np.ndarray:
        """RC taps at ``sps`` samples per symbol (host ``float64``)."""
        t, rolloff = _symbol_grid(sps, self.span), self.rolloff
        # h(t) = sinc(t)·cos(π·rolloff·t) / (1 - (2·rolloff·t)²); np.sinc
        # handles t = 0, and |t| = 1/(2·rolloff) is a removable singularity
        # whose limit is (π/4)·sinc(1/(2·rolloff)) = (rolloff/2)·sin(π/(2·rolloff)).
        with np.errstate(divide="ignore", invalid="ignore"):
            h = np.sinc(t) * np.cos(np.pi * rolloff * t) / (1 - (2 * rolloff * t) ** 2)
        if rolloff > 0:
            h[np.isclose(np.abs(t), 1 / (2 * rolloff))] = (rolloff / 2) * np.sin(
                np.pi / (2 * rolloff)
            )
        return normalize(h, mode="unit_energy")


@dataclass(frozen=True)
class Gaussian(Pulse):
    """Gaussian pulse.

    Parameters
    ----------
    fwhm : float, default 1.0
        Full width at half maximum of the amplitude (not the intensity, whose
        FWHM is ``fwhm / sqrt(2)``) in symbol periods.  The bandwidth-time
        product is ``BT = sqrt(2) ln(2) / (pi fwhm)``.
    span : int, default 10
        Length in symbols.  Unit energy.
    """

    fwhm: float = 1.0
    span: int = 10

    def __post_init__(self) -> None:
        require_finite(self.fwhm, "fwhm", low=0.0)
        _check_span(self.span)

    def taps(self, sps: float) -> np.ndarray:
        """Gaussian taps at ``sps`` samples per symbol (host ``float64``)."""
        # h(t) = (√π/α) exp(-(π t / α)²) with α = √(ln2 / 2) / BT has its
        # half-maximum at |t| = α √ln2 / π, so FWHM = √2 ln2 / (π BT).
        bt = np.sqrt(2) * np.log(2) / (np.pi * self.fwhm)
        t = _symbol_grid(sps, self.span)
        alpha = np.sqrt(np.log(2) / 2) / bt
        h = (np.sqrt(np.pi) / alpha) * np.exp(-((np.pi * t / alpha) ** 2))
        return normalize(h, mode="unit_energy")


@dataclass(frozen=True)
class Rect(Pulse):
    """Rectangular or trapezoidal pulse (integer ``sps`` only).

    With ``rise_time=0`` a hard rectangle of ``duty_cycle`` symbol periods;
    with ``rise_time > 0`` the edges are linear ramps, an isosceles trapezoid
    that models a slew-rate-limited driver or modulator.

    Parameters
    ----------
    duty_cycle : float, default 1.0
        Total width in symbol periods, in ``(0, 1]``: 1.0 is NRZ, 0.5 is RZ.
    rise_time : float, default 0.0
        Length of each linear edge in symbol periods, at most
        ``duty_cycle / 2``.  The taps are not normalized (unit height).
    """

    duty_cycle: float = 1.0
    rise_time: float = 0.0

    def __post_init__(self) -> None:
        _check_duty_cycle(self.duty_cycle)
        rise_time = require_finite(self.rise_time, "rise_time", low=0.0, inclusive=True)
        if rise_time > self.duty_cycle / 2:
            raise ValueError(
                f"rise_time must be in [0, duty_cycle / 2], got {self.rise_time}."
            )

    def taps(self, sps: float) -> np.ndarray:
        """Taps at integer ``sps`` (host ``float64``).

        ``duty_cycle * sps`` and ``rise_time * sps`` must be whole samples,
        so the pulse is never silently rounded.
        """
        sps = require_integer_sps(sps, "Rect.taps()")
        for name, value in (
            ("duty_cycle", self.duty_cycle),
            ("rise_time", self.rise_time),
        ):
            n = value * sps
            if abs(n - round(n)) > 1e-9:
                raise ValueError(
                    f"Rect: {name} * sps = {value} * {sps} = {n:g} is not a whole "
                    "number of samples; choose sps accordingly."
                )
        # Both are whole samples now, and rise_time <= duty_cycle / 2.
        n_total = int(round(sps * self.duty_cycle))
        n_ramp = int(round(sps * self.rise_time))
        if n_ramp == 0:
            return np.ones(n_total, dtype=np.float64)
        ramp_up = (np.arange(n_ramp, dtype=np.float64) + 0.5) / n_ramp
        flat = np.ones(max(0, n_total - 2 * n_ramp), dtype=np.float64)
        return np.concatenate([ramp_up, flat, ramp_up[::-1]])


@dataclass(frozen=True)
class SmoothRect(Pulse):
    """Rectangle convolved with a Gaussian (integer ``sps`` only).

    Parameters
    ----------
    rise_time : float, default 0.22
        10%-90% edge time in symbol periods: the Gaussian's standard
        deviation is ``rise_time / (2 sqrt(2) erfinv(0.8))``.  Smaller values
        give sharper edges, larger ones a pulse closer to a Gaussian.
    duty_cycle : float, default 1.0
        Width of the underlying rectangle in symbol periods: 1.0 is NRZ,
        0.5 is RZ.
    span : int, default 10
        Length in symbols.  Unit energy.
    """

    rise_time: float = 0.22
    duty_cycle: float = 1.0
    span: int = 10

    def __post_init__(self) -> None:
        require_finite(self.rise_time, "rise_time", low=0.0)
        _check_duty_cycle(self.duty_cycle)
        _check_span(self.span)

    def taps(self, sps: float) -> np.ndarray:
        """Smoothed rectangular taps at integer ``sps`` (host ``float64``).

        The closed form of the convolution (a difference of error functions)
        on the sample grid, so the pulse is centered on a sample, without the
        half-sample shift of convolving two discrete arrays.
        """
        t = _symbol_grid(require_integer_sps(sps, "SmoothRect.taps()"), self.span)
        # 10 %-90 % rise time = 2·√2·erfinv(0.8)·σ.
        sigma = self.rise_time / (2 * np.sqrt(2) * float(scipy.special.erfinv(0.8)))
        w_half = self.duty_cycle / 2.0  # the rect spans ±duty_cycle/2
        h = 0.5 * (
            scipy.special.erf((t + w_half) / (sigma * np.sqrt(2)))
            - scipy.special.erf((t - w_half) / (sigma * np.sqrt(2)))
        )
        return normalize(h, mode="unit_energy")
