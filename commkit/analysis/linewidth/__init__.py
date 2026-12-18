r"""Laser and carrier linewidth: :func:`estimate_linewidth` and its methods.

The method object chooses the estimator and the kind of record it reads:

* phase trajectories (radians, real-valued) - ``IncrementSlope``,
  ``IncrementSubtract`` and ``BetaSeparation``, e.g. the output of
  ``carrier_phase_trajectory`` or ``separate_drift_phase_noise``;
* delayed self-heterodyne / self-homodyne beat records (real photocurrent or
  complex IQ, array or Signal) - ``DshFmFit``, ``DshIncrement`` and
  ``DshLorentzian`` (see :mod:`commkit.analysis.interferometry`).

Every method returns a :class:`LinewidthEstimate`, the linewidth in Hz, as
the subclass that holds that method's diagnostics, ready for the
``plotting.analysis`` plots: :class:`IncrementSlopeEstimate`,
:class:`IncrementEstimate` (``IncrementSubtract``),
:class:`BetaSeparationEstimate`, :class:`DshFmFitEstimate`,
:class:`DshIncrementEstimate` and :class:`DshLorentzianEstimate`.  The
plots take the family classes: :class:`FmNoiseFitEstimate` for
``BetaSeparation`` and ``DshFmFit``, :class:`IncrementEstimate` for the
three increment methods.  The values are host floats (SISO) or ``(C,)`` arrays
(MIMO), like the metrics: the fits run host-side on plot-sized
reductions.
"""

lazy from collections.abc import Callable
lazy from typing import Any

lazy from ...backend import ArrayType, dispatch
lazy from ...core._signal_input import SignalInput
lazy from ...core.signal import Signal
lazy from .dsh import (
    DshFmFit,
    DshIncrement,
    DshLorentzian,
    _dsh_fm_psd,
    _dsh_increment,
    _dsh_lorentzian,
    _warn_if_phase_trajectory,
)
lazy from .phase import (
    BetaSeparation,
    IncrementSlope,
    IncrementSubtract,
    _beta_separation,
    _increment_slope,
    _increment_subtract,
)
lazy from .result import (
    BetaSeparationEstimate,
    DshFmFitEstimate,
    DshIncrementEstimate,
    DshLorentzianEstimate,
    FmNoiseFitEstimate,
    IncrementEstimate,
    IncrementSlopeEstimate,
    LinewidthEstimate,
)

__all__ = [
    "BetaSeparation",
    "BetaSeparationEstimate",
    "DshFmFit",
    "DshFmFitEstimate",
    "DshIncrement",
    "DshIncrementEstimate",
    "DshLorentzian",
    "DshLorentzianEstimate",
    "FmNoiseFitEstimate",
    "IncrementEstimate",
    "IncrementSlope",
    "IncrementSlopeEstimate",
    "IncrementSubtract",
    "LinewidthEstimate",
    "estimate_linewidth",
]


# -----------------------------------------------------------------------------
# Verb
# -----------------------------------------------------------------------------


def estimate_linewidth(
    samples: ArrayType | Signal,
    method: Any,
    *,
    sampling_rate: float | None = None,
) -> LinewidthEstimate:
    r"""Estimate a laser or carrier linewidth with the given method.

    Parameters
    ----------
    samples : array_like or Signal
        The record the method reads, ``(N,)`` or ``(C, N)`` (channels are
        independent records):

        * ``IncrementSlope``, ``IncrementSubtract``, ``BetaSeparation``: a
          real phase trajectory in radians (``carrier_phase_trajectory``,
          ``separate_drift_phase_noise``, ``dsh_phase``).  Complex input
          raises.
        * ``DshFmFit``, ``DshIncrement``, ``DshLorentzian``: a delayed
          self-heterodyne beat record, real (single photodetector) or complex
          (IQ front end), as an array or a Signal.  A phase trajectory is
          real too, so it cannot be rejected by type: real input logs a
          warning when its power sits near DC (below half the carrier, or
          below ``sampling_rate/400`` without ``f_shift``) or when it has no
          beat line, a peak 10 dB above the spectrum at half and 1.5 times
          its frequency (a drift-removed residual, or a beat too weak or too
          wide for its carrier to measure).
    method : IncrementSlope, IncrementSubtract, BetaSeparation, DshFmFit, DshIncrement or DshLorentzian
        The estimator and its parameters.
    sampling_rate : float, optional
        Sampling rate of the record in Hz (a property: the symbol rate for a
        per-symbol phase trajectory).  Taken from a Signal; required for
        arrays.  A value that disagrees with the Signal raises.

    Returns
    -------
    LinewidthEstimate
        ``value`` in Hz, as the subclass holding the method's diagnostics,
        on the host (see the module docstring for the class of each
        method).

    Raises
    ------
    TypeError
        If ``method`` is not one of the methods above.
    ValueError
        On complex input to a phase method, a missing ``sampling_rate`` or a
        delay below one sample.
    """
    name = "estimate_linewidth()"
    inp = SignalInput(samples, name)
    fs = inp.sampling_rate(sampling_rate)
    x, xp, _ = dispatch(inp.samples)
    kind = type(method)
    phase_fn: Callable[..., LinewidthEstimate] | None = None
    beat_fn: Callable[..., LinewidthEstimate] | None = None
    match kind.__name__:
        case "IncrementSlope" if kind is IncrementSlope:
            phase_fn = _increment_slope
        case "IncrementSubtract" if kind is IncrementSubtract:
            phase_fn = _increment_subtract
        case "BetaSeparation" if kind is BetaSeparation:
            phase_fn = _beta_separation
        case "DshFmFit" if kind is DshFmFit:
            beat_fn = _dsh_fm_psd
        case "DshIncrement" if kind is DshIncrement:
            beat_fn = _dsh_increment
        case "DshLorentzian" if kind is DshLorentzian:
            beat_fn = _dsh_lorentzian
    if phase_fn is not None:
        if xp.iscomplexobj(x):
            raise ValueError(
                f"{name}: {kind.__name__} reads a real phase trajectory in "
                "radians, got complex samples (extract it with "
                "carrier_phase_trajectory or dsh_phase, or use a Dsh* method "
                "for a beat record)."
            )
        return phase_fn(x, method, fs)
    if beat_fn is not None:
        f_shift = method.f_shift if kind in (DshFmFit, DshIncrement) else None
        _warn_if_phase_trajectory(x, f_shift, fs)
        return beat_fn(x, method, fs)
    raise TypeError(
        f"{name}: method must be IncrementSlope, IncrementSubtract, "
        "BetaSeparation, DshFmFit, DshIncrement or DshLorentzian, got "
        f"{kind.__name__}."
    )
