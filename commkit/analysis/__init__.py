"""Laser and carrier-phase characterization.

Post-processing of recovered signals and laser captures, as opposed to the
DSP stages that produce them:

- :func:`carrier_phase_trajectory`: the data-aided unwrapped carrier phase
  that the other analyses consume.
- :func:`separate_drift_phase_noise` and :func:`frequency_drift`: slow
  frequency drift against fast phase noise.
- :func:`fm_noise_psd` and :func:`dsh_fm_noise_psd`: FM-noise spectra.
- :func:`allan_deviation`: overlapping Allan deviation of the frequency.
- :func:`estimate_linewidth`: the laser linewidth, with one method object per
  estimator (:class:`IncrementSlope`, :class:`IncrementSubtract`,
  :class:`BetaSeparation` on phase trajectories; :class:`DshFmFit`,
  :class:`DshIncrement`, :class:`DshLorentzian` on delayed self-heterodyne
  beats, whose front end is :func:`dsh_beat` and :func:`dsh_phase`).

Sample-rate outputs (``carrier_phase_trajectory``,
``separate_drift_phase_noise``, ``frequency_drift(...).df``, ``dsh_phase``,
the FM-noise PSDs) stay on the input's device, so they chain without
transfers.  Summaries (:class:`LinewidthEstimate`, :class:`AllanDeviation`,
the :class:`FrequencyDrift` statistics) are reporting-layer fits: they
reduce on the device, transfer plot-sized arrays once and return host floats
(SISO) or ``(C,)`` arrays (MIMO).  Host-side NumPy is otherwise limited to
metadata (lag lists, segment sizes, tau grids) and the small fits on those
reductions.
"""

lazy from .allan import AllanDeviation, allan_deviation
lazy from .drift import FrequencyDrift, frequency_drift, separate_drift_phase_noise
lazy from .fm_noise import DshFmNoisePsd, dsh_fm_noise_psd, fm_noise_psd
lazy from .interferometry import dsh_beat, dsh_phase
lazy from .linewidth import (
    BetaSeparation,
    BetaSeparationEstimate,
    DshFmFit,
    DshFmFitEstimate,
    DshIncrement,
    DshIncrementEstimate,
    DshLorentzian,
    DshLorentzianEstimate,
    FmNoiseFitEstimate,
    IncrementEstimate,
    IncrementSlope,
    IncrementSlopeEstimate,
    IncrementSubtract,
    LinewidthEstimate,
    estimate_linewidth,
)
lazy from .trajectory import carrier_phase_trajectory

__all__ = [
    "AllanDeviation",
    "BetaSeparation",
    "BetaSeparationEstimate",
    "DshFmFit",
    "DshFmFitEstimate",
    "DshFmNoisePsd",
    "DshIncrement",
    "DshIncrementEstimate",
    "DshLorentzian",
    "DshLorentzianEstimate",
    "FmNoiseFitEstimate",
    "FrequencyDrift",
    "IncrementEstimate",
    "IncrementSlope",
    "IncrementSlopeEstimate",
    "IncrementSubtract",
    "LinewidthEstimate",
    "allan_deviation",
    "carrier_phase_trajectory",
    "dsh_beat",
    "dsh_fm_noise_psd",
    "dsh_phase",
    "estimate_linewidth",
    "fm_noise_psd",
    "frequency_drift",
    "separate_drift_phase_noise",
]
