"""Equalization: the inverses of channel and front-end responses.

- Sequential (symbol-by-symbol) equalizers :func:`lms` and :func:`rls`
  (trained, decision-directed or pilot-aided) and :func:`cma` and :func:`rde`
  (blind or pilot-aided), as Numba loops on the CPU; :class:`EqualizerPilots`
  runs any of them pilot-aided (hybrid or ``pilots_only=True``).
- Frequency-domain block equalizers :func:`block_lms`, :func:`block_cma` and
  :func:`block_rde`, on the input's device (CUDA graphs on the GPU,
  pilot-aided included).
- Linear block equalization: :func:`estimate_channel` (a
  :class:`ChannelEstimate` from a known reference), :func:`correct_channel`
  (its ZF / MMSE inverse) and :func:`apply_taps` (frozen taps).
- Square-law detection: :func:`correct_square_law` recovers a
  single-sideband field from its intensity, exactly with
  :class:`KramersKronig` or approximately with :class:`SSBICancellation`.
- Sequence detection: :func:`mlse`, the maximum-likelihood sequence through
  a known ISI channel (Viterbi), and :func:`prediction_error_filter`, which
  whitens a coloured noise for it.
- Gain: :func:`estimate_gain` (data-aided against a reference or blind M2M4
  against a constellation, a :class:`GainEstimate`) and :func:`correct_gain`,
  which puts symbols on the reference's or constellation's scale before LLRs.
- Polarization demultiplexing: :func:`estimate_polarization` (a
  :class:`PolarizationEstimate`) with :class:`PolarizationTones` (a
  :class:`PolarizationTonesEstimate`), and
  :func:`correct_polarization`.
- Fiber: :func:`estimate_chromatic_dispersion` (blind
  :class:`ClockToneScan` and :class:`FourthMomentScan`, giving a
  :class:`DispersionScanEstimate`, and data-aided :class:`QuadraticPhaseFit`,
  giving a :class:`QuadraticPhaseFitEstimate`) and
  :func:`correct_chromatic_dispersion`, the inverse of
  :func:`commkit.impairments.apply_chromatic_dispersion` (its FIR filter
  designed by :func:`dispersion_compensation_taps`), and digital
  backpropagation :func:`correct_fiber_propagation`, the inverse of
  :func:`commkit.impairments.apply_fiber_propagation`.
- IQ imbalance: :func:`estimate_iq_imbalance` (an
  :class:`IQImbalanceEstimate`) and :func:`correct_iq_imbalance` with an
  estimate, :class:`Lowdin` or :class:`GramSchmidt`, the inverse of
  :func:`commkit.impairments.apply_iq_imbalance`.

The adaptive equalizers take ``(N,)`` or butterfly-MIMO ``(C, N)`` input,
run optional inline carrier-phase recovery (``cpr=PLL()`` or ``BPS()``) and
return an :class:`EqualizerResult`, whose ``state`` (an
:class:`EqualizerState`) continues a later call with ``state=``.
"""

lazy from .adaptive import (
    EqualizerPilots,
    EqualizerResult,
    EqualizerState,
    block_cma,
    block_lms,
    block_rde,
    cma,
    lms,
    rde,
    rls,
)
lazy from .fiber import (
    ChromaticDispersionEstimate,
    ClockToneScan,
    DispersionScanEstimate,
    FourthMomentScan,
    QuadraticPhaseFit,
    QuadraticPhaseFitEstimate,
    correct_chromatic_dispersion,
    correct_fiber_propagation,
    dispersion_compensation_taps,
    estimate_chromatic_dispersion,
)
lazy from .gain import GainEstimate, correct_gain, estimate_gain
lazy from .iq import (
    GramSchmidt,
    IQImbalanceEstimate,
    Lowdin,
    correct_iq_imbalance,
    estimate_iq_imbalance,
)
lazy from .linear import (
    ChannelEstimate,
    apply_taps,
    correct_channel,
    estimate_channel,
)
lazy from .polarization import (
    PolarizationEstimate,
    PolarizationTones,
    PolarizationTonesEstimate,
    correct_polarization,
    estimate_polarization,
)
lazy from .sequence import mlse, prediction_error_filter
lazy from .square_law import KramersKronig, SSBICancellation, correct_square_law

__all__ = [
    "ChannelEstimate",
    "ChromaticDispersionEstimate",
    "ClockToneScan",
    "DispersionScanEstimate",
    "EqualizerPilots",
    "EqualizerResult",
    "EqualizerState",
    "FourthMomentScan",
    "GainEstimate",
    "GramSchmidt",
    "IQImbalanceEstimate",
    "KramersKronig",
    "Lowdin",
    "PolarizationEstimate",
    "PolarizationTones",
    "PolarizationTonesEstimate",
    "QuadraticPhaseFit",
    "QuadraticPhaseFitEstimate",
    "SSBICancellation",
    "apply_taps",
    "block_cma",
    "block_lms",
    "block_rde",
    "cma",
    "correct_channel",
    "correct_chromatic_dispersion",
    "correct_fiber_propagation",
    "correct_gain",
    "correct_iq_imbalance",
    "correct_polarization",
    "correct_square_law",
    "dispersion_compensation_taps",
    "estimate_channel",
    "estimate_chromatic_dispersion",
    "estimate_gain",
    "estimate_iq_imbalance",
    "estimate_polarization",
    "lms",
    "mlse",
    "prediction_error_filter",
    "rde",
    "rls",
]
