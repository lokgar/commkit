"""Phase corrections, cycle-slip repair and ambiguity resolution.

:func:`smooth_phase` and :func:`correct_cycle_slips` on phase
trajectories, with the :class:`CycleSlip` configuration nested in the
estimation methods; the static :class:`ConstantPhase` rotation; and
:func:`resolve_phase_ambiguity` and :func:`resolve_channel_permutation`
against the reference.
"""

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
lazy from scipy.optimize import linear_sum_assignment

from .. import _fft
from .._array import (
    as_2d,
    broadcast_channels,
    freeze_host,
    require_finite,
    require_int,
    restore_1d,
)
from .._value import _Value
from ..backend import ArrayType, dispatch, to_device
from ..core._signal_input import S, SignalInput
from ..logger import logger
from ..math import _remove_linear_trend
from ._common import _Context, _interp_block_phases
from .estimates import BlockPhaseEstimate, CarrierPhaseEstimate
lazy from . import _numba_loops

__all__ = [
    "CycleSlip",
    "ConstantPhase",
    "correct_cycle_slips",
    "resolve_channel_permutation",
    "resolve_phase_ambiguity",
    "smooth_phase",
]


def _log_phase_summary(
    phi: ArrayType,
    prefix_fmt: str,
    prefix_args: tuple[Any, ...],
    suffix_fmt: str,
    suffix_args: tuple[Any, ...],
) -> None:
    r"""Log the mean and standard deviation of a CPR phase in degrees (INFO).

    Every CPR estimator (BPS, Viterbi-Viterbi, Tikhonov, the PLL and the
    pilot methods) ends with this diagnostic: one host transfer of the phase
    trajectory (skipped when INFO logging is disabled), then the mean and
    standard deviation in degrees, logged as::

        prefix_fmt + ": phase mean=%.2f°, std=%.2f° " + suffix_fmt

    Parameters
    ----------
    phi : array_like
        Phase trajectory in radians, any shape, on either device.
    prefix_fmt : str
        ``%``-style format before the fixed part.
    prefix_args : tuple
        Arguments of ``prefix_fmt`` (the algorithm name, ...).
    suffix_fmt : str
        ``%``-style format after the fixed part.
    suffix_args : tuple
        Arguments of ``suffix_fmt`` (block or pilot counts, channel count,
        ...).
    """
    if not logger.isEnabledFor(logging.INFO):
        return
    phi_np = to_device(phi, "cpu")
    mean_deg = float(np.mean(phi_np)) * 180.0 / np.pi
    std_deg = float(np.std(phi_np)) * 180.0 / np.pi
    fmt = prefix_fmt + ": phase mean=%.2f°, std=%.2f° " + suffix_fmt
    logger.info(fmt, *prefix_args, mean_deg, std_deg, *suffix_args)


# -----------------------------------------------------------------------------
# PHASE-TRACK UTILITIES (array-only)
# -----------------------------------------------------------------------------
# smooth_phase: Zero-phase Wiener smoother on a phase trajectory.
# correct_cycle_slips: Cycle-slip detection/correction on a phase trajectory.
#
# Both operate on a phase trajectory - a derived quantity, not raw IQ samples
# or any field a Signal carries - so neither is Signal-aware.


def smooth_phase(
    phase: ArrayType,
    *,
    process_variance: float | None = None,
    measurement_variance: float | None = None,
    linewidth: float | None = None,
    sampling_rate: float | None = None,
    detrend: bool = True,
) -> ArrayType:
    r"""Smooth a random-walk (Wiener) carrier phase with the zero-phase Wiener filter.

    The minimum-variance estimate of a phase that random-walks with
    per-sample increment variance ``q``, observed in white estimation noise
    of variance ``r``: the non-causal Wiener filter

        H(ω)     = S_φ(ω) / (S_φ(ω) + r),
        S_φ(ω)   = q / (2 - 2 cos ω),

    applied in the frequency domain (FFT, multiplication by the real, even
    ``H``, inverse FFT), so it is zero-phase (no group delay) and costs
    ``O(N log N)``.  It reaches the smallest residual phase error for the
    given ``q`` and ``r``, trading tracking lag against noise by itself,
    where a fixed extraction bandwidth has to be tuned by hand.

    Only the two scalars matter, not where the track came from: ``q`` is
    given directly or derived from a linewidth, ``r`` is the
    ``measurement_variance``, however it was measured.

    It filters the phase track only, so a correction derived from it stays
    unit-modulus: applied to the samples, it cannot hide their excess noise.

    Parameters
    ----------
    phase : array_like
        Unwrapped phase track, ``(N,)`` or ``(C, N)`` (e.g. the ``value`` of a
        ``PilotTone`` or ``PilotTones`` estimate), in radians.
    process_variance : float, optional
        Variance ``q`` of the per-sample phase increment in rad² (the
        random-walk strength).  Give it, or ``linewidth`` and
        ``sampling_rate`` to derive it.
    measurement_variance : float, optional
        Variance ``r`` of the additive estimation noise per sample, in rad².
        Required.
    linewidth, sampling_rate : float, optional
        Instead of ``process_variance``: the combined oscillator linewidth in
        Hz and the sampling rate of ``phase`` in Hz, which give
        ``q = 2π·linewidth / sampling_rate``.  Both together, and only without
        ``process_variance``.
    detrend : bool, default True
        Remove each channel's linear trend (its slope) before filtering and
        add it back after.  The random-walk PSD diverges at DC, so a ramp (a
        residual frequency offset) would otherwise be distorted; the filter
        passes a constant offset unchanged (``H(0) = 1``) either way.

    Returns
    -------
    ndarray
        Smoothed float64 phase, same shape and device as ``phase``.

    Raises
    ------
    ValueError
        Without ``measurement_variance``; without ``process_variance`` or
        both ``linewidth`` and ``sampling_rate``, or with ``process_variance``
        and either of them; for a variance, ``linewidth`` or
        ``sampling_rate`` that is not finite and ``> 0``; or for an empty
        ``phase``.
    TypeError
        If a variance, ``linewidth`` or ``sampling_rate`` is not a real
        number.
    """
    if process_variance is None:
        if linewidth is None or sampling_rate is None:
            raise ValueError(
                "smooth_phase(): provide process_variance, or both linewidth "
                "and sampling_rate."
            )
        lw = require_finite(linewidth, "smooth_phase(): linewidth", low=0.0)
        fs = require_finite(sampling_rate, "smooth_phase(): sampling_rate", low=0.0)
        process_variance = 2.0 * np.pi * lw / fs
    elif linewidth is not None or sampling_rate is not None:
        raise ValueError(
            "smooth_phase(): provide process_variance or linewidth/sampling_rate, not both."
        )
    if measurement_variance is None:
        raise ValueError("smooth_phase(): provide measurement_variance.")
    q = require_finite(process_variance, "smooth_phase(): process_variance", low=0.0)
    r = require_finite(
        measurement_variance, "smooth_phase(): measurement_variance", low=0.0
    )

    phase, xp, _ = dispatch(phase)
    phase, was_1d = as_2d(phase, name="phase")
    C, N = phase.shape
    if N == 0:
        raise ValueError("smooth_phase(): phase must be non-empty.")
    phi = phase.astype(xp.float64)

    # Detrend per channel so the DC-divergent random-walk PSD does not distort
    # the residual-FOE ramp; restore the slope after filtering.  Only the
    # slope is removed (_remove_linear_trend keeps the mean) - the
    # Wiener gain forces H[0] = 1.0 below, so a constant offset passes through
    # filtering unchanged regardless of whether it was present going in.
    xc = xp.arange(N, dtype=xp.float64) - 0.5 * (N - 1)
    if detrend:
        phi_c, slope = _remove_linear_trend(phi)
    else:
        phi_c = phi
        slope = xp.zeros(C, dtype=xp.float64)

    # Real, even Wiener gain H(ω); keep DC (H[0]=1) where S_φ -> ∞.  The phase
    # track is real, so the filter runs on the half spectrum (rfft/irfft) -
    # half the transform work and spectrum memory of the full complex FFT.
    # The track is mirrored to 2N samples first: the FFT filters circularly,
    # and a walk's two ends (which detrending does not bring together) were
    # blended across the wrap: 2.7x the interior error at the edges.
    omega = 2.0 * xp.pi * xp.fft.rfftfreq(2 * N)
    denom_w = 2.0 - 2.0 * xp.cos(omega)
    denom_w = xp.where(denom_w <= 0.0, xp.full_like(denom_w, 1e-300), denom_w)
    S = q / denom_w
    H = S / (S + r)
    H[0] = 1.0

    mirrored = xp.concatenate([phi_c, phi_c[:, ::-1]], axis=-1)
    spectrum = _fft.rfft(mirrored, axis=-1) * H[None, :]
    phi_s = _fft.irfft(spectrum, n=2 * N, axis=-1)[:, :N]
    phi_s = phi_s + slope[:, None] * xc[None, :]

    if logger.isEnabledFor(logging.INFO):
        # Two std reductions + host syncs, needed only for the line below.
        std_in = float(xp.std(phi_c))
        std_out = float(xp.std(phi_s - slope[:, None] * xc[None, :]))
        logger.info(
            "Wiener phase smoother: q=%.3g, r=%.3g rad², residual std %.2f° -> %.2f°.",
            q,
            r,
            np.degrees(std_in),
            np.degrees(std_out),
        )

    return restore_1d(was_1d, phi_s)


def correct_cycle_slips(
    phase: ArrayType,
    *,
    symmetry: int = 4,
    history: int = 20,
    threshold: float = np.pi / 4,
) -> ArrayType:
    """Detect and correct cycle slips in a phase trajectory.

    After the M-fold unwrap, cycle slips can remain where the unwrap chose
    the wrong branch.  The trajectory is scanned in order: each value is
    predicted by a linear fit through up to ``history`` past corrected
    values (the previous value while fewer than ``min(10, history)`` are
    available), and a deviation beyond ``threshold`` is corrected by the
    nearest integer multiple of ``2π/symmetry``.

    Parameters
    ----------
    phase : array_like
        Phase trajectory in radians after the M-fold unwrap, ``(B,)`` or
        ``(C, B)`` (each row repaired on its own), e.g. block phases.
    symmetry : int, default 4
        Rotational symmetry of the constellation; the correction quantum is
        ``2π/symmetry`` (4 for square and cross QAM, M for M-PSK, 1 for pilot
        phases, whose quantum is ``2π``).
    history : int, default 20
        Past corrected values in the linear fit, sized for 32-symbol block
        phases (the 640 symbols of :class:`CycleSlip`'s default).  The fit lags
        a wandering phase: keep ``2π·Δν·Δt·history < threshold²/2`` for a
        linewidth ``Δν`` and a spacing ``Δt`` between values (see
        :class:`CycleSlip`).
    threshold : float, default π/4
        Deviation from the prediction that declares a slip; ``π/4`` is half
        the quantum for 4-fold symmetry.

    Returns
    -------
    ndarray
        Corrected float64 trajectory, shaped as ``phase``, a new array on
        the input's device.

    Raises
    ------
    ValueError
        If ``phase`` is not 1-D or 2-D.

    Notes
    -----
    A sequential scan per row, Numba-compiled on the CPU; GPU input makes
    one host round trip for the whole array.
    """
    symmetry = require_int(symmetry, "correct_cycle_slips(): symmetry", low=1)
    history = require_int(history, "correct_cycle_slips(): history", low=1)
    require_finite(threshold, "correct_cycle_slips(): threshold", low=0.0)
    phase, xp, _ = dispatch(phase)
    if phase.ndim not in (1, 2):
        raise ValueError(f"phase must be (B,) or (C, B), got shape {phase.shape}.")
    host = np.array(to_device(phase, "cpu"), dtype=np.float64, ndmin=2)  # a copy
    out = _numba_loops.cycle_slip(host, int(symmetry), int(history), float(threshold))
    return xp.asarray(out.reshape(phase.shape))


@dataclass(frozen=True)
class CycleSlip:
    """Cycle-slip repair of a phase trajectory, nested in a CPR method.

    Each value is predicted by a linear fit through up to ``history`` past
    repaired values; a deviation beyond ``threshold`` is snapped back by the
    nearest multiple of the method's ambiguity quantum (see
    :func:`correct_cycle_slips`).

    Parameters
    ----------
    history : int, optional
        Past values in the linear fit, counted in values of the trajectory
        (blocks for BPS, Viterbi-Viterbi and Tikhonov, symbols for the PLL
        and for an equalizer's inline ``cpr=``, pilots for ``PilotInterpolation``),
        not in symbols.  By default the values that span 640 symbol periods,
        at least 10: 20 blocks for ``BPS()``, 640 symbols for an equalizer's
        inline ``BPS``.  For the PLL (standalone or inline) the default is
        twice the loop memory, ``2/(B·T) = 8/μ`` symbols, between 10 and 640.
    threshold : float, default π/4
        Deviation in radians that declares a slip.

    Notes
    -----
    The fit lags a wandering phase.  For a Wiener phase of linewidth ``Δν``
    sampled every ``Δt`` (``block_size`` symbol periods for the block
    methods), the one-step prediction error of a ``history``-point line has
    variance ``≈ (2/15)·2πΔνΔt·history + σ_v²`` for ``history ≳ 20``, with
    ``σ_v²`` the estimator noise.  A deviation beyond ``threshold`` is
    snapped by a full quantum and the following values follow it, so one
    false detection leaves a lasting slip.  Keep::

        2π·Δν·Δt·history < threshold² / 2

    which puts ``threshold`` about 3.9 standard deviations out.  At 32 GBd
    with ``BPS()`` (``block_size=32``) and ``threshold=π/4`` this allows
    ``Δν·history ≲ 50 MHz``: ``history=100`` adds slips at a 1 MHz
    linewidth, ``history=20`` does not.  The default span of 640 symbols
    holds up to ``Δν ≈ 2.4 MHz`` at 32 GBd for every method.  Below about 10
    values the fit's noise gain ``1 + 4/history`` dominates instead, at low
    SNR.

    A PLL's trajectory is already smoothed by the loop, so its default
    history is short, which keeps the rule above for ``2π·Δν·T < B·T/6.5``
    (the 640-symbol span broke it at ``B·T = 2e-2``, ``2π·Δν·T = 2π·1e-4``,
    and more than doubled the slips there).  The repair still cannot undo a
    PLL slip: the loop drifts by a quantum over about ``1/(B·T)`` symbols,
    which the fit follows like phase noise (16-QAM at 16 dB at that
    operating point: the same slips with and without the repair).  Pilots
    (``PilotInterpolation``) bound such slips instead.

    Examples
    --------
    >>> est = estimate_carrier_phase(y, BPS(cycle_slip=CycleSlip(history=50)))
    """

    history: int | None = None
    threshold: float = np.pi / 4

    def __post_init__(self) -> None:
        if self.history is not None:
            require_int(self.history, "history", low=1)
        require_finite(self.threshold, "threshold", low=0.0)

    def _history_values(self, spacing: float, default: int | None = None) -> int:
        """``history`` for a trajectory with ``spacing`` symbol periods per value.

        ``default`` replaces the 640-symbol span when ``history`` is not set
        (the PLL's, from its loop bandwidth).
        """
        if self.history is not None:
            return self.history
        if default is not None:
            return default
        return max(10, round(_HISTORY_SPAN / spacing))


# Symbol periods the default ``CycleSlip`` history spans, whatever the method.
_HISTORY_SPAN = 640


def _block_phase_estimate(
    phi_u: ArrayType,
    cycle_slip: CycleSlip | None,
    M: int,
    num_symbols: int,
    num_channels: int,
    block_size: int,
    xp: Any,
) -> BlockPhaseEstimate:
    """The estimate of an unwrapped block phase trajectory ``(R, N_blocks)``.

    Shared by the block estimators (BPS, Viterbi-Viterbi, Tikhonov): cycle
    slips are repaired, the phase is interpolated over the symbols, and a
    joint trajectory (``R = 1`` for ``num_channels > 1``) is copied to every
    channel.
    """
    phi_u = _repair_slips(phi_u, cycle_slip, M, block_size)
    phi_full = _interp_block_phases(phi_u, num_symbols, block_size, xp)
    num_blocks = phi_u.shape[-1]
    if phi_u.shape[0] != num_channels:
        phi_full = xp.broadcast_to(phi_full, (num_channels, num_symbols)).copy()
        phi_u = xp.broadcast_to(phi_u, (num_channels, num_blocks)).copy()
    return BlockPhaseEstimate(
        value=phi_full,
        block_centers=np.arange(num_blocks, dtype=np.float64) * block_size
        + (block_size - 1) / 2,
        block_phase=phi_u,
    )


def _repair_slips(
    phase: ArrayType,
    cycle_slip: CycleSlip | None,
    symmetry: int,
    spacing: float,
    default_history: int | None = None,
) -> ArrayType:
    """Row-wise cycle-slip repair of a ``(R, B)`` trajectory (one host round
    trip for all rows).

    ``spacing`` is the number of symbol periods between trajectory values;
    ``default_history`` replaces the 640-symbol default span.
    """
    if cycle_slip is None:
        return phase
    history = cycle_slip._history_values(spacing, default_history)
    out = correct_cycle_slips(
        phase, symmetry=symmetry, history=history, threshold=cycle_slip.threshold
    )
    return out.astype(phase.dtype, copy=False)


# -----------------------------------------------------------------------------
# DATA-AIDED STATIC ROTATION
# -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ConstantPhase(_Value):
    """One constant carrier phase per channel, fitted to known symbols.

    A rotationally invariant blind equalizer (CMA, RDE) leaves an arbitrary
    constant phase on each output channel, not limited to the discrete grid
    that :func:`resolve_phase_ambiguity` tests.  The ML estimate per channel
    is ``θ = ∠ Σ y·s*`` over the overlap of the samples and the known
    symbols; the trajectory is constant.

    Parameters
    ----------
    symbols : array_like, optional
        Known transmitted symbols, ``(N_ref,)`` (shared) or ``(C, N_ref)``.
        Only the first ``min(N, N_ref)`` symbols are used.  Defaults to the
        Signal's ``reference`` symbols.
    num_skip_symbols : int, default 0
        Leading symbols excluded from the estimate (an unconverged
        equalizer transient).

    Examples
    --------
    >>> y = correct_carrier_phase(sig, ConstantPhase())  # sig.reference
    >>> y = correct_carrier_phase(y_arr, ConstantPhase(symbols=tx, num_skip_symbols=500))
    """

    symbols: np.ndarray | None = None
    num_skip_symbols: int = 0

    def __post_init__(self) -> None:
        require_int(self.num_skip_symbols, "num_skip_symbols", low=0)
        if self.symbols is not None:
            symbols = freeze_host(self, "symbols", self.symbols)
            if symbols.ndim not in (1, 2):
                raise ValueError(
                    f"symbols must have shape (N,) or (C, N), got {symbols.shape}."
                )


def _data_aided(
    x: ArrayType, method: ConstantPhase, ctx: _Context
) -> CarrierPhaseEstimate:
    if ctx.reference is None:
        raise ValueError(
            "estimate_carrier_phase(): ConstantPhase needs known symbols (pass "
            "ConstantPhase(symbols=...) or a Signal with a reference)."
        )
    x, xp, _ = dispatch(x)
    C, N = x.shape
    ref = broadcast_channels(xp.asarray(ctx.reference), C, xp, name="symbols")
    n = min(N, ref.shape[-1])
    skip = method.num_skip_symbols
    if skip >= n:
        raise ValueError(
            f"num_skip_symbols={skip} must be less than the number of known "
            f"symbols used ({n})."
        )
    # Products in the samples' precision (a complex128 reference would
    # promote the whole record), summed in double.
    ref = ref.astype(xp.result_type(x.dtype, xp.complex64), copy=False)
    corr = xp.sum(
        x[:, skip:n] * xp.conj(ref[:, skip:n]), axis=-1, dtype=xp.complex128
    )  # (C,)
    theta = xp.angle(corr)
    if logger.isEnabledFor(logging.INFO):
        deg = np.degrees(to_device(theta, "cpu"))
        logger.info(
            "CPR (data-aided): theta per channel %s°", np.round(deg, 2).tolist()
        )
    return CarrierPhaseEstimate(value=xp.broadcast_to(theta[:, None], (C, N)).copy())


# -----------------------------------------------------------------------------
# AMBIGUITY RESOLUTION (Signal-aware)
# -----------------------------------------------------------------------------
# resolve_channel_permutation: Fix a MIMO polarization/channel-order swap.
# resolve_phase_ambiguity:     Fix a rotational (k·2π/symmetry_order) ambiguity.
# Both correct a Signal's samples against reference.symbols.


def _pairing_scores(y: ArrayType, s: ArrayType, xp: Any, metric: str) -> np.ndarray:
    """``(C_out, C_ref)`` match scores between output and reference streams.

    Higher is better, so the assignment below maximizes the total score.

    * ``"coherence"``: the normalized cross-correlation magnitude
      ``|<y_i, s_j>| / (||y_i|| ||s_j||)``, in ``[0, 1]``.  One matrix
      product, and blind to any constant phase rotation.
    * ``"phase_increment"``: minus the variance of the wrapped increment of
      the phase error, ``Var(Δ angle(y_i · conj(s_j)))``.  Immune not only to
      a constant rotation but to a residual frequency offset and to phase noise,
      which drive the coherence sum toward zero for every pairing (the
      rotating phasor averages out) and make ``"coherence"`` unusable on
      records whose carrier phase is deliberately left intact.  Evaluated one
      reference stream at a time so the working set stays ``(C, N)`` rather
      than ``(C, C, N)``.
    """
    if metric == "coherence":
        yn = y / xp.maximum(xp.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
        sn = s / xp.maximum(xp.linalg.norm(s, axis=-1, keepdims=True), 1e-12)
        return to_device(xp.abs(yn @ xp.conj(sn).T), "cpu")
    if metric == "phase_increment":
        if y.shape[-1] < 2:
            raise ValueError(
                "resolve_channel_permutation(metric='phase_increment') needs at "
                f"least 2 symbols, got {y.shape[-1]}."
            )
        s = s.astype(np.result_type(y.dtype, np.complex64), copy=False)
        cols = []
        for j in range(s.shape[0]):
            d = xp.diff(
                xp.angle(y * xp.conj(s[j][None, :])).astype(xp.float64), axis=-1
            )
            d -= xp.round(d / (2.0 * np.pi)) * (2.0 * np.pi)
            cols.append(xp.var(d, axis=-1))
        return to_device(-xp.stack(cols, axis=-1), "cpu")
    raise ValueError(
        f"Unknown metric {metric!r} (use 'coherence' or 'phase_increment')."
    )


def resolve_channel_permutation(
    symbols: S,
    reference: ArrayType | None = None,
    *,
    num_skip_symbols: int = 0,
    metric: str = "coherence",
) -> S:
    """Resolve a polarization (channel) permutation after MIMO equalization.

    A MIMO (butterfly) equalizer can emit the streams in a permuted order
    (output 0 carrying polarization 1, ...): a valid demultiplexing that
    per-channel metrics, which compare ``output[i]`` with ``reference[i]``,
    would score as random.  This matches each output stream to the reference
    stream it carries (the one-to-one assignment that maximizes the
    rotation-invariant correlation magnitude ``|Σ yᵢ · conj(sⱼ)|``) and
    reorders ``symbols`` to the reference order.

    Run it before :func:`resolve_phase_ambiguity` (it is rotation-invariant,
    so the two compose) and before SER and BER.  After a converged trained
    equalizer the outputs already follow the training order and this is a
    no-op; it is meant for blind equalizers, whose output order is
    arbitrary.  Only a constant permutation is resolved: a swap in the
    middle of a record is an equalizer-tracking problem, not a labeling
    one.

    Parameters
    ----------
    symbols : array_like or Signal
        Recovered symbols, ``(N,)`` or ``(C, N)``.  Returned unchanged for SISO.
        A Signal must be at one sample per symbol; its ``reference.symbols``
        is the default reference.
    reference : array_like, optional
        Known transmitted symbols, same layout as ``symbols`` (the full
        sequence, a pilot subset, or any known reference).  Required for
        arrays.
    num_skip_symbols : int, default 0
        Leading symbols excluded from the correlation scoring (e.g. an
        unconverged transient).  The reorder still covers the full input.
    metric : {"coherence", "phase_increment"}, default "coherence"
        How output streams are scored against reference streams.
        ``"coherence"`` is the rotation-invariant correlation magnitude, the
        right choice after carrier recovery.  ``"phase_increment"`` scores by
        the negated variance of the wrapped phase-error increment, which a
        residual frequency offset and strong phase noise do not disturb: use
        it on records whose carrier phase is left in on purpose (e.g. the
        frozen-tap output that feeds
        :func:`commkit.analysis.carrier_phase_trajectory`), where the
        coherence sum falls towards zero for every pairing and the assignment
        would be arbitrary.

    Returns
    -------
    ndarray or Signal
        ``symbols`` with channels reordered to the reference order; same
        shape, dtype and device.  A Signal gives a new Signal with the
        samples reordered (its reference is already in that order).
    """
    name = "resolve_channel_permutation()"
    inp = SignalInput(symbols, name)
    x = inp.symbols()
    resolved = _resolve_channel_permutation_array(
        x,
        inp.reference_symbols(reference, required=True),
        num_skip_symbols=num_skip_symbols,
        metric=metric,
    )
    return inp.wrap(resolved)


def _resolve_channel_permutation_array(
    symbols: ArrayType,
    ref_symbols: ArrayType,
    *,
    num_skip_symbols: int = 0,
    metric: str = "coherence",
) -> ArrayType:
    """Array-only channel assignment implementation."""
    if metric not in ("coherence", "phase_increment"):
        raise ValueError(
            f"resolve_channel_permutation(): metric must be 'coherence' or "
            f"'phase_increment', got {metric!r}."
        )
    num_skip_symbols = require_int(
        num_skip_symbols, "resolve_channel_permutation(): num_skip_symbols", low=0
    )
    symbols, xp, _ = dispatch(symbols)
    was_1d = symbols.ndim == 1
    if was_1d:
        return symbols
    C, N = symbols.shape
    if C == 1:
        return symbols

    ref = broadcast_channels(xp.asarray(ref_symbols), C, xp, name="ref_symbols")
    n = min(N, ref.shape[-1])
    if num_skip_symbols >= n:
        raise ValueError(
            f"resolve_channel_permutation(): num_skip_symbols={num_skip_symbols} "
            f"leaves no symbols (n={n})."
        )
    y = symbols[:, num_skip_symbols:n]
    s = ref[:, num_skip_symbols:n]

    M = _pairing_scores(y, s, xp, metric)  # (C_out, C_ref), higher = better

    _, perm = linear_sum_assignment(-M)  # perm[i] = ref stream matched by output i
    perm = np.asarray(perm)
    inv = np.argsort(perm)  # reorder: out'[j] is the output carrying ref j

    assigned = M[np.arange(C), perm]
    is_identity = bool(np.array_equal(perm, np.arange(C)))
    matrix_str = np.array2string(M, precision=2, suppress_small=True)
    if metric == "coherence":
        weak = float(assigned.min()) < 0.3
        quality = f"min coherence {float(assigned.min()):.2f}"
    else:
        # A mismatched pairing leaves a uniformly distributed phase error,
        # whose increment variance approaches 2π²/3 ≈ 6.6 rad²; a locked
        # pairing sits orders of magnitude below that.
        worst = float(-assigned.min())
        weak = worst > 1.0
        quality = f"max increment variance {worst:.2f} rad²"
    if weak:
        # An output did not lock to any distinct reference stream - the demux
        # likely collapsed (both outputs on one pol) rather than swapped.
        logger.warning(
            "resolve_channel_permutation: weak match (%s) - streams may not "
            "be cleanly separated (EQ collapse?). Applying best assignment "
            "%s anyway. Score matrix (rows=out, cols=ref):\n%s",
            quality,
            perm.tolist(),
            matrix_str,
        )
    elif is_identity:
        logger.info(
            "resolve_channel_permutation: identity %s (no swap).", perm.tolist()
        )
    else:
        logger.info(
            "resolve_channel_permutation: POLARIZATION SWAP %s - "
            "reordering outputs to reference order. "
            "Score matrix (rows=out, cols=ref):\n%s",
            perm.tolist(),
            matrix_str,
        )

    return symbols[xp.asarray(inv)]


def resolve_phase_ambiguity(
    symbols: S,
    reference: ArrayType | None = None,
    *,
    constellation: Any = None,
    symmetry: int | None = None,
    num_skip_symbols: int = 0,
) -> S:
    """Resolve the rotational phase ambiguity left by blind carrier recovery.

    Blind CPR (Viterbi-Viterbi, BPS, Tikhonov, PLL) cannot tell the
    ``symmetry`` rotated copies of the constellation apart.  The ML choice
    of rotation ``k·2π/symmetry`` is the one closest to ``-∠ Σ y·s*`` against
    the known symbols, and the symbols are returned rotated by it.

    For MIMO input each channel is resolved independently: after MIMO
    equalization the output streams can land on different branches.

    Parameters
    ----------
    symbols : array_like or Signal
        Received symbols after carrier-phase correction, ``(N,)`` or
        ``(C, N)``.  A Signal must be at one sample per symbol; its
        ``reference.symbols`` is the default reference.
    reference : array_like, optional
        Known transmitted symbols, ``(N,)`` or ``(C, N)``.  Required for
        arrays.
    constellation : Constellation, optional
        Its ``rotational_symmetry`` is the default ``symmetry``.  Defaults to
        the Signal's ``constellation``.
    symmetry : int, optional
        Number of rotations tested; overrides the constellation's.  One of
        the two is required.
    num_skip_symbols : int, default 0
        Leading symbols excluded from the estimate (an unconverged
        transient); the rotation still covers the full input.  Must be less
        than the symbol count.

    Returns
    -------
    ndarray or Signal
        Rotated symbols, same shape and dtype; a Signal gives a new Signal.
    """
    name = "resolve_phase_ambiguity()"
    inp = SignalInput(symbols, name)
    x = inp.symbols()
    constellation = inp.constellation(constellation)
    if symmetry is None and constellation is None:
        raise ValueError(f"{name} requires constellation or symmetry.")
    resolved = _resolve_phase_ambiguity_array(
        x,
        inp.reference_symbols(reference, required=True),
        constellation,
        symmetry=symmetry,
        num_skip_symbols=num_skip_symbols,
    )
    return inp.wrap(resolved)


def _resolve_phase_ambiguity_array(
    symbols: ArrayType,
    ref_symbols: ArrayType,
    constellation: Any,
    *,
    symmetry: int | None,
    num_skip_symbols: int = 0,
) -> ArrayType:
    """Array-only rotational-ambiguity resolution."""
    if symmetry is not None:
        symmetry = require_int(symmetry, "resolve_phase_ambiguity(): symmetry", low=1)
    num_skip_symbols = require_int(
        num_skip_symbols, "resolve_phase_ambiguity(): num_skip_symbols", low=0
    )
    symbols, xp, _ = dispatch(symbols)
    symbols, was_1d = as_2d(symbols, name="symbols")
    C, N = symbols.shape

    if num_skip_symbols >= N:
        raise ValueError(
            f"num_skip_symbols={num_skip_symbols} must be less than the total "
            f"symbol count N={N}."
        )

    ref = broadcast_channels(xp.asarray(ref_symbols), C, xp, name="ref_symbols")

    if symmetry is None:
        symmetry = int(constellation.rotational_symmetry)
    else:
        symmetry = int(symmetry)

    step = 2.0 * np.pi / symmetry

    # ML phase ambiguity estimator: the optimal rotation maximizes
    # Re(e^{jkθ} · Σ y_n s_n*), which equals choosing k closest to
    # -∠(Σ y_n s_n*) / step.  Single inner product replaces symmetry
    # full SER passes.  All channels batched: one D2H of the (C,) angles
    # instead of one float() sync per channel.
    seg_y = symbols[:, num_skip_symbols:]
    seg_r = ref[:, num_skip_symbols:]
    corr = xp.sum(seg_y * xp.conj(seg_r), axis=-1)  # (C,)
    theta_np = -to_device(xp.angle(corr), "cpu")  # (C,) float64, one transfer
    best_k_np = np.round(theta_np / step).astype(np.int64) % symmetry
    rotation = np.exp(1j * best_k_np * step)
    if not xp.iscomplexobj(symbols):
        # A real record (PAM, BPSK) can only be turned by 0 or π.
        if np.any(np.abs(rotation.imag) > 1e-9):
            raise ValueError(
                "resolve_phase_ambiguity(): a real record can only be rotated "
                f"by 0 or 180°, but symmetry={symmetry} chose "
                f"{np.round(np.degrees(best_k_np * step), 1).tolist()}°."
            )
        rotation = rotation.real
    # (C,) - built on host from host indices, single H2D
    phasors = xp.asarray(rotation.astype(symbols.dtype))
    out = symbols * phasors[:, None]

    logger.info(
        "Phase ambiguity resolution: best_k per channel %s, rotation %s°",
        best_k_np.tolist(),
        np.round(best_k_np * step * 180.0 / np.pi, 1).tolist(),
    )

    return restore_1d(was_1d, out)
