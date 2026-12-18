"""Equalizer results.

:class:`EqualizerResult` is what every adaptive equalizer returns; its
``state``, an :class:`EqualizerState`, continues a later call.
"""

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ..._value import _Record
from ...backend import ArrayType, dispatch, to_device
from ...logger import logger

__all__ = ["EqualizerResult", "EqualizerState"]

if TYPE_CHECKING:
    from ...core.signal import Signal

# -----------------------------------------------------------------------------
# RESULT CONTAINER
# -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class EqualizerState(_Record):
    """Where an adaptive equalizer stopped; pass as ``state=`` to continue.

    The state is taken after the last output symbol whose filter window lies
    entirely inside the data seen so far (a block boundary for the block
    equalizers).  It carries the weights, the input normalization, the input
    from that point on, the inline CPR state and, for RLS, the inverse
    correlation matrix.  The last ``overlap`` symbols of the result that
    produced it were computed with a zero-padded window; the next call
    recomputes them, so stitching ``y1[..., :-overlap]`` (all of ``y1`` when
    ``overlap == 0``) with the next output gives exactly the output of one
    uninterrupted call.

    Training symbols and pilots of a continued call start at its first
    output symbol.  A state only continues the equalizer and configuration
    that produced it; anything else raises.

    Attributes
    ----------
    equalizer : str
        Name of the equalizer that produced the state.
    num_taps, sps, block_size : int
        Its configuration (``block_size`` is 0 for the sequential ones).
    cpr : PLL, BPS or None
        Its inline carrier phase recovery.
    weights : numpy.ndarray
        ``(C, C, num_taps)`` complex64 butterfly weights, followed by the
        feedback weights, ``(C, C, num_taps + num_feedback_taps)``.
    input_norm_factor : float or numpy.ndarray
        Per-channel RMS the input was divided by (``(C,)`` for MIMO).
    pending : numpy.ndarray
        ``(C, L)`` complex64 normalized input from the resume point on.
    lead : int
        Samples of ``pending`` before the first resumed symbol's position.
    overlap : int
        Trailing output symbols of the previous result that the next call
        recomputes.
    inverse_correlation : numpy.ndarray or None
        RLS only: ``(C·T, C·T)`` complex128 inverse correlation matrix.
    carrier : object
        The inline CPR's arrays, in the private layout of each engine.
    num_feedback_taps : int
        Decision-feedback taps of :func:`lms` and :func:`rls` (0 for a
        linear equalizer).
    decision_history : numpy.ndarray or None
        ``(C, num_feedback_taps)`` complex64 last decisions, newest first;
        ``None`` without feedback taps.
    """

    equalizer: str
    num_taps: int
    sps: int
    block_size: int
    cpr: Any
    weights: np.ndarray
    input_norm_factor: float | np.ndarray
    pending: np.ndarray
    lead: int
    overlap: int
    inverse_correlation: np.ndarray | None = None
    carrier: Any = None  # inline CPR arrays (private layout per engine)
    num_feedback_taps: int = 0
    decision_history: np.ndarray | None = None

    @property
    def num_channels(self) -> int:
        """Number of channels ``C``."""
        return int(self.weights.shape[0])


# (state made by, continued by): equalizer changes a state may carry over.
_HANDOVER = frozenset({("cma", "rde"), ("block_cma", "block_rde")})


def _check_state(
    state: EqualizerState | None,
    *,
    equalizer: str,
    num_taps: int,
    sps: int,
    num_ch: int,
    block_size: int = 0,
    cpr: Any = None,
    initial_taps: Any = None,
    center_tap: int | None = None,
    num_feedback_taps: int = 0,
) -> None:
    """Raise unless ``state`` continues this exact equalizer configuration.

    The one allowed change of equalizer is the blind handover from CMA to RDE
    (``_HANDOVER``): the two share their engine and state layout, and CMA
    pre-convergence is how RDE is started on multi-ring QAM.
    """
    if state is None:
        return
    if not isinstance(state, EqualizerState):
        raise TypeError(
            f"{equalizer}(): state must be an EqualizerState (result.state), got "
            f"{type(state).__name__}."
        )
    if initial_taps is not None:
        raise ValueError(
            f"{equalizer}(): give initial_taps or state, not both (the state "
            "carries the weights)."
        )
    if center_tap is not None:
        raise ValueError(
            f"{equalizer}(): center_tap is fixed by the state that is continued."
        )
    expected = {
        "equalizer": equalizer,
        "num_taps": num_taps,
        "sps": sps,
        "block_size": block_size,
        "number of channels": num_ch,
        "num_feedback_taps": num_feedback_taps,
    }
    handover = (state.equalizer, equalizer) in _HANDOVER
    actual = {
        "equalizer": equalizer if handover else state.equalizer,
        "num_taps": state.num_taps,
        "sps": state.sps,
        "block_size": state.block_size,
        "number of channels": state.num_channels,
        "num_feedback_taps": state.num_feedback_taps,
    }
    for key, value in expected.items():
        if actual[key] != value:
            raise ValueError(
                f"{equalizer}(): the state was made with {key}={actual[key]!r}, "
                f"this call has {value!r}."
            )
    if state.cpr != cpr:
        raise ValueError(
            f"{equalizer}(): the state was made with cpr={state.cpr!r}, this "
            f"call has cpr={cpr!r}."
        )


@dataclass(frozen=True, eq=False)
class EqualizerResult(_Record):
    """Output of an adaptive or block equalizer.

    Arrays stay on the input's device.

    Attributes
    ----------
    y_hat : ndarray
        Equalized symbols, always an array (also for Signal input),
        ``(N_sym,)`` SISO or ``(C, N_sym)`` MIMO.
    weights : ndarray
        Final tap weights, ``(num_taps,)`` SISO or ``(C, C, num_taps)`` for
        the MIMO butterfly: the feedforward filter only, for a
        decision-feedback equalizer.
    error : ndarray
        Error signal, ``(N_sym,)`` or ``(C, N_sym)``.
    weights_history : ndarray or None
        Tap weights over time, only with ``store_weights=True``: one row per
        symbol of ``y_hat`` (RLS's trimmed tail included).  For the
        sequential equalizers (:func:`lms`, :func:`rls`, :func:`cma`,
        :func:`rde`) row ``n`` holds the taps after the update at symbol
        ``n``, so symbol ``n`` was produced by row ``n - 1`` (symbol 0 by the
        initial taps); for :func:`block_lms`, by the taps at the start of its
        block, which row ``n`` holds.  The feedforward taps only, for a decision-feedback
        equalizer.
    num_train_symbols : int
        Training symbols consumed in the data-aided phase (LMS/RLS); skip
        them before steady-state metrics such as EVM, SNR and BER.
    input_norm_factor : float or numpy.ndarray
        Per-channel RMS ``a_j = sqrt(mean(|x_j|²))`` of the input samples
        ``x_j`` as given, which each channel was divided by before
        equalization: a ``float`` for SISO, ``(C,)`` for MIMO (the factor
        passed in through ``state`` for a continued call).  With the taps
        ``W_n`` that produced symbol ``n`` (see ``weights_history``) and the
        centre tap ``T_c``, the output is exactly::

            y_hat[i, n] = sum_j sum_t conj(W_n[i, j, t])
                          * x_j[n*sps - T_c + t] / a_j      (* exp(-j phi_n))

        with zeros outside the record and the factor ``exp(-j phi_n)`` of an
        inline ``cpr`` (``phase_trajectory``).  The overall gain on the
        received samples is therefore ``W / a_j``, and ``y_hat`` is on the
        decision constellation's unit-power scale.  To put a different
        capture (vacuum noise) through the same frozen taps on the same
        absolute scale::

            α = signal_result.input_norm_factor  # float or (C,) array
            β = noise_result.input_norm_factor
            P_noise_corrected = (
                np.mean(np.abs(noise_result.y_hat) ** 2, axis=-1) * (β / α) ** 2
            )

        ``P_signal / P_noise_corrected`` is then the per-channel signal to
        noise power ratio through the DSP chain.
    tail_trim : int
        Symbols trimmed from the tail of ``y_hat`` (the zero-padded window);
        non-zero only for RLS, where it is ``num_taps // 2``.
        ``result.signal`` carries the reference trimmed to match; with array
        input, trim the reference arrays::

            symbols = symbols[..., :-result.tail_trim]
            bits = bits[..., :-result.tail_trim * bits_per_symbol]
    phase_trajectory : ndarray or None
        Phase in radians that the inline CPR applied to each symbol before
        the decision and the weight update,
        ``y_hat[n] = (Wᴴ x[n]) · exp(-j · phase_trajectory[n])``;
        ``(N_sym,)`` or ``(C, N_sym)``, ``None`` without ``cpr``.  For
        phase-noise analysis, cycle-slip diagnostics, or to start a later
        CPR stage.
    state : EqualizerState or None
        Continuation state; pass as ``state=`` to the next call.
    feedback_weights : ndarray or None
        Final decision-feedback weights of :func:`lms` or :func:`rls` with
        ``num_feedback_taps=F``, ``(F,)`` SISO or ``(C, C, F)``: output ``i``
        adds ``sum_j sum_f conj(B[i, j, f]) * d_j[n - 1 - f]`` over the
        decisions ``d_j`` (training, pilot or decided symbols).  ``None``
        for a linear equalizer.  ``apply_taps`` applies ``weights`` alone,
        so it reproduces only the feedforward part of such an equalizer.
    signal : Signal or None
        For Signal input, the output as a 1-SPS Signal (``sampling_rate =
        symbol_rate``) whose reference is cut to the output symbols.  It
        keeps the input Signal's description (``constellation``, ``pulse``):
        a ``constellation`` passed to the equalizer applies to that call
        only.  After
        a continued call it starts at the call's own first symbol, past the
        ``overlap`` recomputed for the previous chunk.  ``None`` for array
        input.
    """

    y_hat: ArrayType
    weights: ArrayType
    error: ArrayType
    weights_history: ArrayType | None = None
    num_train_symbols: int = 0
    input_norm_factor: float | np.ndarray = 1.0
    tail_trim: int = 0
    phase_trajectory: ArrayType | None = None
    state: EqualizerState | None = None
    signal: Signal | None = None
    feedback_weights: ArrayType | None = None


def _log_equalizer_exit(result: EqualizerResult, name: str) -> EqualizerResult:
    """Log the exit MSE of an EqualizerResult (INFO level)."""
    # Skip the device->host transfer when nothing will consume the result, and
    # transfer only the tail window (<= 100 samples per channel) when it will.
    if result.error is None or not logger.isEnabledFor(logging.INFO):
        return result
    n_sym = result.error.shape[-1]  # time axis; (N_sym,) or (C, N_sym)
    window = max(1, min(100, n_sym))
    tail = to_device(result.error[..., -window:], "cpu")
    if tail.ndim == 1:  # SISO
        mse_db = 10.0 * np.log10(float(np.mean(np.abs(tail) ** 2)) + 1e-30)
        logger.info("%s: exit MSE=%.1f dB (final %s symbols)", name, mse_db, window)
    else:  # MIMO: per-channel MSE
        per_ch_mse = np.mean(np.abs(tail) ** 2, axis=-1)  # (C,)
        parts = ", ".join(
            f"ch{c}={10.0 * np.log10(m + 1e-30):.1f}" for c, m in enumerate(per_ch_mse)
        )
        logger.info("%s: exit MSE (final %s symbols): %s dB", name, window, parts)
    return result


# Decided symbols whose power differs from the constellation's by more than
# this (in dB) mean the slicer no longer sees the constellation's levels: a
# false lock at a wrong gain (one level decided low on the outer points) or a
# decision constellation that does not match the signal.  A correct lock
# decides with nearly the constellation's own distribution: measured within
# 1 dB for square QAM and PAM down to a pre-FEC BER of about 0.1.  Below,
# decision-directed adaptation itself pulls the output towards the inner
# points and the BER exceeds the AWGN value, which is worth the warning too.
# The false locks of a cold start measure -3.1 dB (64-QAM) and -3.7 dB
# (unipolar PAM-4).
_DECISION_POWER_TOLERANCE_DB = 1.5
_DECISION_POWER_WINDOW = 16384
# A point is unused when it receives under a quarter of its share of the
# decisions; the decisions collapsed when the unused points hold this much
# of the probability mass.  A correct lock uses every point (unused mass 0
# for PAM-4, unipolar PAM-4, 16- and 64-QAM and shaped 64-QAM at a BER below
# 0.1, 0.06 for 64-QAM at 0.17 and 0.36 at 0.25; a shrunk 16-QAM lock that
# misses its four corners leaves 0.25, which the power check judges); a
# collapse onto one level leaves 0.75 for four points, onto two 0.5 (blind
# unipolar PAM-4 below about 8 dB Es/N0).
_DECISION_COLLAPSE_MASS = 0.4


def _check_decision_power(
    result: EqualizerResult, constellation: Any, name: str
) -> EqualizerResult:
    """Log a WARNING when the decisions collapse or lack the constellation's power.

    Decides the last half of the decision-directed output (at most
    16384 symbols per channel) against ``constellation`` and histograms the
    decisions per channel.  A collapse (points holding at least 0.4 of the
    probability mass left nearly unused) is reported as such; otherwise
    the mean power of the decided points is compared with the
    constellation's.  One histogram on the device and one ``(C, M)``
    transfer.
    """
    if constellation is None:
        return result
    y = result.y_hat
    n_dd = y.shape[-1] - result.num_train_symbols
    if n_dd < 512:
        return result
    window = min(n_dd // 2, _DECISION_POWER_WINDOW)
    tail = y[..., -window:]
    tail, xp, _ = dispatch(tail)
    tail = tail.reshape(-1, window)  # (C, W)
    m = constellation.order
    points = np.asarray(constellation.points)
    energies = np.abs(points) ** 2
    pmf = constellation.pmf
    pmf = np.full(m, 1.0 / m) if pmf is None else np.asarray(pmf)
    expected = float(np.sum(pmf * energies))
    idx = constellation._nearest(tail.reshape(-1)).reshape(tail.shape)
    rows = xp.arange(tail.shape[0])[:, None] * m
    counts = xp.bincount((idx + rows).reshape(-1), minlength=tail.shape[0] * m)
    share = to_device(counts, "cpu").reshape(-1, m) / window  # (C, M)
    unused = np.sum(np.where(share < 0.25 * pmf, pmf, 0.0), axis=-1)  # (C,)
    ratio_db = 10.0 * np.log10(share @ energies / expected + 1e-30)
    if np.any(unused >= _DECISION_COLLAPSE_MASS):
        logger.warning(
            "%s: the decided symbols carry %s dB of the constellation's power "
            "on only %s of its %d points (last %d symbols): decision-directed "
            "adaptation collapsed (too low an SNR for a blind start), or the "
            "decision constellation does not match the signal.",
            name,
            ", ".join(f"{r:+.1f}" for r in ratio_db),
            ", ".join(str(int(n)) for n in np.sum(share >= 0.25 * pmf, axis=-1)),
            m,
            window,
        )
    elif np.any(np.abs(ratio_db) > _DECISION_POWER_TOLERANCE_DB):
        logger.warning(
            "%s: the decided symbols carry %s dB of the constellation's power "
            "(last %d symbols): the equalizer may have locked at a wrong gain, "
            "or the decision constellation does not match the signal.",
            name,
            ", ".join(f"{r:+.1f}" for r in ratio_db),
            window,
        )
    return result


def _attach_equalized_signal(
    result: EqualizerResult,
    signal: Signal | None,
    state: EqualizerState | None = None,
) -> EqualizerResult:
    """Attach the 1-SPS output Signal for Signal input.

    The Signal holds the output symbols that belong to ``signal``'s own
    samples (after any ``(pending - lead) // sps`` symbols carried over from
    the previous chunk, covering both recomputed overlaps and trimmed RLS
    tails), with the reference cut to match, at ``sampling_rate =
    symbol_rate``.  ``y_hat`` stays an array.
    """
    if signal is None:
        return result
    leading = (
        0
        if state is None
        else max(0, (state.pending.shape[-1] - state.lead) // state.sps)
    )
    y = result.y_hat[..., leading:]
    reference = signal.reference
    if reference is not None:
        reference = reference.head(y.shape[-1])
    return replace(
        result,
        signal=signal.replace(
            samples=y, sampling_rate=signal.symbol_rate, reference=reference
        ),
    )
