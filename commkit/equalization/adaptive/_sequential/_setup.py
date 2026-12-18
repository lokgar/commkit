"""Shared front end and result assembly of the sequential equalizers (private).

``lms``, ``rls``, ``cma`` and ``rde`` validate their own parameters, call
:func:`_prepare_sequential` for the host-side setup, run their Numba kernel
through :func:`_run_resumable` and hand the buffers to
:func:`_assemble_sequential`.

Continuation (``state=``): the kernel runs in two segments split at the
``resume`` symbol, the last one whose filter window lies inside the data.
All loop state lives in the arrays passed to the kernel (weights, ``P``, the
CPR arrays), so the split changes nothing numerically; the snapshot taken
between the segments, plus the input from ``resume`` on, is the
:class:`EqualizerState` that a later call continues from.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...._array import as_2d, restore_1d, warn_if_double
from ....backend import ArrayType, dispatch, to_device
from ....core._signal_input import require_value
from ....recovery import BPS, PLL, CycleSlip
from .._common import (
    _build_padded_samples,
    _cpr_symmetry,
    _init_butterfly_weights,
    _normalize_inputs,
    _validate_sps,
    _validate_w_init,
)
from ..pilots import _deboost_pilot_samples
from ..result import EqualizerResult, EqualizerState, _check_state


def _prepare_training(
    training_symbols: Any,
    num_ch: int,
    n_sym: int,
) -> tuple[np.ndarray, int]:
    """Training symbols for the Numba scan kernels, from host input.

    Returns ``(train_full, n_train)``: complex64 ``(C, n_train)``,
    C-contiguous, with ``n_train = min(K, n_sym)`` for ``(K,)`` (shared) or
    ``(C, K)`` input; ``None`` gives ``(C, 0)`` and 0.
    """
    if training_symbols is None:
        return np.zeros((num_ch, 0), dtype=np.complex64), 0
    train_arr, _ = as_2d(
        np.asarray(training_symbols, dtype=np.complex64), name="training_symbols"
    )
    n_train_aligned = max(0, min(train_arr.shape[1], n_sym))
    train_full = np.empty((num_ch, n_train_aligned), dtype=np.complex64)
    train_full[:] = train_arr[:, :n_train_aligned]
    return train_full, n_train_aligned


def _unpack_result(
    y_out: np.ndarray,
    e_out: np.ndarray,
    W_final: np.ndarray,
    w_hist: np.ndarray,
    was_1d: bool,
    store_weights: bool,
    n_sym: int | None = None,
    xp: Any = np,
    num_train_symbols: int = 0,
    input_norm_factor: Any = 1.0,
    phase_trajectory: Any = None,
    state: EqualizerState | None = None,
    tail_trim: int = 0,
    num_feedback: int = 0,
) -> EqualizerResult:
    """Convert the Numba kernels' host outputs into an ``EqualizerResult``.

    The outputs are moved to ``xp``, the array module of the input.  The
    last ``num_feedback`` taps of ``W_final`` are the decision-feedback
    weights, returned apart from the feedforward ones.
    """
    y_hat = xp.asarray(y_out.T)  # (N_sym, C) -> (C, N_sym)
    errors = xp.asarray(e_out.T)
    num_ff = W_final.shape[-1] - num_feedback
    W = xp.asarray(W_final[..., :num_ff])
    B = xp.asarray(W_final[..., num_ff:]) if num_feedback else None

    if n_sym is not None:
        y_hat = y_hat[..., :n_sym]
        errors = errors[..., :n_sym]

    if was_1d:
        y_hat, errors = restore_1d(was_1d, y_hat, errors)
        W = W[0, 0]
        B = None if B is None else B[0, 0]

    w_history = None
    if store_weights:
        hist = w_hist[..., :num_ff]
        w_history = xp.asarray(hist if n_sym is None else hist[:n_sym])
        if was_1d:
            w_history = w_history[:, 0, 0, :]

    return EqualizerResult(
        y_hat=y_hat,
        weights=W,
        error=errors,
        weights_history=w_history,
        num_train_symbols=num_train_symbols,
        input_norm_factor=input_norm_factor,
        phase_trajectory=phase_trajectory,
        state=state,
        tail_trim=tail_trim,
        feedback_weights=B,
    )


@dataclass
class _Sequential:
    """Host buffers and geometry of one sequential equalizer run."""

    xp: Any  # array module of the input (results go back there)
    was_1d: bool
    num_ch: int
    n_sym: int
    stride: int
    num_taps: int
    x: np.ndarray  # (C, N_pad) complex64, normalized and padded
    lead: int  # samples of x before symbol 0's nominal position
    real_end: int  # x[:, :real_end] is data (or left padding), the rest zeros
    n_done: int  # symbols whose filter window lies inside x[:, :real_end]
    training: np.ndarray | None  # normalized training symbols (host)
    train_full: np.ndarray  # (C, n_train) complex64
    n_train: int
    eq_norm: Any  # input_norm_factor actually applied
    W: np.ndarray  # (C, C, T) complex64, updated in place by the kernel
    y_out: np.ndarray  # (n_sym, C) complex64
    e_out: np.ndarray  # (n_sym, C) complex64
    w_hist: np.ndarray  # (n_sym or 1, C, C, T) complex64
    store_weights: bool
    use_pilots: bool
    pref: np.ndarray  # (C, n_sym) complex64 with pilots, (C, 0) without
    pmask: np.ndarray  # (n_sym,) uint8 with pilots, (0,) without
    pilots_only: bool
    feedback: np.ndarray  # (C, F) complex64 decision history, updated in place

    def pilot_segment(self, start: int) -> tuple[bool, np.ndarray, np.ndarray, bool]:
        """Pilot kernel arguments sliced from ``start`` (C-contiguous)."""
        if not self.use_pilots:
            return False, self.pref, self.pmask, False
        if start == 0:
            return True, self.pref, self.pmask, self.pilots_only
        return (
            True,
            np.ascontiguousarray(self.pref[:, start:]),
            np.ascontiguousarray(self.pmask[start:]),
            self.pilots_only,
        )

    def segment(
        self, start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, np.int32, np.ndarray, np.ndarray, np.ndarray]:
        """Kernel inputs and output views for symbols ``[start, stop)``.

        Returns ``(x, training, n_train, y_out, e_out, w_hist)`` with indices
        relative to ``start`` (contiguous copies of the inputs past the first
        segment, so the kernels keep their compiled C layout).
        """
        if start == 0:
            x, train = self.x, self.train_full
        else:
            x = np.ascontiguousarray(self.x[:, start * self.stride :])
            train = np.ascontiguousarray(self.train_full[:, start:])
        w_hist = self.w_hist[start:stop] if self.store_weights else self.w_hist
        return (
            x,
            train,
            np.int32(self.n_train - start),
            self.y_out[start:stop],
            self.e_out[start:stop],
            w_hist,
        )


def _prepare_sequential(
    samples: ArrayType,
    *,
    equalizer: str,
    sps: int,
    num_taps: int,
    center_tap: int | None,
    initial_taps: ArrayType | None,
    state: EqualizerState | None,
    store_weights: bool,
    pad_mode: str,
    cpr: Any = None,
    training_symbols: ArrayType | None = None,
    pilot_ref: np.ndarray | None = None,
    pilot_mask: np.ndarray | None = None,
    pilot_gain_db: float = 0.0,
    pilots_only: bool = False,
    num_feedback_taps: int = 0,
) -> _Sequential:
    """Validate, move to the host, normalize, pad and allocate.

    ``num_feedback_taps`` appends that many decision-feedback taps to each
    filter, ``W`` ``(C, C, num_taps + F)``, starting at zero with an empty
    (zero) decision history, or the state's.

    A cold start pads the record per ``pad_mode`` around ``center_tap``; a
    ``state`` prepends its pending input instead and reuses its weights and
    normalization.  ``pilot_mask`` with a non-zero ``pilot_gain_db``
    de-boosts the pilot samples before the normalization, so boosted pilots
    do not inflate the RMS estimate (blind equalizers).
    """
    samples, xp, _ = dispatch(samples)
    _validate_sps(sps, num_taps)
    stride = int(sps)

    if training_symbols is not None:
        training_symbols, _, _ = dispatch(training_symbols)

    was_1d = samples.ndim == 1
    num_ch = 1 if was_1d else samples.shape[0]
    n_new = samples.shape[-1]
    _check_state(
        state,
        equalizer=equalizer,
        num_taps=num_taps,
        sps=stride,
        num_ch=num_ch,
        cpr=cpr,
        initial_taps=initial_taps,
        center_tap=center_tap,
        num_feedback_taps=num_feedback_taps,
    )

    if state is None:
        n_sym = n_new // stride
        c_tap = center_tap if center_tap is not None else num_taps // 2
        lead = c_tap
        pad_right = max(0, n_sym * stride + num_taps - 1 - (lead + n_new))
        offset = 0  # position of the new samples relative to symbol 0
    else:
        lead = state.lead
        offset = state.pending.shape[-1] - lead
        n_sym = (offset + n_new) // stride
        pad_right = max(0, n_sym * stride + num_taps - 1 - (lead + offset + n_new))

    if training_symbols is not None and training_symbols.shape[-1] > n_sym:
        raise ValueError(
            f"{equalizer}(): training_symbols has {training_symbols.shape[-1]} "
            f"symbols but the record holds {n_sym}; slice it to the record."
        )

    # Plain NumPy (no-op for CPU NumPy; downloads CuPy)
    warn_if_double(samples, f"{equalizer}()")
    samples_np = np.ascontiguousarray(to_device(samples, "cpu"), dtype=np.complex64)
    samples_np = _deboost_pilot_samples(
        samples_np, pilot_mask, pilot_gain_db, stride, state=state, offset=offset, xp=np
    )
    training_np = (
        to_device(training_symbols, "cpu").astype(np.complex64)
        if training_symbols is not None
        else None
    )
    samples_np, eq_norm = _normalize_inputs(
        samples_np,
        input_norm_factor=None if state is None else state.input_norm_factor,
    )
    if state is None:
        x = np.ascontiguousarray(
            _build_padded_samples(samples_np, lead, pad_right, None, pad_mode, None)
        )
        real_end = lead + n_new
    else:
        x = np.ascontiguousarray(
            np.concatenate(
                [
                    state.pending,
                    samples_np.reshape(num_ch, n_new),
                    np.zeros((num_ch, pad_right), dtype=np.complex64),
                ],
                axis=-1,
            ),
            dtype=np.complex64,
        )
        real_end = state.pending.shape[-1] + n_new
    # Symbol k's window is x[:, k*stride : k*stride + T]; it lies inside the
    # data while k*stride + T <= real_end.
    n_done = min(n_sym, max(0, (real_end - num_taps) // stride + 1))
    train_full, n_train = _prepare_training(training_np, num_ch, n_sym)

    if state is not None:
        W = state.weights.copy()
    elif initial_taps is not None:
        w_arr = np.ascontiguousarray(to_device(initial_taps, "cpu"), dtype=np.complex64)
        W = _validate_w_init(w_arr, num_ch, num_taps).copy()
    else:
        W = _init_butterfly_weights(num_ch, num_taps, center_tap=center_tap)
    if state is None and num_feedback_taps:
        W = np.concatenate(
            [W, np.zeros((num_ch, num_ch, num_feedback_taps), dtype=np.complex64)],
            axis=-1,
        )
    if state is not None and state.decision_history is not None:
        feedback = state.decision_history.copy()
    else:
        feedback = np.zeros((num_ch, num_feedback_taps), dtype=np.complex64)

    y_out = np.empty((n_sym, num_ch), dtype=np.complex64)
    e_out = np.empty((n_sym, num_ch), dtype=np.complex64)
    w_hist = np.empty(
        (n_sym if store_weights else 1, num_ch, num_ch, W.shape[-1]),
        dtype=np.complex64,
    )
    use_pilots = pilot_ref is not None and pilot_mask is not None
    if use_pilots:
        assert pilot_ref is not None and pilot_mask is not None
        pref = np.ascontiguousarray(to_device(pilot_ref, "cpu"), dtype=np.complex64)
        pmask = np.ascontiguousarray(pilot_mask, dtype=np.uint8)
    else:
        pref = np.empty((num_ch, 0), dtype=np.complex64)
        pmask = np.empty(0, dtype=np.uint8)
    return _Sequential(
        xp=xp,
        was_1d=was_1d,
        num_ch=num_ch,
        n_sym=n_sym,
        stride=stride,
        num_taps=num_taps,
        x=x,
        lead=lead,
        real_end=real_end,
        n_done=n_done,
        training=training_np,
        train_full=train_full,
        n_train=int(n_train),
        eq_norm=eq_norm,
        W=W,
        y_out=y_out,
        e_out=e_out,
        w_hist=w_hist,
        store_weights=store_weights,
        use_pilots=use_pilots,
        pref=pref,
        pmask=pmask,
        pilots_only=bool(pilots_only) if use_pilots else False,
        feedback=feedback,
    )


def _run_resumable(
    run: _Sequential,
    resume: int,
    segment: Callable[[int, int], None],
    snapshot: Callable[[], Any],
) -> Any:
    """Run ``segment(0, resume)``, take ``snapshot()``, run the rest.

    Returns the snapshot: the loop state at symbol ``resume``.
    """
    if resume > 0:
        segment(0, resume)
    snap = snapshot()
    if resume < run.n_sym:
        segment(resume, run.n_sym)
    return snap


def _dd_constellation(
    constellation: Any, function_name: str, *, decisions: bool = True
) -> np.ndarray:
    """Decision constellation (complex64, unit power) for the DD slicer.

    A run without ``decisions`` (training covers every symbol) needs none;
    the kernel then gets a placeholder point it never reads.
    """
    if constellation is None and not decisions:
        return np.zeros(1, dtype=np.complex64)
    require_value(
        constellation, "constellation", function_name, purpose=" for its decisions"
    )
    return np.ascontiguousarray(constellation.points, dtype=np.complex64)


@dataclass
class _CarrierArrays:
    """In-place CPR state of the inline LMS/RLS kernels (host)."""

    pll_phi: np.ndarray  # (C,) float64
    pll_freq: np.ndarray  # (C,) float64
    cs_buf_y: np.ndarray  # (C, H) float64
    cs_buf_ptr: np.ndarray  # (C,) int64
    cs_buf_n: np.ndarray  # (C,) int64
    cs_stats: np.ndarray  # (C, 4) float64
    bps_prev4: np.ndarray  # (C,) float64
    bps_dist_buf: np.ndarray  # (C, K, B) float32, BPS window metrics
    bps_running_sum: np.ndarray  # (C, B) float64
    bps_dist_ptr: np.ndarray  # (1,) int64, window write position
    bps_da_buf: np.ndarray  # (C, K) complex128, data-aided BPS anchor window
    bps_da_sum: np.ndarray  # (C,) complex128, data-aided BPS anchor sum
    bps_da_ptr: np.ndarray  # (1,) int64, anchor write position

    def args(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """The kernels' in-place CPR arguments, in their order."""
        return (
            self.pll_phi,
            self.pll_freq,
            self.cs_buf_y,
            self.cs_buf_ptr,
            self.cs_buf_n,
            self.cs_stats,
            self.bps_prev4,
            self.bps_dist_buf,
            self.bps_running_sum,
            self.bps_dist_ptr,
            self.bps_da_buf,
            self.bps_da_sum,
            self.bps_da_ptr,
        )

    def copy(self) -> _CarrierArrays:
        """Independent copies of the arrays."""
        return _CarrierArrays(*(a.copy() for a in self.args()))


@dataclass(frozen=True)
class _InlineCpr:
    """Kernel arguments of the inline CPR, resolved from a ``PLL``/``BPS``."""

    kind: str  # "pll" or "bps"
    pll_mu: float
    pll_beta: float
    phase_init: float
    angles: np.ndarray  # (B,) float64 BPS candidates over [0, 2π/symmetry)
    phases_neg: np.ndarray  # (B,) complex64, exp(-j*angle)
    window: int  # BPS averaging window
    joint: bool
    symmetry: int  # BPS search range and cycle-slip quantum, 2π/symmetry
    cycle_slip: bool
    history: int
    threshold: float

    def bps_args(self) -> tuple[np.ndarray, np.ndarray, np.int32, bool]:
        """The BPS arguments of the CPR kernel."""
        return (self.phases_neg, self.angles, np.int32(self.window), bool(self.joint))

    def loop_args(
        self,
    ) -> tuple[np.int32, float, float, np.int32, bool, np.float32]:
        """The loop arguments of the CPR kernel.

        Kind, PLL gains, symmetry and the cycle-slip settings.
        """
        return (
            np.int32(1 if self.kind == "pll" else 2),
            self.pll_mu,
            self.pll_beta,
            np.int32(self.symmetry),
            bool(self.cycle_slip),
            np.float32(self.threshold),
        )

    def cold_carrier(self, num_ch: int) -> _CarrierArrays:
        """Zero CPR state, the PLL at ``phase_init``."""
        return _CarrierArrays(
            pll_phi=np.full(num_ch, self.phase_init, dtype=np.float64),
            pll_freq=np.zeros(num_ch, dtype=np.float64),
            cs_buf_y=np.zeros((num_ch, self.history), dtype=np.float64),
            cs_buf_ptr=np.zeros(num_ch, dtype=np.int64),
            cs_buf_n=np.zeros(num_ch, dtype=np.int64),
            cs_stats=np.zeros((num_ch, 4), dtype=np.float64),
            bps_prev4=np.zeros(num_ch, dtype=np.float64),
            bps_dist_buf=np.zeros((num_ch, self.window, len(self.angles)), np.float32),
            bps_running_sum=np.zeros((num_ch, len(self.angles)), dtype=np.float64),
            bps_dist_ptr=np.zeros(1, dtype=np.int64),
            bps_da_buf=np.zeros((num_ch, self.window), dtype=np.complex128),
            bps_da_sum=np.zeros(num_ch, dtype=np.complex128),
            bps_da_ptr=np.zeros(1, dtype=np.int64),
        )


def _inline_cpr(cpr: Any, constellation: Any, function_name: str) -> _InlineCpr | None:
    """Resolve ``cpr=`` (``PLL``, ``BPS`` or ``None``) for the LMS/RLS kernels."""

    if cpr is None:
        return None
    if not isinstance(cpr, PLL | BPS):
        raise TypeError(
            f"{function_name}: cpr must be a recovery.PLL or recovery.BPS, got "
            f"{type(cpr).__name__}."
        )
    cycle_slip = cpr.cycle_slip
    slip = cycle_slip if cycle_slip is not None else CycleSlip()
    if isinstance(cpr, PLL):
        mu, beta = cpr.gains
        test_phases, window, phase_init = 64, 32, float(cpr.phase_init)
    else:
        mu, beta = PLL().gains  # unused by the BPS path
        test_phases, window, phase_init = cpr.test_phases, cpr.block_size, 0.0
    symmetry = _cpr_symmetry(constellation)
    angles_f64 = np.linspace(
        0.0, 2.0 * np.pi / symmetry, int(test_phases), endpoint=False, dtype=np.float64
    )
    return _InlineCpr(
        kind="pll" if isinstance(cpr, PLL) else "bps",
        pll_mu=mu,
        pll_beta=beta,
        phase_init=phase_init,
        angles=angles_f64,
        phases_neg=np.exp(-1j * angles_f64).astype(np.complex64),
        window=int(window),
        joint=bool(cpr.joint_channels),
        symmetry=symmetry,
        cycle_slip=cycle_slip is not None,
        history=slip._history_values(  # per-symbol phase
            1, cpr._slip_history if isinstance(cpr, PLL) else None
        ),
        threshold=float(slip.threshold),
    )


@dataclass(frozen=True)
class _Snapshot:
    """Loop state at the resume symbol (host copies)."""

    weights: np.ndarray
    carrier: _CarrierArrays | None = None
    inverse_correlation: np.ndarray | None = None
    decision_history: np.ndarray | None = None


def _assemble_sequential(
    run: _Sequential,
    *,
    equalizer: str,
    cpr: Any,
    resume: int,
    snapshot: _Snapshot,
    n_sym: int | None = None,
    phase_out: np.ndarray | None = None,
    tail_trim: int = 0,
) -> EqualizerResult:
    """Build the ``EqualizerResult`` from the kernel buffers, on the input's device.

    ``n_sym`` truncates the outputs and ``tail_trim`` records it (RLS drops
    its zero-padded tail).  ``phase_out`` gives the inline CPR trajectory.
    The state continues at symbol ``resume`` from ``snapshot``.
    """
    phase_trajectory = None
    if phase_out is not None:
        phi = phase_out if n_sym is None else phase_out[:n_sym]
        phase_trajectory = restore_1d(run.was_1d, run.xp.asarray(phi.T))
    n_out = run.n_sym if n_sym is None else n_sym
    state = EqualizerState(
        equalizer=equalizer,
        num_taps=run.num_taps,
        sps=run.stride,
        block_size=0,
        cpr=cpr,
        weights=snapshot.weights,
        input_norm_factor=run.eq_norm,
        pending=run.x[:, resume * run.stride : run.real_end].copy(),
        lead=run.lead,
        overlap=max(0, n_out - resume),
        inverse_correlation=snapshot.inverse_correlation,
        carrier=snapshot.carrier,
        num_feedback_taps=run.feedback.shape[1],
        decision_history=snapshot.decision_history,
    )
    return _unpack_result(
        run.y_out,
        run.e_out,
        run.W,
        run.w_hist,
        run.was_1d,
        run.store_weights,
        n_sym=n_sym,
        xp=run.xp,
        num_train_symbols=run.n_train,
        input_norm_factor=run.eq_norm,
        phase_trajectory=phase_trajectory,
        state=state,
        tail_trim=tail_trim,
        num_feedback=run.feedback.shape[1],
    )
