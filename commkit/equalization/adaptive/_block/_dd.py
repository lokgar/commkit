"""Trained, decision-directed and pilot-aided frequency-domain block equalizer (private).

:func:`block_lms`, re-exported by :mod:`commkit.equalization`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ....backend import ArrayType, to_device
from ....core._signal_input import SignalInput, require_value
from ....core.signal import Signal
from ....logger import logger
from ....mapping._lattice import slicer_params
from ....math import _unit_phasor
from ....recovery import BPS, CycleSlip
from .._common import _cpr_symmetry
from ..pilots import EqualizerPilots, _check_pilots, _pilots_to_device
from ..result import (
    EqualizerResult,
    EqualizerState,
    _attach_equalized_signal,
    _check_decision_power,
    _log_equalizer_exit,
)
from ._cpr import _block_bps, _BlockBps, _select_cuda_kernels, _Slicer
from ._engine import (
    _Block,
    _block_loop,
    _block_state,
    _fdaf_forward,
    _fdaf_gradient_update,
    _prepare_block,
)


@dataclass
class _BlockLmsRun:
    """One ``block_lms`` run: its persistent buffers and the block loop's steps.

    The methods are the callbacks of :func:`._engine._block_loop`.  They
    write only the buffers held here and read training and pilot symbols from
    the staged ``d_ws``, ``pref_ws`` and ``pmask_ws``, so full decision-directed,
    pilot-aided and training blocks can each be captured into a CUDA graph
    and replayed.
    """

    run: _Block
    slicer: _Slicer
    bps: _BlockBps | None
    mu: float
    n_train: int
    training: ArrayType  # (C, K) training symbols, (C, 0) without
    pilot: tuple[ArrayType, ArrayType] | None  # (pref (C, N), pmask (1, N) uint8)
    pilots_only: bool
    y_all: ArrayType  # (C, n_sym) outputs
    e_all: ArrayType  # (C, n_sym) errors
    w_hist: ArrayType | None  # (n_sym, C, C, T) weights, with store_weights
    e_scatter: ArrayType  # (C, fftsize) gradient scratch
    y_rot_ws: ArrayType  # (C, block_size) the block's outputs
    e_clean_ws: ArrayType  # (C, block_size) the block's errors
    d_ws: ArrayType  # (C, block_size) staged training, (C, 0) without
    pref_ws: ArrayType  # (C, block_size) staged pilot refs, (C, 0) without
    pmask_ws: ArrayType  # (1, block_size) uint8 staged pilot mask, (1, 0) without
    zero: ArrayType  # 0-d complex64 device zero (graph-safe)
    # Weights and BPS state where a later call resumes.
    snap: list[tuple[np.ndarray, Any]] = field(default_factory=list)

    def prepare(self, B: int, b_start: int) -> None:
        """Stage per-block training and/or pilot symbols into fixed buffers."""
        if self.n_train - b_start >= B:
            self.run.take(self.d_ws, self.training, B)
        elif self.pilot is not None:
            pref, pmask = self.pilot
            self.run.take(self.pref_ws, pref, B)
            self.run.take(self.pmask_ws, pmask, B)

    def run_block(self, B: int, b_start: int) -> None:
        """One block: filter, CPR, training/pilot/slicer error, update."""
        run, bps, xp = self.run, self.bps, self.run.xp
        n_train_blk = max(0, min(self.n_train - b_start, B))
        y_block, X_fd = _fdaf_forward(run.h, run.x_win, run.fftsize, run.sps, B, xp)
        d_train = None
        if n_train_blk == B:
            d_train = self.d_ws[:, :B]
        elif n_train_blk > 0:  # the one partially trained block, eager
            d_train = self.training[:, b_start : b_start + n_train_blk]

        if bps is not None:
            phi_c, phi_traj = bps.phase(y_block, self.slicer, xp, d_train)
            rot = _unit_phasor(-phi_c, xp.complex64, xp)  # (C, B), phi_c wrapped
            y_rot = y_block * rot
            bps.phi_ws[:, :B] = phi_traj  # unwrapped float64, for the trajectory
        else:
            y_rot = y_block

        e_clean = self.e_clean_ws[:, :B]
        if d_train is not None:
            e_clean[:, :n_train_blk] = d_train - y_rot[:, :n_train_blk]
        if n_train_blk < B:
            y_dd = y_rot[:, n_train_blk:]
            if self.pilot is not None:
                pm = self.pmask_ws[:, n_train_blk:B] != 0
                pref_rem = self.pref_ws[:, n_train_blk:B]
                if self.pilots_only:
                    e_clean[:, n_train_blk:] = xp.where(pm, pref_rem - y_dd, self.zero)
                else:
                    d_dd = xp.where(pm, pref_rem, self.slicer.decide(y_dd, xp))
                    e_clean[:, n_train_blk:] = d_dd - y_dd
            else:
                e_clean[:, n_train_blk:] = self.slicer.decide(y_dd, xp) - y_dd

        self.y_rot_ws[:, :B] = y_rot
        if self.w_hist is not None:
            self.w_hist[b_start : b_start + B] = run.h[None, :, :, :]

        # The update works in the tap plane: undo the CPR rotation.
        e_taps = e_clean * xp.conj(rot) if bps is not None else e_clean
        _fdaf_gradient_update(
            run.h, X_fd, e_taps, self.e_scatter, run.sps, B, run.num_taps, self.mu, xp
        )

    def store(self, B: int) -> None:
        """Store the block's outputs, errors and (with BPS) phases."""
        self.run.put(self.y_all, self.y_rot_ws, B)
        self.run.put(self.e_all, self.e_clean_ws, B)
        if self.bps is not None:
            self.run.put(self.bps.phi_all, self.bps.phi_ws, B)

    def at_resume(self) -> None:
        """Snapshot the weights and the BPS state where a later call resumes."""
        weights = to_device(self.run.h, "cpu").copy()
        self.snap.append((weights, None if self.bps is None else self.bps.snapshot()))

    def capturable(self, B: int, b_start: int) -> str | None:
        """Graph key of a block: ``"train"``, ``"dd"`` or ``None``.

        ``None`` for a short block or one that mixes training and decisions.
        """
        if B != self.run.block_size:
            return None
        if self.n_train - b_start <= 0:
            return "dd"
        if self.n_train - b_start >= B:
            return "train"
        return None


def block_lms(
    samples: ArrayType | Signal,
    training_symbols: ArrayType | None = None,
    *,
    num_taps: int = 21,
    sps: int | None = None,
    step_size: float | None = None,
    block_size: int = 256,
    constellation: Any = None,
    store_weights: bool = False,
    initial_taps: ArrayType | None = None,
    cpr: BPS | None = None,
    pilots: EqualizerPilots | None = None,
    pad_mode: str = "zeros",
    state: EqualizerState | None = None,
    cuda_graph: bool = True,
) -> EqualizerResult:
    """Equalize with block LMS, the gradient accumulated in the frequency domain.

    The record is processed in blocks of ``block_size`` symbols: within a
    block the filter is frozen, the errors of all its symbols are summed
    into one frequency-domain gradient, and the weights are updated once per
    block.  The FFTs are shared by many symbols, which makes it much faster
    than per-symbol LMS on the GPU for large MIMO configurations (C ≥ 4) or
    long records.

    It is meant for GPU (CuPy) input.  On the CPU the per-symbol :func:`lms`
    (Numba) is usually faster, because the block FFTs cost more than the
    accumulated gradient saves at small channel counts.

    ``block_lms`` is the trained, decision-directed and pilot-aided
    frequency-domain equalizer.  With ``pilots`` (:class:`EqualizerPilots`),
    pilot positions adapt towards their known symbols (hybrid with decisions
    on data by default, or with zero error on data when
    ``pilots.pilots_only=True``, in which case only pilots contribute to each
    block's gradient and no ``constellation`` is needed without ``cpr``).
    Its blind siblings :func:`block_cma` (constant modulus) and
    :func:`block_rde` (radius-directed, for multi-ring QAM) share its
    overlap-save engine with a phase-blind error.  For fast channel dynamics,
    the per-symbol :func:`lms` adapts with a lag of one symbol.

    Parameters
    ----------
    samples : array_like or Signal
        Received samples, ``(N,)`` for SISO or ``(C, N)`` for the MIMO
        butterfly, usually at 2 samples per symbol (fractionally spaced).
        A :class:`Signal` supplies ``sps`` and ``constellation``; the result
        then also carries ``signal``, the 1-SPS output Signal.
    training_symbols : array_like, optional
        Known transmitted symbols at 1 SPS, on the scale of the unit-power
        ``constellation`` (used as given), ``(N_train,)`` or
        ``(C, N_train)``.
    num_taps : int, default 21
        Number of taps per FIR filter (tap count in samples).
    sps : int, optional
        Samples per symbol at the input, an integer (2 is T/2-spaced).
        Taken from the Signal; required for array input.  A value that
        disagrees with the Signal raises.
    step_size : float, optional
        LMS step size ``μ`` on the scale of :func:`lms`: the block update is
        the gradient summed over the block's symbols, exactly what a
        per-symbol LMS with frozen weights accumulates over them, so the same
        ``μ`` converges at the same speed per symbol, whatever
        ``block_size``.

        Because the weights are frozen across the block, the stability
        ceiling falls as ``1/block_size``: on input normalized to unit mean
        power, ``μ·block_size·sps`` must stay below about 1.5 (whatever
        ``num_taps`` and the channel count).  The default
        ``min(0.5 / block_size, 8e-3) / sps`` sits at a quarter of that
        ceiling, where convergence takes a few blocks and the steady-state
        MSE is within a few tenths of a dB of the best step; for
        ``block_size`` below 64 the cap limits the per-symbol misadjustment.
    block_size : int, default 256
        Output symbols per weight update.  Larger blocks use the GPU better
        but adapt more slowly.  Independent of the BPS window
        (``cpr.block_size``).
    constellation : Constellation, optional
        Decision constellation, at unit power (a shaped constellation brings
        its pmf).  Defaults to the Signal's ``constellation``; required for
        array input unless fully trained or ``pilots.pilots_only=True``
        without ``cpr``.  A WARNING is logged when the decided symbols of the
        last half of the decision-directed output lack its power by more
        than 1.5 dB: a lock at a wrong gain, or a constellation that does
        not match the signal.  An explicit constellation applies to this call
        only: ``signal`` of the result keeps the input Signal's
        ``constellation``, which describes its reference symbols, so pass
        the same constellation to the metrics, or set it on the Signal with
        ``replace`` (with matching reference symbols) before equalizing.
    store_weights : bool, default False
        Record the weights at the start of every block in
        ``weights_history``.
    initial_taps : array_like, optional
        Initial tap weights instead of the center-tap identity,
        ``(C, C, T)`` or the SISO shapes of :func:`lms`.  Only for a cold
        start.
    cpr : BPS, optional
        Inline blind phase search (:class:`commkit.recovery.BPS`):
        ``test_phases`` candidates in ``[0, 2π/S)`` (``S`` the
        constellation's rotational symmetry), a causal window of the last
        ``block_size`` symbols for every output symbol (independent of the
        equalizer's ``block_size``), ``joint_channels`` to sum the metrics
        across MIMO channels, and an optional nested ``CycleSlip``.  There is
        no PLL option: its per-symbol integration does not fit the block
        gradient.
    pilots : EqualizerPilots, optional
        Known pilot symbols, their positions among the ``N_sym`` output
        symbols, their boost and whether to adapt on pilots only (see
        :class:`EqualizerPilots`).  May be combined with leading
        ``training_symbols``; staged per block on the device so CUDA graph
        capture stays active.
    pad_mode : {'zeros', 'edge', 'reflect'}, default 'zeros'
        Left padding of a cold start; see :func:`lms`.
    state : EqualizerState, optional
        Continue from ``result.state`` of a previous call with the same
        configuration; see :func:`lms`.  The state is taken at the last block
        boundary before the zero-padded tail.  Training symbols and pilots
        start at this call's first output symbol.
    cuda_graph : bool, default True
        For GPU (CuPy) input, capture the work of one block into a CUDA graph
        and replay it once per block: one launch instead of about 30 to 50,
        which removes the launch overhead that dominates at small and medium
        ``block_size``.  Full blocks are captured, one graph for training
        blocks and one for decision-directed / pilot-aided ones; the block
        that straddles the end of the training and the last, partial block
        run eagerly.  No effect on the CPU or with ``store_weights=True``.
        The output is the same either way; ``False`` forces the eager loop
        (e.g. for debugging or profiling).

    Returns
    -------
    EqualizerResult
        The fields described for :func:`lms`; ``state`` also carries the BPS
        accumulators, and ``phase_trajectory`` (with ``cpr``) has one
        estimate per symbol, ``(N_sym,)`` or ``(C, N_sym)``.  ``y_hat`` is
        always an array; for Signal input ``signal`` is the 1-SPS output
        Signal.

    Warnings
    --------
    **GPU throughput: use a large block_size.**  On the GPU each block
    launches about 10 to 20 kernels (FFT, einsum, IFFT, BPS rotations, ...):
    100k symbols are about 1500 blocks at ``block_size=64`` but 49 at
    ``block_size=2048``, and the throughput rises once the cuFFT and cuBLAS
    work of a block outweighs the Python overhead.  On the GPU prefer
    ``block_size`` of 512 or more, ideally 1024 to 4096.

    **Cycle-slip correction (``cpr.cycle_slip``).**  On the GPU the detector
    is a sequential CUDA kernel on history buffers kept on the device, which
    adds one launch per block and no host synchronization.  On the CPU the
    Numba detector corrects each block's ``(C, block_size)`` float64 phases.

    **CPU (NumPy) input** is slower than on the GPU: the Python loop over the
    blocks dominates at any practical block size.  Use the per-symbol
    :func:`lms` (Numba) on the CPU.

    **Stability.**  ``step_size`` multiplies the gradient summed (not
    averaged) over the block.  That keeps ``μ`` on the scale of :func:`lms`
    (the same ``μ`` converges at the same speed per symbol), but it makes the
    stability ceiling, ``μ·block_size·sps`` below about 1.5, about
    ``block_size`` times lower than for per-symbol LMS, because the weights
    are frozen across the block.  Above the ceiling the run diverges (NaN
    weights, detected at the end, raise) or stays bounded without
    converging.  The default step scales with ``block_size`` and stays below
    the ceiling.

    Notes
    -----
    **Algorithm (per block b).**

    1. **Forward pass**: the butterfly filter in the frequency domain::

           Y_fd[i] = sum_j conj(H_fd[i,j]) * X_fd[j]

       with ``H_fd = FFT(h, n=F)`` and ``X_fd = FFT(x_block, n=F)``; the
       output symbols are the decimated samples ``y[n] = y_time[n*sps]``.

    2. **BPS phase recovery** (with ``cpr``): for each symbol of the block,
       the distance metric is averaged over a causal window of the last
       ``cpr.block_size`` symbols and the candidate rotation with the
       smallest metric is picked.  That gives one phase ``phi_n`` per symbol,
       not per block, so the two block sizes are independent: ``block_size``
       sets the efficiency of the FFTs and the gradient, ``cpr.block_size``
       the suppression of phase noise.  The raw
       ``[0, 2*pi/S)`` argmin (``S`` the constellation's rotational symmetry)
       is converted to full-range radians by a causal ``S``-fold unwrap and
       stored in a float64 accumulator in ``phase_trajectory``.

    3. **Cycle-slip correction** (with ``cpr.cycle_slip``): each phase
       ``phi_n`` of the block's ``(C, B)`` BPS phases is compared with the
       prediction of a regression line through a circular buffer of the last
       ``history`` corrected phases (the algorithm of :func:`lms`).  If
       ``|phi_n - phi_pred| > threshold``, the nearest multiple of
       ``2*pi/symmetry`` is subtracted and the corrected value enters the
       buffer.  On the GPU the detector is a small sequential CUDA kernel on
       buffers kept on the device; on the CPU it is the Numba detector.

    4. **Error**: from the training symbols, pilot symbols or decisions on the
       CPR-corrected output (zero on data positions when
       ``pilots.pilots_only=True``), rotated back to the tap plane with each
       symbol's own phase ``phi_n``::

           e_taps[n] = e_clean[n] * exp(+j*phi_n)

    5. **Gradient**: ``e_taps`` scattered to the sample positions, then::

           dH_fd[i,j]  = conj(E_fd[i]) * X_fd[j]
           h          += mu * IFFT(dH_fd)[...:T]

       ``mu`` multiplies the block's summed gradient (the contributions of
       all B symbols), exactly what a per-symbol LMS with frozen weights
       accumulates over them, so ``step_size`` is on the scale of
       :func:`lms`: the same ``mu`` gives the same convergence and
       steady-state MSE (see ``step_size`` above).  Only the stability
       ceiling is B times lower; the step that matches :func:`lms` is the
       same.
    """
    inp = SignalInput(samples, "block_lms()")
    x = inp.samples
    sig = inp.signal
    sps = inp.integer_sps(sps)
    constellation = inp.constellation(constellation)

    if cpr is not None and not isinstance(cpr, BPS):
        raise TypeError(
            "block_lms(): cpr must be a recovery.BPS (the PLL's per-symbol "
            f"integration does not fit the block gradient), got {type(cpr).__name__}."
        )

    pilot_ref, pilot_mask, pilot_gain_db, pilots_only = _check_pilots(
        inp.samples, sps, pilots, "block_lms()", state
    )
    use_pilots = pilot_ref is not None

    run = _prepare_block(
        x,
        equalizer="block_lms",
        sps=sps,
        num_taps=num_taps,
        block_size=block_size,
        initial_taps=initial_taps,
        state=state,
        pad_mode=pad_mode,
        cpr=cpr,
        name="block_lms",
        cpu_hint="lms()",
        training_symbols=training_symbols,
        pilot_mask=pilot_mask if use_pilots else None,
        pilot_gain_db=pilot_gain_db,
    )
    xp, C, n_sym, sps, block_size = run.xp, run.C, run.n_sym, run.sps, run.block_size
    num_taps = run.num_taps
    training = run.training
    mu = min(0.5 / block_size, 8e-3) / sps if step_size is None else step_size

    n_train = min(int(training.shape[-1]), n_sym) if training is not None else 0
    decisions = (not pilots_only) and (n_train < n_sym)

    if constellation is None and not decisions and cpr is None:
        constellation_np = np.zeros(1, dtype=np.complex64)
        sq_side, sq_lev_min, sq_d_grid = 0, np.float32(0.0), np.float32(1.0)
    else:
        constellation = require_value(
            constellation,
            "constellation",
            "block_lms()",
            purpose=" for its decisions" if decisions else " for inline BPS",
        )
        constellation_np = np.ascontiguousarray(
            constellation.points, dtype=np.complex64
        )
        sq_side, sq_lev_min, sq_d_grid = slicer_params(constellation)
    slicer = _Slicer(
        constellation=xp.asarray(constellation_np),
        side=sq_side,
        lev_min=float(sq_lev_min),
        d_grid=float(sq_d_grid),
    )

    bps = None
    if cpr is not None:
        slip = cpr.cycle_slip if cpr.cycle_slip is not None else CycleSlip()
        bps = _block_bps(
            xp,
            C,
            test_phases=int(cpr.test_phases),
            window=int(cpr.block_size),
            joint=bool(cpr.joint_channels),
            cycle_slip=cpr.cycle_slip is not None,
            history=slip._history_values(1),  # per-symbol phase
            threshold=float(slip.threshold),
            symmetry=_cpr_symmetry(constellation),
            carrier=None if state is None else state.carrier,
        )

    if xp is not np:
        _select_cuda_kernels(
            slicer,
            bps,
            decisions=decisions,
            trained=n_train > 0,
            max_block=block_size,
            xp=xp,
        )

    pilot = None
    if use_pilots:
        assert pilot_ref is not None and pilot_mask is not None
        pilot = _pilots_to_device(pilot_ref, pilot_mask, C, xp)

    cpr_info = ""
    if bps is not None:
        cs_info = (
            f", cs_corr=True(thr={bps.threshold:.3f})" if bps.cs else ", cs_corr=False"
        )
        joint_info = ", joint" if bps.joint and C > 1 else ""
        cpr_info = f", cpr=bps(P={bps.P}, K={bps.K}{joint_info}{cs_info})"
    pilot_info = f", pilot_aided=True(pilots_only={pilots_only})" if use_pilots else ""
    logger.info(
        "Block-LMS: C=%s, num_taps=%s, sps=%s, block_size=%s, fftsize=%s, "
        "mu=%s, n_sym=%s%s%s",
        C,
        num_taps,
        sps,
        block_size,
        run.fftsize,
        mu,
        n_sym,
        cpr_info,
        pilot_info,
    )

    if bps is not None:
        bps.phi_all = xp.zeros((C, n_sym), dtype=xp.float64)
        bps.phi_ws = xp.empty((C, block_size), dtype=xp.float64)
    loop = _BlockLmsRun(
        run=run,
        slicer=slicer,
        bps=bps,
        mu=mu,
        n_train=n_train,
        training=(
            training if training is not None else xp.empty((C, 0), dtype=xp.complex64)
        ),
        pilot=pilot,
        pilots_only=pilots_only,
        y_all=xp.empty((C, n_sym), dtype=xp.complex64),
        e_all=xp.empty((C, n_sym), dtype=xp.complex64),
        w_hist=(
            xp.empty((n_sym, C, C, num_taps), dtype=xp.complex64)
            if store_weights
            else None
        ),
        e_scatter=xp.zeros((C, run.fftsize), dtype=xp.complex64),
        y_rot_ws=xp.empty((C, block_size), dtype=xp.complex64),
        e_clean_ws=xp.empty((C, block_size), dtype=xp.complex64),
        d_ws=xp.empty((C, block_size if n_train else 0), dtype=xp.complex64),
        pref_ws=xp.empty((C, block_size if use_pilots else 0), dtype=xp.complex64),
        pmask_ws=xp.empty((1, block_size if use_pilots else 0), dtype=xp.uint8),
        zero=xp.zeros((), dtype=xp.complex64),
    )
    first_dd_full = ((n_train + block_size - 1) // block_size) * block_size
    n_dd_full = max(0, (n_sym - first_dd_full) // block_size)
    n_train_full = min(n_train, n_sym) // block_size
    _block_loop(
        run,
        run_block=loop.run_block,
        store=loop.store,
        capturable=loop.capturable,
        use_graph=(
            cuda_graph
            and xp is not np
            and not store_weights
            # need >= 1 warmup block + >= 1 captured block of a kind
            and (n_dd_full >= 2 or n_train_full >= 2)
        ),
        name="block_lms",
        at_resume=loop.at_resume,
        prepare=loop.prepare,
    )

    # Non-finite weights stay non-finite, so one check after the loop sees a
    # divergence anywhere in the record.
    if not bool(xp.isfinite(run.h).all()):
        raise RuntimeError(
            f"block_lms diverged (step_size={mu}, block_size={block_size}). "
            f"Because the weights are frozen across the block, step_size * "
            f"block_size * sps must stay below about 1.5; the default "
            f"min(0.5 / block_size, 8e-3) / sps = "
            f"{min(0.5 / block_size, 8e-3) / sps:.2e} sits at a quarter of that "
            f"ceiling."
        )
    weights, carrier = loop.snap[0]
    state_out = _block_state(
        run, equalizer="block_lms", cpr=cpr, weights=weights, carrier=carrier
    )
    result = _assemble_block(
        run,
        loop.y_all,
        loop.e_all,
        loop.w_hist,
        None if bps is None else bps.phi_all,
        n_train,
        state_out,
    )
    label = "Block-LMS" if not use_pilots else "Block-LMS(PA)"
    result = _log_equalizer_exit(result, name=label)
    if not pilots_only:
        result = _check_decision_power(result, constellation, "block_lms()")
    return _attach_equalized_signal(result, sig, state)


def _assemble_block(
    run: _Block,
    y_all: ArrayType,
    e_all: ArrayType,
    w_hist: ArrayType | None,
    phi_all: ArrayType | None,
    n_train: int,
    state: EqualizerState,
) -> EqualizerResult:
    """Build the ``EqualizerResult`` from the device buffers (SISO squeezed)."""
    if run.was_1d:
        return EqualizerResult(
            y_hat=y_all[0],
            weights=run.h[0, 0],
            error=e_all[0],
            weights_history=None if w_hist is None else w_hist[:, 0, 0, :],
            num_train_symbols=n_train,
            input_norm_factor=run.eq_norm,
            phase_trajectory=None if phi_all is None else phi_all[0],
            state=state,
        )
    return EqualizerResult(
        y_hat=y_all,
        weights=run.h,
        error=e_all,
        weights_history=w_hist,
        num_train_symbols=n_train,
        input_norm_factor=run.eq_norm,
        phase_trajectory=phi_all,
        state=state,
    )
