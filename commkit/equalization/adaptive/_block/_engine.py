"""Frequency-domain (FDAF) block equalizer engine (private).

Shared by ``block_lms``, ``block_cma`` and ``block_rde``.  One run is:
:func:`_prepare_block` (normalization, padding, weights on the input's
device), a ``run_block(B, b_start)`` callback per block driven by
:func:`_block_loop` (eager, or replayed from a captured CUDA graph), and the
caller's result assembly.  :func:`_fdaf_forward` and
:func:`_fdaf_gradient_update` are the filter and the LMS-type update every
block uses.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
lazy import cupy as cp

from .... import _fft
from ...._array import as_2d, broadcast_channels, require_int, warn_if_double
from ....backend import ArrayType, dispatch, to_device
from ....logger import logger
from ....math import _next_pow2
from .._common import (
    _build_padded_samples,
    _init_butterfly_weights,
    _normalize_inputs,
    _validate_sps,
    _validate_w_init,
)
from ..pilots import _deboost_pilot_samples
from ..result import EqualizerResult, EqualizerState, _check_state
lazy from ...._cuda.graphs import GraphRunner


@dataclass
class _Block:
    """Device buffers and geometry of one block-equalizer run."""

    xp: Any
    was_1d: bool
    C: int
    n_sym: int
    sps: int
    num_taps: int
    block_size: int
    fftsize: int
    x_padded: ArrayType  # (C, N_pad) complex64, normalized and padded
    lead: int  # samples of x_padded before symbol 0's nominal position
    real_end: int  # x_padded[:, :real_end] is data (or left padding)
    resume: int  # block boundary where the continuation state is taken
    training: ArrayType | None  # (C, K) normalized training on the device
    eq_norm: Any
    h: ArrayType  # (C, C, T) complex64 weights, updated in place
    x_win: ArrayType  # (C, F) input window of the current block
    # Index of the current block: on the host for NumPy, and on the device
    # for CuPy (int64 (1,)), where the per-block copies read it, so that a
    # captured graph replays them at the right offset.
    block: int = 0
    block_dev: ArrayType | None = None

    def fill_window(self, B: int) -> None:
        """Load the input samples of the current block into ``x_win``.

        ``B·sps + T - 1`` samples, zeros after them.

        Only these samples reach the block's outputs and gradient; loading
        later ones too would change the FFT's rounding with data the block
        does not use (and break exact continuation at a block boundary).
        """
        need = B * self.sps + self.num_taps - 1
        if self.block_dev is not None:
            n_src = self.x_padded.shape[1]
            _block_kernels()["window"](
                self.x_padded, n_src, self.block_dev, self.block_size * self.sps,
                need, self.x_win.shape[1], self.x_win,
            )  # fmt: skip
            return
        x_start = self.block * self.block_size * self.sps
        self.x_win.fill(0)
        available = min(need, self.x_padded.shape[1] - x_start)
        if available > 0:
            self.x_win[:, :available] = self.x_padded[:, x_start : x_start + available]

    def take(self, dst: ArrayType, src: ArrayType, B: int) -> None:
        """Copy the current block's window of ``src`` into ``dst``.

        ``dst[:, :B] = src[:, start : start + B]`` with ``start`` the block's
        first symbol; ``src`` C-contiguous ``(C, K)``, ``K >= start + B``.
        """
        if self.block_dev is not None:
            _block_kernels()["window"](
                src, src.shape[1], self.block_dev, self.block_size, B, B, dst[:, :B]
            )
            return
        start = self.block * self.block_size
        dst[:, :B] = src[:, start : start + B]

    def put(self, dst: ArrayType, src: ArrayType, B: int) -> None:
        """Store ``src`` at the current block's place in ``dst``.

        ``dst[:, start : start + B] = src[:, :B]`` with ``start`` the block's
        first symbol; ``dst`` C-contiguous ``(C, n_sym)``.
        """
        if self.block_dev is not None:
            _block_kernels()["put"](
                src[:, :B], self.block_dev, self.block_size, dst.shape[1], B, dst
            )
            return
        start = self.block * self.block_size
        dst[:, start : start + B] = src[:, :B]

    def advance(self) -> None:
        """Advance the device block index, the last step of a block body.

        The host index is set by the loop, which a replay does not run.
        """
        if self.block_dev is not None:
            _block_kernels()["advance"](self.block_dev, size=1)


@functools.cache
def _block_kernels() -> dict[str, Any]:
    """Elementwise CuPy kernels of the per-block copies, at the offset of the
    device block index ``blk[0]`` (times ``step``), so they can be captured.

    ``window``: ``dst[c, j] = src[c, start + j]`` for ``j < min(n, n_src -
    start)``, zero after (``dst`` ``(C, cols)``, possibly a strided view),
    cast to ``dst``'s type as a slice assignment would (double training
    symbols into the complex64 staging buffer).
    ``put``: ``dst[c, start + j] = src[c, j]``, only inside ``dst``'s row.
    ``advance``: ``blk[0] += 1``.
    """
    kernels: dict[str, Any] = {}
    kernels["window"] = cp.ElementwiseKernel(
        "raw S src, int64 n_src, raw int64 blk, int64 step, int64 n, int64 cols",
        "T dst",
        """
        const long long c = i / cols, j = i % cols;
        const long long start = blk[0] * step;
        const long long avail = min(n, n_src - start);
        dst = (j < avail) ? T(src[c * n_src + start + j]) : T(0);
        """,
        "commkit_block_window",
    )
    kernels["put"] = cp.ElementwiseKernel(
        "T src, raw int64 blk, int64 step, int64 n_dst, int64 cols",
        "raw T dst",
        """
        const long long c = i / cols, j = i % cols;
        const long long col = blk[0] * step + j;
        if (col < n_dst) dst[c * n_dst + col] = src;  // never past the row
        """,
        "commkit_block_put",
    )
    kernels["advance"] = cp.ElementwiseKernel(
        "", "raw int64 blk", "blk[0] += 1", "commkit_block_advance"
    )
    return kernels


def _prepare_block(
    samples: ArrayType,
    *,
    equalizer: str,
    sps: int,
    num_taps: int,
    block_size: int,
    initial_taps: ArrayType | None,
    state: EqualizerState | None,
    pad_mode: str,
    name: str,
    cpu_hint: str,
    cpr: Any = None,
    training_symbols: ArrayType | None = None,
    pilot_mask: np.ndarray | None = None,
    pilot_gain_db: float = 0.0,
) -> _Block:
    """Normalize, pad and allocate on the input's device.

    A cold start pads around the center tap; a ``state`` prepends its
    pending input and reuses its weights and normalization.  ``pilot_mask``
    with a non-zero ``pilot_gain_db`` de-boosts the pilot samples (on a
    copy) before the normalization.
    """
    block_size = require_int(block_size, f"{equalizer}(): block_size", low=1)
    num_taps = int(num_taps)
    block_size = int(block_size)
    _validate_sps(sps, num_taps)
    sps = int(sps)

    samples, xp, _ = dispatch(samples)
    if xp is np:
        logger.debug(
            "%s is running on CPU (NumPy). For CPU workloads %s is typically "
            "faster. Move samples to GPU (CuPy) to benefit from block-FFT "
            "acceleration.",
            name,
            cpu_hint,
        )
    samples, was_1d = as_2d(samples, name="samples")
    warn_if_double(samples, f"{equalizer}()")
    # The working precision from here on, normalization included.
    samples = samples.astype(xp.complex64, copy=False)
    C, N = samples.shape
    _check_state(
        state,
        equalizer=equalizer,
        num_taps=num_taps,
        sps=sps,
        num_ch=C,
        block_size=block_size,
        cpr=cpr,
        initial_taps=initial_taps,
    )
    if state is None:
        n_sym = N // sps
        offset = 0
    else:
        offset = state.pending.shape[-1] - state.lead
        n_sym = (offset + N) // sps

    if training_symbols is not None:
        training_symbols, _, _ = dispatch(training_symbols)
        # Known symbols are small: they follow the samples' device.
        training_symbols = to_device(training_symbols, "cpu" if xp is np else "gpu")
        training_symbols = broadcast_channels(
            training_symbols, C, xp, name="training_symbols"
        )
        if training_symbols.shape[-1] > n_sym:
            raise ValueError(
                f"{equalizer}(): training_symbols has {training_symbols.shape[-1]} "
                f"symbols but the record holds {n_sym}; slice it to the record."
            )

    samples = _deboost_pilot_samples(
        samples, pilot_mask, pilot_gain_db, sps, state=state, offset=offset, xp=xp
    )

    samples, eq_norm = _normalize_inputs(
        samples,
        input_norm_factor=None if state is None else state.input_norm_factor,
    )

    # Overlap-save FFT size: the next power of 2 >= block_size*sps + T - 1.
    ols_min = block_size * sps + num_taps - 1
    fftsize = _next_pow2(ols_min)

    if state is None:
        c_tap = num_taps // 2
        lead = c_tap
        pad_right = max(0, n_sym * sps + num_taps - 1 - (lead + N))
        real_end = lead + N
        # Padding runs on the samples' device, whatever the pad mode.
        x_padded = _build_padded_samples(
            samples.astype(xp.complex64, copy=False),
            lead,
            pad_right,
            None,
            pad_mode,
            None,
        )
    else:
        lead = state.lead
        real_end = state.pending.shape[-1] + N
        pad_right = max(0, n_sym * sps + num_taps - 1 - real_end)
        x_padded = xp.concatenate(
            [
                xp.asarray(state.pending),
                samples.astype(xp.complex64, copy=False),
                xp.zeros((C, pad_right), dtype=xp.complex64),
            ],
            axis=1,
        )

    # Last block boundary before the first symbol whose window
    # x[k*sps : k*sps + T] reaches past the data.
    n_done = min(n_sym, max(0, (real_end - num_taps) // sps + 1))
    resume = (n_done // block_size) * block_size

    if state is not None:
        h = xp.asarray(state.weights.copy())
    elif initial_taps is not None:
        w_arr = np.ascontiguousarray(to_device(initial_taps, "cpu"), dtype=np.complex64)
        h = xp.asarray(_validate_w_init(w_arr, C, num_taps).copy())
    else:
        h = xp.asarray(_init_butterfly_weights(C, num_taps))  # (C, C, T)

    return _Block(
        xp=xp,
        was_1d=was_1d,
        C=C,
        n_sym=n_sym,
        sps=sps,
        num_taps=num_taps,
        block_size=block_size,
        fftsize=fftsize,
        x_padded=xp.ascontiguousarray(x_padded),
        lead=lead,
        real_end=real_end,
        resume=resume,
        training=(
            None if training_symbols is None else xp.ascontiguousarray(training_symbols)
        ),
        eq_norm=eq_norm,
        h=h,
        x_win=xp.zeros((C, fftsize), dtype=xp.complex64),
        block_dev=None if xp is np else xp.zeros(1, dtype=xp.int64),
    )


def _block_state(
    run: _Block, *, equalizer: str, cpr: Any, weights: np.ndarray, carrier: Any
) -> EqualizerState:
    """The continuation state at ``run.resume`` (host copies)."""
    return EqualizerState(
        equalizer=equalizer,
        num_taps=run.num_taps,
        sps=run.sps,
        block_size=run.block_size,
        cpr=cpr,
        weights=weights,
        input_norm_factor=run.eq_norm,
        pending=to_device(
            run.x_padded[:, run.resume * run.sps : run.real_end], "cpu"
        ).copy(),
        lead=run.lead,
        overlap=run.n_sym - run.resume,
        carrier=carrier,
    )


def _block_result(
    run: _Block,
    y_all: ArrayType,
    e_all: ArrayType,
    state: EqualizerState,
    *,
    num_train_symbols: int = 0,
    weights_history: ArrayType | None = None,
    phase_trajectory: ArrayType | None = None,
) -> EqualizerResult:
    """The ``EqualizerResult`` of a block run's device buffers (SISO squeezed)."""
    weights = run.h
    if run.was_1d:
        y_all, e_all, weights = y_all[0], e_all[0], weights[0, 0]
        if weights_history is not None:
            weights_history = weights_history[:, 0, 0, :]
        if phase_trajectory is not None:
            phase_trajectory = phase_trajectory[0]
    return EqualizerResult(
        y_hat=y_all,
        weights=weights,
        error=e_all,
        weights_history=weights_history,
        num_train_symbols=num_train_symbols,
        input_norm_factor=run.eq_norm,
        phase_trajectory=phase_trajectory,
        state=state,
    )


def _fdaf_forward(
    h: ArrayType, x_win: ArrayType, fftsize: int, sps: int, B: int, xp: Any
) -> tuple[ArrayType, ArrayType]:
    """Butterfly filter of one block in the frequency domain.

    ``y[c] = Σ_c' conj(h[c, c']) ⋆ x[c']`` (cross-correlation), decimated to
    the ``B`` symbols of the block.  The sum over the C input channels runs
    in complex64, like the FFTs around it, which do the sum over the taps.
    Returns the block output ``(C, B)`` and the input spectrum ``X_fd``
    reused by the update.
    """
    X_fd = _fft.fft(x_win, axis=-1)  # (C, F)
    H_fd = _fft.fft(h, n=fftsize, axis=-1)  # (C, C, F)
    Y_fd = (xp.conj(H_fd) * X_fd[None]).sum(axis=1)  # (C, F)
    y_time = _fft.ifft(Y_fd, axis=-1)
    y_block = y_time[:, : B * sps : sps].astype(xp.complex64)  # (C, B)
    return y_block, X_fd


def _fdaf_gradient_update(
    h: ArrayType,
    X_fd: ArrayType,
    e_block: ArrayType,
    e_scatter: ArrayType,
    sps: int,
    B: int,
    num_taps: int,
    mu: float,
    xp: Any,
) -> None:
    """In-place block update ``h += mu · Σ_n conj(e[n]) x_n`` via the FFT.

    The errors are scattered onto the sample grid (every ``sps``-th sample),
    correlated with the block input and truncated to the ``num_taps`` taps.
    """
    e_scatter.fill(0)
    e_scatter[:, : B * sps : sps] = e_block
    E_fd = _fft.fft(e_scatter, axis=-1)  # (C, F)
    dH_fd = xp.conj(E_fd)[:, None, :] * X_fd[None, :, :]  # (C, C, F)
    dh = _fft.ifft(dH_fd, axis=-1)[:, :, :num_taps]  # (C, C, T)
    h += xp.float32(mu) * dh


def _block_loop(
    run: _Block,
    *,
    run_block: Callable[[int, int], None],
    store: Callable[[int], None],
    capturable: Callable[[int, int], Any],
    use_graph: bool,
    name: str,
    at_resume: Callable[[], None] | None = None,
    prepare: Callable[[int, int], None] | None = None,
) -> None:
    """Drive ``run_block(B, b_start)`` over all blocks of ``run``.

    ``capturable(B, b_start)`` returns a graph key (any hashable; ``True``
    for a single kind) or ``None``/``False`` for an eager block.  With
    ``use_graph`` (CuPy only), per key the first block runs eagerly to prime
    the memory pool, the second is captured into a CUDA graph and every
    later block of that key replays it (:class:`GraphRunner`): one launch
    per block instead of dozens.  ``prepare(B, b_start)`` runs before every
    block, inside its body like ``run.fill_window``: it stages per-block
    inputs into fixed buffers (with ``run.take``, at the device block index on
    CuPy).  ``store(B)`` ends the body (with ``run.put``).
    ``at_resume()`` runs once, before block ``run.resume`` (or after the last
    block), to snapshot the continuation state.
    """
    n_blocks = (run.n_sym + run.block_size - 1) // run.block_size

    def body(B: int, b_start: int) -> None:
        """Everything one block does, so that a replay does all of it."""
        run.fill_window(B)
        if prepare is not None:
            prepare(B, b_start)
        run_block(B, b_start)
        store(B)
        run.advance()

    if run.block_dev is not None:
        run.block_dev.fill(0)
    with GraphRunner(name, use_graph) as graphs:
        for b in range(n_blocks):
            b_start = b * run.block_size
            # Symbols this block (the last may be short).
            B = min(run.block_size, run.n_sym - b_start)
            if at_resume is not None and b_start == run.resume:
                at_resume()
            key = capturable(B, b_start) if graphs.enabled else None
            run.block = b
            graphs.run(key, functools.partial(body, B, b_start))
        if at_resume is not None and run.resume >= run.n_sym:
            at_resume()
