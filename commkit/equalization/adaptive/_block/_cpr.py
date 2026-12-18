"""Hard-decision slicer and inline BPS carrier recovery for block equalizers (private).

Extracted from :mod:`._dd`: :class:`_Slicer`, :class:`_BlockCarrier`,
:class:`_BlockBps`, :func:`_select_cuda_kernels` and :func:`_block_bps`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ...._value import _Record
from ....backend import ArrayType, to_device
lazy from .... import _cuda
lazy from .. import _numba_loops


@dataclass
class _Slicer:
    """Hard-decision slicer: per-axis rounding for square QAM, else a table."""

    constellation: ArrayType  # (M,) complex64 on the device
    side: int  # points per axis of a square lattice, 0 otherwise
    lev_min: float
    d_grid: float
    kernel: Any = None  # CUDA argmin kernel for the table path, or None
    phasor: ArrayType | None = None  # unit rotation fed to that kernel

    def decide(self, y: ArrayType, xp: Any) -> ArrayType:
        """Nearest constellation points of ``y``."""
        if self.side > 0:
            m1 = self.side - 1
            d_r = (
                self.lev_min
                + xp.clip(xp.round((y.real - self.lev_min) / self.d_grid), 0, m1)
                * self.d_grid
            )
            d_i = (
                self.lev_min
                + xp.clip(xp.round((y.imag - self.lev_min) / self.d_grid), 0, m1)
                * self.d_grid
            )
            d = xp.empty(y.shape, dtype=xp.complex64)
            d.real[:] = d_r
            d.imag[:] = d_i
            return d
        if self.kernel is not None:
            _, idx = self.kernel(y, self.phasor, constellation=self.constellation)
            return self.constellation[idx[0]]
        d2 = (xp.abs(y[:, :, None] - self.constellation[None, None, :]) ** 2).real
        return self.constellation[xp.argmin(d2, axis=-1)]

    def min_d2(self, rotated: ArrayType, xp: Any) -> ArrayType:
        """Squared distance to the nearest point, for rotated ``(P, C, B)``."""
        if self.side > 0:
            m1 = self.side - 1
            nr = (
                self.lev_min
                + xp.clip(xp.round((rotated.real - self.lev_min) / self.d_grid), 0, m1)
                * self.d_grid
            )
            ni = (
                self.lev_min
                + xp.clip(xp.round((rotated.imag - self.lev_min) / self.d_grid), 0, m1)
                * self.d_grid
            )
            return ((rotated.real - nr) ** 2 + (rotated.imag - ni) ** 2).astype(
                xp.float32
            )
        d2_all = (
            xp.abs(rotated[..., None] - self.constellation[None, None, None, :]) ** 2
        ).real
        return xp.min(d2_all, axis=-1).astype(xp.float32)


@dataclass(frozen=True, eq=False)
class _BlockCarrier(_Record):
    """Host copy of the cross-block BPS state, for ``EqualizerState``.

    ``da_hist`` is the trailing window of the data-aided anchor (``None``
    before any training symbol), so a continued call keeps anchoring on
    the training symbols of the previous chunk.
    """

    prev4: np.ndarray
    offset4: np.ndarray
    d2_hist: np.ndarray
    cs_buf_y: np.ndarray
    cs_buf_ptr: np.ndarray
    cs_buf_n: np.ndarray
    cs_stats: np.ndarray
    cs_H: int
    da_hist: np.ndarray | None = None


@dataclass
class _BlockBps:
    """Blind phase search state carried across blocks.

    The candidates, the window history, the S-fold unwrap and the
    cycle-slip state, as device arrays (host arrays for the Numba slip
    path).
    """

    P: int
    K: int  # BPS averaging window
    hist_len: int
    joint: bool
    angles: ArrayType  # (P,) float64
    phases_neg: ArrayType  # (P,) complex64, exp(-j*angle)
    prev4: ArrayType  # (C,) float64, last S x angle
    offset4: ArrayType  # (C,) float64, accumulated unwrapped S x phase
    d2_hist: ArrayType  # (P, C, K-1) float32 trailing metrics
    cs: bool
    cs_H: int
    symmetry: int  # S: candidates over [0, 2π/S), S-fold unwrap
    quantum: float
    threshold: float
    cs_buf_y: Any
    cs_buf_ptr: Any
    cs_buf_n: Any
    cs_stats: Any
    da_hist: Any = None  # (C, K-1) trailing y·conj(d) (complex64 on the kernel path)
    anchor_kernel: Any = None  # CUDA data-aided anchor kernel, or None
    kernel: Any = None  # CUDA min-distance kernel, or None
    cs_kernel: Any = None  # CUDA cycle-slip launch bound to the buffers, or None
    phi_all: Any = None  # (C, n_sym) float64 unwrapped phase, the trajectory
    phi_ws: Any = None  # (C, block_size) float64, the block's phase

    def snapshot(self) -> _BlockCarrier:
        """Host copies of the state, at a block boundary."""
        return _BlockCarrier(
            prev4=to_device(self.prev4, "cpu").copy(),
            offset4=to_device(self.offset4, "cpu").copy(),
            d2_hist=to_device(self.d2_hist, "cpu").copy(),
            cs_buf_y=to_device(self.cs_buf_y, "cpu").copy(),
            cs_buf_ptr=to_device(self.cs_buf_ptr, "cpu").copy(),
            cs_buf_n=to_device(self.cs_buf_n, "cpu").copy(),
            cs_stats=to_device(self.cs_stats, "cpu").copy(),
            cs_H=self.cs_H,
            da_hist=None
            if self.da_hist is None
            else to_device(self.da_hist, "cpu").copy(),
        )

    def _anchor(self, y: ArrayType, d: ArrayType, xp: Any) -> ArrayType:
        """Data-aided phase over the training columns, ``(C, n)`` float64.

        The angle of ``sum(y conj(d))`` over a causal ``K``-symbol window
        (continued across blocks), unwrapped from the current phase over the
        full 2π.  The unwrap state then continues from it, so blind BPS keeps
        its branch once decisions take over.
        """
        C = y.shape[0]
        K = self.K
        S = float(self.symmetry)
        if self.anchor_kernel is not None:
            # GPU: one launch per block and no host synchronization (the
            # NumPy path below is its reference).
            if self.da_hist is None:
                self.da_hist = xp.zeros((C, max(0, K - 1)), dtype=xp.complex64)
            phi, hist = self.anchor_kernel(
                xp.ascontiguousarray(y, dtype=xp.complex64),
                xp.ascontiguousarray(d, dtype=xp.complex64),
                self.da_hist,
                self.offset4,
                self.prev4,
                symmetry=self.symmetry,
                joint=self.joint and C > 1,
            )
            # In place: a captured graph keeps reading this buffer.
            self.da_hist[...] = hist
            return phi
        # CPU input (GPU input always has the kernel).
        if self.da_hist is None:
            self.da_hist = np.zeros((C, max(0, K - 1)), dtype=np.complex128)
        y_h = np.asarray(y, dtype=np.complex128)
        d_h = np.asarray(d, dtype=np.complex128)
        cat = np.concatenate([self.da_hist, y_h * np.conj(d_h)], axis=1)
        cs = np.concatenate(
            [np.zeros((C, 1), dtype=np.complex128), np.cumsum(cat, axis=1)], axis=1
        )
        win = cs[:, K:] - cs[:, :-K]  # (C, n), causal K-symbol window
        if self.joint and C > 1:
            win = np.broadcast_to(win.sum(axis=0, keepdims=True), win.shape)
        offset = np.asarray(self.offset4, dtype=np.float64)
        ext = np.concatenate([(offset / S)[:, None], np.angle(win)], axis=1)
        phi = np.unwrap(ext, axis=1)[:, 1:]
        if K > 1:
            self.da_hist = cat[:, -(K - 1) :].copy()
        self.offset4[...] = phi[:, -1] * S
        self.prev4[...] = phi[:, -1] * S
        return phi

    def phase(
        self,
        y_block: ArrayType,
        slicer: _Slicer,
        xp: Any,
        d_train: ArrayType | None = None,
    ) -> tuple[ArrayType, ArrayType]:
        """Wrapped float32 phase to rotate by, and the unwrapped trajectory.

        The first ``d_train.shape[-1]`` columns are training symbols: their
        phase is data-aided (see ``_anchor``) and blind BPS covers the rest.
        """
        C, B = y_block.shape
        P = self.P
        if self.kernel is not None:
            if slicer.side > 0:
                min_d2 = self.kernel(
                    y_block,
                    self.phases_neg,
                    lev_min=slicer.lev_min,
                    d_grid=slicer.d_grid,
                    side=slicer.side,
                )
            else:
                min_d2 = self.kernel(
                    y_block, self.phases_neg, constellation=slicer.constellation
                )
        else:
            rotated = self.phases_neg[:, None, None] * y_block[None, :, :]
            min_d2 = slicer.min_d2(rotated, xp)

        # Causal K-sample window that continues across blocks: the last K-1
        # metrics of the previous block are prepended.  The window sum ranks
        # the phases like its mean (always a full K-sample window).
        K = self.K
        combined = xp.concatenate([self.d2_hist, min_d2], axis=2)  # (P, C, K-1+B)
        # Window sums as differences of a float64 running sum: in float32
        # the sum over a long block loses the window's own digits.  The
        # differences themselves fit float32, which halves the copy argmin
        # makes to reduce over the phase axis.
        cs_d2 = xp.concatenate(
            [
                xp.zeros((P, C, 1), dtype=xp.float64),
                combined.cumsum(axis=2, dtype=xp.float64),
            ],
            axis=2,
        )  # (P, C, K+B)
        win_sum = (cs_d2[:, :, K:] - cs_d2[:, :, :-K]).astype(xp.float32)  # (P, C, B)
        if self.joint and C > 1:
            best_k = xp.argmin(win_sum.sum(axis=1), axis=0)  # (B,)
            phi_raw = xp.broadcast_to(self.angles[best_k][None, :], (C, B)).copy()
        else:
            best_k = xp.argmin(win_sum, axis=0)  # (C, B)
            phi_raw = self.angles[best_k]  # (C, B)
        if self.hist_len > 0:
            self.d2_hist[...] = combined[:, :, -self.hist_len :]

        n_da = 0 if d_train is None else int(d_train.shape[-1])
        phi_da = self._anchor(y_block[:, :n_da], d_train, xp) if n_da else None
        phi_raw = phi_raw[:, n_da:]

        # S-fold unwrap continuing from the previous block (or the anchor).
        S = float(self.symmetry)
        if phi_raw.shape[1] == 0:
            phi_f64 = xp.empty((C, 0), dtype=xp.float64)
        elif xp is np:
            raw4 = phi_raw.astype(np.float64) * S  # (C, B)
            extended = np.concatenate([self.prev4[:, np.newaxis], raw4], axis=1)
            unwrapped_ext = np.unwrap(extended, axis=1)  # (C, B+1)
            cumul = unwrapped_ext[:, 1:] - unwrapped_ext[:, 0:1]  # (C, B)
            phi_f64 = (self.offset4[:, np.newaxis] + cumul) / S  # (C, B)
            self.prev4[:] = unwrapped_ext[:, -1]
            self.offset4 += cumul[:, -1]
        else:
            raw4_dev = phi_raw.astype(xp.float64) * xp.float64(S)  # (C, B)
            ext_dev = xp.concatenate([self.prev4[:, None], raw4_dev], axis=1)
            two_pi = xp.float64(2.0 * np.pi)
            d4 = ext_dev[:, 1:] - ext_dev[:, :-1]  # (C, B)
            d4 -= xp.round(d4 / two_pi) * two_pi  # wrap to [-π, π]
            cumul_dev = xp.cumsum(d4, axis=1)  # (C, B)
            phi_f64 = (self.offset4[:, None] + cumul_dev) / xp.float64(S)
            self.prev4 += cumul_dev[:, -1]
            self.offset4 += cumul_dev[:, -1]
        if phi_da is not None:
            phi_f64 = xp.concatenate([phi_da, phi_f64], axis=1)

        if self.cs:
            if self.cs_kernel is not None:
                phi_corr = xp.empty_like(phi_f64)
                self.cs_kernel(phi_f64, phi_corr)
            else:
                phi_blk_np = to_device(phi_f64, "cpu").astype(np.float64)  # (C, B)
                phi_corr_np = phi_blk_np.copy()
                _numba_loops.cs_block(
                    phi_blk_np,
                    phi_corr_np,
                    self.cs_buf_y,
                    self.cs_buf_ptr,
                    self.cs_buf_n,
                    self.cs_stats,
                    float(self.quantum),
                    float(self.threshold),
                )
                phi_corr = xp.asarray(phi_corr_np)
            # Carry the slip correction into the unwrap accumulator.
            self.offset4 += (phi_corr[:, -1] - phi_f64[:, -1]) * S
            phi_f64 = phi_corr

        two_pi = xp.float64(2.0 * np.pi)
        phi_wrapped = (phi_f64 - xp.round(phi_f64 / two_pi) * two_pi).astype(xp.float32)
        return phi_wrapped, phi_f64


def _select_cuda_kernels(
    slicer: _Slicer,
    bps: _BlockBps | None,
    *,
    decisions: bool,
    trained: bool,
    max_block: int,
    xp: Any,
) -> None:
    """Attach the CUDA kernels of ``block_lms`` on CuPy: the BPS metric (at
    most 128 test phases; a square-QAM grid or a table of at most 1024
    points), the decision slicer of a non-square constellation, the BPS
    anchor after training and the cycle-slip block scan."""
    num_points = int(slicer.constellation.size)
    if bps is not None and bps.P <= 128:
        if slicer.side > 0:
            bps.kernel = _cuda.get_kernel("bps_min_d2", mode="grid")
        elif num_points <= 1024:
            bps.kernel = _cuda.get_kernel("bps_min_d2", mode="table")
    if decisions and slicer.side == 0 and num_points <= 1024:
        slicer.kernel = _cuda.get_kernel("bps_min_d2", mode="table", return_argmin=True)
        slicer.phasor = xp.ones(1, dtype=xp.complex64)
    if bps is None:
        return
    if trained:
        bps.anchor_kernel = _cuda.get_kernel("bps_anchor")
    if bps.cs:
        bps.cs_buf_y = xp.asarray(bps.cs_buf_y)
        bps.cs_buf_ptr = xp.asarray(bps.cs_buf_ptr)
        bps.cs_buf_n = xp.asarray(bps.cs_buf_n)
        bps.cs_stats = xp.asarray(bps.cs_stats)
        bps.cs_kernel = _cuda.get_kernel("cs_block")(
            bps.cs_buf_y,
            bps.cs_buf_ptr,
            bps.cs_buf_n,
            bps.cs_stats,
            quantum=float(bps.quantum),
            threshold=float(bps.threshold),
            cs_H=bps.cs_H,
            max_block=max_block,
        )


def _block_bps(
    xp: Any,
    C: int,
    *,
    test_phases: int,
    window: int,
    joint: bool,
    cycle_slip: bool,
    history: int,
    threshold: float,
    symmetry: int,
    carrier: _BlockCarrier | None,
) -> _BlockBps:
    """BPS state for ``block_lms``: continued from ``carrier``, or cold."""
    P = test_phases
    angles_np = np.linspace(
        0.0, 2.0 * np.pi / symmetry, P, endpoint=False, dtype=np.float64
    )
    hist_len = max(0, window - 1)
    if carrier is not None:
        cs_H = carrier.cs_H
        prev4 = carrier.prev4.copy()
        offset4 = carrier.offset4.copy()
        cs_buf_y = carrier.cs_buf_y.copy()
        cs_buf_ptr = carrier.cs_buf_ptr.copy()
        cs_buf_n = carrier.cs_buf_n.copy()
        cs_stats = carrier.cs_stats.copy()
        d2_hist = xp.array(carrier.d2_hist, dtype=xp.float32)
        da_hist = (
            None
            if carrier.da_hist is None
            # complex64 for the GPU anchor kernel, complex128 on the CPU.
            else xp.array(
                carrier.da_hist, dtype=np.complex128 if xp is np else xp.complex64
            )
        )
    else:
        da_hist = None
        cs_H = history
        prev4 = np.zeros(C, dtype=np.float64)
        offset4 = np.zeros(C, dtype=np.float64)
        cs_buf_y = np.zeros((C, cs_H), dtype=np.float64)
        cs_buf_ptr = np.zeros(C, dtype=np.int64)
        cs_buf_n = np.zeros(C, dtype=np.int64)
        cs_stats = np.zeros((C, 4), dtype=np.float64)
        d2_hist = xp.zeros((P, C, hist_len), dtype=xp.float32)
    return _BlockBps(
        P=P,
        K=window,
        hist_len=hist_len,
        joint=joint,
        angles=xp.asarray(angles_np),
        phases_neg=xp.asarray(np.exp(-1j * angles_np).astype(np.complex64)),
        prev4=xp.asarray(prev4),
        offset4=xp.asarray(offset4),
        d2_hist=d2_hist,
        cs=cycle_slip,
        cs_H=cs_H,
        symmetry=symmetry,
        quantum=float(np.float64(2.0 * np.pi / symmetry)),
        threshold=threshold,
        cs_buf_y=cs_buf_y,
        cs_buf_ptr=cs_buf_ptr,
        cs_buf_n=cs_buf_n,
        cs_stats=cs_stats,
        da_hist=da_hist,
    )
