"""Array-only core of soft-decision demapping (private).

The LLR computations behind :meth:`commkit.mapping.Constellation.llr`
and :func:`commkit.mapping.compute_llr`, and the conversion of
``esn0_db`` to a noise variance shared with :mod:`commkit.metrics`.  It
imports nothing from ``core``, so the value object ``Constellation``
sits above it.  float32 on the input's device; a positive LLR means
bit 0 is more likely.

Three paths: the metrics of every point (any constellation); the metrics
of the levels of each axis of a separable square lattice (exact LLRs, or a
shaping prior); and, for max-log LLRs of a uniform separable lattice, a
closed form.  There the largest metric of each bit's half is that of the
nearest level with that bit value: the nearest level itself for its own
value (metric 0, the reference of every metric), and for the other value
the nearer of the two levels just outside the nearest level's run of equal
bits (2k metrics per axis instead of sqrt(M)).  It is the faster path at
every order on both devices (2^18 symbols on the CPU: 0.76x the level
metrics at 16-QAM, 0.69x at 64, 0.44x at 256).  A prior moves the maxima
off the nearest levels, so it keeps the level metrics.
"""

from __future__ import annotations

import numpy as np

from .._array import require_finite
from .._bits import pack_bits
from ..backend import ArrayType, _device_tables, dispatch
from ._lattice import Axis
lazy from .. import _cuda
lazy from .._cuda.llr import LLR_MAX_K
lazy from . import _numba_llr
lazy from .constellation import Constellation


def _noise_variance(
    noise_var: float | None,
    esn0_db: float | None,
    constellation: Constellation,
    real: bool,
    function_name: str,
) -> float:
    """The noise variance in the symbols, from ``noise_var`` or ``esn0_db``.

    ``esn0_db`` is the channel's Es/N0 with Es the constellation's average
    energy: complex symbols carry noise of variance ``N0 = Es / (Es/N0)``,
    real ones its in-phase half, ``N0 / 2``, as
    :func:`commkit.impairments.apply_awgn` adds.
    """
    if (noise_var is None) == (esn0_db is None):
        raise ValueError(f"{function_name}: give one of noise_var and esn0_db.")
    if noise_var is not None:
        return require_finite(noise_var, f"{function_name}: noise_var", low=0.0)
    snr = require_finite(esn0_db, f"{function_name}: esn0_db")
    n0 = constellation.power() / 10 ** (snr / 10)
    return n0 / 2 if real else n0


def _half_indices(bit_labels: np.ndarray) -> np.ndarray:
    """Indices of the points whose bit b is 0 and 1: ``(2, k, M/2)`` int64."""
    k = bit_labels.shape[1]
    return np.stack(
        [
            np.stack([np.flatnonzero(bit_labels[:, b] == v) for b in range(k)])
            for v in (0, 1)
        ]
    ).astype(np.int64)


def _opposite_levels(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest levels of the other bit value, for the closed-form max-log.

    For bit ``b`` and level ``m`` of one axis (``labels`` ``(L, k)``, levels
    ascending): ``lo[b, m]``, the highest level below ``m`` whose bit ``b``
    differs from level ``m``'s, and ``hi[b, m]``, the lowest one above it;
    -1 where there is none.  These are the levels just outside the run of
    equal bits that holds ``m``.  int32 ``(k, L)`` each.
    """
    L, k = labels.shape
    lo = np.empty((k, L), dtype=np.int32)
    hi = np.empty((k, L), dtype=np.int32)
    for b in range(k):
        col = labels[:, b]
        change = np.flatnonzero(col[1:] != col[:-1])  # level j differs from j + 1
        run = np.concatenate([[0], np.cumsum(col[1:] != col[:-1])])
        starts = np.concatenate([[0], change + 1])
        ends = np.concatenate([change, [L - 1]])
        lo[b] = starts[run] - 1
        hi[b] = np.where(ends[run] + 1 < L, ends[run] + 1, -1)
    return lo, hi


def _closed_form(axes: tuple[Axis, Axis], method: str) -> bool:
    """Max-log LLRs of a uniform separable constellation: the closed form."""
    return method == "maxlog" and all(
        a.pmf is None and a.levels.size >= 2 for a in axes
    )


def _check_method(method: str) -> None:
    if method not in ("maxlog", "exact"):
        raise ValueError(f"Unknown method: {method}. Use 'maxlog' or 'exact'.")


def _log_prior(pmf: np.ndarray | None, order: int) -> np.ndarray:
    """float32 log prior (``-inf`` where ``pmf == 0``); zeros for no prior."""
    if pmf is None:
        return np.zeros(order, dtype=np.float32)
    p = np.asarray(pmf, np.float64)
    out = np.full(order, -np.inf, dtype=np.float32)
    nz = p > 0
    out[nz] = np.log(p[nz]).astype(np.float32)
    return out


def _real_imag(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 real and imaginary parts of flat CPU symbols for the kernels.

    Strided views of complex64 data, so the record is not copied on one
    thread before the parallel kernel; zeros for the imaginary part of
    real data.
    """
    if flat.dtype == np.complex64:
        return flat.real, flat.imag
    re = np.ascontiguousarray(flat.real, dtype=np.float32)
    im = (
        np.ascontiguousarray(flat.imag, dtype=np.float32)
        if flat.dtype.kind == "c"
        else np.zeros(flat.size, np.float32)
    )
    return re, im


def _llr(
    symbols: ArrayType,
    points: np.ndarray,
    bit_labels: np.ndarray,
    pmf: np.ndarray | None,
    noise_var: float,
    method: str,
    owner: Constellation | None = None,
) -> ArrayType:
    """LLRs of ``symbols`` against host ``points`` labeled by ``bit_labels``.

    Behind :meth:`Constellation.llr` (and so :func:`compute_llr`), which
    passes itself as ``owner`` to cache the GPU tables.  Returns float32
    LLRs, ``(..., N * k)``, on the input's device.
    """
    _check_method(method)
    order, k = bit_labels.shape
    symbols, xp, _ = dispatch(symbols)
    is_complex = symbols.dtype.kind == "c"
    sym_flat = symbols.reshape(-1).astype(xp.complex64 if is_complex else xp.float32)
    inv_sigma2 = np.float32(1.0 / max(noise_var, 1e-20))

    n = sym_flat.shape[0]
    if xp is np:
        # CPU: one parallel pass, no (chunk, k, M/2) intermediates.

        def build_cpu() -> tuple[np.ndarray, ...]:
            """Points per axis, log prior and the halves of each bit."""
            return (
                np.ascontiguousarray(np.real(points), dtype=np.float32),
                np.ascontiguousarray(np.imag(points), dtype=np.float32),
                _log_prior(pmf, order),
                _half_indices(bit_labels),
            )

        c_re, c_im, log_pmf_cpu, halves = _device_tables(owner, "llr", np, build_cpu)
        llrs = np.empty((n, k), dtype=np.float32)
        _numba_llr.llr_kernel(
            *_real_imag(sym_flat),
            c_re,
            # Real symbols are the complex ones r + 0j, as on the GPU and in
            # the separable kernels: the points keep their imaginary parts.
            c_im,
            log_pmf_cpu,
            halves,
            inv_sigma2,
            method == "exact",
            llrs,
        )
        return llrs.reshape((*symbols.shape[:-1], symbols.shape[-1] * k))
    # GPU: one thread per symbol, likewise.
    _require_gpu_bits(k)

    def build() -> tuple[np.ndarray, ...]:
        """The device tables: points, log prior and packed labels."""
        return (
            points.astype(np.complex64),
            _log_prior(pmf, order),
            _packed_labels(bit_labels),
        )

    pts_dev, log_pmf_dev, labels_dev = _device_tables(owner, "llr", xp, build)
    llrs = _cuda.get_kernel("llr")(
        sym_flat.astype(xp.complex64, copy=False),
        pts_dev,
        log_pmf_dev,
        labels_dev,
        k=k,
        inv_s2=float(inv_sigma2),
        exact=method == "exact",
    )
    return llrs.reshape((*symbols.shape[:-1], symbols.shape[-1] * k))


def _require_gpu_bits(k: int) -> None:
    """Raise for more bits per symbol than the CUDA LLR kernels handle."""
    if k > LLR_MAX_K:
        raise ValueError(
            f"compute_llr(): GPU input supports at most {LLR_MAX_K} bits "
            f"per symbol, the constellation has {k}"
        )


def _llr_separable(
    symbols: np.ndarray,
    axes: tuple[Axis, Axis],
    noise_var: float,
    method: str,
    owner: Constellation | None = None,
) -> np.ndarray:
    """CPU LLRs of a separable constellation, one pass over both axes.

    The metric splits as ``m(s) = m_re(s_re) + m_im(s_im)`` and every bit
    depends on one axis, so the other axis's factor cancels from its LLR in
    both methods: 2·sqrt(M) metrics per symbol instead of M.  Max-log LLRs
    without a prior take the closed form (module docstring).  The tables
    are cached on ``owner``.
    """
    _check_method(method)
    re, im = axes
    flat = np.asarray(symbols).reshape(-1)
    k = re.bits.size + im.bits.size
    llrs = np.empty((flat.size, k), dtype=np.float32)
    if _closed_form(axes, method):

        def build_closed() -> tuple[np.ndarray, ...]:
            """Levels, packed labels, opposite levels and bit positions per axis."""
            return tuple(
                t
                for a in axes
                for t in (
                    a.levels.astype(np.float32),
                    _packed_labels(a.labels),
                    *_opposite_levels(a.labels),
                    a.bits.astype(np.int64),
                )
            )

        (
            lev_re,
            lab_re,
            lo_re,
            hi_re,
            pos_re,
            lev_im,
            lab_im,
            lo_im,
            hi_im,
            pos_im,
        ) = _device_tables(owner, "llr_separable_maxlog", np, build_closed)
        _numba_llr.llr_separable_maxlog_kernel(
            *_real_imag(flat),
            lev_re,
            lab_re,
            lo_re,
            hi_re,
            pos_re,
            lev_im,
            lab_im,
            lo_im,
            hi_im,
            pos_im,
            np.float32(1.0 / max(noise_var, 1e-20)),
            llrs,
        )
        return llrs.reshape((*symbols.shape[:-1], symbols.shape[-1] * k))

    def build() -> tuple[np.ndarray, ...]:
        """Levels, log priors, halves of each bit and bit positions per axis."""
        return (
            re.levels.astype(np.float32),
            im.levels.astype(np.float32),
            _log_prior(re.pmf, re.levels.size),
            _log_prior(im.pmf, im.levels.size),
            _half_indices(re.labels),
            _half_indices(im.labels),
            re.bits.astype(np.int64),
            im.bits.astype(np.int64),
        )

    (
        lev_re,
        lev_im,
        logp_re,
        logp_im,
        idx_re,
        idx_im,
        bits_re,
        bits_im,
    ) = _device_tables(owner, "llr_separable", np, build)
    _numba_llr.llr_separable_kernel(
        *_real_imag(flat),
        lev_re,
        lev_im,
        logp_re,
        logp_im,
        idx_re,
        idx_im,
        bits_re,
        bits_im,
        np.float32(1.0 / max(noise_var, 1e-20)),
        method == "exact",
        llrs,
    )
    return llrs.reshape((*symbols.shape[:-1], symbols.shape[-1] * k))


def _llr_separable_gpu(
    symbols: ArrayType,
    axes: tuple[Axis, Axis],
    noise_var: float,
    method: str,
    owner: Constellation | None = None,
) -> ArrayType:
    """GPU LLRs of a separable constellation (as :func:`_llr_separable`)."""
    _check_method(method)
    re, im = axes
    k = re.bits.size + im.bits.size
    _require_gpu_bits(k)
    symbols, xp, _ = dispatch(symbols)
    x = symbols.reshape(-1).astype(xp.complex64, copy=False)
    inv_s2 = float(np.float32(1.0 / max(noise_var, 1e-20)))

    if _closed_form(axes, method):

        def build_closed() -> tuple[np.ndarray, ...]:
            """The device tables of the closed form, per axis."""
            return tuple(
                t
                for a in axes
                for t in (
                    a.levels.astype(np.float32),
                    _packed_labels(a.labels),
                    *_opposite_levels(a.labels),
                    a.bits.astype(np.int32),
                )
            )

        closed = _device_tables(owner, "llr_separable_maxlog", xp, build_closed)
        llrs = _cuda.get_kernel("llr_separable_maxlog")(
            x, closed[:5], closed[5:], inv_s2=inv_s2
        )
        return llrs.reshape((*symbols.shape[:-1], symbols.shape[-1] * k))

    def build() -> tuple[np.ndarray, ...]:
        """The device tables of the level metrics, per axis."""
        return tuple(
            t
            for a in axes
            for t in (
                a.levels.astype(np.float32),
                _log_prior(a.pmf, a.levels.size),
                _packed_labels(a.labels),
                a.bits.astype(np.int32),
            )
        )

    tables = _device_tables(owner, "llr_separable", xp, build)
    llrs = _cuda.get_kernel("llr_separable")(
        x, tables[:4], tables[4:], inv_s2=inv_s2, exact=method == "exact"
    )
    return llrs.reshape((*symbols.shape[:-1], symbols.shape[-1] * k))


def _packed_labels(bit_labels: np.ndarray) -> np.ndarray:
    """MSB-first bit rows to int32 labels, the CUDA kernels' layout."""
    return pack_bits(bit_labels).astype(np.int32)
