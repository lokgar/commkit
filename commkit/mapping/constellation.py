"""The :class:`Constellation` value object.

A constellation is described by its ``points``, the ``bit_labels`` assigned to
each point, and an optional probabilistic-shaping prior ``pmf``.  It is the
single way to describe a modulation in CommKit: functions take a
``Constellation``, never a ``modulation`` string plus an ``order``.

Build one with a factory (Gray labeled, unit average power)::

    Constellation.qam(16)
    Constellation.psk(8)
    Constellation.pam(4, unipolar=True)
    Constellation.qam(64).shaped(entropy=5.0)

or from arbitrary points (natural-binary labels unless given)::

    Constellation(points, bit_labels=labels)

Instances are immutable, hashable, compare by value, and hold read-only
NumPy arrays: they live on the host (device arrays given to the constructor
are copied there), and methods that take data run on the data's device.
"""

import itertools
import math
from dataclasses import dataclass, replace
from functools import cache, cached_property
from typing import Any

import numpy as np

from .._array import (
    freeze_host,
    host_array,
    require_finite,
    require_int,
    warn_if_double,
)
from .._bits import pack_bits, unpack_bits
from ..backend import ArrayType, _device_tables, dispatch
from ._demap import _llr, _llr_separable, _llr_separable_gpu, _log_prior
from ._lattice import Axis, find_separable_axes, find_square_grid, level_index
from .gray import _gray_points, _nearest_index
from .shaping import (
    _entropy_bits,
    _grid_energies,
    _mb_pmf,
    _nu_for_entropy,
)

__all__ = ["Constellation"]

_FAMILIES = ("qam", "psk", "pam", "apsk")


# DVB-S2 APSK by label (ETSI EN 302 307-1, clauses 5.4.3 and 5.4.4): the
# ring of each point (0 innermost) and its angle in units of pi.
_APSK = {
    16: (
        np.array([1] * 12 + [0] * 4),
        np.array([3, -3, 9, -9, 1, -1, 11, -11, 5, -5, 7, -7, 3, -3, 9, -9]) / 12,
    ),
    32: (
        np.array([1] * 8 + [2] * 8 + [1, 0] * 4 + [2] * 8),
        np.array(
            [3, 5, -3, -5, 9, 7, -9, -7]
            + [x * 1.5 for x in (1, 3, -2, -4, 6, 4, -7, -5)]
            + [1, 3, -1, -3, 11, 9, -11, -9]
            + [x * 1.5 for x in (0, 2, -1, -3, 7, 5, 8, -6)]
        )
        / 12,
    ),
}


@dataclass(frozen=True, eq=False, repr=False)
class Constellation:
    """Immutable constellation: points, bit labels and an optional shaping pmf.

    Parameters
    ----------
    points : array_like
        Constellation points, ``(M,)`` with ``M = 2**k``.  Complex for
        two-dimensional constellations, real for PAM.  Stored as
        ``complex128`` or ``float64``.  Points must be distinct.
    bit_labels : array_like, optional
        Bit pattern of each point, ``(M, k)``, MSB first, values 0 and 1.
        Every pattern must occur exactly once.  ``None`` assigns the natural
        binary labels (``points[i]`` carries the bits of ``i``).  The factories
        assign Gray labels this way, because their points are ordered by label.
    pmf : array_like, optional
        Prior probability of each point, ``(M,)``, non-negative and
        summing to 1.  ``None`` means uniform.  Use :meth:`shaped` to build a
        Maxwell-Boltzmann prior.
    family : {"qam", "psk", "pam", "apsk"}, optional
        Informational label set by the factories and shown by ``repr``.
        ``None`` for arbitrary points.  Algorithms never rely on it, and it
        does not take part in equality.

    Notes
    -----
    The factories return unit average power, ``E[|s|^2] = 1`` under the
    ``pmf``.  A shaped constellation is rescaled to keep that property, so
    received symbols normalized to unit power lie on ``points`` directly.
    """

    points: np.ndarray
    bit_labels: np.ndarray = None  # type: ignore[assignment]  # None -> natural binary
    pmf: np.ndarray | None = None
    family: str | None = None

    def __post_init__(self) -> None:
        points = host_array(self.points)
        if points.ndim != 1 or points.size < 2:
            raise ValueError(
                f"points must have shape (M,) with M >= 2, got {points.shape}."
            )
        points = (
            points.astype(np.complex128)
            if np.iscomplexobj(points)
            else points.astype(np.float64)
        )
        if not np.all(np.isfinite(points)):
            raise ValueError("points must be finite.")
        order = points.size
        if np.unique(points).size != order:
            raise ValueError("points must be distinct.")

        k = int(np.log2(order))
        if 2**k != order:
            raise ValueError(f"The number of points must be a power of 2, got {order}.")
        if self.bit_labels is None:
            labels = unpack_bits(np.arange(order, dtype=np.int32), k)
        else:
            labels = host_array(self.bit_labels)
            if labels.shape != (order, k):
                raise ValueError(
                    f"bit_labels must have shape ({order}, {k}), got {labels.shape}."
                )
            if not np.all((labels == 0) | (labels == 1)):
                raise ValueError("bit_labels must contain only 0 and 1.")
            labels = labels.astype(np.int8)
            if np.unique(pack_bits(labels)).size != order:
                raise ValueError("bit_labels must assign every bit pattern once.")

        pmf = None
        if self.pmf is not None:
            pmf = host_array(self.pmf, np.float64)
            if pmf.shape != (order,):
                raise ValueError(f"pmf must have shape ({order},), got {pmf.shape}.")
            if not np.all(np.isfinite(pmf)) or np.any(pmf < 0):
                raise ValueError("pmf must be finite and non-negative.")
            total = pmf.sum()
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"pmf must sum to 1, got {total:.8g}.")
            # A pmf normalized before (a stored one, a replace()) sums to 1
            # within rounding; dividing again would move it by an ulp.
            if abs(total - 1.0) > order * np.finfo(np.float64).eps:
                pmf = pmf / total

        if self.family is not None and self.family not in _FAMILIES:
            raise ValueError(f"family must be one of {_FAMILIES} or None.")

        freeze_host(self, "points", points)
        freeze_host(self, "bit_labels", labels)
        if pmf is not None:
            freeze_host(self, "pmf", pmf)

    # -- factories -----------------------------------------------------------

    @classmethod
    def qam(cls, order: int) -> Constellation:
        """Gray-labeled M-QAM at unit average power.

        Square QAM for even ``k = log2(M)``, rectangular 8-QAM, and cross QAM
        for other odd ``k`` (32, 128, ...).
        """
        return _named("qam", order, False)

    @classmethod
    def psk(cls, order: int) -> Constellation:
        """Gray-labeled M-PSK on the unit circle."""
        return _named("psk", order, False)

    @classmethod
    def pam(cls, order: int, *, unipolar: bool = False) -> Constellation:
        """Gray-labeled M-PAM (real) at unit average power.

        ``unipolar=True`` gives non-negative levels, which is M-ASK as used in
        intensity modulation (``pam(2, unipolar=True)`` is on-off keying).
        Both sets share their bit labels in level order.  At unit power the
        unipolar levels lie closer together, since the mean level carries
        power but no information: at equal Es/N0 the unipolar set needs
        ``2(2M - 1)/(M + 1)`` times the energy of the bipolar one for the
        same error rate, 3.01 dB for on-off keying against BPSK and 4.47 dB
        for PAM-4.
        """
        return _named("pam", order, unipolar)

    @classmethod
    def apsk(cls, order: int, *, ring_ratios: tuple[float, ...]) -> Constellation:
        """DVB-S2 amplitude and phase-shift keying at unit average power.

        Concentric PSK rings with the labels of the DVB-S2 standard [1]_:
        16APSK has 4 points on the inner ring and 12 on the outer, 32APSK
        4, 12 and 16.  The optimum ring ratios depend on the code rate, so
        they are given, as the standard defines them: ``(gamma,)`` with
        ``gamma = R2 / R1`` for 16APSK, ``(gamma1, gamma2)`` with ``gamma1 =
        R2 / R1`` and ``gamma2 = R3 / R1`` for 32APSK.  The standard's
        values:

        ==========  =====  =====  =====  =====  =====  =====
        code rate   2/3    3/4    4/5    5/6    8/9    9/10
        ==========  =====  =====  =====  =====  =====  =====
        16: gamma   3.15   2.85   2.75   2.70   2.60   2.57
        32: gamma1         2.84   2.72   2.64   2.54   2.53
        32: gamma2         5.27   4.87   4.64   4.33   4.30
        ==========  =====  =====  =====  =====  =====  =====

        The inner rings put the points of a few amplitudes on the angles of
        the outer ones, which keeps the peak-to-average power low through a
        nonlinear amplifier: the reason for APSK on satellite links.

        Parameters
        ----------
        order : {16, 32}
            Number of points.
        ring_ratios : tuple of float
            Radii relative to the inner ring: one ratio for 16APSK, two
            increasing ones for 32APSK, each above 1.

        Returns
        -------
        Constellation
            The points by label (``points[i]`` carries the bits of ``i``,
            MSB first), ``family="apsk"``.

        Raises
        ------
        ValueError
            If ``order`` is not 16 or 32, or the ratios are not as many,
            above 1 and increasing.

        References
        ----------
        .. [1] ETSI EN 302 307-1 V1.4.1, *Digital Video Broadcasting (DVB);
           Second generation framing structure, channel coding and
           modulation systems for Broadcasting, Interactive Services, News
           Gathering and other broadband satellite applications; Part 1:
           DVB-S2* (2014), clauses 5.4.3 and 5.4.4.

        Examples
        --------
        >>> c = Constellation.apsk(16, ring_ratios=(2.85,))  # code rate 3/4
        """
        order = require_int(order, "order", low=2)
        if order not in _APSK:
            raise ValueError(f"apsk(): order must be 16 or 32, got {order}.")
        rings, angles = _APSK[order]
        num_ratios = int(rings.max())
        if not isinstance(ring_ratios, tuple | list) or len(ring_ratios) != num_ratios:
            raise ValueError(
                f"apsk(): {order}APSK takes {num_ratios} ring ratio(s), got "
                f"{ring_ratios!r}."
            )
        ratios = [
            require_finite(r, "apsk(): ring_ratios", low=1.0, inclusive=False)
            for r in ring_ratios
        ]
        if any(b <= a for a, b in itertools.pairwise(ratios)):
            raise ValueError(f"apsk(): ring_ratios must increase, got {ring_ratios!r}.")
        radius = np.array([1.0, *ratios])[rings]
        points = radius * np.exp(1j * np.pi * angles)
        points /= np.sqrt(np.mean(np.abs(points) ** 2))
        return Constellation(points, family="apsk")

    def shaped(
        self, *, nu: float | None = None, entropy: float | None = None
    ) -> Constellation:
        r"""Return a copy with a Maxwell-Boltzmann prior, rescaled to unit power.

        ``P(s) ∝ exp(-nu |s'|^2)``, where ``s'`` are the points scaled to a
        minimum distance of 2 (the integer grid for QAM and PAM, so ``nu``
        matches the literature and :func:`maxwell_boltzmann`).  Give exactly
        one of ``nu`` (``>= 0``) or ``entropy`` (bits per symbol, in
        ``(0, log2(M)]``).

        The points are rescaled so that the pmf-weighted power is 1; labels and
        point order are unchanged.
        """
        if (nu is None) == (entropy is None):
            raise ValueError("shaped() takes exactly one of nu or entropy.")
        if nu is not None:
            nu = require_finite(nu, "shaped(): nu", low=0.0, inclusive=True)
        if entropy is not None:
            entropy = require_finite(entropy, "shaped(): entropy", low=0.0)
        energies = _grid_energies(self.points)
        if np.ptp(energies) < 1e-9:
            raise ValueError(
                "shaped() needs points of different energy; every point of "
                "this constellation has the same energy."
            )
        if entropy is not None:
            nu = _nu_for_entropy(energies, float(entropy))
        assert nu is not None
        if nu < 0:
            raise ValueError(f"nu must be >= 0, got {nu}.")
        pmf = _mb_pmf(energies, float(nu)).copy()
        power = float(np.dot(pmf, np.abs(self.points) ** 2))
        # A point at the origin (unipolar PAM) takes all the probability as
        # nu grows; no rescaling brings that prior to unit power.
        if not power > 1e-300:
            raise ValueError(
                f"shaped(): nu={nu} puts all the probability on the point at "
                "the origin, whose power cannot be normalized to 1; use a "
                "smaller nu."
            )
        scale = 1.0 / math.sqrt(power)
        return replace(self, points=self.points * scale, pmf=pmf)

    # -- properties ----------------------------------------------------------

    @property
    def order(self) -> int:
        """Number of points ``M``."""
        return int(self.points.size)

    @property
    def bits_per_symbol(self) -> int:
        """Bits per symbol, ``k = log2(M)``."""
        return int(self.bit_labels.shape[1])

    @property
    def is_complex(self) -> bool:
        """Whether the points are complex (two-dimensional)."""
        return bool(np.iscomplexobj(self.points))

    @property
    def unipolar(self) -> bool:
        """Whether the constellation is real with non-negative points."""
        return not self.is_complex and bool(np.all(self.points >= 0))

    @cached_property
    def rotational_symmetry(self) -> int:
        """Order of the rotational symmetry of the points.

        The largest ``n`` for which a rotation by ``2π/n`` maps the points
        onto themselves: ``M`` for M-PSK, 4 for square and cross QAM, 2 for
        bipolar PAM and 1 for unipolar PAM.

        Raising symbols to this power removes the modulation phase, which is
        what M-th power frequency and phase estimators rely on.
        """
        pts = self.points.astype(np.complex128)
        scale = float(np.max(np.abs(pts))) or 1.0
        tol = 1e-6 * scale
        # A rotation by 2π/n moves the points off the origin in orbits of n,
        # so n divides their count.
        off_origin = int(np.count_nonzero(np.abs(pts) > tol))
        for n in range(off_origin, 1, -1):
            if off_origin % n:
                continue
            rotated = pts * np.exp(2j * np.pi / n)
            dist = np.abs(rotated[:, None] - pts[None, :]).min(axis=1)
            if float(dist.max()) < tol:
                return n
        return 1

    @property
    def entropy(self) -> float:
        """Entropy of the prior in bits per symbol (``log2(M)`` if uniform)."""
        if self.pmf is None:
            return float(self.bits_per_symbol)
        return _entropy_bits(self.pmf)

    # -- operations ----------------------------------------------------------

    def power(self) -> float:
        """Average symbol power ``E[|s|^2]`` under the pmf (uniform if none).

        The power of the points as they are: about 1 for a normalized uniform
        grid, ``E_PS < 1`` for a normalized grid with a shaped prior, 10 for
        an integer 16-QAM grid.
        """
        energies = np.abs(self.points).astype(np.float64) ** 2
        if self.pmf is None:
            return float(np.mean(energies))
        return float(np.dot(self.pmf, energies))

    def map(self, bits: ArrayType) -> ArrayType:
        """Map bits to symbols on the bits' device.

        ``bits`` is ``(..., n)`` with ``n`` a multiple of ``k``; each group of
        ``k`` bits (MSB first) becomes one symbol.  Returns ``(..., n / k)``,
        ``complex64`` (``float32`` for real points).
        """
        bits, xp, _ = dispatch(bits)
        k = self.bits_per_symbol
        if bits.shape[-1] % k:
            raise ValueError(
                f"bits: the last axis ({bits.shape[-1]}) must be a multiple of "
                f"bits_per_symbol ({k})."
            )
        groups = bits.reshape(*bits.shape[:-1], -1, k)
        if groups.dtype.kind not in "biu" or groups.dtype.itemsize > 4:
            groups = groups.astype(xp.int8)
        # Shift in one bit per pass: the only temporary is the int32 label
        # per symbol, a quarter of the bits' size in int8.
        label = groups[..., 0].astype(xp.int32)
        for b in range(1, k):
            label <<= 1
            label |= groups[..., b]
        (points,) = _device_tables(self, "map", xp, lambda: (self._points_by_label,))
        return points[label]

    def demap(self, symbols: ArrayType, *, noise_var: float | None = None) -> ArrayType:
        """Hard decisions: bits of the most probable point, on the symbols' device.

        ``symbols`` is ``(..., N)``; returns ``int8`` bits, ``(..., N * k)``.
        Symbols are compared with ``points`` as they are, so they must be on
        the constellation's scale.  Without ``noise_var`` the decision is
        the nearest point (maximum likelihood).  With it, the maximum a
        posteriori point under ``pmf``: the minimum of ``|r - s|² - σ² log
        P(s)`` for complex symbols and of ``|r - s|² - 2σ² log P(s)`` for
        real ones (the noise conventions of :meth:`llr`), the nearest point
        again for a uniform constellation.
        """
        symbols, xp, _ = dispatch(symbols)
        if noise_var is not None:
            noise_var = require_finite(
                noise_var, "Constellation.demap(): noise_var", low=0.0
            )
        idx = self._decide(symbols.reshape(-1), noise_var)
        (labels,) = _device_tables(self, "labels", xp, lambda: (self.bit_labels,))
        bits = labels[idx]
        return bits.reshape(*symbols.shape[:-1], -1)

    def _decide(self, symbols: ArrayType, noise_var: float | None) -> ArrayType:
        """Index of the decided point for each symbol: the nearest one, or
        the MAP one under ``pmf`` with a (validated) ``noise_var``.

        The hard decision behind :meth:`demap` and ``metrics.ser``; int64,
        ``(N,)`` for ``(N,)`` symbols, on their device, computed in their
        precision.
        """
        if noise_var is None or self.pmf is None:
            return self._nearest(symbols)
        x, xp, _ = dispatch(symbols)
        real = np.float64 if x.dtype in (np.complex128, np.float64) else np.float32
        s2 = noise_var if x.dtype.kind == "c" else 2.0 * noise_var
        axes, grid = self._axes, self._square_grid
        if axes is not None and grid is not None and x.dtype.kind == "c":
            # The prior factors per axis and so does the metric: each axis
            # decides among its own levels, O(N sqrt(M)) instead of O(N M).
            re_lev, re_logp, im_lev, im_logp = _device_tables(
                self,
                f"map_axes_{real.__name__}",
                xp,
                lambda: tuple(
                    a
                    for axis in axes
                    for a in (
                        axis.levels.astype(real),
                        _log_prior(axis.pmf, axis.levels.size).astype(real),
                    )
                ),
            )
            i = _nearest_index(x.real, re_lev, s2 * re_logp)
            q = _nearest_index(x.imag, im_lev, s2 * im_logp)
            _, _, side, lut = grid
            (lut_dev,) = _device_tables(self, "grid", xp, lambda: (lut,))
            return lut_dev[i * side + q]
        (log_prior,) = _device_tables(
            self,
            f"log_prior_{real.__name__}",
            xp,
            lambda: (_log_prior(self.pmf, self.order).astype(real),),
        )
        return _nearest_index(x, self._points_for(x, xp), s2 * log_prior)

    def _points_for(self, x: ArrayType, xp: Any) -> ArrayType:
        """``points`` on ``x``'s device, in its precision: as stored for
        double input, in the storage dtype otherwise (cached)."""
        if x.dtype in (np.complex128, np.float64):
            (points,) = _device_tables(self, "points_f64", xp, lambda: (self.points,))
        else:
            (points,) = _device_tables(
                self,
                "points",
                xp,
                lambda: (self.points.astype(self._storage_dtype()),),
            )
        return points

    def llr(
        self, symbols: ArrayType, *, noise_var: float, method: str = "maxlog"
    ) -> ArrayType:
        """Bit LLRs (positive means bit 0 is more likely), with this prior.

        ``noise_var`` is the variance ``E[|n|^2]`` of the noise in the
        symbols on the constellation's scale: circular complex noise for
        complex symbols, real noise for real ones, whose likelihood has
        ``2 noise_var`` in place of ``noise_var``.  ``method`` is
        ``"maxlog"`` or ``"exact"`` (log-sum-exp).  Returns ``float32``,
        ``(..., N * k)``, on the symbols' device.
        """
        x, xp, _ = dispatch(symbols)
        nv = require_finite(noise_var, "Constellation.llr(): noise_var", low=0.0)
        warn_if_double(x, "compute_llr() / Constellation.llr()", "float32")
        if x.dtype.kind != "c":
            # Real noise of variance s2 has the likelihood of the in-phase
            # part of circular noise of variance 2 s2, which the kernels take.
            nv = 2.0 * nv
        if self._axes is not None:
            if xp is np:
                return _llr_separable(x, self._axes, nv, method, self)
            return _llr_separable_gpu(x, self._axes, nv, method, self)
        return _llr(x, self.points, self.bit_labels, self.pmf, nv, method, self)

    def _nearest(self, symbols: ArrayType) -> ArrayType:
        """Index of the nearest point for each symbol.

        int64, ``(N,)`` for ``(N,)`` symbols, on their device: the decision
        behind :meth:`demap` and the decision-directed metrics.
        """
        x, xp, _ = dispatch(symbols)
        grid = self._square_grid
        if grid is None:
            return _nearest_index(x, self._points_for(x, xp))
        # Square lattice: the nearest point is found per axis, O(N) with no
        # (N, M) distance matrix.
        lev_min, step, side, lut = grid
        dtype = x.real.dtype if x.real.dtype.kind == "f" else np.dtype(np.float64)
        i, q = (
            level_index(v.astype(dtype, copy=False), lev_min, step, side, xp)
            for v in (x.real, x.imag)
        )
        (lut_dev,) = _device_tables(self, "grid", xp, lambda: (lut,))
        return lut_dev[i.astype(xp.int64) * side + q.astype(xp.int64)]

    # -- value semantics -----------------------------------------------------

    def __eq__(self, other: object) -> bool:
        # The device-table cache compares an object with itself on every
        # lookup.
        if self is other:
            return True
        if not isinstance(other, Constellation):
            return NotImplemented
        return (
            np.array_equal(self.points, other.points)
            and np.array_equal(self.bit_labels, other.bit_labels)
            and (
                (self.pmf is None and other.pmf is None)
                or (
                    self.pmf is not None
                    and other.pmf is not None
                    and np.array_equal(self.pmf, other.pmf)
                )
            )
        )

    def __hash__(self) -> int:
        # Cached: the device-table cache hashes the object on every call.
        h: int | None = self.__dict__.get("_hash")
        if h is None:
            # ``+ 0.0`` maps -0.0 to 0.0, which array_equal treats as equal.
            pmf = None if self.pmf is None else (self.pmf + 0.0).tobytes()
            h = hash(((self.points + 0.0).tobytes(), self.bit_labels.tobytes(), pmf))
            self.__dict__["_hash"] = h
        return h

    def __getstate__(self) -> dict[str, Any]:
        # Not the cached hash: hashes of bytes differ between processes.
        state = self.__dict__.copy()
        state.pop("_hash", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Copies (deepcopy, pickle) rebuild the arrays writable.
        for value in state.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        self.__dict__.update(state)

    def __repr__(self) -> str:
        name = self.family.upper() if self.family else "custom"
        if self.family == "pam" and self.unipolar:
            name += ", unipolar"
        shaped = "" if self.pmf is None else f", shaped H={self.entropy:.3f} bits"
        return f"Constellation({self.order}-{name}{shaped})"

    # -- internals -----------------------------------------------------------

    def _storage_dtype(self) -> type:
        return np.complex64 if self.is_complex else np.float32

    @cached_property
    def _prior(self) -> np.ndarray:
        """The pmf, or the uniform prior without one: ``(M,)`` host float64."""
        if self.pmf is not None:
            return self.pmf
        prior = np.full(self.order, 1.0 / self.order)
        prior.setflags(write=False)
        return prior

    @cached_property
    def _kurtosis(self) -> float:
        """``E|s|^4 / E^2|s|^2`` under the pmf, for the blind moment gain."""
        p = np.abs(self.points) ** 2
        w = self._prior
        return float(w @ p**2 / (w @ p) ** 2)

    @cached_property
    def _square_grid(self) -> tuple[float, float, int, np.ndarray] | None:
        """Cache of :func:`._lattice.find_square_grid`."""
        return find_square_grid(self)

    @cached_property
    def _axes(self) -> tuple[Axis, Axis] | None:
        """Cache of :func:`._lattice.find_separable_axes`."""
        return find_separable_axes(self)

    @cached_property
    def _points_by_label(self) -> np.ndarray:
        """Points in the storage dtype, indexed by packed label, ``(M,)``."""
        points: np.ndarray = np.empty(self.order, dtype=self._storage_dtype())
        points[pack_bits(self.bit_labels)] = self.points
        points.setflags(write=False)
        return points


@cache
def _named(family: str, order: int, unipolar: bool) -> Constellation:
    order = require_int(order, "order", low=2)
    points = _gray_points(family, order, unipolar=unipolar)
    return Constellation(points, family=family)
