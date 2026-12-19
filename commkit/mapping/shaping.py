"""Probabilistic shaping: :func:`maxwell_boltzmann` and :func:`optimal_nu`.

Maxwell-Boltzmann priors over any constellation, the shaping parameter that
reaches a target entropy, and the pmf-weighted constellation power.  Shaped
constellations are built with :meth:`Constellation.shaped`, which uses these
functions.

The shaping parameter ``nu`` is defined on the points scaled to a minimum
distance of 2, which is the odd-integer grid for QAM and PAM, so ``nu``
matches the literature (``P(s) ∝ exp(-nu |s|^2)`` on that grid) for every
scale of the same geometry.

The distribution matchers that turn uniform bits into symbols with such a
prior (:class:`~commkit.coding.CCDM`, :class:`~commkit.coding.PAS`) are in
:mod:`commkit.coding.shaping`.
"""

from functools import lru_cache

import numpy as np
lazy from scipy.optimize import brentq

from .._array import require_finite
lazy from .constellation import Constellation

__all__ = ["maxwell_boltzmann", "optimal_nu"]


def maxwell_boltzmann(constellation: Constellation, *, nu: float) -> np.ndarray:
    r"""Maxwell-Boltzmann prior over the points of a constellation.

    ``P(s_m) = exp(-nu |s'_m|^2) / Z``, where ``s'`` are the points scaled to
    a minimum distance of 2 (the odd-integer grid for QAM and PAM), so ``nu``
    is the literature value and does not depend on the constellation's scale.

    Parameters
    ----------
    constellation : Constellation
        Points to shape; any existing pmf is ignored.
    nu : float
        Shaping parameter, ``nu >= 0``.  ``nu = 0`` gives the uniform prior;
        larger values favor low-energy points.

    Returns
    -------
    numpy.ndarray
        pmf, ``(M,)``, float64, aligned with ``constellation.points``
        and summing to 1.
    """
    if not isinstance(constellation, Constellation):
        raise TypeError(
            f"maxwell_boltzmann(): constellation must be a Constellation, got "
            f"{type(constellation).__name__}."
        )
    nu = require_finite(nu, "maxwell_boltzmann(): nu", low=0.0, inclusive=True)
    return _mb_pmf(_grid_energies(constellation.points), nu).copy()


def optimal_nu(constellation: Constellation, *, entropy: float) -> float:
    r"""Shaping parameter ``nu`` whose Maxwell-Boltzmann prior has ``entropy``.

    Solves ``H(maxwell_boltzmann(constellation, nu=nu)) = entropy`` by
    bracketing and Brent's method (tolerance 1e-12).

    Parameters
    ----------
    constellation : Constellation
        Points to shape; any existing pmf is ignored.
    entropy : float
        Target entropy in bits per symbol, in ``(log2(m_min), log2(M)]``,
        where ``m_min`` is the number of points on the minimum-energy shell.

    Returns
    -------
    float
        ``nu >= 0``; ``0.0`` when ``entropy = log2(M)``.
    """
    if not isinstance(constellation, Constellation):
        raise TypeError(
            f"optimal_nu(): constellation must be a Constellation, got "
            f"{type(constellation).__name__}."
        )
    energies = _grid_energies(constellation.points)
    if np.ptp(energies) < 1e-9:
        raise ValueError(
            "constellation: every point has the same energy, so shaping cannot "
            "change the entropy."
        )
    return _nu_for_entropy(energies, float(entropy))


# -----------------------------------------------------------------------------
# Internals (shared with Constellation.shaped)
# -----------------------------------------------------------------------------


def _grid_energies(points: np.ndarray) -> np.ndarray:
    """Point energies on the grid scaled to a minimum distance of 2."""
    d = np.abs(points[:, None] - points[None, :])
    d_min = d[~np.eye(points.size, dtype=bool)].min()
    energies: np.ndarray = np.abs(points * (2.0 / d_min)) ** 2
    return energies


@lru_cache(maxsize=256)
def _mb_pmf_cached(energies: bytes, nu: float) -> np.ndarray:
    e = np.frombuffer(energies, dtype=np.float64)
    log_p = -nu * e
    p: np.ndarray = np.exp(log_p - log_p.max())
    p_norm: np.ndarray = p / p.sum()
    p_norm.setflags(write=False)
    return p_norm


def _mb_pmf(energies: np.ndarray, nu: float) -> np.ndarray:
    """Read-only MB pmf for ``energies`` (cached by value)."""
    return _mb_pmf_cached(np.ascontiguousarray(energies, np.float64).tobytes(), nu)


def _entropy_bits(pmf: np.ndarray) -> float:
    p = pmf[pmf > 0]
    return float(-np.sum(p * np.log2(p)))


def _nu_for_entropy(energies: np.ndarray, entropy: float) -> float:
    min_e = float(energies.min())
    m_min = int(np.count_nonzero(np.isclose(energies, min_e, rtol=1e-9, atol=1e-12)))
    min_h = float(np.log2(m_min))
    max_h = float(np.log2(energies.size))
    if not min_h < require_finite(entropy, "entropy") <= max_h:
        raise ValueError(
            f"entropy must be in ({min_h:g}, {max_h:g}] bits, got {entropy}."
        )
    if np.isclose(entropy, max_h, atol=1e-8):
        return 0.0

    def gap(nu: float) -> float:
        """Entropy of the Maxwell-Boltzmann pmf at ``nu`` minus the target."""
        return _entropy_bits(_mb_pmf(energies, nu)) - entropy

    nu_hi = 0.01
    while gap(nu_hi) > 0:
        nu_hi *= 10.0
    return float(brentq(gap, 0.0, nu_hi, xtol=1e-12, rtol=1e-12))
