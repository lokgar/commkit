"""Hard bit mapping and demapping.

``map_bits`` maps bits to the points of a :class:`Constellation`;
``demap_symbols`` returns the bits of the nearest point (minimum Euclidean
distance), or of the most probable one under the constellation's prior when
the noise level is given.  Both run on the data's device.
"""

from ..backend import ArrayType, dispatch
from ..core._signal_input import SignalInput, require_value
from ..core.signal import Signal
from ._demap import _noise_variance
from .constellation import Constellation

__all__ = ["demap_symbols", "map_bits"]


def map_bits(bits: ArrayType, *, constellation: Constellation) -> ArrayType:
    """Map bits to constellation points.

    Groups of ``k = constellation.bits_per_symbol`` bits (MSB first) become
    one symbol, following ``constellation.bit_labels``.

    Parameters
    ----------
    bits : array_like
        Bits (0 and 1), ``(..., n)`` with ``n`` a multiple of ``k``.
    constellation : Constellation
        Points and bit labels to map onto.

    Returns
    -------
    ndarray
        Symbols, ``(..., n / k)``, on the bits' device: ``complex64``, or
        ``float32`` for a real constellation.
    """
    require_value(constellation, "constellation", "map_bits()", kind=Constellation)
    return constellation.map(bits)


def demap_symbols(
    symbols: ArrayType | Signal,
    *,
    constellation: Constellation | None = None,
    noise_var: float | None = None,
    esn0_db: float | None = None,
) -> ArrayType:
    """Demap hard decisions: the bits of the nearest or most probable point.

    Without a noise level, the decision is the nearest point: the maximum
    likelihood decision, which ignores the constellation's ``pmf``.  Given
    ``noise_var`` or ``esn0_db``, it is the maximum a posteriori point
    under the ``pmf``, the one that minimises the symbol error rate of a
    shaped constellation: the noise widens the decision regions of the
    probable points.  For a uniform constellation both are the nearest
    point.

    Symbols are compared with ``constellation.points`` as they are, so they
    must be on the constellation's scale (unit average power for the
    factories, including shaped constellations).

    Parameters
    ----------
    symbols : array_like or Signal
        Received symbols at one sample per symbol, ``(..., N)``.  A
        :class:`Signal` must be at one sample per symbol.
    constellation : Constellation, optional
        Decision constellation.  Defaults to the Signal's ``constellation``;
        required for array input.
    noise_var : float, optional
        Variance ``sigma^2 = E[|n|^2]`` of the noise in ``symbols`` on the
        constellation's scale, as for :func:`compute_llr`: of circular
        complex noise for complex symbols, of real noise for real ones.
        Gives the MAP decision.
    esn0_db : float, optional
        Es/N0 of the channel in dB, instead of ``noise_var`` (as for
        :func:`compute_llr`).  Gives the MAP decision.

    Returns
    -------
    ndarray
        ``int8`` bits, ``(..., N * k)``, on the symbols' device.

    Raises
    ------
    ValueError
        Without a constellation, with both ``noise_var`` and ``esn0_db``,
        or for a frame Signal or one not at one sample per symbol.

    Notes
    -----
    The MAP point maximises ``P(s) p(r | s)``: it minimises
    ``|r - s|^2 / sigma^2 - log P(s)`` for complex symbols and
    ``(r - s)^2 / (2 sigma^2) - log P(s)`` for real ones.  Between two
    neighbours ``a`` and ``b`` of a square lattice the boundary moves from
    the midpoint by ``sigma^2 log(P(a) / P(b)) / (2 |b - a|)`` (complex)
    towards the less probable point: for the Maxwell-Boltzmann prior
    ``P(s) ∝ exp(-ν|s|^2)`` (``ν``, ``sigma^2`` and the levels on one
    scale) every boundary between levels ``a`` and ``b`` of one axis sits at
    ``(1 + ν sigma^2)(a + b)/2``.
    """
    inp = SignalInput(symbols, "demap_symbols()")
    x = inp.symbols()
    constellation = inp.constellation(constellation, required=True)
    if noise_var is None and esn0_db is None:
        return constellation.demap(x)
    _, xp, _ = dispatch(x)
    nv = _noise_variance(
        noise_var, esn0_db, constellation, not xp.iscomplexobj(x), "demap_symbols()"
    )
    return constellation.demap(x, noise_var=nv)
