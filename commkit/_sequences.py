"""Synchronization sequences (private).

Barker and Zadoff-Chu generators and the per-stream ZC root assignment.
They live below ``core`` so that ``core.preamble`` can build preambles without
importing a DSP module; ``commkit.timing`` exposes the generators publicly.
"""

import math

import numpy as np

from ._array import require_int
from .logger import logger

# Standard Barker codes
_BARKER_SEQUENCES = frozendict(
    {
        2: (1, -1),
        3: (1, 1, -1),
        4: (1, 1, -1, 1),
        5: (1, 1, 1, -1, 1),
        7: (1, 1, 1, -1, -1, 1, -1),
        11: (1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1),
        13: (1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1),
    }
)


def barker_sequence(num_symbols: int) -> np.ndarray:
    """Generate a Barker sequence.

    Barker sequences are binary (+1, -1) sequences whose aperiodic
    autocorrelation sidelobes are at most 1 in magnitude, used for frame
    synchronization and pulse compression.

    Parameters
    ----------
    num_symbols : {2, 3, 4, 5, 7, 11, 13}
        Sequence length in symbols.

    Returns
    -------
    ndarray
        Host float32 BPSK symbols (+1, -1), ``(num_symbols,)``; move them with
        ``to_device`` if needed.

    Raises
    ------
    ValueError
        If ``num_symbols`` is not a Barker length.

    Examples
    --------
    >>> barker_sequence(7)
    array([ 1.,  1.,  1., -1., -1.,  1., -1.], dtype=float32)
    """
    if num_symbols not in _BARKER_SEQUENCES:
        valid = sorted(_BARKER_SEQUENCES.keys())
        raise ValueError(f"No Barker sequence of length {num_symbols}. Valid: {valid}")

    seq = np.array(_BARKER_SEQUENCES[num_symbols], dtype="float32")

    logger.debug("Generated Barker-%s sequence.", num_symbols)
    return seq


def zadoff_chu_sequence(num_symbols: int, *, root: int = 1) -> np.ndarray:
    r"""Generate a Zadoff-Chu (ZC) synchronization sequence.

    ZC sequences are constant-amplitude zero-autocorrelation (CAZAC)
    sequences: the periodic autocorrelation vanishes at every non-zero lag,
    and the DFT of a ZC sequence is again one.  They serve timing and
    frequency synchronization (LTE, 5G NR).

    Parameters
    ----------
    num_symbols : int
        Sequence length ``N_ZC``; a prime gives the lowest cross-correlation
        between roots.
    root : int, default 1
        Root index ``u`` in ``[1, num_symbols)``, coprime to ``num_symbols``
        (otherwise the periodic autocorrelation has full-height sidelobes).

    Returns
    -------
    ndarray
        Host complex64 symbols of unit magnitude, ``(num_symbols,)``.

    Raises
    ------
    ValueError
        If ``num_symbols < 1``, ``root`` is outside ``[1, num_symbols)`` or
        ``root`` shares a factor with ``num_symbols``.

    Notes
    -----
    - For odd lengths: x[n] = exp(-j * pi * u * n * (n + 1) / N_ZC)
    - For even lengths: x[n] = exp(-j * pi * u * n^2 / N_ZC)
    """
    num_symbols = require_int(num_symbols, "num_symbols", low=1)
    root = require_int(root, "root")
    if root < 1 or root >= num_symbols:
        raise ValueError(f"Root must be in [1, {num_symbols - 1}].")
    if math.gcd(root, num_symbols) != 1:
        raise ValueError(
            f"zadoff_chu_sequence(): root={root} shares the factor "
            f"{math.gcd(root, num_symbols)} with num_symbols={num_symbols}; a "
            "Zadoff-Chu root must be coprime to the length."
        )

    n = np.arange(num_symbols)
    if num_symbols % 2 == 0:
        # Even length: x[n] = exp(-j * pi * u * n^2 / N)
        seq = np.exp(-1j * np.pi * root * n * n / num_symbols)
    else:
        # Odd length: x[n] = exp(-j * pi * u * n * (n+1) / N)
        seq = np.exp(-1j * np.pi * root * n * (n + 1) / num_symbols)

    out: np.ndarray = seq.astype(np.complex64)

    logger.debug("Generated ZC sequence: num_symbols=%s, root=%s.", num_symbols, root)
    return out


def zc_mimo_root(channel_index: int, base_root: int, num_symbols: int) -> int:
    """Return the Zadoff-Chu root for channel ``channel_index`` in a MIMO preamble.

    Assigns a deterministic root to each channel by cycling through the roots
    coprime to ``num_symbols`` in ``[1, num_symbols-1]``, starting from
    ``base_root`` and skipping the others (which are not CAZAC).  For a prime
    ``num_symbols`` every root qualifies, and any two distinct roots are
    near-orthogonal with cross-correlation magnitude ``1/sqrt(num_symbols)``
    at every lag.

    Parameters
    ----------
    channel_index : int
        Channel index (0-based).
    base_root : int
        ZC root assigned to channel 0, in ``[1, num_symbols-1]`` and coprime
        to ``num_symbols``.
    num_symbols : int
        Sequence length; a prime gives the lowest cross-correlation.

    Returns
    -------
    int
        ZC root for channel ``channel_index``, guaranteed in ``[1, num_symbols-1]``.

    Examples
    --------
    >>> [zc_mimo_root(k, 1, 13) for k in range(4)]
    [1, 2, 3, 4]
    >>> [zc_mimo_root(k, 10, 13) for k in range(4)]
    [10, 11, 12, 1]
    >>> [zc_mimo_root(k, 1, 64) for k in range(4)]
    [1, 3, 5, 7]
    """
    roots = [r for r in range(1, num_symbols) if math.gcd(r, num_symbols) == 1]
    if base_root not in roots:
        raise ValueError(
            f"zc_mimo_root(): base_root={base_root} must be in "
            f"[1, {num_symbols - 1}] and coprime to num_symbols={num_symbols}."
        )
    return roots[(roots.index(base_root) + channel_index) % len(roots)]
