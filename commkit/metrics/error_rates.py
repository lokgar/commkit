"""Error rates of decisions: :func:`ber`, :func:`fer` and :func:`ser`.

Each returns an :class:`ErrorRate` (a ``float``) or :class:`ErrorRates` (an
``ndarray``) that keeps its counts and displays as a bit error rate tester
does, ``BER 2.4 × 10⁻³ (336 of 140,000 bits)``, whatever the log level.

The received symbols are decided as given, against the constellation's
points.  A :class:`~commkit.coding.DecodeResult` gives the post-FEC rates
against the reference's ``info_bits``, in blocks of the code's ``k`` bits.
"""

import logging
from typing import Any

import numpy as np

from .._array import require_int
from .._error_rate import ErrorRate, ErrorRates, _error_rate_text
from ..backend import ArrayType, dispatch, to_device
from ..core._signal_input import SignalInput
from ..core.signal import Reference, Signal
from ..logger import logger
from ..mapping import Constellation, demap_symbols
from ..mapping._demap import _noise_variance
from ._common import (
    _decoded,
    _paired,
    _reference,
    _require_points,
    _skip,
)

__all__ = ["ErrorRate", "ErrorRates", "ber", "fer", "ser"]


def _rate(
    label: str, errors: np.ndarray, total: int, unit: str
) -> ErrorRate | ErrorRates:
    """The error rate of host ``errors`` (0-d for 1-D input) in ``total``,
    with its counts, logged on one INFO line."""
    if errors.ndim == 0:
        out: ErrorRate | ErrorRates = ErrorRate(int(errors), total, unit, label)
        logger.info("%r", out)
        return out
    out = ErrorRates(errors, total, unit, label)
    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "%s: %s",
            label,
            ", ".join(
                f"ch{ch} {_error_rate_text(int(e), total, unit)}"
                for ch, e in enumerate(errors)
            ),
        )
    return out


def ber(
    bits: ArrayType | Signal | Any,
    reference: ArrayType | Signal | Reference | None = None,
    *,
    constellation: Constellation | None = None,
    num_skip_symbols: int = 0,
    noise_var: float | None = None,
    esn0_db: float | None = None,
) -> ErrorRate | ErrorRates:
    """Bit error rate.

    Parameters
    ----------
    bits : array_like, Signal or DecodeResult
        Received bits (0 and 1), ``(N_bits,)`` or ``(C, N_bits)``.  A Signal holds
        received *symbols* at one sample per symbol: they are hard-decided
        against the constellation, as by
        :func:`~commkit.mapping.demap_symbols`, and compared with
        ``reference.bits``, the bits on the air (the pre-FEC BER of a coded
        payload).  A
        :class:`~commkit.coding.DecodeResult` gives the post-FEC BER: its
        bits against the reference's ``info_bits``.
    reference : array_like, Signal or Reference, optional
        Transmitted bits, same shape as the received bits.  Required for
        arrays.  With a DecodeResult, the transmitted Signal or its
        :class:`~commkit.core.Reference` (or the information bits):
        ``ber(decode(llrs, code=sig.reference.code), sig)``.
    constellation : Constellation, optional
        Decision constellation for a Signal (defaults to the Signal's).  For
        bit arrays, needed only to convert ``num_skip_symbols`` to bits.
    num_skip_symbols : int, default 0
        Leading symbols left out, ``k = constellation.bits_per_symbol`` bits
        each.
    noise_var : float, optional
        For a Signal: the variance of the noise in its symbols on the
        constellation's scale, which makes the decisions MAP under the
        constellation's ``pmf`` (as for
        :func:`~commkit.mapping.demap_symbols`).
    esn0_db : float, optional
        For a Signal: Es/N0 in dB, instead of ``noise_var``.

    Returns
    -------
    ErrorRate or ErrorRates
        BER in ``[0, 1]``: an :class:`ErrorRate` (a ``float``) for 1-D
        input, :class:`ErrorRates` (an ``ndarray (C,)``) for 2-D input.  Both
        keep the bit counts (``errors``, ``total``) and display them,
        ``BER 2.4 × 10⁻³ (336 of 140,000 bits)``: labelled ``pre-FEC BER``
        for a Signal whose reference holds a code, ``post-FEC BER`` for a
        DecodeResult.

    Raises
    ------
    ValueError
        On a missing reference or constellation, a shape mismatch, an empty
        selection, a noise level for bits rather than a Signal, both
        ``noise_var`` and ``esn0_db``, or a frame Signal or one not at one
        sample per symbol.
    """
    name = "ber()"
    post = _decoded(bits, reference, name)
    if post is not None:
        if num_skip_symbols:
            raise ValueError(
                f"{name}: num_skip_symbols does not apply to decoded bits."
            )
        bits, reference, _ = post
    inp = SignalInput(bits, name)
    received = inp.symbols()
    if (noise_var is not None or esn0_db is not None) and inp.signal is None:
        raise ValueError(
            f"{name}: noise_var and esn0_db decide symbols, so they need a Signal."
        )
    if inp.signal is not None or num_skip_symbols:
        c = inp.constellation(constellation, required=True)
        k = c.bits_per_symbol
        if inp.signal is not None:
            received = demap_symbols(
                received, constellation=c, noise_var=noise_var, esn0_db=esn0_db
            )
    rx, xp, _ = dispatch(received)
    rx, tx = _paired(rx, _reference(inp, reference, "bits", name), xp, name)
    if num_skip_symbols:
        rx = _skip(rx, num_skip_symbols * k, name)
        tx = _skip(tx, num_skip_symbols * k, name)
    elif rx.shape[-1] == 0:
        raise ValueError(f"{name}: nothing to measure (no bits).")

    errors = to_device(xp.sum(rx != tx, axis=-1), "cpu")  # one transfer, logged too
    total = rx.shape[-1]
    ref = inp.reference()
    if post is not None:
        label = "post-FEC BER"
    elif ref is not None and ref.code is not None:
        label = "pre-FEC BER"  # the bits on the air of a coded payload
    else:
        label = "BER"
    return _rate(label, errors, total, "bits")


def fer(
    bits: ArrayType | Any,
    reference: ArrayType | Signal | Reference,
    *,
    info_bits: int | None = None,
) -> ErrorRate | ErrorRates:
    """Block (frame) error rate: the fraction of blocks with any bit in error.

    The post-FEC companion of :func:`ber`: compare the decoded information
    bits of :func:`commkit.coding.decode` with the reference's
    ``info_bits``, in blocks of the code's ``k`` bits:
    ``fer(decode(llrs, code=sig.reference.code), sig)``.

    Parameters
    ----------
    bits : array_like or DecodeResult
        Received bits (0 and 1), ``(N,)`` or ``(C, N)``, with ``N`` a multiple
        of ``info_bits``, or a :class:`~commkit.coding.DecodeResult`.  Not a
        Signal, unlike :func:`ber`'s: blocks are decoder output, never
        samples.
    reference : array_like, Signal or Reference
        Transmitted bits, same shape.  With a DecodeResult, the transmitted
        Signal or its :class:`~commkit.core.Reference`, whose ``info_bits``
        and code (``k`` bits per block) are used.
    info_bits : int, optional
        Information bits per block, the code's ``k``.  Required for arrays;
        with a Signal or Reference it defaults to the code's ``k`` and must
        agree with it.

    Returns
    -------
    ErrorRate or ErrorRates
        FER in ``[0, 1]``: an :class:`ErrorRate` (a ``float``) for 1-D
        input, :class:`ErrorRates` (an ``ndarray (C,)``) for 2-D input, with
        the block counts.

    Raises
    ------
    ValueError
        On a shape mismatch, a length that is not a multiple of
        ``info_bits``, or no bits.
    """
    name = "fer()"
    post = _decoded(bits, reference, name)
    if post is not None:
        bits, reference, code = post
        k = None if code is None else int(code.k)
        if info_bits is None:
            info_bits = k
        elif k is not None and info_bits != k:
            raise ValueError(
                f"{name}: info_bits={info_bits} disagrees with the "
                f"reference's code (k = {k})."
            )
    if info_bits is None:
        raise ValueError(
            f"{name}: give info_bits, or a DecodeResult and the Signal or "
            "Reference that holds the code."
        )
    require_int(info_bits, f"{name}: info_bits", low=1)
    rx, xp, _ = dispatch(bits)
    rx, tx = _paired(rx, reference, xp, name)
    total = rx.shape[-1]
    if total == 0:
        raise ValueError(f"{name}: nothing to measure (no bits).")
    if total % info_bits:
        raise ValueError(
            f"{name}: the last axis ({total}) is not a multiple of info_bits "
            f"({info_bits})."
        )
    wrong = (rx != tx).reshape(*rx.shape[:-1], -1, info_bits).any(axis=-1)
    errors = to_device(xp.sum(wrong, axis=-1), "cpu")  # one transfer, logged too
    blocks = total // info_bits
    return _rate("FER", errors, blocks, "blocks")


def ser(
    symbols: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    constellation: Constellation | None = None,
    num_skip_symbols: int = 0,
    noise_var: float | None = None,
    esn0_db: float | None = None,
) -> ErrorRate | ErrorRates:
    """Symbol error rate of hard decisions, nearest-point or MAP.

    The received symbols are decided as by
    :func:`~commkit.mapping.demap_symbols`: by the nearest point, or with
    ``noise_var`` or ``esn0_db`` by the maximum a posteriori point under the
    constellation's ``pmf``, which gives a shaped constellation its lowest
    SER.  The reference symbols are decided by the nearest point, so
    rounding in the reference does not count, but a reference that is not
    on the constellation raises.  SER does not depend on the bit labeling.

    Parameters
    ----------
    symbols : array_like or Signal
        Received symbols at one sample per symbol, ``(N,)`` or ``(C, N)``, on
        the constellation's scale.  A Signal must be at one sample per
        symbol; its ``reference.symbols`` is the default reference.
    reference : array_like, optional
        Transmitted symbols, same shape as ``symbols``.  Required for arrays.
    constellation : Constellation, optional
        Decision constellation.  Defaults to the Signal's; required for
        arrays.
    num_skip_symbols : int, default 0
        Leading symbols left out (for example equalizer training).
    noise_var : float, optional
        Variance of the noise in ``symbols`` on the constellation's scale,
        as for :func:`~commkit.mapping.demap_symbols`: MAP decisions.
    esn0_db : float, optional
        Es/N0 in dB, instead of ``noise_var``: MAP decisions.

    Returns
    -------
    ErrorRate or ErrorRates
        SER in ``[0, 1]``: an :class:`ErrorRate` (a ``float``) for ``(N,)``
        input, :class:`ErrorRates` (an ``ndarray (C,)``) for ``(C, N)``, with
        the symbol counts.

    Raises
    ------
    ValueError
        On a missing reference or constellation, reference symbols that are
        not points of the constellation, a shape mismatch, an empty
        selection, both ``noise_var`` and ``esn0_db``, or a frame Signal or
        one not at one sample per symbol.
    """
    name = "ser()"
    inp = SignalInput(symbols, name)
    rx, xp, _ = dispatch(inp.symbols())
    c = inp.constellation(constellation, required=True)
    rx, tx = _paired(rx, _reference(inp, reference, "symbols", name), xp, name)
    rx = _skip(rx, num_skip_symbols, name)
    tx = _skip(tx, num_skip_symbols, name)

    nv = None
    if noise_var is not None or esn0_db is not None:
        nv = _noise_variance(noise_var, esn0_db, c, not xp.iscomplexobj(rx), name)
    dec_rx = c._decide(rx.reshape(-1), nv).reshape(rx.shape)
    dec_tx = c._nearest(tx.reshape(-1)).reshape(tx.shape)
    _require_points(tx, c, xp, name, dec_tx)
    errors = to_device(xp.sum(dec_rx != dec_tx, axis=-1), "cpu")  # logged too
    total = rx.shape[-1]
    return _rate("SER", errors, total, "symbols")
