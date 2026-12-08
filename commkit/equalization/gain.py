"""Gain estimation and correction on a reference's or constellation's scale.

:func:`estimate_gain` measures the amplitude gain of symbols against a known
reference or, blindly, from the second and fourth moments of a constellation
(a :class:`GainEstimate`, the gain the metrics divide by).  :func:`correct_gain`
divides samples by it, putting them on the reference's or constellation's scale
before LLRs or soft metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .._array import as_2d, broadcast_channels, require_int, restore_1d
from .._value import _Record
from ..backend import ArrayType, dispatch, to_device
from ..core._signal_input import S, SignalInput
from ..core.signal import Signal
from ..logger import logger
from ..mapping import Constellation
from ..math import _blind_gain, _data_aided_gain

__all__ = [
    "GainEstimate",
    "correct_gain",
    "estimate_gain",
]


@dataclass(frozen=True, eq=False)
class GainEstimate(_Record):
    """The amplitude gain of symbols on a reference's or constellation's
    scale, from :func:`estimate_gain`, removed by :func:`correct_gain`.

    The constructor takes the same fields.

    Attributes
    ----------
    value : ndarray
        Gain ``g`` per channel, float64: 0-d for ``(N,)`` input, ``(C,)``
        for ``(C, N)``, on the input's device.
    """

    value: ArrayType


def estimate_gain(
    symbols: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    blind: bool = False,
    constellation: Constellation | None = None,
    num_skip_symbols: int = 0,
) -> GainEstimate:
    """Measure the amplitude gain of symbols against a reference or, blindly,
    a constellation.

    The gain ``g`` per channel is the amplitude at which the transmitted
    symbols appear in the received ones ``r``, so ``r / g`` is on the scale
    of the reference (or the constellation).  Both estimates are unbiased at
    any SNR, unlike the gain of a power normalization, which counts the
    noise as signal and shrinks the symbols by ``1/sqrt(1 + 1/SNR)``, and
    both measure only the magnitude: a rotation is left to carrier recovery.

    * Data-aided (default): ``g = |<r s*>| / <|s|^2>`` against the reference
      ``s``; AWGN is uncorrelated with ``s``.  It is the gain
      :func:`~commkit.metrics.evm`, :func:`~commkit.metrics.snr`,
      :func:`~commkit.metrics.noise_variance` and the information rates of a
      Signal divide by.
    * ``blind=True``: from the second and fourth moments of ``r`` (M2M4).
      With Gaussian noise of kurtosis ``k_n`` (2 for complex symbols, 3 for
      real ones) and the constellation's ``k = E|s|^4 / E^2|s|^2``, the
      signal power is ``S = sqrt((k_n <|r|^2>^2 - <|r|^4>) / (k_n - k))``
      and ``g = sqrt(S / E|s|^2)``.  It needs no decision and no phase, so
      it holds before carrier recovery and under a frequency offset; it is
      the gain BPS and the PLL put the symbols on the constellation with.
      Its spread is about 0.06 dB at 0 dB SNR for 2^14 symbols of QAM, and
      it assumes Gaussian noise.  A near-Gaussian constellation (shaped QAM
      at middle entropies, ``k`` within 0.1 of ``k_n``) carries no moment
      contrast and gets the power normalization's gain instead.

    Parameters
    ----------
    symbols : array_like or Signal
        Received symbols at one sample per symbol, ``(N,)`` or ``(C, N)``.  A
        Signal must be at one sample per symbol; its ``reference.symbols`` is
        the default reference and its ``constellation`` the default
        constellation.
    reference : array_like, optional
        Transmitted symbols, ``(N,)`` (shared by every channel) or the shape
        of ``symbols``.  Required for arrays unless ``blind=True``.
    blind : bool, default False
        Estimate from the moments of the symbols and the constellation
        instead of the reference.
    constellation : Constellation, optional
        Constellation for ``blind=True``.  Defaults to the Signal's.
    num_skip_symbols : int, default 0
        Leading symbols left out of the estimate (for example equalizer
        training or convergence).

    Returns
    -------
    GainEstimate
        The gain per channel, on the input's device.

    Raises
    ------
    ValueError
        Without a reference (unless ``blind=True``) or with one and
        ``blind=True``, without a constellation for ``blind=True``, on a
        shape mismatch, if ``num_skip_symbols`` is negative or leaves no
        symbol, or for a frame Signal or one not at one sample per symbol.
    TypeError
        If ``num_skip_symbols`` is not an integer or ``blind`` not a bool.

    See Also
    --------
    correct_gain : Divide the symbols by the gain.

    Examples
    --------
    >>> y = correct_gain(y, estimate_gain(y, tx))
    >>> llrs = compute_llr(y, constellation=c, noise_var=noise_variance(y, tx))
    >>> y = correct_gain(y, estimate_gain(y, blind=True, constellation=c))
    """
    name = "estimate_gain()"
    skip = require_int(num_skip_symbols, f"{name}: num_skip_symbols", low=0)
    if not isinstance(blind, bool):
        raise TypeError(f"{name}: blind must be a bool, got {type(blind).__name__}.")
    inp = SignalInput(symbols, name)
    y, xp, _ = dispatch(inp.symbols())
    y2, was_1d = as_2d(y, name="symbols")
    if skip >= y2.shape[-1]:
        raise ValueError(
            f"{name}: num_skip_symbols={skip} leaves no symbol of {y2.shape[-1]}."
        )
    if blind:
        if reference is not None:
            raise ValueError(
                f"{name}: blind=True estimates from the constellation; drop reference=."
            )
        c = inp.constellation(constellation, required=True, purpose=" for blind=True")
        g = _blind_gain(y2[:, skip:], xp, c._kurtosis, c.power(), dtype=xp.float64)
        g = g[:, 0]
    else:
        ref = inp.reference_symbols(reference)
        if ref is None:
            raise ValueError(
                f"{name}: no reference symbols: pass reference=, use a Signal "
                "with a reference, or blind=True."
            )
        d2 = broadcast_channels(
            to_device(ref, "cpu" if xp is np else "gpu"),
            y2.shape[0],
            xp,
            name="reference",
        )
        if d2.shape[-1] != y2.shape[-1]:
            raise ValueError(
                f"{name}: shape mismatch: symbols have {y2.shape[-1]} symbols, "
                f"the reference {d2.shape[-1]}."
            )
        g = _data_aided_gain(y2[:, skip:], d2[:, skip:], xp, dtype=xp.float64)
        g = g[:, 0]
    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "estimate_gain%s: g = %s",
            " (blind)" if blind else "",
            np.round(to_device(g, "cpu"), 4).tolist(),
        )
    return GainEstimate(value=restore_1d(was_1d, g))


def correct_gain(samples: S, how: GainEstimate) -> S:
    """Divide samples by a gain, onto the reference's or constellation's scale.

    Parameters
    ----------
    samples : array_like or Signal
        Samples, ``(N,)`` or ``(C, N)``, at any rate: the gain of the
        symbols applies to the waveform they came from too.
    how : GainEstimate
        From :func:`estimate_gain`; its value is 0-d (one gain for every
        channel) or ``(C,)`` for ``C`` channels of ``samples``.

    Returns
    -------
    ndarray or Signal
        ``samples / g``, in the precision of ``samples``, on their device.

    Raises
    ------
    TypeError
        If ``how`` is not a :class:`GainEstimate`.
    ValueError
        If the gain has another number of channels than ``samples``, or a
        value that is not finite and ``> 0``.
    """
    name = "correct_gain()"
    if not isinstance(how, GainEstimate):
        raise TypeError(
            f"{name}: how must be a GainEstimate, got {type(how).__name__}."
        )
    inp = SignalInput(samples, name)
    x, xp, _ = dispatch(inp.samples)
    x2, was_1d = as_2d(x, name="samples")
    g = xp.asarray(to_device(how.value, "cpu" if xp is np else "gpu"), dtype=xp.float64)
    if g.ndim > 1 or (g.ndim == 1 and g.shape[0] != x2.shape[0]):
        raise ValueError(
            f"{name}: the gain has shape {g.shape}; samples have {x2.shape[0]} "
            "channel(s)."
        )
    if not bool(xp.all(xp.isfinite(g) & (g > 0))):
        raise ValueError(f"{name}: the gain must be finite and > 0.")
    real = x2.real.dtype if x2.dtype.kind in "fc" else xp.dtype(xp.float32)
    inverse = (1.0 / xp.reshape(g, (-1, 1))).astype(real)
    logger.debug("correct_gain: %d channel(s)", x2.shape[0])
    return inp.wrap(restore_1d(was_1d, x2 * inverse))
