"""Intensity-modulation metrics: extinction ratio, Q factor and eye opening.

:func:`extinction_ratio`, :func:`q_factor` and :func:`eye_opening` measure
the levels of an intensity-modulated signal (on-off keying, PAM) at the
decision instants: real samples at one sample per symbol, the optical power
or the detected photocurrent, grouped by the transmitted level of their
reference symbol.  Levels are ordered by the reference, never by the
measurement, so a transfer that inverts them reads negative rather than
being reordered silently.
"""

from typing import Any

import numpy as np

from .._array import as_2d, to_report_scalar
from ..backend import ArrayType, dispatch, to_device
from ..core._signal_input import SignalInput
from ..core.signal import Signal
from ..logger import logger
from ..math import linear_to_db
from ._common import _log_per_channel, _paired, _reference, _skip

__all__ = ["extinction_ratio", "eye_opening", "q_factor"]

_MAX_LEVELS = 64


def _level_statistics(
    samples: ArrayType | Signal,
    reference: Any,
    num_skip_symbols: int,
    name: str,
    *,
    extremes: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, bool]:
    """Per channel and level, ordered by the reference: mean, standard
    deviation and (``extremes``) minimum and maximum, as host ``(C, M)``
    arrays, and whether the input was 1-D."""
    inp = SignalInput(samples, name)
    x, xp, _ = dispatch(inp.symbols())
    if x.dtype.kind == "c":
        raise TypeError(f"{name}: needs real intensity samples, got complex.")
    if x.dtype.kind != "f":
        x = x.astype(xp.float64)
    ref = _reference(inp, reference, "symbols", name)
    x, ref = _paired(x, ref, xp, name)
    if ref.dtype.kind == "c":
        if bool(xp.any(ref.imag != 0)):
            raise ValueError(f"{name}: the reference levels must be real.")
        ref = ref.real
    x, was_1d = as_2d(_skip(x, num_skip_symbols, name), name="samples")
    ref, _ = as_2d(_skip(ref, num_skip_symbols, name), name="reference")
    levels = to_device(xp.unique(ref), "cpu")
    if not 2 <= levels.size <= _MAX_LEVELS:
        raise ValueError(
            f"{name}: the reference must hold 2 to {_MAX_LEVELS} distinct levels, "
            f"got {levels.size}."
        )
    stats: dict[str, list[Any]] = {
        "count": [], "mean": [], "std": [], "min": [], "max": []
    }  # fmt: skip
    for level in levels:
        mask = ref == level
        count = xp.sum(mask, axis=-1)
        # Sums accumulate in float64 (metric reductions); a missing level
        # raises below, after one transfer.
        total = xp.sum(xp.where(mask, x, 0), axis=-1, dtype=xp.float64)
        mean = total / xp.maximum(count, 1)
        dev = xp.where(mask, x - mean[:, None].astype(x.dtype), 0)
        power = xp.sum(dev * dev, axis=-1, dtype=xp.float64)
        stats["count"].append(count)
        stats["mean"].append(mean)
        stats["std"].append(xp.sqrt(power / xp.maximum(count, 1)))
        if extremes:
            stats["min"].append(xp.min(xp.where(mask, x, xp.inf), axis=-1))
            stats["max"].append(xp.max(xp.where(mask, x, -xp.inf), axis=-1))
    host = {
        k: np.asarray(to_device(xp.stack(v, axis=-1), "cpu"), dtype=np.float64)
        for k, v in stats.items()
        if v
    }
    missing = np.flatnonzero(np.any(host["count"] == 0, axis=0))
    if missing.size:
        raise ValueError(
            f"{name}: level {levels[missing[0]]:g} is missing from a channel."
        )
    return host["mean"], host["std"], host.get("min"), host.get("max"), was_1d


def _report(
    value: np.ndarray, was_1d: bool, label: str, fmt: str
) -> float | np.ndarray:
    """A float for 1-D input, else the ``(C,)`` array, logged at INFO."""
    out = to_report_scalar(value, was_1d=was_1d)
    if isinstance(out, float):
        logger.info("%s: %s", label, fmt % out)
    else:
        _log_per_channel(label, fmt, out)
    return out


def extinction_ratio(
    samples: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    """Extinction ratio in dB: the mean power of the highest level over the lowest.

    ``ER = 10 log10(mean(x | s = s_max) / mean(x | s = s_min))`` per channel,
    ``x`` the intensity at the decision instants and ``s`` the reference
    level.  On the optical power it is the transmitter's extinction ratio;
    on a detected photocurrent it includes the receiver's offsets (dark
    current, ASE), so a DC-coupled detector reads it lower.  Zero-mean noise
    does not change it.

    Parameters
    ----------
    samples : array_like or Signal
        Real intensity samples at one sample per symbol, ``(N,)`` or
        ``(C, N)``.  A Signal must be at one sample per symbol; its
        ``reference.symbols`` is the default reference.
    reference : array_like, optional
        Transmitted levels (real, or complex with zero imaginary part), the
        shape of ``samples``, with 2 to 64 distinct values.  Required for
        arrays.
    num_skip_symbols : int, default 0
        Leading symbols left out.

    Returns
    -------
    float or ndarray
        The extinction ratio in dB: a float for ``(N,)`` input, ``(C,)``
        for ``(C, N)``.  ``inf`` where the lowest level's mean power is not
        positive (an AC-coupled record has none).

    Raises
    ------
    TypeError
        If ``samples`` are complex.
    ValueError
        On a missing reference, a shape mismatch, a reference with
        a nonzero imaginary part, fewer than 2 or more than 64 levels, a
        level missing from a channel, an empty selection, or a frame Signal
        or one not at one sample per symbol.

    See Also
    --------
    q_factor, eye_opening
    """
    name = "extinction_ratio()"
    mean, _, _, _, was_1d = _level_statistics(
        samples, reference, num_skip_symbols, name
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(mean[:, 0] > 0, linear_to_db(mean[:, -1] / mean[:, 0]), np.inf)
    return _report(ratio, was_1d, "Extinction ratio", "%.2f dB")


def q_factor(
    samples: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    r"""Q factor in dB of the worst eye between adjacent levels.

    For the eye between levels ``i`` and ``i + 1`` (ordered by the
    reference),

    .. math::

        Q_i = \frac{\mu_{i+1} - \mu_i}{\sigma_{i+1} + \sigma_i},

    with ``μ`` and ``σ`` the mean and standard deviation of the samples at
    each level, and the result is ``20 log10(min_i Q_i)``.  For Gaussian
    noise a decision threshold where the two tails meet errs on ``Q(Q_i)``
    of the symbols on either side (``Q`` the Gaussian tail), so on-off keying
    has ``BER = Q(Q)`` with level-dependent noise (shot noise, signal-ASE
    beat) included.  Residual ISI counts as noise.

    Parameters
    ----------
    samples : array_like or Signal
        Real intensity samples at one sample per symbol, ``(N,)`` or
        ``(C, N)``.  A Signal must be at one sample per symbol; its
        ``reference.symbols`` is the default reference.
    reference : array_like, optional
        Transmitted levels, as in :func:`extinction_ratio`.  Required for
        arrays.
    num_skip_symbols : int, default 0
        Leading symbols left out.

    Returns
    -------
    float or ndarray
        ``20 log10 Q`` in dB: a float for ``(N,)`` input, ``(C,)`` for
        ``(C, N)``.  ``inf`` for a noiseless eye; ``nan`` where an eye is
        inverted (its upper level's mean below the lower one's).

    Raises
    ------
    TypeError
        If ``samples`` are complex.
    ValueError
        As :func:`extinction_ratio`.

    See Also
    --------
    extinction_ratio, eye_opening

    Notes
    -----
    The estimate's relative spread is about ``sqrt(1 / (2 n))`` for ``n``
    samples per level (from the standard deviations), 0.04 dB for 10^4.
    Non-Gaussian noise (ASE-ASE beat on the zeros, a chi-square) makes
    ``Q(Q)`` an approximation of the error rate.
    """
    name = "q_factor()"
    mean, std, _, _, was_1d = _level_statistics(
        samples, reference, num_skip_symbols, name
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.diff(mean, axis=-1) / (std[:, 1:] + std[:, :-1])
        q = np.where(np.diff(mean, axis=-1) > 0, q, np.nan)
        q_db = linear_to_db(np.min(q, axis=-1), power=False)
    return _report(q_db, was_1d, "Q factor", "%.2f dB")


def eye_opening(
    samples: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    r"""Vertical opening of the worst eye, relative to the mean level spacing.

    For the eye between levels ``i`` and ``i + 1`` (ordered by the
    reference) the opening is the gap between the lowest sample of the upper
    level and the highest of the lower one, and the result is

    .. math::

        \min_i \frac{\min(x \mid s_{i+1}) - \max(x \mid s_i)}
        {(\mu_{M-1} - \mu_0) / (M - 1)},

    1 for an ideal eye of equally spaced levels, 0 where an eye closes and
    negative beyond.  It is the peak-distortion measure: for a noiseless
    channel ``h`` and ``M`` equally spaced levels of zero mean it reaches
    ``1 - (M - 1) Σ_{k≠0} |h_k| / h_0`` once the record holds the worst
    patterns.  With noise it depends on the record's length (its extreme
    samples); :func:`q_factor` does not.

    Parameters
    ----------
    samples : array_like or Signal
        Real intensity samples at one sample per symbol, ``(N,)`` or
        ``(C, N)``.  A Signal must be at one sample per symbol; its
        ``reference.symbols`` is the default reference.
    reference : array_like, optional
        Transmitted levels, as in :func:`extinction_ratio`.  Required for
        arrays.
    num_skip_symbols : int, default 0
        Leading symbols left out.

    Returns
    -------
    float or ndarray
        The relative opening: a float for ``(N,)`` input, ``(C,)`` for
        ``(C, N)``.

    Raises
    ------
    TypeError
        If ``samples`` are complex.
    ValueError
        As :func:`extinction_ratio`.

    See Also
    --------
    extinction_ratio, q_factor
    """
    name = "eye_opening()"
    mean, _, low, high, was_1d = _level_statistics(
        samples, reference, num_skip_symbols, name, extremes=True
    )
    assert low is not None and high is not None
    spacing = (mean[:, -1] - mean[:, 0]) / (mean.shape[-1] - 1)
    gap = np.min(low[:, 1:] - high[:, :-1], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        opening = gap / spacing
    return _report(opening, was_1d, "Eye opening", "%.3f")
