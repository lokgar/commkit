"""Achievable information rates: :func:`mi`, :func:`gmi` and :func:`ngmi`.

Symbols with a reference are put on the constellation's scale by the
data-aided gain; ``noise_var`` is on that scale.  The rates are at most the
constellation's entropy ``H(X)``.
"""

import math

import numpy as np

from .._array import to_report_scalar
from ..backend import ArrayType, dispatch, to_device
from ..core._signal_input import SignalInput
from ..core.signal import Signal
from ..logger import logger
from ..mapping import Constellation
from ..mapping._demap import _noise_variance
from ..math import _data_aided_gain
from ._common import (
    _log_per_channel,
    _paired,
    _reference,
    _reference_moments,
    _require_points,
    _skip,
)

__all__ = ["gmi", "mi", "ngmi"]


# Elements of each (C, chunk, M) intermediate of mi().
_MI_ELEMENTS = 1 << 24


def _gmi_loss(
    llrs: ArrayType | Signal,
    reference: ArrayType | None,
    constellation: Constellation | None,
    noise_var: float | None,
    esn0_db: float | None,
    method: str,
    num_skip_symbols: int,
    name: str,
) -> tuple[ArrayType, Constellation]:
    """``E[log2(1 + e^{-(1 - 2c) L})]`` per channel, averaged over the bits.

    Behind :func:`gmi` (``GMI = H(X) - k * loss``) and :func:`ngmi`
    (``NGMI = 1 - loss``); returns the loss on the device, ``(...)``, and
    the constellation.
    """
    inp = SignalInput(llrs, name)
    received = inp.symbols()
    c = inp.constellation(constellation, required=True)
    k = c.bits_per_symbol
    if inp.signal is not None:
        if noise_var is None and esn0_db is None:
            raise ValueError(
                f"{name} needs noise_var or esn0_db to compute LLRs of a Signal."
            )
        # Divide by the data-aided gain against the reference symbols after
        # the first num_skip_symbols (none without a reference).
        reference_symbols = inp.reference_symbols()
        if reference_symbols is not None:
            xp = dispatch(received)[1]
            _, ref = _paired(received, reference_symbols, xp, name)
            measured = _skip(received, num_skip_symbols, name)
            ref = _skip(ref, num_skip_symbols, name)
            corr, ref_pwr = _reference_moments(measured, ref, xp, name)
            gain = _data_aided_gain(measured, ref, xp, ref_pwr, correlation=corr)
            received = received / gain
        nv = _noise_variance(noise_var, esn0_db, c, received.dtype.kind != "c", name)
        received = c.llr(received, noise_var=nv, method=method)
    elif noise_var is not None or esn0_db is not None:
        raise ValueError(
            f"{name}: noise_var and esn0_db are for Signal input; LLR arrays "
            "already contain the noise."
        )
    llr_arr, xp, _ = dispatch(received)
    llr_arr, ref = _paired(llr_arr, _reference(inp, reference, "bits", name), xp, name)
    if llr_arr.shape[-1] % k:
        raise ValueError(
            f"{name}: the last axis ({llr_arr.shape[-1]}) is not a multiple of "
            f"bits_per_symbol ({k})."
        )
    # Per element in the LLRs' precision (float32 from compute_llr), summed in
    # float64: single precision changed no GMI by more than 2e-8 bit (QAM 16
    # to 256), far below the Monte Carlo error.
    llr_arr = _skip(llr_arr, num_skip_symbols * k, name)
    real = llr_arr.dtype if llr_arr.dtype.kind == "f" else xp.dtype(xp.float32)
    llr_arr = llr_arr.astype(real, copy=False)
    bits_arr = _skip(ref, num_skip_symbols * k, name).astype(real)

    # -(1 - 2c) L: negative (small loss) when the LLR favors the sent bit.
    x = -llr_arr * (1.0 - 2.0 * bits_arr)
    # log2(1 + e^x) = (log1p(e^-|x|) + max(0, x)) / ln 2
    # math.log, not np.log: a NumPy float64 scalar would promote (NEP 50).
    softplus = (xp.log1p(xp.exp(-xp.abs(x))) + xp.maximum(0.0, x)) / math.log(2.0)
    return xp.mean(softplus, axis=-1, dtype=xp.float64), c


def gmi(
    llrs: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    constellation: Constellation | None = None,
    noise_var: float | None = None,
    esn0_db: float | None = None,
    method: str = "maxlog",
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    r"""Generalized mutual information (bit-metric decoding rate), bits/symbol.

    .. math::

        \mathrm{GMI} = H(X) - \sum_{b=0}^{k-1}
            \mathbb{E}\big[\log_2(1 + e^{-(1 - 2 c_b) L_b})\big]

    with the entropy ``H(X)`` of the constellation's prior (``k`` bits when
    uniform), the LLR ``L_b`` of bit ``b`` (positive favors 0) and the
    transmitted bit ``c_b``.  Each expectation estimates ``H(B_b | Y)``; with
    a shaped constellation the bits are not uniform, so the rate is not
    ``k - ...``.  The LLRs must include the prior, as those of
    :func:`~commkit.mapping.compute_llr` do.  The softplus is evaluated in a
    numerically stable form.

    Parameters
    ----------
    llrs : array_like or Signal
        Bit LLRs in the layout of :func:`~commkit.mapping.compute_llr`,
        ``(N * k,)`` or ``(C, N * k)`` (the ``k`` bits of a symbol adjacent).
        A Signal holds received *symbols* at one sample per symbol: they are
        divided by the data-aided gain against ``reference.symbols`` (if
        present), and their LLRs are computed with ``noise_var`` (or
        ``esn0_db``) and ``method`` and compared with ``reference.bits``.
    reference : array_like, optional
        Transmitted bits, same shape as the LLRs.  Required for arrays.
    constellation : Constellation, optional
        Gives ``k``, and for a Signal the points, labels and prior of the
        LLRs.  Defaults to the Signal's; required for arrays.
    noise_var : float, optional
        Variance of the noise in the Signal's symbols on the constellation's
        scale, as for :func:`~commkit.mapping.compute_llr` (complex or real
        noise, after the symbols' dtype); for a Signal only (an LLR array
        already contains it).
    esn0_db : float, optional
        Es/N0 of the channel in dB, instead of ``noise_var``, as for
        :func:`~commkit.mapping.compute_llr`.
    method : {"maxlog", "exact"}, default "maxlog"
        LLR computation for a Signal.
    num_skip_symbols : int, default 0
        Leading symbols left out (``k`` LLRs each).

    Returns
    -------
    float or ndarray
        GMI in bits per symbol: a float for 1-D input, ``(C,)`` for 2-D
        input.

    Raises
    ------
    ValueError
        On a missing reference, constellation or noise (``noise_var`` or
        ``esn0_db``), a shape
        mismatch, an empty selection, or a frame Signal or one not at one
        sample per symbol.
    """
    loss, c = _gmi_loss(
        llrs,
        reference,
        constellation,
        noise_var,
        esn0_db,
        method,
        num_skip_symbols,
        "gmi()",
    )
    # H(X) - sum_b E[...], written so that H(X)/k is exactly 1.0 when uniform.
    k = c.bits_per_symbol
    out = to_report_scalar(k * (c.entropy / k - loss))
    if isinstance(out, float):
        logger.info("GMI: %.4f b/symbol", out)
    else:
        _log_per_channel("GMI", "%.4f b/symbol", out)
    return out


def ngmi(
    llrs: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    constellation: Constellation | None = None,
    noise_var: float | None = None,
    esn0_db: float | None = None,
    method: str = "maxlog",
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    r"""Normalized generalized mutual information, the soft-FEC threshold metric.

    .. math::

        \mathrm{NGMI} = 1 - \frac{H(X) - \mathrm{GMI}}{m}
            = 1 - \frac{1}{m} \sum_{b=0}^{m-1}
            \mathbb{E}\big[\log_2(1 + e^{-(1 - 2 c_b) L_b})\big]

    for ``m`` bits per symbol: 1 for error-free LLRs, and the same for
    uniform and shaped constellations at equal LLR quality.  A soft-decision
    FEC of rate ``R_c`` decodes error-free above an NGMI threshold close to
    ``R_c`` (the threshold of a given code is published with it).

    Parameters
    ----------
    llrs : array_like or Signal
        As for :func:`gmi`.
    reference : array_like, optional
        Transmitted bits, same shape as the LLRs.  Required for arrays.
    constellation : Constellation, optional
        As for :func:`gmi`.
    noise_var, esn0_db : float, optional
        As for :func:`gmi`: for a Signal only, one of them.
    method : {"maxlog", "exact"}, default "maxlog"
        LLR computation for a Signal.
    num_skip_symbols : int, default 0
        Leading symbols left out (``m`` LLRs each).

    Returns
    -------
    float or ndarray
        NGMI, at most 1: a float for 1-D input, ``(C,)`` for 2-D input.

    Raises
    ------
    ValueError
        As :func:`gmi`.

    See Also
    --------
    gmi : The unnormalized rate in bits per symbol.
    """
    loss, _ = _gmi_loss(
        llrs,
        reference,
        constellation,
        noise_var,
        esn0_db,
        method,
        num_skip_symbols,
        "ngmi()",
    )
    out = to_report_scalar(1.0 - loss)
    if isinstance(out, float):
        logger.info("NGMI: %.4f", out)
    else:
        _log_per_channel("NGMI", "%.4f", out)
    return out


def mi(
    symbols: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    noise_var: float | None = None,
    esn0_db: float | None = None,
    constellation: Constellation | None = None,
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    r"""Mismatched achievable information rate (MI) under an AWGN channel model.

    Monte-Carlo estimate of the mutual information achievable with symbol-wise
    decoding under Gaussian auxiliary channel likelihoods ``q(r | s)`` and
    constellation prior ``P(s_m)``:

    .. math::

        \mathrm{MI} = H(X) + \frac{1}{N} \sum_n
            \log_2 q(x_n \mid r_n), \qquad
        q(x \mid r) = \frac{P(x) q(r \mid x)}{\sum_m P(s_m) q(r \mid s_m)}.

    Requires the transmitted reference symbols ``x_n`` (matching every other
    data-aided metric); it upper-bounds :func:`gmi` on matched channels and
    degrades cleanly under phase errors, mismatch or noise.

    Parameters
    ----------
    symbols : array_like or Signal
        Received symbols at one sample per symbol, ``(N,)`` or ``(C, N)``, on
        the constellation's scale.  A Signal is first divided by its
        data-aided gain ``|<r s*>| / <|s|^2>`` against ``reference.symbols``.
    reference : array_like, optional
        Transmitted reference symbols, same shape as ``symbols``.  Defaults to
        the Signal's ``reference.symbols``; required for array input.
    noise_var : float, optional
        Variance ``sigma^2 = E[|n|^2]`` of the noise in the symbols on the
        constellation's scale: circular complex noise for complex symbols
        (``q(r | s) ∝ exp(-|r - s|^2 / sigma^2)``), real noise for real ones
        (``exp(-(r - s)^2 / (2 sigma^2))``).  Give this or ``esn0_db``.
    esn0_db : float, optional
        Es/N0 of the channel in dB, instead of ``noise_var``, as for
        :func:`~commkit.mapping.compute_llr`.
    constellation : Constellation, optional
        Points and prior.  Defaults to the Signal's; required for arrays.
    num_skip_symbols : int, default 0
        Leading symbols left out (for example equalizer training).

    Returns
    -------
    float or ndarray
        Mismatched MI in bits per symbol: a float for ``(N,)`` input,
        ``(C,)`` for ``(C, N)``.

    Raises
    ------
    ValueError
        On a missing reference or constellation, neither or both of
        ``noise_var`` and ``esn0_db``, a shape mismatch, a zero-probability
        reference symbol, an empty selection, or a frame Signal or one not at
        one sample per symbol.
    """
    name = "mi()"
    inp = SignalInput(symbols, name)
    rx, xp, _ = dispatch(inp.symbols())
    c = inp.constellation(constellation, required=True)
    ref_raw = _reference(inp, reference, "symbols", name)
    rx, ref = _paired(rx, ref_raw, xp, name)
    measured, ref = (
        _skip(rx, num_skip_symbols, name),
        _skip(ref, num_skip_symbols, name),
    )
    corr, ref_pwr = _reference_moments(measured, ref, xp, name)
    if inp.signal is not None:
        rx = measured / _data_aided_gain(measured, ref, xp, ref_pwr, correlation=corr)
    else:
        rx = measured
    decisions = c._nearest(ref.reshape(-1)).reshape(ref.shape)
    _require_points(ref, c, xp, name, decisions=decisions)
    noise_var = _noise_variance(noise_var, esn0_db, c, rx.dtype.kind != "c", name)
    if rx.dtype.kind != "c":
        noise_var = 2.0 * noise_var  # real noise: the in-phase half of 2 s2
    cdtype = np.result_type(rx.dtype, np.complex64)
    rx = rx.astype(cdtype, copy=False)
    real = np.empty(0, cdtype).real.dtype
    points = xp.asarray(c.points.astype(cdtype))
    if c.pmf is not None:
        pmf = np.asarray(c.pmf, dtype=np.float64)
        log_prior_np = np.full(points.size, -np.inf, dtype=real)
        nz = pmf > 0
        log_prior_np[nz] = np.log(pmf[nz]).astype(real)
        log_prior = xp.asarray(log_prior_np)
        if not bool(np.all(nz)) and bool(xp.any(xp.isneginf(log_prior[decisions]))):
            raise ValueError(
                f"{name}: reference contains zero-probability constellation point(s)."
            )
    else:
        log_prior = xp.full(points.size, -np.log(points.size), dtype=real)
    inv_nv = real.type(1.0 / noise_var)
    h_x = c.entropy

    # Chunk over N so that each (C, chunk, M) intermediate holds at most 2^24
    # elements (128 MB for the complex differences), whatever C and M, and
    # at most 65536 symbols; the sums accumulate on the device.
    rows = rx.reshape(-1, rx.shape[-1])
    dec_rows = decisions.reshape(rows.shape)
    n_sym = rows.shape[-1]
    chunk = max(1, min(65536, _MI_ELEMENTS // (rows.shape[0] * points.size)))
    acc = xp.zeros(rows.shape[0], dtype=xp.float64)
    for n0 in range(0, n_sym, chunk):
        n1 = min(n0 + chunk, n_sym)
        diff = rows[:, n0:n1, None] - points  # (C, chunk, M)
        log_joint = log_prior - (diff.real**2 + diff.imag**2) * inv_nv
        max_lj = log_joint.max(axis=-1, keepdims=True)
        log_sent = xp.take_along_axis(log_joint, dec_rows[:, n0:n1, None], axis=-1)[
            ..., 0
        ]
        log_post = (log_sent - max_lj[..., 0]) - xp.log(
            xp.sum(xp.exp(log_joint - max_lj), axis=-1)
        )
        acc += xp.sum(log_post, axis=-1, dtype=xp.float64)
    mi_bits = h_x + to_device(acc, "cpu") / n_sym / np.log(2.0)
    out = to_report_scalar(mi_bits.reshape(rx.shape[:-1]))
    if isinstance(out, float):
        logger.info("MI: %.4f b/symbol (max %.2f)", out, h_x)
    else:
        _log_per_channel("MI", "%.4f b/symbol", out)
    return out
