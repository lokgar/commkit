"""Maximum-likelihood sequence estimation through a known ISI channel.

:func:`mlse` decides the most likely symbol sequence by the Viterbi
algorithm over the channel's memory, and :func:`prediction_error_filter`
designs the filter that whitens a coloured noise first, as the detector's
metric assumes white noise.
"""

import logging
from typing import Any

import numpy as np
lazy from scipy.linalg import solve_toeplitz

from .._array import as_2d, require_int, restore_1d
from ..backend import ArrayType, dispatch, to_device
from ..core._signal_input import S, SignalInput
from ..logger import logger
lazy from ..timing.synchronization import cross_correlate
lazy from . import _numba_mlse

__all__ = ["mlse", "prediction_error_filter"]

_MAX_STATES = 2**16


def mlse(
    samples: S,
    *,
    channel_taps: Any,
    constellation: Any = None,
) -> S:
    r"""Decide the most likely symbol sequence through a known ISI channel.

    The received symbols are modelled as the channel's response to the
    transmitted ones in white Gaussian noise,

    .. math::

        r_n = \sum_{k=0}^{L} h_k s_{n-k} + w_n,

    and the Viterbi algorithm finds the sequence of constellation points
    that minimizes ``Σ_n |r_n - Σ_k h_k s_(n-k)|²``, the maximum-likelihood
    sequence (Forney).  Its states are the last ``L`` symbols, ``M^L`` of
    them for ``M`` points, and every start state counts as equally likely,
    since the symbols before the record are unknown.  Unlike an equalizer
    it does not invert the channel, so a spectral null costs it no noise
    enhancement: it approaches the matched-filter bound where a linear
    equalizer and a decision-feedback equalizer lose several dB.

    The metric is optimal for white noise.  Coloured noise (the output of a
    feedforward equalizer, a receiver filter) is whitened first by the
    :func:`prediction_error_filter` of a noise record, whose taps then join
    the channel: ``channel_taps = np.convolve(h, p)`` for the samples
    filtered causally by ``p`` (``fir_filter(r, p, causal=True)``).

    Parameters
    ----------
    samples : array_like or Signal
        Received symbols at one sample per symbol, ``(N,)``, or ``(C, N)``
        detected channel by channel; real or complex.  A Signal must be at
        one sample per symbol and not a frame (take its payload with
        :func:`~commkit.core.extract_payload`).
    channel_taps : array_like
        Channel response ``h_0 ... h_L`` at the symbol rate, causal (``h_0``
        acts on the current symbol), on the constellation's scale: ``(L + 1,)``
        for all channels or ``(C, L + 1)``.  At most ``2^16`` states.
    constellation : Constellation, optional
        The transmitted points, at most 256 of them.  Defaults to the
        Signal's; required for array input.

    Returns
    -------
    ndarray or Signal
        The decided constellation points, ``samples``' shape, in its
        precision (real for real input and a real constellation), on its
        device; a Signal keeps its properties and reference, so
        :func:`~commkit.metrics.ser` counts the errors directly.

    Raises
    ------
    ValueError
        If ``channel_taps`` is empty, not finite or of the wrong shape, the
        trellis would exceed ``2^16`` states or the constellation 256
        points, or a Signal is a frame or not at one sample per symbol.

    See Also
    --------
    prediction_error_filter : The whitening filter for coloured noise.
    lms, rls : Adaptive equalizers, with decision feedback
        (``num_feedback_taps``).

    Notes
    -----
    The recursion is sequential, so it runs as one compiled Numba loop on
    the CPU, ``O(N M^(L+1))``, keeping one byte per state and symbol for
    the traceback (``N M^L`` bytes).  GPU input is copied to the host once
    and the decisions back once.

    References
    ----------
    .. [1] G. D. Forney, "Maximum-likelihood sequence estimation of digital
       sequences in the presence of intersymbol interference," IEEE Trans.
       Inf. Theory 18(3), 363-378 (1972).

    Examples
    --------
    >>> decided = mlse(rx, channel_taps=[0.407, 0.815, 0.407])
    >>> ser(decided)
    """
    name = "mlse()"
    inp = SignalInput(samples, name)
    c = inp.constellation(constellation, required=True)
    x, xp, _ = dispatch(inp.symbols())
    x, was_1d = as_2d(x, name="samples")
    num_ch, n_sym = x.shape
    taps = np.atleast_2d(
        np.asarray(to_device(channel_taps, "cpu"), dtype=np.complex128)
    )
    if taps.ndim != 2 or taps.shape[-1] == 0 or taps.shape[0] not in (1, num_ch):
        raise ValueError(
            f"{name}: channel_taps must be (L + 1,) or ({num_ch}, L + 1), got "
            f"{np.shape(channel_taps)}."
        )
    if not np.all(np.isfinite(taps)):
        raise ValueError(f"{name}: channel_taps must be finite.")
    taps = np.broadcast_to(taps, (num_ch, taps.shape[-1]))
    points = np.asarray(c.points, dtype=np.complex128)
    m, memory = points.size, taps.shape[-1] - 1
    if m > 256:
        raise ValueError(f"{name}: at most 256 constellation points, got {m}.")
    if m**memory > _MAX_STATES:
        raise ValueError(
            f"{name}: {m} points and memory {memory} make {m**memory} states, "
            f"more than {_MAX_STATES}."
        )
    num_states = m**memory
    # digits[t, k]: the index of symbol n - k in state t (newest first).
    digits = (np.arange(num_states)[:, None] // m ** np.arange(memory)) % m
    host = np.ascontiguousarray(to_device(x, "cpu"))
    if host.dtype.kind != "c":
        host = host.astype(np.complex64 if host.dtype == np.float32 else np.complex128)
    decided = np.empty((num_ch, n_sym), dtype=np.int64)
    survivors = np.empty((n_sym if memory else 0, num_states), dtype=np.uint8)
    for ch in range(num_ch):
        h = taps[ch]
        if memory == 0:  # no trellis: |r - h s| = |h| |r / h - s|, the nearest point
            if h[0] == 0:
                decided[ch] = 0
            else:
                # Python complex scalar keeps complex64 input in single precision (NEP 50).
                decided[ch] = c._nearest(host[ch] / complex(h[0]))
            continue
        # Noiseless output of the branch into state t dropping symbol q.
        expected = (points[digits] @ h[:memory])[:, None] + h[memory] * points[None, :]
        _numba_mlse.viterbi_isi(
            host[ch], np.ascontiguousarray(expected), m, survivors, decided[ch]
        )
    real = x.dtype.kind != "c" and not c.is_complex
    dtype = x.real.dtype if x.dtype.kind in "cf" else np.dtype(np.float64)
    table = (
        points.real.astype(dtype)
        if real
        else points.astype(np.result_type(dtype, np.complex64))
    )
    out = xp.asarray(table[decided])
    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "MLSE: memory %d, %d states, %d symbols per channel.",
            memory,
            num_states,
            n_sym,
        )
    return inp.wrap(restore_1d(was_1d, out))


def prediction_error_filter(noise: ArrayType, *, num_taps: int) -> ArrayType:
    r"""Design the prediction-error filter that whitens a noise record.

    The filter ``p = [1, -a_1, ..., -a_P]``, ``P = num_taps - 1``, removes
    from each sample its best linear prediction from the ``P`` before it,
    leaving the white innovation: the coefficients solve the normal
    equations ``Σ_k a_k ρ(i - k) = ρ(i)``, ``i = 1 ... P``, of the record's
    (biased) autocorrelation ``ρ(k) = mean(x_n x*_(n-k))``.  For a
    ``P``-th order autoregressive noise it is the exact whitening filter.

    Filter the samples causally by ``p`` before :func:`mlse` and give the
    detector the channel convolved with it; for the output of an equalizer
    with error ``e``: ``p = prediction_error_filter(e, num_taps=3)``.

    Parameters
    ----------
    noise : array_like
        A record of the noise to whiten, ``(N,)`` or ``(C, N)`` (one filter
        per channel), real or complex, e.g. an equalizer's error over its
        training symbols.
    num_taps : int
        Taps of the filter, at least 1 (1 is the identity), fewer than
        ``N``.

    Returns
    -------
    ndarray
        The filter ``(num_taps,)`` or ``(C, num_taps)``, first tap 1, in the
        noise's precision and on its device.

    Raises
    ------
    ValueError
        If ``num_taps`` is out of range or a channel's noise is all zeros.

    References
    ----------
    .. [1] S. Haykin, *Adaptive Filter Theory*, 5th ed., Pearson (2014),
       ch. 3 (linear prediction).

    Examples
    --------
    >>> p = prediction_error_filter(result.error, num_taps=3)
    >>> white = fir_filter(y, p, causal=True)
    """
    name = "prediction_error_filter()"
    x, xp, _ = dispatch(noise)
    x, was_1d = as_2d(x, name="noise")
    n = x.shape[-1]
    taps = require_int(num_taps, f"{name}: num_taps", low=1, high=max(1, n - 1))
    order = taps - 1
    # The biased autocorrelation rho(k) = sum(x_n conj(x_(n-k))) / N,
    # k = 0 ... P, on the device (one FFT on a grid with no wrap-around).
    rho = cross_correlate(x, x, mode="positive_lags")[:, : order + 1] / n
    if x.dtype.kind != "c":
        rho = rho.real
    rho = np.asarray(to_device(rho, "cpu"), dtype=np.complex128)
    if np.any(rho[:, 0].real == 0):
        raise ValueError(f"{name}: a channel's noise is all zeros.")
    filters = np.zeros((x.shape[0], taps), dtype=np.complex128)
    filters[:, 0] = 1.0
    for ch in range(x.shape[0]):
        if order:
            r = rho[ch]
            a = solve_toeplitz((r[:order], np.conj(r[:order])), r[1 : order + 1])
            filters[ch, 1:] = -a
    out = filters if x.dtype.kind == "c" else filters.real
    dtype = x.dtype if x.dtype.kind in "cf" else np.dtype(np.float64)
    return restore_1d(was_1d, xp.asarray(out.astype(dtype)))
