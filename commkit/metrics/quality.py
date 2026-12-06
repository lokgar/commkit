"""Signal quality: :func:`evm`, :func:`snr`, :func:`noise_variance` and :func:`esn0`.

All three measure the relative error power ``E[|r / g - s|^2] / E[|s|^2]``
per channel.  Against the reference (default) ``g = |<r s*>| / <|s|^2>`` is
the data-aided gain: it does not depend on the scale of either the symbols
or the reference, is unbiased at any SNR, and keeps a rotation as an error.
Blind (``blind=True``), ``g`` and the error power are the maximum-likelihood
fit of the symbols as the constellation plus Gaussian noise
(:mod:`._blind`), unbiased at any SNR too.  :func:`esn0` reads the channel's
Es/N0 off the spectrum of the samples, before any symbol is recovered.
"""

from typing import Any

import numpy as np

from .._array import as_2d, require_finite, require_int, to_report_scalar
from ..backend import ArrayType, dispatch, to_device
from ..core._signal_input import SignalInput
from ..core.signal import Signal
from ..logger import logger
from ..mapping import Constellation
from ..math import _data_aided_gain, linear_to_db
from ..spectral import _welch
from ._blind import _blind_relative_error
from ._common import (
    _correlation,
    _log_per_channel,
    _paired,
    _reference,
    _require_points,
    _skip,
    _warn_if_rotated,
)

# Below this reference power a channel counts as empty (EVM inf, SNR -inf).
_NO_POWER = 1e-20

__all__ = ["esn0", "evm", "noise_variance", "snr"]


def evm(
    symbols: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    constellation: Constellation | None = None,
    blind: bool = False,
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    """Error vector magnitude (RMS), in percent.

    Data-aided by default: the error is measured against the known
    transmitted symbols.  With ``blind=True`` no reference is needed: the
    gain and the noise are fitted to the symbols as the constellation plus
    Gaussian noise (see :func:`snr`), unbiased at any SNR, where hard
    decisions, as a vector signal analyzer takes, miss the noise beyond the
    decision boundaries and read optimistic at low SNR.

    Parameters
    ----------
    symbols : array_like or Signal
        Received symbols at one sample per symbol, ``(N,)`` or ``(C, N)``.  A
        Signal must be at one sample per symbol; its ``reference.symbols`` is
        the default reference.
    reference : array_like, optional
        Transmitted symbols, same shape as ``symbols``.  Required for
        data-aided EVM of an array.
    constellation : Constellation, optional
        Constellation for ``blind=True``.  Defaults to the Signal's.  The
        scale of the symbols does not matter.  Data-aided, a known
        constellation (this or the Signal's) checks that the reference
        symbols are its points.
    blind : bool, default False
        Fit the symbols to the constellation instead of measuring against
        the reference.
    num_skip_symbols : int, default 0
        Leading symbols left out (for example equalizer training).

    Returns
    -------
    float or ndarray
        EVM in percent: a float for ``(N,)`` input, ``(C,)`` for ``(C, N)``.
        ``inf`` where the reference has no power.  In dB:
        ``20 * log10(evm / 100)``.

    Raises
    ------
    ValueError
        On a missing reference or constellation, reference symbols that are
        not points of a known constellation, a shape mismatch, an empty
        selection, or a frame Signal or one not at one sample per symbol.

    Notes
    -----
    Data-aided EVM is ``100·sqrt(E[|r/g - s|^2] / E[|s|^2])`` per channel
    with the data-aided gain ``g = |<r s*>| / <|s|^2>``, so a common gain
    does not count as error at any SNR (normalizing to unit total power
    would shrink the symbols by ``1/sqrt(1 + 1/SNR)``), and neither the
    symbols' nor the reference's scale matters.  Blind EVM is
    ``100·sqrt(σ² / (g² E|s|²))`` from the fit of :func:`snr`.  No rotation
    is applied: data-aided, a common rotation counts as error and one beyond
    22.5° logs a WARNING (see :func:`snr`); blind, a rotation by a multiple
    of the constellation's symmetry is invisible and any other one counts as
    error.
    """
    name = "evm()"
    inp = SignalInput(symbols, name)
    rx, xp, _ = dispatch(inp.symbols())

    if not isinstance(blind, bool):
        raise TypeError(f"{name}: blind must be a bool, got {type(blind).__name__}.")
    if blind:
        error_power, ref_pwr, _, _, xp = _blind_or_reference(
            inp, reference, constellation, True, num_skip_symbols, name
        )
    else:
        ref = _reference(inp, reference, "symbols", name, hint=", or blind=True")
        rx, tx = _paired(rx, ref, xp, name)
        rx = _skip(rx, num_skip_symbols, name)
        tx = _skip(tx, num_skip_symbols, name)
        known = inp.constellation(constellation)
        if known is not None:
            _require_points(tx, known, xp, name)
        error_power, ref_pwr = _relative_error(rx, tx, xp, name)

    evm_percent = xp.sqrt(error_power) * 100.0
    evm_percent = xp.where(ref_pwr < _NO_POWER, xp.inf, evm_percent)
    out = to_report_scalar(evm_percent)
    if np.any(np.isinf(out)):
        logger.warning("Reference signal power near zero in one or more channels.")
    if isinstance(out, float):
        logger.info("EVM: %.2f%%", out)
    else:
        _log_per_channel("EVM", "%.2f%%", out)
    return out


def _relative_error(
    rx: ArrayType, tx: ArrayType, xp: Any, name: str
) -> tuple[ArrayType, ArrayType]:
    """``E[|r/g - s|^2] / E[|s|^2]`` and ``E[|s|^2]`` per channel (float64,
    on the device), warning on a rotation against the reference.

    Invariant under any scaling of ``r`` or ``s``: ``g`` scales with ``r``
    and inversely with ``s``, and the ratio cancels what remains.  A channel
    without reference power keeps its unscaled error power.
    """
    ref_pwr = xp.mean(xp.abs(tx) ** 2, axis=-1, keepdims=True, dtype=xp.float64)
    corr = _correlation(rx, tx, xp)
    _warn_if_rotated(rx, xp, name, corr, ref_pwr)
    rx = rx / _data_aided_gain(rx, tx, xp, ref_pwr, correlation=corr)
    error = xp.mean(xp.abs(rx - tx) ** 2, axis=-1, keepdims=True, dtype=xp.float64)
    error = error / xp.where(ref_pwr < _NO_POWER, 1.0, ref_pwr)
    return error[..., 0], ref_pwr[..., 0]


def _error_power(
    inp: SignalInput[Any], reference: Any, num_skip_symbols: int, name: str
) -> tuple[ArrayType, ArrayType, ArrayType, Any]:
    """The relative error power and reference power of
    :func:`_relative_error`, for a Signal or arrays, the reference symbols
    measured and the array module."""
    rx, xp, _ = dispatch(inp.symbols())
    rx, tx = _paired(rx, _reference(inp, reference, "symbols", name), xp, name)
    rx = _skip(rx, num_skip_symbols, name)
    tx = _skip(tx, num_skip_symbols, name)
    error, ref_pwr = _relative_error(rx, tx, xp, name)
    return error, ref_pwr, tx, xp


def _blind_constellation(
    inp: SignalInput[Any], reference: Any, constellation: Any, name: str
) -> Constellation:
    """The constellation of a blind metric; a reference passed with
    ``blind=True`` raises."""
    if reference is not None:
        raise ValueError(
            f"{name}: blind=True fits the symbols to the constellation; drop "
            "reference=."
        )
    return inp.constellation(constellation, required=True, purpose=" for blind=True")


def _blind_or_reference(
    inp: SignalInput[Any],
    reference: Any,
    constellation: Any,
    blind: bool,
    num_skip_symbols: int,
    name: str,
) -> tuple[ArrayType, ArrayType, ArrayType | None, Constellation | None, Any]:
    """Relative error power and reference power per channel (``(C,)`` or
    0-d, on the device) of a blind or data-aided metric, with the reference
    symbols measured (``None`` blind), the constellation and the array
    module."""
    if not isinstance(blind, bool):
        raise TypeError(f"{name}: blind must be a bool, got {type(blind).__name__}.")
    if not blind:
        error, ref_pwr, tx, xp = _error_power(inp, reference, num_skip_symbols, name)
        return error, ref_pwr, tx, inp.constellation(constellation), xp
    c = _blind_constellation(inp, reference, constellation, name)
    rx, xp, _ = dispatch(inp.symbols())
    rx = _skip(rx, num_skip_symbols, name)
    error = xp.asarray(_blind_relative_error(rx, c, xp, name))
    if rx.ndim == 1:
        error = error[0]
    return error, xp.ones_like(error), None, c, xp


def noise_variance(
    symbols: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    constellation: Constellation | None = None,
    blind: bool = False,
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    """Variance of the noise in the symbols, on the constellation's scale.

    ``σ² = P · E[|r / g - s|^2] / E[|s|^2]`` with the gain ``g`` of
    :func:`snr` (data-aided, or the blind fit with ``blind=True``) and ``P``
    the constellation's average power (so ``σ² = P
    · 10 ** (-snr / 10)``; ``P = 1`` for every factory constellation): the
    noise variance of the symbols once
    :func:`~commkit.equalization.correct_gain` has put them on the
    constellation's scale.  That is the ``noise_var`` that
    :func:`~commkit.mapping.compute_llr`, :func:`gmi`, :func:`ngmi` and
    :func:`mi` take for those symbols, complex or real: each uses the
    likelihood of the noise they carry, and ``noise_var=noise_variance(y)``
    gives the same LLRs as ``esn0_db=snr(y)`` for complex symbols (``snr(y)
    - 3.01`` for real ones, whose SNR is 3.01 dB above Es/N0).  For symbols
    at another scale
    (after :func:`~commkit.math.normalize`, whose unit total power includes
    the noise), the LLRs would be mis-scaled: correct the gain first.

    Parameters
    ----------
    symbols : array_like or Signal
        Received symbols at one sample per symbol, ``(N,)`` or ``(C, N)``.  A
        Signal must be at one sample per symbol; its ``reference.symbols`` is
        the default reference.
    reference : array_like, optional
        Transmitted symbols, same shape as ``symbols``.  Required for arrays.
    constellation : Constellation, optional
        The constellation whose scale ``σ²`` is on.  Defaults to the
        Signal's.  The reference symbols must be its points.  Without one,
        ``σ² = E[|r / g - s|^2]`` is on the reference's own scale, the same
        when the reference holds the constellation's points.  Required for
        ``blind=True``.
    blind : bool, default False
        Fit the symbols to the constellation instead of measuring against
        the reference (see :func:`snr`).
    num_skip_symbols : int, default 0
        Leading symbols left out (for example equalizer training).

    Returns
    -------
    float or ndarray
        ``σ²``: a float for ``(N,)`` input, ``(C,)`` for ``(C, N)``.  A
        channel without reference power gets its error power ``E[|r|^2]``.

    Raises
    ------
    ValueError
        As for :func:`snr`, and on reference symbols that are not points of
        the constellation.

    See Also
    --------
    commkit.equalization.estimate_gain : The gain ``g``, as an estimate.
    commkit.equalization.correct_gain : Divide symbols by it.

    Examples
    --------
    >>> y = correct_gain(y, estimate_gain(y, tx))
    >>> noise_var = float(np.mean(noise_variance(y, tx)))
    >>> llrs = compute_llr(y, constellation=c, noise_var=noise_var)
    """
    name = "noise_variance()"
    inp = SignalInput(symbols, name)
    error, ref_pwr, tx, c, xp = _blind_or_reference(
        inp, reference, constellation, blind, num_skip_symbols, name
    )
    if c is None:
        scale = xp.where(ref_pwr < _NO_POWER, 1.0, ref_pwr)
    else:
        if tx is not None:
            _require_points(tx, c, xp, name)
        scale = c.power()
    noise_power = error * scale
    out = to_report_scalar(noise_power)
    if isinstance(out, float):
        logger.info("Noise variance: %.3e", out)
    else:
        _log_per_channel("Noise variance", "%.3e", out)
    return out


def snr(
    symbols: ArrayType | Signal,
    reference: ArrayType | None = None,
    *,
    blind: bool = False,
    constellation: Constellation | None = None,
    num_skip_symbols: int = 0,
) -> float | np.ndarray:
    """SNR in dB: signal power over error power, data-aided or blind.

    ``SNR = E[|s|^2] / E[|r / g - s|^2]`` per channel with the data-aided
    gain ``g = |<r s*>| / <|s|^2>``, which is unbiased at any SNR
    (normalizing ``r`` to unit total power is not) and independent of the
    scale of ``r`` and ``s``.  No rotation is applied.  A power
    ratio in the symbols, as ``apply_awgn(snr_db=)`` sets: for complex
    symbols it equals the Es/N0 of AWGN, for real symbols it is 3.01 dB
    above it (they carry the in-phase half of the noise).

    Parameters
    ----------
    symbols : array_like or Signal
        Received symbols at one sample per symbol, ``(N,)`` or ``(C, N)``.  A
        Signal must be at one sample per symbol; its ``reference.symbols`` is
        the default reference.
    reference : array_like, optional
        Transmitted symbols, same shape as ``symbols``.  Required for arrays
        unless ``blind=True``.
    blind : bool, default False
        Fit the symbols to the constellation instead of measuring against
        the reference (Notes).
    constellation : Constellation, optional
        Constellation for ``blind=True``.  Defaults to the Signal's.
    num_skip_symbols : int, default 0
        Leading symbols left out (for example equalizer training).

    Returns
    -------
    float or ndarray
        SNR in dB: a float for ``(N,)`` input, ``(C,)`` for ``(C, N)``.
        ``inf`` without error, ``-inf`` where the reference has no power.

    Raises
    ------
    ValueError
        On a missing reference (unless ``blind=True``), a reference with
        ``blind=True``, a missing constellation for ``blind=True``, real
        symbols with a complex constellation, a shape mismatch, an empty
        selection, or a frame Signal or one not at one sample per symbol.
    TypeError
        If ``blind`` is not a bool.

    Notes
    -----
    The estimate holds for any noise uncorrelated with the reference, not
    only Gaussian: whatever is not the reference at gain ``g`` counts,
    residual ISI, phase noise, nonlinear distortion and quantization
    included, as it counts at the demapper.  Its relative spread is about
    ``sqrt(1/N)`` on ``N`` symbols.

    Two readings are not noise.  A common rotation ``θ`` against the
    reference caps the SNR at ``-10 log10(2 - 2 cos θ)`` dB, -3.01 dB at 90°
    and -6.02 dB at 180°, however clean the symbols are (one beyond 22.5°
    that the noise cannot explain logs a WARNING).  Symbols that hold no
    reference at all (lost lock, a wrong alignment) read about ``-10
    log10(N)`` dB.

    **Blind** (``blind=True``), for symbols without a known reference (live
    traffic, monitoring): ``g`` and the noise variance ``σ²`` maximize the
    likelihood of the symbols as ``g s + n``, with ``s`` drawn from the
    constellation under its pmf and Gaussian ``n``, and ``SNR = g² E|s|² /
    σ²``.  Unbiased wherever the symbols show the constellation (uniform
    QAM and PSK from about -5 dB, a shaped constellation near its operating
    point), with a spread close to the data-aided one above about 10 dB
    (16-QAM) to 20 dB (64-QAM) and up to a few times it at 0 dB: the
    clusters overlap and the fit must find them.  Decisions
    instead miss the noise beyond the decision boundaries and read high at
    low SNR (+9.6 dB for 16-QAM at 0 dB), and the moment (M2M4) estimate
    loses its noise term at high SNR (±70 dB spread for 16-QAM at 25 dB on
    2^14 symbols).  The symbols must have their carrier phase recovered: a
    rotation by a multiple of the constellation's symmetry is invisible,
    any other one counts as error.  It assumes Gaussian noise.  Where the
    clusters overlap so far that a smaller gain with more noise explains
    the symbols almost as well (far below 0 dB, or a shaped constellation
    below its operating point) no blind estimate can tell signal from
    noise: a WARNING then reports the fit's standard error and its
    likelihood margin over noise alone.  The expectation maximization runs
    on a histogram of the symbols built on their device, with bins sized to
    the noise, so its cost hardly depends on ``N`` (a few to a few hundred
    milliseconds per channel).
    """
    name = "snr()"
    noise_power, ref_pwr, _, _, xp = _blind_or_reference(
        SignalInput(symbols, name),
        reference,
        constellation,
        blind,
        num_skip_symbols,
        name,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_db = linear_to_db(1.0 / noise_power, power=True)
    # No error: +inf even for a zero reference; error but no reference: -inf.
    zero_noise = noise_power < _NO_POWER
    snr_db = xp.where(zero_noise, xp.inf, snr_db)
    snr_db = xp.where((ref_pwr < _NO_POWER) & ~zero_noise, -xp.inf, snr_db)
    out = to_report_scalar(snr_db)
    if isinstance(out, float):
        logger.info("SNR: %.2f dB", out)
    else:
        _log_per_channel("SNR", "%.2f dB", out)
    return out


# Guard band beyond the signal band's edge, as a fraction of the symbol rate,
# kept out of the noise estimate (window leakage, a slow roll-off edge).
_GUARD = 0.05
# Fewest spectrum bins the noise floor is read from.
_MIN_NOISE_BINS = 8


def esn0(
    samples: ArrayType | Signal,
    *,
    symbol_rate: float | None = None,
    sampling_rate: float | None = None,
    signal_band: float | None = None,
    nperseg: int = 1024,
) -> float | np.ndarray:
    """Es/N0 in dB from the spectrum: signal power in its band over the noise
    floor outside it.

    The channel's Es/N0 at the receiver input, before any DSP: it needs no
    reference, no symbol and no lock, so it tells how good the channel is
    when the receiver is not, and the gap to :func:`snr` after the DSP is
    the receiver's penalty.  From a Welch PSD ``S(f)`` of the samples:

    * the noise density ``S_n`` is the median of ``S(f)`` outside the signal
      band and a guard of ``0.05·R_s`` (robust to spurs and tones there);
    * the signal power is ``P_s = Σ (S(f) - S_n) Δf`` over the band and its
      guard;
    * ``Es/N0 = P_s / (N0 R_s)`` with ``N0 = S_n`` for complex samples and
      ``N0 = 2 S_n`` for real ones, whose two-sided density carries the
      in-phase half of the noise.

    These are the conventions of :func:`~commkit.impairments.apply_awgn`
    (``esn0_db``), whose value it reads back on a waveform of any
    oversampling.  For complex samples the band is centred where it holds
    the most power, so a frequency offset does not matter; for real
    samples it is the baseband ``|f| <= signal_band``.

    Parameters
    ----------
    samples : array_like or Signal
        Oversampled waveform, ``(N,)`` or ``(C, N)``, with white noise in
        the band and outside it (before any filter that removes it, such as
        the matched filter).
    symbol_rate : float, optional
        Symbol rate ``R_s`` in Hz.  Taken from the Signal; required for array
        input.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.
    signal_band : float, optional
        Half-width of the signal band in Hz.  Defaults to ``(1 + β) R_s / 2``
        for the Signal's raised-cosine or root-raised-cosine pulse of
        roll-off ``β``; required otherwise.
    nperseg : int, default 1024
        Welch segment length (at most the record): finer frequency
        resolution against more variance per bin.

    Returns
    -------
    float or ndarray
        Es/N0 in dB: a float for ``(N,)`` input, ``(C,)`` for ``(C, N)``.
        ``-inf`` without signal power above the floor, ``inf`` without noise.

    Raises
    ------
    ValueError
        Without a symbol or sampling rate, without ``signal_band`` for a
        pulse that is not (root-)raised-cosine, if ``signal_band`` is not
        positive, or if the band and its guard leave fewer than 8 bins of
        noise (oversample more, or narrow ``signal_band``).
    TypeError
        If ``nperseg`` is not an integer.

    Notes
    -----
    The noise floor must be white across the simulated band: noise shaped
    by a front-end filter, or a pulse whose spectrum spills beyond
    ``signal_band`` (a rectangular pulse), biases it.  The median of ``K``
    averaged periodograms reads about ``2/(3K)`` low (0.03 dB for 1024-sample
    segments of a 2^15-symbol record at 2 samples per symbol).  Its spread
    on 2^15 symbols of 16-QAM at 4 samples per symbol is about 0.07 dB at
    0 dB, set by the noise in the band, and 0.014 dB at 30 dB; at 2
    samples per symbol, with a third of the spectrum left to the noise,
    0.11 and 0.04 dB.
    """
    name = "esn0()"
    inp = SignalInput(samples, name)
    fs = inp.sampling_rate(sampling_rate)
    rs = inp.symbol_rate(symbol_rate)
    if signal_band is None:
        pulse = inp.pulse()
        rolloff = getattr(pulse, "rolloff", None)
        if rolloff is None:
            raise ValueError(
                f"{name}: signal_band is required unless the Signal's pulse is "
                "raised-cosine or root-raised-cosine."
            )
        half = (1.0 + float(rolloff)) * rs / 2.0
    else:
        half = require_finite(signal_band, f"{name}: signal_band", low=0.0)
    x, xp, sp = dispatch(inp.samples)
    x2, _ = as_2d(x, name="samples")
    n = x2.shape[-1]
    if n == 0:
        raise ValueError(f"{name}: samples must be non-empty.")
    seg = min(require_int(nperseg, f"{name}: nperseg", low=16), n)
    real = not xp.iscomplexobj(x2)
    f, psd = _welch(
        x2, xp, sp, fs, "hann", seg, None, None, False, False, "density", "mean"
    )
    f, psd = xp.fft.fftshift(f), xp.fft.fftshift(psd.astype(xp.float64), axes=-1)
    df = fs / seg
    edge = half + max(_GUARD * rs, 2.0 * df)

    # Band centre: the bin whose band of ±half holds the most power, by a
    # running sum over the uniform grid (complex); the baseband for real
    # samples, whose spectrum is mirrored.
    num_bins = psd.shape[-1]
    k = int(half / df + 1e-9)  # bins on each side of the centre
    if real or 2 * k + 1 > num_bins:
        centre = xp.zeros(x2.shape[0])
    else:
        running = xp.cumsum(psd, axis=-1)
        running = xp.concatenate([xp.zeros_like(running[:, :1]), running], axis=-1)
        power = running[:, 2 * k + 1 :] - running[:, : num_bins - 2 * k]
        centre = f[k + xp.argmax(power, axis=-1)]
    in_band = xp.abs(f[None, :] - centre[:, None]) <= edge  # (C, F)
    num_noise = to_device(xp.min(xp.sum(~in_band, axis=-1)), "cpu")
    if int(num_noise) < _MIN_NOISE_BINS:
        raise ValueError(
            f"{name}: the signal band (±{half:.4g} Hz and a guard) leaves "
            f"{int(num_noise)} spectrum bins of noise at a sampling rate of "
            f"{fs:.4g} Hz; oversample more or narrow signal_band."
        )
    floor = xp.nanmedian(xp.where(in_band, xp.nan, psd), axis=-1)
    signal_power = xp.sum(xp.where(in_band, psd - floor[:, None], 0.0), axis=-1) * df
    n0 = floor * (2.0 if real else 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = signal_power / (n0 * rs)
        out_db = linear_to_db(xp.where(signal_power > 0, ratio, 0.0), power=True)
    out_db = xp.where((n0 <= 0) & (signal_power > 0), xp.inf, out_db)
    if x.ndim == 1:
        out_db = out_db[0]
    out = to_report_scalar(out_db)
    if isinstance(out, float):
        logger.info("Es/N0 (spectral): %.2f dB", out)
    else:
        _log_per_channel("Es/N0 (spectral)", "%.2f dB", out)
    return out
