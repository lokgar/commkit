"""Spectral estimation and frequency shifting.

:func:`welch_psd` (Welch's averaged periodogram) and :func:`spectrogram`
(a :class:`Spectrogram`); :func:`shift_frequency` (complex mixing) and
:func:`add_pilot_tone` (a CW tone), both at a frequency snapped to the FFT
grid so that a periodic record stays periodic, and :func:`grid_frequency`,
which returns that grid frequency.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from . import _fft
from ._array import as_2d, require_finite, require_int, restore_1d
from ._value import _Record
from .backend import ArrayType, dispatch
from .core._signal_input import S, SignalInput
from .core.signal import Signal
from .logger import logger
from .math import _derotate, _phasor

__all__ = [
    "Spectrogram",
    "add_pilot_tone",
    "grid_frequency",
    "shift_frequency",
    "spectrogram",
    "welch_psd",
]


def _validate_and_shift(
    xp: Any, is_complex: bool, return_onesided: bool | None, label: str
) -> tuple[bool, Callable[..., tuple[ArrayType, ...]]]:
    """Resolve ``return_onesided`` and build the matching shift of the result.

    Shared by :func:`welch_psd` and :func:`spectrogram`: ``return_onesided``
    defaults to ``not is_complex``, a one-sided request for complex data is
    rejected, and a two-sided result has its frequency axis (and the data
    indexed by it) fftshifted to centered order, ``-fs/2`` to ``fs/2``.

    Parameters
    ----------
    xp : module
        Array module providing ``fft.fftshift``.
    is_complex : bool
        Whether the input samples are complex-valued.
    return_onesided : bool or None
        The caller-supplied value (``None`` triggers the default).
    label : str
        Name for the error message (``"PSD"``, ``"spectrogram"``).

    Returns
    -------
    return_onesided : bool
        The resolved value to pass through to the ``scipy.signal`` call.
    shift : callable
        ``shift(f, *arrays_with_axis) -> (f, *arrays)`` where each element of
        ``arrays_with_axis`` is an ``(array, axis)`` pair.  No-op when
        ``return_onesided`` is ``True``; otherwise fftshifts ``f`` and every
        array at its given axis.
    """
    if return_onesided is None:
        return_onesided = not is_complex
    if is_complex and return_onesided:
        raise ValueError(f"Cannot compute one-sided {label} for complex data.")

    def shift(
        f: ArrayType, *arrays_with_axis: tuple[ArrayType, int]
    ) -> tuple[ArrayType, ...]:
        """Order a two-sided spectrum by ascending frequency.

        ``f`` and each array, along its given axis; one-sided spectra pass through.
        """
        if return_onesided:
            return (f, *(a for a, _ in arrays_with_axis))
        f_shifted = xp.fft.fftshift(f)
        shifted = (xp.fft.fftshift(a, axes=ax) for a, ax in arrays_with_axis)
        return (f_shifted, *shifted)

    return return_onesided, shift


def grid_frequency(
    frequency: float | Sequence[float],
    *,
    sampling_rate: float,
    num_samples: int,
) -> float | np.ndarray:
    """The FFT-bin frequency that ``shift_frequency`` / ``add_pilot_tone`` apply.

    Both functions snap a requested frequency to the nearest multiple of the
    bin spacing ``sampling_rate / num_samples`` (ties to even), so the tone or
    shift completes a whole number of cycles over the record.  This returns
    that applied value, for example to tell a receiver where a pilot tone
    sits.

    Parameters
    ----------
    frequency : float or sequence of float
        Requested frequency (or one per channel) in Hz.
    sampling_rate : float
        Sampling rate in Hz.
    num_samples : int
        Record length ``N`` along the time axis (``samples.shape[-1]``).

    Returns
    -------
    float or numpy.ndarray
        The applied frequency in Hz; an array for sequence input.

    Examples
    --------
    >>> grid_frequency(1.03e6, sampling_rate=8e6, num_samples=1000)
    1032000.0
    >>> tone = grid_frequency(f, sampling_rate=sig.sampling_rate,
    ...                       num_samples=sig.samples.shape[-1])
    """
    num_samples = require_int(num_samples, "grid_frequency(): num_samples", low=1)
    sampling_rate = require_finite(
        sampling_rate, "grid_frequency(): sampling_rate", low=0.0
    )
    df = sampling_rate / num_samples
    snapped = np.round(np.asarray(frequency, dtype=np.float64) / df) * df
    return float(snapped) if snapped.ndim == 0 else snapped


def shift_frequency(
    samples: S,
    *,
    frequency: float,
    sampling_rate: float | None = None,
) -> S:
    """Shift the spectrum by a frequency (complex mixing).

    ``y[n] = x[n] · exp(j 2π f n / f_s)``, with ``f`` snapped to the FFT grid
    ``f_s / N`` (see :func:`grid_frequency`; the INFO line gives the applied
    and the requested value), so the shift completes a whole number of cycles over the record
    and a periodic record stays periodic.

    Parameters
    ----------
    samples : array_like or Signal
        Input samples, time on the last axis.
    frequency : float
        Requested frequency shift in Hz; positive values move the spectrum
        up.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.  A value that disagrees with the Signal raises.

    Returns
    -------
    ndarray or Signal
        The shifted samples, complex, on the input's device.  The applied
        shift is ``grid_frequency(frequency, sampling_rate=fs, num_samples=N)``.
    """
    inp = SignalInput(samples, "shift_frequency()")
    x = inp.samples
    sampling_rate = inp.sampling_rate(sampling_rate)

    x, xp, _ = dispatch(x)

    # Axis -1 is time
    n = x.shape[-1]
    df = sampling_rate / n

    # Quantize offset to nearest bin to ensure phase continuity
    actual_offset = grid_frequency(
        frequency, sampling_rate=sampling_rate, num_samples=n
    )

    logger.info(
        "Shifting by %.3f Hz (requested %.3f Hz, grid step %.3f Hz).",
        actual_offset,
        frequency,
        df,
    )

    # x · exp(j 2π f t): the phase in float64, the rotation in the samples'
    # precision (one fused kernel for complex64 on the GPU).
    phase = (2.0 * np.pi * actual_offset / sampling_rate) * xp.arange(
        n, dtype=xp.float64
    )
    return inp.wrap(_derotate(x, -phase))


def add_pilot_tone(
    samples: S,
    *,
    frequency: float | Sequence[float],
    sampling_rate: float | None = None,
    power_ratio_db: float | Sequence[float] = -15.0,
    phase_init: float = 0.0,
    renormalize: bool = False,
) -> S:
    r"""Add a continuous-wave (CW) pilot tone to a baseband waveform.

    Adds ``a · exp(j (2π f_p n / f_s + φ_0))`` to the samples.  The tone
    acquires the same carrier frequency offset and phase noise as the data,
    so its phase at the receiver recovers both (see
    :class:`commkit.recovery.PilotTone`).

    Apply it to the pulse-shaped, oversampled waveform before the channel
    impairments, with the tone in a guard band:
    ``(1 + rolloff) / 2 · R_s < |f_p| < f_s / 2``.

    Parameters
    ----------
    samples : array_like or Signal
        Complex baseband samples, ``(N,)`` or ``(C, N)``.  The tone is added
        to every channel, scaled to that channel's power.
    frequency : float or sequence of float
        Requested tone frequency ``f_p`` in Hz, in ``(-f_s/2, f_s/2)``.  A
        scalar places the same tone on every channel; a sequence of length
        ``C`` places one tone per channel (channel ``c`` gets
        ``frequency[c]``), as for tone-based polarization demultiplexing
        (:func:`~commkit.equalization.estimate_polarization` with
        :class:`~commkit.equalization.PolarizationTones`).
        Each value is snapped to the FFT grid ``f_s/N`` (see Notes);
        :func:`grid_frequency` gives the applied value.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.  A value that disagrees with the Signal raises.
    power_ratio_db : float or sequence of float, default -15.0
        Pilot-to-signal power ratio (PSR) in dB, ``10·log10(P_tone /
        P_signal)``; typically -20 to -10 dB.  A scalar applies to every
        channel, a sequence of length ``C`` sets one PSR per channel.
    phase_init : float, default 0.0
        Initial tone phase ``φ_0`` in radians, common to all channels.  Acts as
        a known phase reference; it appears as a constant offset in the
        recovered phase and is absorbed by the usual post-CPR ambiguity
        resolution.
    renormalize : bool, default False
        Rescale each channel after adding the tone so that its mean power
        matches the input (keeping ``E[|x|²] = 1/sps``).  Otherwise the power
        rises by the factor ``1 + 10^(PSR/10)``.

    Returns
    -------
    ndarray or Signal
        Samples with the pilot tone added, same shape, dtype and device as
        the input.  The tones sit at
        ``grid_frequency(frequency, sampling_rate=fs, num_samples=N)``, not at
        the requested values; pass that to the receiver.

    Raises
    ------
    ValueError
        If any requested frequency lies outside ``(-fs/2, fs/2)``, if a
        per-channel sequence is given whose length does not equal ``C``, or
        if a real tone snapped to DC or Nyquist has no power at
        ``phase_init`` (``cos(phase_init) = 0``).

    Notes
    -----
    Each requested frequency is snapped to the nearest FFT bin ``f_s/N`` (the
    INFO line gives the applied value), so the tone completes a whole number of
    cycles per record and loops seamlessly on an AWG/DAC.  The snapping error
    is at most ``f_s/(2N)``.  The phase ramp is computed and wrapped in
    float64, so long records keep their phase accuracy in complex64.
    """
    inp = SignalInput(samples, "add_pilot_tone()")
    x = inp.samples
    sampling_rate = inp.sampling_rate(sampling_rate)

    x, xp, _ = dispatch(x)
    x, was_1d = as_2d(x, name="samples")
    C, N = x.shape

    # One host frequency per channel; a scalar frequency gives a scalar back.
    scalar_input = np.ndim(frequency) == 0
    if scalar_input:
        f_req = [float(cast(float, frequency))] * C
    else:
        f_req = [float(f) for f in cast(Sequence[float], frequency)]
        if len(f_req) != C:
            raise ValueError(
                f"frequency sequence has length {len(f_req)} but the signal has "
                f"C={C} channel(s); supply one frequency per channel."
            )

    nyq = sampling_rate / 2.0
    for f in f_req:
        if not (-nyq < f < nyq):
            raise ValueError(
                f"frequency={f} must lie in (-fs/2, fs/2) = (±{nyq:.3g}) Hz."
            )

    # Snap each tone to the FFT bin grid so it is buffer-periodic (loop-seamless
    # on an AWG/DAC), mirroring shift_frequency's quantization.
    df = sampling_rate / N
    actual = [
        float(grid_frequency(f, sampling_rate=sampling_rate, num_samples=N))
        for f in f_req
    ]
    for f_in, f_out in zip(f_req, actual):
        if abs(f_out - f_in) > 1e-12 * max(1.0, abs(f_in)):
            logger.debug(
                "add_pilot_tone: requested %.3f Hz quantized to %.3f Hz "
                "(grid step fs/N=%.3f Hz) for buffer-periodic "
                "(loop-seamless) playback.",
                f_in,
                f_out,
                df,
            )

    # Normalize ``power_ratio_db`` to a per-channel (C,) list, mirroring how
    # ``frequency`` is handled: a scalar broadcasts to every channel; a sequence
    # must supply exactly one PSR per channel.
    scalar_power = np.ndim(power_ratio_db) == 0
    if scalar_power:
        psr_req = [float(cast(float, power_ratio_db))] * C
    else:
        psr_req = [float(p) for p in cast(Sequence[float], power_ratio_db)]
        if len(psr_req) != C:
            raise ValueError(
                f"power_ratio_db sequence has length {len(psr_req)} but the signal "
                f"has C={C} channel(s); supply one PSR per channel."
            )

    is_complex = xp.iscomplexobj(x)
    if not is_complex:
        # A real tone is cos(phase): on the grid its power is 1/2 except at
        # DC (cos^2 phase_init) and Nyquist ((-1)^n cos phase_init).
        for f in actual:
            on_edge = f == 0.0 or abs(f) == nyq
            if on_edge and abs(np.cos(phase_init)) < 1e-6:
                raise ValueError(
                    f"a real tone at {f} Hz (frequency snapped to DC or "
                    f"Nyquist) with phase_init={phase_init} has no power."
                )

    # Per-channel phase ramp (C, N) in float64, wrapped by _phasor before the
    # trigonometry in the samples' precision (long ramps keep their accuracy).
    n = xp.arange(N, dtype=xp.float64)  # (N,)
    f_ch = xp.asarray(actual, dtype=xp.float64).reshape(C, 1)  # (C, 1)
    phase = 2.0 * np.pi * f_ch * n[None, :] / sampling_rate + phase_init  # (C, N)
    tone = _phasor(phase, np.result_type(x.dtype, np.complex64), xp)
    if not is_complex:
        tone = tone.real
    tone = tone.astype(x.dtype, copy=False)  # (C, N)

    # Per-channel signal power and the tone amplitude that realizes the PSR,
    # from the tone's own power (1 for a complex tone; 1/2 for a real one
    # off the band edges).
    p_signal = xp.mean(xp.abs(x) ** 2, axis=-1, keepdims=True)  # (C, 1) float
    psr_lin = (10.0 ** (xp.asarray(psr_req, dtype=xp.float64) / 10.0)).reshape(
        C, 1
    )  # (C, 1)
    if is_complex:
        p_tone = 1.0
    else:
        p_tone = xp.mean(tone.astype(xp.float64) ** 2, axis=-1, keepdims=True)
    amp = xp.sqrt(p_signal * psr_lin / p_tone)  # (C, 1)
    out = x + amp.astype(x.dtype) * tone  # (C, N)

    if renormalize:
        # Restore each channel to its original mean power (leave zero channels zero).
        p_out = xp.mean(xp.abs(out) ** 2, axis=-1, keepdims=True)  # (C, 1)
        safe = xp.where(p_out > 0, p_out, 1.0)
        scale = xp.where(p_out > 0, xp.sqrt(p_signal / safe), 1.0)
        out = out * scale.astype(x.dtype)

    f_log = f"{actual[0]:.3g} Hz" if scalar_input else f"{actual} Hz"
    psr_log = f"{psr_req[0]:.1f} dB" if scalar_power else f"{psr_req} dB"
    logger.info(
        "add_pilot_tone: f_p=%s, PSR=%s, phase_init=%.3g rad, "
        "renormalize=%s [C=%s, N=%s]",
        f_log,
        psr_log,
        phase_init,
        renormalize,
        C,
        N,
    )

    samples_out = restore_1d(was_1d, out)
    return inp.wrap(samples_out)


def welch_psd(
    samples: ArrayType | Signal,
    *,
    sampling_rate: float | None = None,
    nperseg: int = 256,
    detrend: str | bool | None = False,
    average: str | None = "mean",
    window: str | tuple[Any, ...] | Any = "hann",
    noverlap: int | None = None,
    nfft: int | None = None,
    scaling: str = "density",
    return_onesided: bool | None = None,
) -> tuple[ArrayType, ArrayType]:
    """Estimate the power spectral density (PSD) with Welch's method.

    Averaging the periodograms of overlapping, windowed segments gives a
    lower-variance estimate than one periodogram of the record.  The
    definitions are those of ``scipy.signal.welch``: segments start at
    sample 0 every ``nperseg - noverlap`` samples, as many as fit the
    record.  The segments are transformed in batches on the input's device,
    each periodogram in the input's precision, the mean accumulated in
    float64.

    Parameters
    ----------
    samples : array_like or Signal
        Input samples, ``(N,)`` or ``(C, N)``.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.  A value that disagrees with the Signal raises.
    nperseg : int, default 256
        Segment length in samples: longer segments resolve frequency more
        finely, at a higher variance (fewer segments to average).  A record
        shorter than ``nperseg`` is one segment of its own length, with a
        WARNING.
    detrend : str or bool or callable, default False
        How to detrend each segment (``"constant"``, ``"linear"``, ``False``
        for none, or a function of the segments, ``(..., nperseg)``).
    average : {"mean", "median"}, default "mean"
        How the segment periodograms are averaged; the median is more robust
        to transient outliers.
    window : str or tuple or array_like, default "hann"
        Window; a string or tuple is passed to ``scipy.signal.get_window``.
    noverlap : int, optional
        Samples of overlap between segments; ``None`` gives ``nperseg // 2``.
    nfft : int, optional
        FFT length, for zero-padded segments; ``None`` gives ``nperseg``.
    scaling : {"density", "spectrum"}, default "density"
        Power spectral density (units² per Hz) or power spectrum (units²).
    return_onesided : bool, optional
        One-sided spectrum (``0`` to ``f_s/2``), only for real input.
        ``None`` gives one-sided for real and two-sided for complex input.

    Returns
    -------
    f : ndarray
        Frequencies in Hz, ``(F,)``, ascending (a two-sided spectrum runs
        from ``-f_s/2``).
    Pxx : ndarray
        Linear PSD (or power spectrum), ``(F,)`` or ``(C, F)``, in the
        samples' squared units per Hz: samples are dimensionless, so this is
        not dBm/Hz (a function that needs absolute power takes it as a
        ``*_power_dbm`` argument).

    Raises
    ------
    ValueError
        If ``return_onesided=True`` for complex input, ``nperseg`` is not
        positive or differs from the length of an array ``window``,
        ``noverlap`` is not below ``nperseg``, ``nfft`` is below
        ``nperseg``, ``average``, ``scaling`` or ``detrend`` is unknown, or
        ``samples`` is empty.
    """
    inp = SignalInput(samples, "welch_psd()")
    x = inp.samples
    sampling_rate = inp.sampling_rate(sampling_rate)
    axis = -1

    x, xp, sp = dispatch(x)
    is_complex = xp.iscomplexobj(x)

    # scipy.signal.welch returns onesided by default for real, two-sided for complex
    # unless return_onesided is explicitly set.
    # Note: scipy's return_onesided argument serves to force one-sided for real data.
    # It cannot force one-sided for complex data (always raises error).
    # For complex data, it always returns two-sided (0 to fs).
    return_onesided, shift = _validate_and_shift(xp, is_complex, return_onesided, "PSD")

    f, Pxx = _welch(
        x,
        xp,
        sp,
        sampling_rate,
        window,
        nperseg,
        noverlap,
        nfft,
        detrend,
        return_onesided,
        scaling,
        average,
    )
    f, Pxx = shift(f, (Pxx, axis))
    return f, Pxx


# Spectrum elements per batch of Welch segments (64 MB of complex64).
_WELCH_ELEMENTS = 1 << 23


def _welch(
    x: ArrayType,
    xp: Any,
    sp: Any,
    fs: float,
    window: Any,
    nperseg: int,
    noverlap: int | None,
    nfft: int | None,
    detrend: Any,
    onesided: bool,
    scaling: str,
    average: str | None,
) -> tuple[ArrayType, ArrayType]:
    """Welch's estimate of ``x`` (``(N,)`` or ``(C, N)``), unshifted.

    ``scipy.signal.welch`` transforms one segment per FFT call, a Python
    loop over the segments; here the segments are a strided view,
    windowed and transformed in batches.
    """
    if not np.issubdtype(x.dtype, np.inexact):
        # Integer ADC codes: the PSD is in the float precision that holds
        # them (float32 up to 16 bits), not cast back to integers (zeros).
        x = x.astype(np.result_type(x.dtype, np.float32))
    n = x.shape[-1]
    real = x.real.dtype
    if isinstance(window, str | tuple):
        nperseg = require_int(nperseg, "nperseg", low=1)
        if 0 < n < nperseg:
            logger.warning(
                "welch_psd: nperseg=%s exceeds the record (%s samples); one "
                "segment of %s samples.",
                nperseg,
                n,
                n,
            )
            nperseg = n
        win = sp.signal.get_window(window, max(nperseg, 1))
    else:
        win = xp.asarray(window)
        if win.ndim != 1 or len(win) != nperseg:
            raise ValueError(
                f"window must be 1-D of length nperseg={nperseg}, got shape "
                f"{tuple(win.shape)}."
            )
    nfft = nperseg if nfft is None else int(nfft)
    if nfft < nperseg:
        raise ValueError(f"nfft={nfft} must be at least nperseg={nperseg}.")
    noverlap = nperseg // 2 if noverlap is None else int(noverlap)
    if not 0 <= noverlap < nperseg:
        raise ValueError(f"noverlap={noverlap} must lie in 0 .. nperseg - 1.")
    if scaling not in ("density", "spectrum"):
        raise ValueError(f"scaling must be 'density' or 'spectrum', got {scaling!r}.")
    if average not in ("mean", "median"):
        raise ValueError(f"average must be 'mean' or 'median', got {average!r}.")
    if detrend in (False, None):
        detrend_fn = None
    elif detrend == "constant":
        detrend_fn = lambda s: s - s.mean(axis=-1, keepdims=True)  # noqa: E731
    elif detrend == "linear":
        detrend_fn = lambda s: sp.signal.detrend(s, axis=-1, type="linear")  # noqa: E731
    elif callable(detrend):
        detrend_fn = detrend
    else:
        raise ValueError(
            f"detrend must be 'constant', 'linear', False or a function, got "
            f"{detrend!r}."
        )

    if n == 0:
        raise ValueError("welch_psd(): samples must be non-empty.")
    f = xp.fft.rfftfreq(nfft, 1 / fs) if onesided else xp.fft.fftfreq(nfft, 1 / fs)
    win = xp.asarray(win, dtype=np.float64)
    if scaling == "density":
        scale = 1.0 / (fs * float(xp.sum(win * win)))
    else:
        scale = 1.0 / float(xp.sum(win)) ** 2
    win = win.astype(real)

    x2, was_1d = as_2d(x, name="samples")
    num_ch = x2.shape[0]
    hop = nperseg - noverlap
    num_seg = (n - noverlap) // hop
    if num_seg < 1:
        raise ValueError(f"window of {nperseg} samples exceeds the record ({n}).")
    s0, s1 = x2.strides
    segments = xp.lib.stride_tricks.as_strided(  # a view, no copy
        x2, shape=(num_ch, num_seg, nperseg), strides=(s0, hop * s1, s1)
    )
    transform = _fft.rfft if onesided else _fft.fft
    batch = max(1, _WELCH_ELEMENTS // (num_ch * nfft))
    total = xp.zeros((num_ch, len(f)), dtype=np.float64)
    periodograms = []
    for k in range(0, num_seg, batch):
        seg = segments[:, k : k + batch]
        if detrend_fn is not None:
            seg = detrend_fn(seg).astype(x.dtype, copy=False)
        spec = transform(seg * win, n=nfft, axis=-1)
        p = spec.real**2 + spec.imag**2  # in the input's precision
        if average == "mean":
            total += xp.sum(p, axis=1, dtype=np.float64)
        else:
            periodograms.append(p)
    if average == "mean":
        pxx = total / num_seg
    else:
        p = xp.concatenate(periodograms, axis=1)
        pxx = xp.median(p, axis=1) / _median_bias(num_seg)
    pxx *= scale
    if onesided:
        pxx[:, 1 : -1 if nfft % 2 == 0 else None] *= 2
    return f, restore_1d(was_1d, pxx.astype(real))


def _median_bias(n: int) -> float:
    """Bias of the median of ``n`` periodograms against their mean
    (``scipy.signal``'s correction: Allen et al., Phys. Rev. D 85, 2012,
    Appendix B)."""
    ii_2 = 2 * np.arange(1.0, (n - 1) // 2 + 1)
    return float(1 + np.sum(1.0 / (ii_2 + 1) - 1.0 / ii_2))


@dataclass(frozen=True, eq=False)
class Spectrogram(_Record):
    """Result of :func:`spectrogram`.

    Attributes
    ----------
    frequencies : ndarray
        Frequencies in Hz, ``(F,)``, ascending (two-sided spectra are
        fftshifted).
    times : ndarray
        Segment center times in seconds, ``(T,)``.
    values : ndarray
        ``(F, T)`` or ``(C, F, T)``; power density, power, complex, magnitude
        or phase depending on ``mode``.
    """

    frequencies: ArrayType
    times: ArrayType
    values: ArrayType


def spectrogram(
    samples: ArrayType | Signal,
    *,
    sampling_rate: float | None = None,
    window: str | tuple[Any, ...] | Any = "hann",
    nperseg: int = 256,
    noverlap: int | None = None,
    nfft: int | None = None,
    detrend: str | bool | None = False,
    return_onesided: bool | None = None,
    scaling: str = "density",
    mode: str = "psd",
) -> Spectrogram:
    """Compute a spectrogram: the spectra of consecutive segments.

    ``scipy.signal.spectrogram`` on the input's device, with the frequency
    axis of a two-sided result in ascending order.

    Parameters
    ----------
    samples : array_like or Signal
        Input samples, ``(N,)`` or ``(C, N)``.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.  A value that disagrees with the Signal raises.
    window : str or tuple or array_like, default "hann"
        Window; a string or tuple is passed to ``scipy.signal.get_window``.
    nperseg : int, default 256
        Segment length in samples: longer segments resolve frequency more
        finely and time more coarsely.
    noverlap : int, optional
        Samples of overlap between segments; ``None`` gives ``nperseg // 8``
        (SciPy's default for spectrograms).
    nfft : int, optional
        FFT length, for zero-padded segments; ``None`` gives ``nperseg``.
    detrend : str or bool or callable, default False
        How to detrend each segment (``"constant"``, ``"linear"``, ``False``
        for none, or a function of the segments, ``(..., nperseg)``).
    return_onesided : bool, optional
        One-sided spectrum (``0`` to ``f_s/2``), only for real input.
        ``None`` gives one-sided for real and two-sided for complex input.
    scaling : {"density", "spectrum"}, default "density"
        Power spectral density (units² per Hz) or power spectrum (units²).
    mode : {"psd", "complex", "magnitude", "angle", "phase"}, default "psd"
        What ``values`` holds: power, the complex STFT, its magnitude, its
        wrapped angle or its unwrapped phase.

    Returns
    -------
    Spectrogram
        ``frequencies``, ``times`` and ``values``.

    Raises
    ------
    ValueError
        If ``return_onesided=True`` for complex input, or ``samples`` is
        empty.
    """
    inp = SignalInput(samples, "spectrogram()")
    x = inp.samples
    sampling_rate = inp.sampling_rate(sampling_rate)
    axis = -1

    x, xp, sp = dispatch(x)
    if x.shape[-1] == 0:
        raise ValueError("spectrogram(): samples must be non-empty.")
    is_complex = xp.iscomplexobj(x)

    return_onesided, shift = _validate_and_shift(
        xp, is_complex, return_onesided, "spectrogram"
    )

    f, t, Sxx = sp.signal.spectrogram(
        x,
        fs=sampling_rate,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=detrend,
        return_onesided=return_onesided,
        scaling=scaling,
        axis=axis,
        mode=mode,
    )

    # Sxx frequency axis is at position axis_pos in output
    axis_pos = axis % x.ndim
    f, Sxx = shift(f, (Sxx, axis_pos))
    return Spectrogram(frequencies=f, times=t, values=Sxx)
