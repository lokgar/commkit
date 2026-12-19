"""Pilot-aided carrier-phase recovery.

:class:`PilotInterpolation` (known pilot symbols in the frame), :class:`PilotTone`
(one CW pilot tone) and :class:`PilotTones` (two or more tones, combined).
"""

import logging
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
lazy import cupyx.scipy.interpolate
lazy import scipy.interpolate
lazy from scipy.signal import get_window

from .. import _fft
from .._array import broadcast_channels, freeze_host, require_finite
from .._peaks import refine_tones
from .._value import _Value
from ..backend import ArrayType, dispatch, to_device
from ..frequency import correct_frequency_offset
from ..logger import logger
from ..math import _remove_linear_trend, db_to_linear, linear_to_db
from ._common import _Context
from .corrections import CycleSlip, _log_phase_summary, _repair_slips
from .estimates import PilotInterpolationEstimate, PilotToneEstimate, PilotTonesEstimate

__all__ = ["PilotInterpolation", "PilotTone", "PilotTones"]


@dataclass(frozen=True, eq=False)
class PilotInterpolation(_Value):
    """Phase from known pilot symbols, interpolated between pilots.

    The phase at each pilot is ``∠(r_k·s_k*)``; the pilot phases are
    unwrapped and interpolated over the whole record.  Single-carrier only.

    Parameters
    ----------
    indices : array_like of int
        Symbol indices of the pilots, strictly increasing, ``(P,)``.
    values : array_like
        Transmitted pilot symbols, ``(P,)`` shared or ``(C, P)`` per channel.
    interpolation : {"linear", "cubic"}, default "linear"
        ``"linear"`` holds the first and last pilot phase outside the pilot
        span; ``"cubic"`` is a natural cubic spline inside the span with the
        same constant hold outside.
    joint_channels : bool, default False
        MIMO: average ``r·s*`` coherently across channels before the angle
        (no wrap-around artifacts) and give every channel the one trajectory.
    cycle_slip : CycleSlip, optional
        Repair ``2π`` wraps in the unwrapped pilot phases (large pilot gaps)
        before interpolation.
    """

    indices: np.ndarray
    values: np.ndarray
    interpolation: Literal["linear", "cubic"] = "linear"
    joint_channels: bool = False
    cycle_slip: CycleSlip | None = None

    def __post_init__(self) -> None:
        indices = freeze_host(self, "indices", self.indices, np.intp)
        values = freeze_host(self, "values", self.values)
        if indices.ndim != 1 or indices.size < 1:
            raise ValueError("indices must be 1-D with at least one pilot.")
        if int(indices[0]) < 0:
            raise ValueError(f"indices must be non-negative, got {int(indices[0])}.")
        if np.any(np.diff(indices) <= 0):
            raise ValueError("indices must be strictly increasing.")
        if values.shape[-1] != indices.size or values.ndim not in (1, 2):
            raise ValueError(
                f"values must have shape (P,) or (C, P) with P={indices.size}, "
                f"got {values.shape}."
            )
        if self.interpolation not in ("linear", "cubic"):
            raise ValueError(
                f"Unknown interpolation method: {self.interpolation!r}. "
                "Choose 'linear' or 'cubic'."
            )
        if self.interpolation == "cubic" and indices.size < 2:
            raise ValueError(
                "PilotInterpolation with interpolation='cubic' requires at least 2 pilots."
            )

    @classmethod
    def from_frame(
        cls, frame: Any, *, include_preamble: bool = True, **options: Any
    ) -> PilotInterpolation:
        """Build the pilots of a ``SingleCarrierFrame``.

        For its symbols at one sample per symbol.

        Parameters
        ----------
        frame : SingleCarrierFrame
            A frame with pilots.
        include_preamble : bool, default True
            Count the indices from the frame start (the preamble's first
            symbol, as after ``correct_timing(mode="slice")``); ``False``
            counts from the end of the preamble.
        **options
            ``interpolation``, ``joint_channels``, ``cycle_slip``.

        Returns
        -------
        PilotInterpolation

        Raises
        ------
        ValueError
            If the frame has no pilots.
        """
        if frame.pilot_symbols is None:
            raise ValueError(
                "PilotInterpolation.from_frame(): the frame has no pilots."
            )
        indices = frame.pilot_indices(include_preamble=include_preamble)
        return cls(indices, np.asarray(frame.pilot_symbols), **options)


def _pilot_aided(
    symbols: ArrayType, method: PilotInterpolation, ctx: _Context
) -> PilotInterpolationEstimate:
    """Pilot-aided phase of ``(C, N)`` symbols."""
    symbols, xp, _ = dispatch(symbols)
    C, N = symbols.shape
    interpolation = method.interpolation

    pilot_indices_np = method.indices
    pilot_indices_xp = xp.asarray(pilot_indices_np, dtype=xp.float64)
    P = len(pilot_indices_np)
    if pilot_indices_np[-1] >= N:
        raise ValueError(
            f"Pilot index {int(pilot_indices_np[-1])} is outside the {N} symbols."
        )

    # Broadcast shared pilots (P,) -> (C, P) for all channels
    pilot_values_xp = broadcast_channels(
        xp.asarray(method.values), C, xp, name="pilot_values"
    )

    # Phase at each pilot position: angle(r_pilot · conj(s_pilot))
    r_pilots = symbols[:, pilot_indices_np]  # (C, P)

    joint = method.joint_channels and C > 1
    if joint:
        # Coherent complex averaging before angle() - avoids wrap-around artifacts
        # that arise from averaging phases directly (e.g. antipodal channels).
        z_joint = xp.mean(r_pilots * xp.conj(pilot_values_xp), axis=0)  # (P,)
        phi_pilots_u = xp.unwrap(xp.angle(z_joint).astype(xp.float64))[None, :]
    else:
        phi_pilots = xp.angle(r_pilots * xp.conj(pilot_values_xp))  # (C, P)
        # Unwrap along the pilot axis in float64 (cp.unwrap preserves input dtype;
        # casting before avoids precision loss in the discontinuity test for float32 input)
        phi_pilots_u = xp.unwrap(phi_pilots.astype(xp.float64), axis=-1)  # (C, P)
    # Correction quantum 2π: wrap-around errors of the unwrap at large gaps.
    spacing = (
        float(np.mean(np.diff(pilot_indices_np))) if pilot_indices_np.size > 1 else 1.0
    )
    phi_pilots_u = _repair_slips(phi_pilots_u, method.cycle_slip, 1, spacing)
    R = phi_pilots_u.shape[0]

    all_positions = xp.arange(N, dtype=xp.float64)
    phi_full = xp.empty((R, N), dtype=xp.float64)
    if interpolation == "linear":
        # xp.interp handles non-uniform pilot spacing natively and holds the
        # first/last pilot value outside the span.  1D-only: loop over rows.
        for ch in range(R):
            phi_full[ch] = xp.interp(all_positions, pilot_indices_xp, phi_pilots_u[ch])
    else:
        # CubicSpline is inherently per-channel (1D y input); loop is unavoidable.
        # Both scipy (CPU) and cupyx.scipy (GPU) share the same API.
        CubicSpline = (
            scipy.interpolate.CubicSpline
            if xp is np
            else cupyx.scipy.interpolate.CubicSpline
        )

        first_idx = int(pilot_indices_np[0])
        last_idx = int(pilot_indices_np[-1])
        for ch in range(R):
            phi_ch = phi_pilots_u[ch]  # already float64
            cs = CubicSpline(pilot_indices_xp, phi_ch, bc_type="natural")
            # Evaluate the spline only within the pilot span; constant-hold outside.
            phi_full[ch, first_idx : last_idx + 1] = cs(
                all_positions[first_idx : last_idx + 1]
            )
            if first_idx > 0:
                phi_full[ch, :first_idx] = phi_ch[0]
            if last_idx < N - 1:
                phi_full[ch, last_idx + 1 :] = phi_ch[-1]
    if joint:
        phi_full = xp.broadcast_to(phi_full, (C, N)).copy()
        phi_pilots_u = xp.broadcast_to(phi_pilots_u, (C, P)).copy()

    _log_phase_summary(
        phi_full,
        "CPR (pilot-aided, %s)",
        (interpolation,),
        "[P=%s pilots, C=%s]",
        (P, C),
    )
    return PilotInterpolationEstimate(
        value=phi_full, pilot_indices=pilot_indices_np, pilot_phase=phi_pilots_u
    )


@dataclass(frozen=True)
class _PilotPhasor:
    """A pilot tone isolated by :func:`_extract_pilot_phasor`.

    ``phasor`` is ``z(n) ≈ A·e^{jθ(n)}`` per channel with the nominal
    carrier removed, complex in the working precision, ``(C, N)``.
    ``f_centers`` is each channel's measured tone center in Hz; ``sig_power``
    the in-band tone power ``|A|²`` and ``noise_power`` the additive noise
    power ``σ²`` in the tracking window, in the units of ``mean(|z|²)`` (for
    SNR weights).  The three are host float64, ``(C,)``.
    """

    phasor: ArrayType
    f_centers: np.ndarray
    sig_power: np.ndarray
    noise_power: np.ndarray


def _extract_pilot_phasor(
    samples: ArrayType,
    sampling_rate: float,
    tone_frequency: float,
    bandwidth: float,
    xp: Any,
    search_band: float | None = None,
    refine_tone: bool = True,
    window: str | tuple[Any, ...] = "tukey",
    X: ArrayType | None = None,
) -> _PilotPhasor:
    """Isolate a CW pilot tone and return its phasor with the carrier removed.

    The shared core of ``PilotTone`` and ``PilotTones``: refine each
    channel's tone center, extract the tone with a zero-phase spectral window
    (FFT, window, IFFT, aligned with the samples), and remove the nominal
    carrier, so that a residual frequency offset remains as a slow phase
    ramp.

    Everything runs in the working precision of the samples (complex64 for
    complex64 input): the part that must be safe at ``±π`` is the float64
    angle before the unwrap, which the callers take, not the spectra.  The
    tone refinement reuses the extraction FFT (a log-parabolic fit on the
    device, one host transfer) instead of a zero-padded FFT of the record per
    channel, and the window and noise statistics touch only the
    ``O(bandwidth/df)`` occupied bins, not dense ``(C, N)`` arrays.

    Parameters
    ----------
    samples : ndarray
        Oversampled complex samples, ``(C, N)`` (the caller promotes SISO).
    sampling_rate : float
        Sampling rate in Hz.
    tone_frequency : float
        Nominal tone frequency in Hz.
    bandwidth : float
        Half-width of the extraction window in Hz.
    xp : module
        Array module of ``samples``.
    search_band : float, optional
        Half-width of the peak search in Hz; defaults to ``bandwidth``.
    refine_tone : bool, default True
        Center the window on the measured tone peak of each channel.
    window : str or tuple, default "tukey"
        Window over the passband, a ``scipy.signal.get_window`` spec.
    X : ndarray, optional
        ``_fft.fft(samples, axis=-1)`` in the working precision, ``(C, N)``.
        Pass it when several tones are extracted from one record, so the
        record is transformed once (``PilotTones``).

    Returns
    -------
    _PilotPhasor
        The phasor, the tone centers and the signal and noise powers.
    """

    C, N = samples.shape
    df = sampling_rate / N
    if search_band is None:
        search_band = bandwidth

    # 1) One FFT in working precision (nfft = N keeps the IFFT sample-aligned).
    if X is None:
        xw = (
            samples
            if samples.dtype == xp.complex128
            else samples.astype(xp.complex64, copy=False)
        )
        X = _fft.fft(xw, axis=-1)  # (C, N)
    real_dtype = xp.float64 if X.dtype == xp.complex128 else xp.float32

    # 2) Per-channel tone center.  Refinement absorbs a frequency offset that
    #    has dragged the tone away from nominal, so the window stays centered on
    #    it.  Runs on the shared spectrum - no extra FFTs, one host transfer.
    if refine_tone:
        f_centers = refine_tones(
            X,
            sampling_rate,
            [float(tone_frequency)] * C,
            search_band,
            rows=range(C),
        )
    else:
        f_centers = np.full(C, float(tone_frequency), dtype=np.float64)

    # 3) Zero-phase extraction window placed circularly at each channel's tone bin.
    half = int(bandwidth // df)  # bins from center to band edge
    n_win = 2 * half + 1
    # The passband and a guard band of its width on either side (the noise
    # floor) must fit in the record without wrapping onto each other.
    if 3 * n_win > N:
        raise ValueError(
            f"pilot tone bandwidth={bandwidth:g} Hz spans {n_win} bins, too many "
            f"for a record of {N} samples (at most {(N // 3 - 1) // 2 * df:g} Hz): "
            "narrow the bandwidth or pass a longer record."
        )
    try:
        win_cpu = np.asarray(get_window(window, n_win, fftbins=False), dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Invalid window {window!r}: {exc}. Pass any scipy.signal.get_window "
            "spec, e.g. 'tukey', ('tukey', 0.3), 'boxcar', ('gaussian', 50)."
        ) from exc
    k_centers = np.round(f_centers / df).astype(np.int64) % N  # (C,) center bins
    idx_np = (k_centers[:, None] + np.arange(-half, half + 1)[None, :]) % N
    idx = xp.asarray(idx_np)  # (C, n_win) circular in-band bins
    rows = xp.arange(C)[:, None]
    Xb = X[rows, idx]  # (C, n_win) gathered in-band spectrum

    # Per-channel in-band tone power and additive-noise power, via Parseval
    # (mean|z|² = ΣΣ|X·W|²/N²).  The noise floor is the median |X|² of a guard
    # band one window-width outside the passband (local, so a neighboring tone
    # on the other channel does not inflate it), over ln 2: the |X|² of
    # Gaussian noise are exponential, whose median is ln 2 times the mean.
    # Through the window the noise keeps ΣW² of the bins' floor (its
    # equivalent noise bandwidth).  Batched over channels on the gathered
    # bins only - no dense (C, N) window/power arrays, one transfer.
    win64 = xp.asarray(win_cpu)  # (n_win,) float64 on device
    pow_b = xp.abs(Xb).astype(xp.float64) ** 2  # (C, n_win)
    guard_off = np.arange(half + 1, half + 1 + n_win)
    guard_np = (
        np.concatenate(
            [
                (k_centers[:, None] + guard_off[None, :]),
                (k_centers[:, None] - guard_off),
            ],
            axis=1,
        )
        % N
    )  # (C, 2·n_win)
    pow_guard = xp.abs(X[rows, xp.asarray(guard_np)]).astype(xp.float64) ** 2
    floor_psd = xp.median(pow_guard, axis=-1) / np.log(2.0)  # (C,)
    noise_dev = floor_psd * (float(np.sum(win_cpu**2)) / (N * N))
    win_tot = xp.sum(pow_b * win64**2, axis=-1)  # (C,)
    sig_dev = xp.maximum(win_tot / (N * N) - noise_dev, 1e-30)
    stats = to_device(xp.stack([sig_dev, noise_dev]), "cpu")  # one transfer
    sig_power, noise_power = stats[0], stats[1]

    # 4) Windowed band -> time domain: scatter the weighted bins into an
    #    otherwise-zero spectrum (equivalent to the dense X·W, without the
    #    full-record multiply) and IFFT.
    Xw = xp.zeros((C, N), dtype=X.dtype)
    Xw[rows, idx] = Xb * win64.astype(real_dtype)[None, :]
    tone_t = _fft.ifft(Xw, axis=-1)  # (C, N) working precision

    # 5) Strip the *nominal* carrier so a residual frequency offset survives as
    #    a phase ramp - exact (non-quantized) complex mixing, same primitive
    #    the FOE correctors use (float64 phase ramp, wrapped, then cast to
    #    tone_t's working precision).
    phasor = correct_frequency_offset(
        tone_t, tone_frequency, sampling_rate=sampling_rate
    )

    return _PilotPhasor(phasor, f_centers, sig_power, noise_power)


@dataclass(frozen=True)
class PilotTone:
    r"""Common carrier phase from a continuous-wave pilot tone.

    The tone (see ``spectral.add_pilot_tone``) shares the data's oscillator
    and channel, so its phase is the common phase
    ``θ[n] = 2π·Δf·n/f_s + φ_PN[n] + φ_0``: frequency offset and phase noise
    together, with no decisions and no M-th power noise enhancement.  It is
    isolated with a zero-phase spectral window (FFT, window, IFFT), so the
    phase is not delayed against the samples.

    Works on the oversampled waveform before matched filtering (the tone
    sits in a guard band the matched filter removes).  Correct the same
    samples, then matched-filter, decimate and run any residual 1-SPS CPR.

    Parameters
    ----------
    frequency : float
        Nominal tone frequency f_p in Hz, in ``(-f_s/2, f_s/2)``.  The phase
        is referenced to this carrier.
    bandwidth : float
        Half-width B of the extraction window in Hz, the tracking
        bandwidth: above a few linewidths, below the tone-to-data guard.
    search_band : float, optional
        Half-width in Hz of the peak search when ``refine=True``; defaults
        to ``bandwidth``.  Keep it inside the guard so the data band never
        wins the search.
    refine : bool, default True
        Center the window on the measured per-channel tone peak (needed when
        a frequency offset can move the tone by more than B).
    window : str or tuple, default "tukey"
        Window over the passband, any ``scipy.signal.get_window`` spec.
    remove_frequency_offset : bool, default True
        Keep the linear phase ramp of a residual frequency offset in the
        estimate, so that the correction removes the offset and the phase
        noise together.  ``False`` subtracts the per-channel least-squares trend
        and leaves only the phase-noise fluctuation.
    joint_channels : bool, default False
        MIMO: sum the tone phasors across channels before the angle (shared
        LO) and give every channel the one trajectory.

    Notes
    -----
    Place the tone at ``|f_p| > (1+β)·R_s/2 + B`` and keep
    ``|f_p| + B < f_s/2``, with ``B`` at least 3 to 5 times the linewidth.
    """

    frequency: float
    bandwidth: float
    search_band: float | None = None
    refine: bool = True
    window: str | tuple[Any, ...] = "tukey"
    remove_frequency_offset: bool = True
    joint_channels: bool = False

    def __post_init__(self) -> None:
        require_finite(self.frequency, "frequency")
        require_finite(self.bandwidth, "bandwidth", low=0.0)
        if self.search_band is not None:
            require_finite(self.search_band, "search_band", low=0.0)


def _pilot_tone(
    samples: ArrayType, method: PilotTone, ctx: _Context
) -> PilotToneEstimate:
    """Pilot-tone phase of ``(C, N)`` samples."""
    sampling_rate = ctx.need_sampling_rate(method)
    tone_frequency = method.frequency
    bandwidth = method.bandwidth
    if not (-sampling_rate / 2.0 < tone_frequency < sampling_rate / 2.0):
        raise ValueError(f"tone frequency {tone_frequency} must lie in (-fs/2, fs/2).")

    samples, xp, _ = dispatch(samples)
    C, N = samples.shape

    df = sampling_rate / N
    if bandwidth < df:
        logger.debug(
            "CPR (pilot-tone): bandwidth=%.3g Hz is below the FFT "
            "resolution df=fs/N=%.3g Hz; the extraction window may capture "
            "too few bins. Increase bandwidth or the record length N.",
            bandwidth,
            df,
        )

    # Isolate the tone and strip the nominal carrier (shared core).
    tone = _extract_pilot_phasor(
        samples,
        sampling_rate,
        tone_frequency,
        bandwidth,
        xp,
        search_band=method.search_band,
        refine_tone=method.refine,
        window=method.window,
    )
    phasor, f_centers = tone.phasor, tone.f_centers

    # Phase extraction + unwrap in float64.
    joint = method.joint_channels and C > 1
    if joint:
        z_joint = xp.sum(phasor, axis=0)  # (N,) coherent sum
        theta_joint = xp.unwrap(xp.angle(z_joint).astype(xp.float64))  # (N,)
        theta = xp.broadcast_to(theta_joint[None, :], (C, N)).copy()
    else:
        theta = xp.unwrap(xp.angle(phasor).astype(xp.float64), axis=-1)  # (C, N)

    if not method.remove_frequency_offset:
        # Subtract the per-channel least-squares linear trend (residual FOE),
        # preserving the mean phase; leaves only the phase-noise fluctuation.
        theta, _ = _remove_linear_trend(theta)

    _log_phase_summary(
        theta,
        "CPR (pilot-tone, %s, %s)",
        (method.window, "joint" if joint else "independent"),
        "[f_p=%.3g Hz, B=%.3g Hz, refine=%s, remove_foe=%s, C=%s]",
        (tone_frequency, bandwidth, method.refine, method.remove_frequency_offset, C),
    )
    return PilotToneEstimate(
        value=theta,
        tone_frequencies=np.asarray(f_centers),
        method=method,
        sampling_rate=float(sampling_rate),
    )


def _lowpass_fft(
    z: ArrayType, sampling_rate: float, cutoff: float, xp: Any
) -> ArrayType:
    """Zero-phase brick-wall low-pass of a complex stream: FFT, mask, IFFT.

    Isolates the slow inter-tone differential phasor; zero phase, so the
    recovered ``δ(n)`` has no lag (it is far inside the passband anyway).
    """
    N = z.shape[-1]
    freqs = xp.fft.fftfreq(N, d=1.0 / sampling_rate)
    mask = (xp.abs(freqs) <= cutoff).astype(z.real.dtype)
    return _fft.ifft(_fft.fft(z, axis=-1) * mask, axis=-1)


@dataclass(frozen=True)
class PilotTones:
    r"""Common carrier phase from two or more pilot tones, combined by MRC.

    For a shared-laser dual-polarization link every pilot rides the same
    common phase φ[n]; combining K tones lowers the residual phase noise by
    up to √K over one tone.  The static inter-tone offset drifts over fiber
    (SOP rotation), so it is tracked: ``z_k·conj(z_0)`` cancels φ[n] and a
    narrow low-pass keeps the slow differential.  The combine is

        z_comb[n] = Σ_k z_k[n]·conj(c_k[n]) / σ_k²,
        c_k[n]    = LPF(z_k[n]·conj(z_0[n])),

    where ``conj(c_k)`` carries the magnitude weight and the de-rotation and
    ``σ_k²`` is the tone's noise power.  The reference is the strongest
    tone; a tone below the SNR or coherence gate is dropped, so a deep fade
    degrades gracefully to one tone.

    Like :class:`PilotTone`, works on the oversampled waveform before
    matched filtering, best after polarization demultiplexing.

    Parameters
    ----------
    frequencies : sequence of float
        Nominal tone frequencies in Hz (K values).
    bandwidth : float
        Half-width of each tone's extraction window in Hz.
    differential_bandwidth : float, default 5e3
        Low-pass cutoff in Hz of the inter-tone differential: above the SOP
        drift rate and far below the phase-noise band.
    search_band : float, optional
        Peak-search half-width in Hz; defaults to ``bandwidth``.
    per_tone_channel : sequence of int, optional
        Channel each tone is read from after demultiplexing (e.g.
        ``(0, 1)``).  ``None`` sums each tone across channels.
    snr_gate_db : float, default 3.0
        A non-reference tone below this in-band SNR is dropped.
    coherence_gate : float, default 0.3
        A non-reference tone whose differential coherence
        ``mean|c_k| / √(S_k·S_ref)`` is below this is dropped.
    refine, window
        As for :class:`PilotTone`.
    """

    frequencies: tuple[float, ...]
    bandwidth: float
    differential_bandwidth: float = 5e3
    search_band: float | None = None
    per_tone_channel: tuple[int, ...] | None = None
    snr_gate_db: float = 3.0
    coherence_gate: float = 0.3
    refine: bool = True
    window: str | tuple[Any, ...] = "tukey"

    def __post_init__(self) -> None:
        frequencies = tuple(float(f) for f in self.frequencies)
        object.__setattr__(self, "frequencies", frequencies)
        if len(frequencies) < 1:
            raise ValueError("frequencies must contain at least one frequency.")
        require_finite(self.bandwidth, "bandwidth", low=0.0)
        if self.per_tone_channel is not None:
            channels = tuple(int(c) for c in self.per_tone_channel)
            object.__setattr__(self, "per_tone_channel", channels)
            if len(channels) != len(frequencies):
                raise ValueError(
                    "per_tone_channel must have one entry per tone (len "
                    f"{len(frequencies)}), got {len(channels)}."
                )


def _pilot_tones(
    samples: ArrayType, method: PilotTones, ctx: _Context
) -> PilotTonesEstimate:
    """MRC pilot-tones phase of ``(C, N)`` samples."""
    sampling_rate = ctx.need_sampling_rate(method)
    tone_frequencies = list(method.frequencies)
    bandwidth = method.bandwidth
    differential_bandwidth = method.differential_bandwidth
    per_tone_channel = method.per_tone_channel
    K = len(tone_frequencies)

    samples, xp, _ = dispatch(samples)
    C, N = samples.shape

    # 1) Validate tone frequencies and channel assignments before FFT work.
    for f_k in tone_frequencies:
        if not (-sampling_rate / 2.0 < f_k < sampling_rate / 2.0):
            raise ValueError(
                f"PilotTones: tone frequency {f_k} Hz is outside "
                f"(-fs/2, fs/2) = ({-sampling_rate / 2.0}, {sampling_rate / 2.0}) Hz."
            )
    if per_tone_channel is not None:
        for k, ch in enumerate(per_tone_channel):
            if not (0 <= int(ch) < C):
                raise ValueError(
                    f"PilotTones: per_tone_channel[{k}]={ch} is out of range "
                    f"for {C} channel(s)."
                )
    require_finite(
        differential_bandwidth, "PilotTones: differential_bandwidth", low=0.0
    )
    if method.search_band is not None:
        require_finite(method.search_band, "PilotTones: search_band", low=0.0)

    # 2) Extract each tone's scalar phasor stream z_k(n) and its (S_k, σ_k²).
    # One shared working-precision FFT of the record serves every tone's
    # refinement and extraction (K windowed IFFTs remain, nothing else scales
    # with K·N).
    xw = (
        samples
        if samples.dtype == xp.complex128
        else samples.astype(xp.complex64, copy=False)
    )
    X = _fft.fft(xw, axis=-1)  # (C, N)
    z_tones, sig, noise, f_centers = [], [], [], []
    for k, f_k in enumerate(tone_frequencies):
        tone = _extract_pilot_phasor(
            samples,
            sampling_rate,
            f_k,
            bandwidth,
            xp,
            search_band=method.search_band,
            refine_tone=method.refine,
            window=method.window,
            X=X,
        )
        ph, s_c, n_c = tone.phasor, tone.sig_power, tone.noise_power
        if per_tone_channel is None:
            # Joint across channels (pre-demux): each channel sees the tone
            # through its own channel phase, so rotate every channel onto
            # the strongest one before the sum, which could cancel otherwise.
            # The product with the strongest channel removes the common phase
            # noise and keeps that static phase.
            strongest = int(np.argmax(s_c))
            lag = xp.sum(ph * xp.conj(ph[strongest]), axis=-1)  # (C,)
            align = xp.conj(lag) / xp.maximum(xp.abs(lag), 1e-30)
            z_k = xp.sum(ph * align.astype(ph.dtype)[:, None], axis=0)
            s_k, n_k = float(np.sum(s_c)), float(np.sum(n_c))
        else:
            ch = int(per_tone_channel[k])
            z_k, s_k, n_k = ph[ch], float(s_c[ch]), float(n_c[ch])
        z_tones.append(z_k)
        sig.append(s_k)
        noise.append(max(n_k, 1e-30))
        f_centers.append(tone.f_centers)

    # 2) Reference = highest-SNR tone; build the slow differential phasors c_k.
    snr = np.array([s / nz for s, nz in zip(sig, noise)], dtype=np.float64)
    ref = int(np.argmax(snr))
    z_ref = z_tones[ref]
    snr_gate = db_to_linear(method.snr_gate_db)

    z_comb = xp.zeros(N, dtype=z_ref.dtype)
    # Build every tone's slow differential phasor c_k first, then batch the
    # coherence reductions into a single host transfer (no per-tone sync).
    c_tones: list[Any] = []
    coh_nums: list[Any] = []
    for k in range(K):
        if k == ref:
            # Self-product: LPF(|z|²) ≈ |A|² + σ²; subtract the floor so the
            # reference weight is the true |A|² (its phase is 0 => no de-rotation).
            c_k = _lowpass_fft(
                (xp.abs(z_ref) ** 2).astype(z_ref.dtype),
                sampling_rate,
                differential_bandwidth,
                xp,
            )
            c_k = xp.clip(xp.real(c_k) - noise[ref], 1e-30, None).astype(z_ref.dtype)
            c_tones.append(c_k)
        else:
            # Cross-product: the two tones' noises are independent => the LPF
            # rejects them, so c_k ≈ A_k A_0* - carries |A_k||A_0| and e^{jδ_k}.
            c_k = _lowpass_fft(
                z_tones[k] * xp.conj(z_ref),
                sampling_rate,
                differential_bandwidth,
                xp,
            )
            c_tones.append(c_k)
            coh_nums.append(xp.mean(xp.abs(c_k)))
    coh_nums_host = (
        to_device(xp.stack(coh_nums), "cpu").astype(np.float64)
        if coh_nums
        else np.empty(0, dtype=np.float64)
    )
    coh_idx = 0
    delta, used = [], []
    for k in range(K):
        c_k = c_tones[k]
        if k != ref:
            coh = float(coh_nums_host[coh_idx]) / np.sqrt(max(sig[k] * sig[ref], 1e-30))
            coh_idx += 1
            if snr[k] < snr_gate or coh < method.coherence_gate:
                logger.info(
                    "CPR (pilot-tones): tone %s dropped (SNR=%.1f dB, coherence=%.2f).",
                    k,
                    linear_to_db(snr[k]),
                    coh,
                )
                delta.append(xp.angle(c_k).astype(xp.float64))
                continue
        # MRC weight 1/σ_k², relative to the smallest σ² so a noiseless tone
        # (σ² floored at 1e-30) cannot overflow complex64.
        contrib = z_tones[k] * xp.conj(c_k)
        contrib *= min(noise) / noise[k]
        z_comb += contrib
        used.append(k)
        delta.append(xp.angle(c_k).astype(xp.float64))

    # 3) Common phase = angle of the combined phasor, unwrapped in float64.
    phi = xp.unwrap(xp.angle(z_comb).astype(xp.float64))  # (N,)
    phi_full = xp.broadcast_to(phi[None, :], (C, N)).copy()

    # Host copy of phi is needed only for the INFO summary; skip the transfer
    # otherwise (phi_full drives the correction).
    if logger.isEnabledFor(logging.INFO):
        phi_np = to_device(phi, "cpu")
        logger.info(
            "CPR (pilot-tones, MRC): phase std=%.2f°, [K=%s, used=%s, "
            "ref=%s, B=%.3g Hz, diff_B=%.3g Hz, C=%s]",
            float(np.std(phi_np)) * 180 / np.pi,
            K,
            used,
            ref,
            bandwidth,
            differential_bandwidth,
            C,
        )

    return PilotTonesEstimate(
        value=phi_full,
        tone_frequencies=np.stack([np.asarray(fc) for fc in f_centers], axis=-1),
        method=method,
        sampling_rate=float(sampling_rate),
        tone_snr_db=linear_to_db(snr),
        differential_phase=xp.stack(delta),
        reference_tone=ref,
        used_tones=tuple(used),
    )
