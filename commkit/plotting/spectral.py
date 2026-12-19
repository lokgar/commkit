"""Power spectral density and spectrogram plots.

:func:`plot_psd` and :func:`plot_spectrogram`.
"""

import math
from typing import Any

import numpy as np

from .. import spectral
from .._array import require_finite
from .._constants import SPEED_OF_LIGHT
from ..backend import ArrayType, _to_host, dispatch, to_device
from ..core._signal_input import SignalInput
from ..core.signal import Signal
from ..logger import logger
from ..math import linear_to_db
from .theme import (
    _draw_channels,
    _finish,
    _guide,
    _set_eng_formatter,
)

__all__ = ["plot_psd", "plot_spectrogram"]

_GUIDE_3DB = "commkit-3db-guide"


def plot_psd(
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
    center_frequency: float | None = None,
    domain: str | None = None,
    x_axis: str = "frequency",
    relative: bool = False,
    annotations: bool = False,
    ax: Any | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    title: str | None = "Power Spectral Density",
    label: str | None = None,
    legend: bool | None = None,
    show: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any] | None:
    """Plot the power spectral density (PSD) of a signal, in dB.

    The Welch estimate of :func:`commkit.spectral.welch_psd`, against
    frequency (SI prefixes) or, for optical signals, wavelength.  ``(C, N)``
    input gets one panel per channel.  The level is ``10 log10`` of the PSD
    in the samples' squared units per Hz (samples are dimensionless), not
    dBm/Hz.

    Parameters
    ----------
    samples : array_like or Signal
        Input samples, ``(N,)`` or ``(C, N)``.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.
    nperseg, detrend, average, window, noverlap, nfft, scaling
        As for :func:`commkit.spectral.welch_psd`.
    center_frequency : float, optional
        Frequency added to the axis in Hz (the carrier of an RF or optical
        signal).  Taken from the Signal (a value that disagrees with it
        raises); 0 for arrays when not given.
    domain : {"DIG", "RF", "OPT"}, optional
        Signal domain.  Taken from the Signal (a value that disagrees with
        it raises); for arrays ``"DIG"`` without a ``center_frequency`` and
        ``"RF"`` with one.  A wavelength axis for a non-optical signal logs
        a warning.
    x_axis : {"frequency", "wavelength"}, default "frequency"
        Horizontal axis: frequency in Hz, or wavelength ``c / f`` in nm
        (which needs ``center_frequency``).
    relative : bool, default False
        Draw each spectrum relative to its peak, in dB (0 dB at the
        maximum), to compare shapes at different powers.
    annotations : bool, default False
        Draw a dashed line 3 dB below the peak, where it reads the 3 dB
        bandwidth, in the theme's accent color and once per level (shared
        by the overlays with ``relative``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; ``None`` creates a figure.
    xlim, ylim : tuple of float, optional
        Axis limits (frequency in Hz or wavelength in nm; PSD in dB).
    title : str or None, default "Power Spectral Density"
        Title of the figure; ``None`` for none.
    label : str, optional
        Label for the plotted spectrum, for comparisons on one axis.
    legend : bool, optional
        Show (``True``) or hide (``False``) the legend; ``None`` keeps the
        default, a legend only where the plot labels its parts.
    show : bool, default False
        Call ``plt.show()`` and return ``None``.
    **kwargs : Any
        Passed to ``ax.plot``.

    Returns
    -------
    (fig, ax) or None
        The figure and the Axes (an array of Axes for several panels);
        ``None`` with ``show=True``, which shows the figure instead.
    """
    if x_axis not in ("frequency", "wavelength"):
        raise ValueError(
            f"plot_psd(): x_axis must be 'frequency' or 'wavelength', got {x_axis!r}."
        )
    inp = SignalInput(samples, "plot_psd()")
    x = inp.samples
    sampling_rate = inp.sampling_rate(sampling_rate)
    center_frequency, domain = _resolve_band(inp, center_frequency, domain)
    logger.debug("Generating PSD plot (sampling_rate=%s Hz).", sampling_rate)
    x, _, _ = dispatch(x)

    def draw(ax: Any, row: Any, title: str | None) -> None:
        # Calculate PSD
        f, Pxx = spectral.welch_psd(
            row,
            sampling_rate=sampling_rate,
            nperseg=nperseg,
            detrend=detrend,
            average=average,
            window=window,
            noverlap=noverlap,
            nfft=nfft,
            scaling=scaling,
        )

        # Move to cpu for plotting
        f = to_device(f, "cpu")
        Pxx = to_device(Pxx, "cpu")

        # Apply center frequency shift
        f = f + center_frequency

        xlabel = "Frequency [Hz]"
        x_values = f

        if x_axis == "wavelength":
            if domain != "OPT":
                logger.warning(
                    "Wavelength plotting is typically used for optical signals."
                )

            c = SPEED_OF_LIGHT
            # Avoid division by zero
            # Convert frequency to wavelength: lambda = c / f
            # Result in nanometers (1e9)
            valid_indices = f > 0
            x_values = np.zeros_like(f)
            x_values[valid_indices] = (c / f[valid_indices]) * 1e9
            x_values[~valid_indices] = np.nan  # Handle non-positive frequencies

            xlabel = "Wavelength [nm]"
        else:
            xlabel = "Frequency [Hz]"

        # Add epsilon to avoid log(0) warnings
        level = linear_to_db(Pxx + 1e-20)
        if relative:
            level = level - np.max(level)
        ax.plot(x_values, level, label=label, **kwargs)
        if annotations:
            _guide(ax, float(np.max(level)) - 3.0, gid=_GUIDE_3DB)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(
            "Relative PSD [dB]"
            if relative
            else "PSD [dB/Hz]"
            if scaling == "density"
            else "Power [dB]"
        )
        if x_axis != "wavelength":
            _set_eng_formatter(ax, "x")
        if title is not None:
            ax.set_title(title)

    return _finish(
        _draw_channels(x, ax, title, draw), show, xlim=xlim, ylim=ylim, legend=legend
    )


def _resolve_band(
    inp: SignalInput[Any], center_frequency: float | None, domain: str | None
) -> tuple[float, str]:
    """The carrier and domain of the samples: the Signal's, or those given."""
    if inp.signal is not None:
        center_frequency = inp.center_frequency(center_frequency)
        if domain is not None:
            domain = _check_domain(domain)
        return center_frequency, inp.domain(domain)
    center_frequency = 0.0 if center_frequency is None else float(center_frequency)
    if domain is None:
        return center_frequency, "RF" if center_frequency else "DIG"
    domain = _check_domain(domain)
    if domain == "DIG" and center_frequency:
        raise ValueError(
            f"center_frequency={center_frequency!r} needs domain='RF' or 'OPT'; a "
            "digital ('DIG') signal has no carrier."
        )
    return center_frequency, domain


def _check_domain(domain: Any) -> str:
    if not isinstance(domain, str) or domain.upper() not in ("DIG", "RF", "OPT"):
        raise ValueError(f"domain must be 'DIG', 'RF' or 'OPT', got {domain!r}.")
    return domain.upper()


def plot_spectrogram(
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
    center_frequency: float | None = None,
    domain: str | None = None,
    relative: bool = False,
    dynamic_range_db: float | None = None,
    ax: Any | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    title: str | None = "Spectrogram",
    cmap: str | None = None,
    max_rows: int = 1000,
    show: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any] | None:
    """Plot the spectrogram of a signal, in dB.

    Frequency on the horizontal axis, time on the vertical one; ``(C, N)``
    input gets one panel per channel.

    Parameters
    ----------
    samples : array_like or Signal
        Input samples, ``(N,)`` or ``(C, N)``.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.
    window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, mode
        As for :func:`commkit.spectral.spectrogram`.
    center_frequency : float, optional
        Frequency added to the axis in Hz (the carrier of an RF or optical
        signal).  Taken from the Signal (a value that disagrees with it
        raises); 0 for arrays when not given.
    domain : {"DIG", "RF", "OPT"}, optional
        Signal domain, resolved as for :func:`plot_psd`; it only checks the
        ``center_frequency`` here.
    relative : bool, default False
        Draw the levels relative to the panel's peak, in dB (0 dB at the
        maximum).  Needs a dB ``mode`` (``"psd"``, ``"magnitude"``,
        ``"complex"``).
    dynamic_range_db : float, optional
        Show this many dB below the peak and clip what lies lower, so a few
        empty or deep cells do not stretch the color scale over the noise.
        Needs a dB ``mode``.  ``vmin`` or ``vmax`` in ``kwargs`` win.
        ``None`` scales the colors to the full range.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; ``None`` creates a figure.
    xlim : tuple of float, optional
        Frequency limits in Hz, ``center_frequency`` included; the data is
        cropped to them before drawing.
    ylim : tuple of float, optional
        Time limits in seconds; the data is cropped to them too.
    title : str or None, default "Spectrogram"
        Title of the figure; ``None`` for none.
    cmap : str, optional
        Colormap; ``None`` uses the theme's ``image.cmap``.
    max_rows : int, default 1000
        Time rows drawn.  A longer spectrogram is averaged over groups of
        ``k = ceil(rows / max_rows)`` consecutive segments on the data's
        device, in power for the dB modes (every ``k``-th segment for
        ``"angle"`` and ``"phase"``), so the image moved to the host has at
        most ``max_rows`` rows whatever the record length.  ``<= 0`` draws
        every segment.
    show : bool, default False
        Call ``plt.show()`` and return ``None``.
    **kwargs : Any
        Passed to ``ax.imshow`` (``ax.pcolormesh`` for a non-uniform grid).

    Returns
    -------
    (fig, ax) or None
        The figure and the Axes (an array of Axes for several panels);
        ``None`` with ``show=True``, which shows the figure instead.
    """
    in_db = mode in ("psd", "magnitude", "complex")
    if (relative or dynamic_range_db is not None) and not in_db:
        raise ValueError(
            f"plot_spectrogram(): relative and dynamic_range_db need a dB mode "
            f"('psd', 'magnitude', 'complex'), got mode={mode!r}"
        )
    if dynamic_range_db is not None:
        require_finite(
            dynamic_range_db, "plot_spectrogram(): dynamic_range_db", low=0.0
        )
    inp = SignalInput(samples, "plot_spectrogram()")
    x = inp.samples
    sampling_rate = inp.sampling_rate(sampling_rate)
    center_frequency, domain = _resolve_band(inp, center_frequency, domain)
    logger.debug("Generating spectrogram plot (sampling_rate=%s Hz).", sampling_rate)
    x, _, _ = dispatch(x)

    def draw(ax: Any, row: Any, title: str | None) -> None:
        # Calculate spectrogram
        spec = spectral.spectrogram(
            row,
            sampling_rate=sampling_rate,
            window=window,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            detrend=detrend,
            return_onesided=return_onesided,
            scaling=scaling,
            mode=mode,
        )

        # The frequency axis is small: bring it over to pick the crop.  The
        # time axis grows with the record but is the uniform STFT grid, so
        # its first two values place the crop; the values are cropped and
        # converted on the device and transferred once.
        f = _to_host(spec.frequencies)
        num_times = spec.times.shape[0]
        head = _to_host(spec.times[:2])
        t0 = float(head[0])
        dt0 = float(head[1] - head[0]) if num_times > 1 else 1.0
        Sxx, xp, _ = dispatch(spec.values)

        # Shift frequency axis first
        f_shifted = f + center_frequency

        # Masking frequency axis (xlim corresponds to frequency axis)
        f_start, f_end = 0, len(f_shifted)
        if xlim is not None:
            f_mask = (f_shifted >= xlim[0]) & (f_shifted <= xlim[1])
            f_indices = np.where(f_mask)[0]
            if len(f_indices) > 0:
                f_start, f_end = f_indices[0], f_indices[-1] + 1
            else:
                logger.warning(
                    "xlim (frequency) %s does not overlap with frequency range "
                    "[%.3f, %.3f]. Plotting whole frequency range.",
                    xlim,
                    f_shifted[0],
                    f_shifted[-1],
                )

        # Masking time axis (ylim corresponds to time axis)
        t_start, t_end = 0, num_times
        if ylim is not None:
            # The segments with ylim[0] <= t <= ylim[1] (a 1e-9 margin for
            # the rounding of the grid).
            lo = max(0, math.ceil((ylim[0] - t0) / dt0 - 1e-9))
            hi = min(num_times, math.floor((ylim[1] - t0) / dt0 + 1e-9) + 1)
            if lo < hi:
                t_start, t_end = lo, hi
            else:
                logger.warning(
                    "ylim (time) %s does not overlap with time range "
                    "[%.3f, %.3f]. Plotting whole time axis.",
                    ylim,
                    t0,
                    t0 + (num_times - 1) * dt0,
                )

        # Slice arrays for plotting performance
        f_plot = f_shifted[f_start:f_end]
        t_plot = t0 + dt0 * np.arange(t_start, t_end)
        Sxx_slice = Sxx[f_start:f_end, t_start:t_end]

        # Power for the dB modes; angles stay as they are.
        if mode == "psd":
            values = Sxx_slice
        elif mode in ("complex", "magnitude"):
            values = xp.abs(Sxx_slice) ** 2
        else:
            values = Sxx_slice
        rows = values.shape[1]
        if max_rows > 0 and rows > max_rows:
            # Groups of k segments on the device, so the image crossing to the
            # host is at most max_rows tall: power is averaged (the last group
            # may be partial), an angle has no mean, so every k-th is kept.
            k = -(-rows // max_rows)
            groups = -(-rows // k)
            if in_db:
                padded = xp.full((values.shape[0], groups * k), xp.nan, values.dtype)
                padded[:, :rows] = values
                values = xp.nanmean(padded.reshape(values.shape[0], groups, k), axis=-1)
            else:
                values = values[:, ::k]
            offset = (k - 1) / 2 if in_db else 0.0
            t_plot = t_plot[0] + (np.arange(groups) * k + offset) * dt0
        Sxx_plot = linear_to_db(values + 1e-20) if in_db else values
        # Time on the y-axis: (len(t_plot), len(f_plot)).
        image = _to_host(Sxx_plot.T)
        limits: dict[str, float] = {}
        if in_db and image.size:
            peak = float(np.max(image))
            if relative:
                image = image - peak
                peak = 0.0
            if dynamic_range_db is not None:
                limits = {"vmin": peak - dynamic_range_db, "vmax": peak}

        # The STFT grids are uniform, so an image with the cell edges as its
        # extent draws the same picture as pcolormesh, much faster.
        if _uniform(f_plot) and _uniform(t_plot):
            df = f_plot[1] - f_plot[0] if f_plot.size > 1 else 1.0
            dt = t_plot[1] - t_plot[0] if t_plot.size > 1 else 1.0
            extent = [
                f_plot[0] - df / 2,
                f_plot[-1] + df / 2,
                t_plot[0] - dt / 2,
                t_plot[-1] + dt / 2,
            ]
            imshow_kwargs: dict[str, Any] = {
                "origin": "lower",
                "aspect": "auto",
                "interpolation": "nearest",
                "extent": extent,
                "cmap": cmap,
                **limits,
            }
            imshow_kwargs.update(kwargs)
            mesh = ax.imshow(image, **imshow_kwargs)
        else:
            mesh = ax.pcolormesh(
                f_plot,
                t_plot,
                image,
                cmap=cmap,
                shading="auto",
                **{**limits, **kwargs},
            )
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("Time [s]")
        _set_eng_formatter(ax, "x")
        _set_eng_formatter(ax, "y")
        if title is not None:
            ax.set_title(title)

        # Add colorbar
        cbar = ax.figure.colorbar(mesh, ax=ax)
        if relative:
            cbar.set_label("Relative Level [dB]")
        elif mode == "psd":
            cbar.set_label("PSD [dB/Hz]")
        elif mode in ("complex", "magnitude"):
            cbar.set_label("Magnitude [dB]")
        elif mode in ("angle", "phase"):
            cbar.set_label("Phase [rad]")

    return _finish(_draw_channels(x, ax, title, draw), show)


def _uniform(axis: np.ndarray) -> bool:
    """True for an increasing, evenly spaced axis (or one with < 3 points)."""
    if axis.size < 3:
        return True
    step = np.diff(axis)
    return bool(np.all(step > 0) and np.allclose(step, step[0], rtol=1e-6))
