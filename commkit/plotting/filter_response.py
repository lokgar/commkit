"""Filter responses: :func:`plot_filter_response`.

Plots the impulse, step, magnitude, phase and group-delay responses of a
filter in any of the forms the library designs: FIR taps
(``RRC(0.1).taps(sps)``, :func:`~commkit.filtering.fir_taps`, ...), a
``(b, a)`` transfer function, or second-order sections
(:func:`commkit.filtering.butterworth_sos` and the other ``*_sos`` designs).
The responses come from :func:`~commkit.filtering.filter_response`,
:func:`~commkit.filtering.impulse_response` and
:func:`~commkit.filtering.step_response`.

Units: seconds and hertz with a ``sampling_rate``; symbol periods and
symbol rates with ``sps`` alone; samples and cycles per sample with
neither.

Time reference: an FIR filter is drawn as :func:`~commkit.filtering.fir_filter`
applies it.  By default that is aligned on tap ``(L - 1) // 2``: the time axes
start at ``-(L - 1) // 2`` and the phase and group delay are measured from that
tap, so a linear-phase filter of odd length has zero group delay.
``causal=True`` gives the causal convolution, with its delay of
``(L - 1) // 2`` samples.  IIR filters are always causal.

``relative=True`` removes the taps' arbitrary scale for comparisons: the
impulse response relative to its peak magnitude, the step response and the
magnitude relative to the filter's peak gain (0 dB at the maximum of
``|H(f)|`` on the plotted grid, which also holds for high-pass and
band-pass filters, whose DC gain is zero). Phase and group delay do not
depend on a positive gain and are drawn unchanged.

The phase is continuous: the jumps of π where the amplitude changes sign
(at the stopband zeros of a linear-phase filter) are not drawn, as the
group delay, ``-dφ/dω``, does not see them either.

Autoscaled frequency panels span at least 0.1 dB, 0.01 rad or 0.01 samples,
so a flat response (a linear-phase filter's group delay, an all-pass
magnitude) draws as a flat line instead of its rounding.
"""

from dataclasses import dataclass
from typing import Any

import matplotlib.ticker as ticker
import numpy as np

from .._array import require_finite, require_int
from ..backend import dispatch, to_device
from ..filtering import filter_response, impulse_response, step_response
from .theme import _finish, _guide, _panel_grid, _select, _set_eng_formatter

__all__ = ["plot_filter_response"]

_GUIDE_3DB = "commkit-3db-guide"
_GUIDE_NYQUIST = "commkit-nyquist-guide"
_GUIDE_FINAL = "commkit-final-value-guide"
_SYMBOL_INSTANTS = "commkit-symbol-instants"


def plot_filter_response(
    system: Any,
    *,
    sps: float | None = None,
    sampling_rate: float | None = None,
    causal: bool = False,
    ax: Any | None = None,
    num_impulse_samples: int | None = None,
    quantity: str | None = None,
    nfft: int = 2048,
    frequencies: Any | None = None,
    relative: bool = False,
    annotations: bool = False,
    label: str | None = None,
    legend: bool | None = None,
    title: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    show: bool = False,
) -> tuple[Any, Any] | None:
    """Plot a digital filter's response.

    Parameters
    ----------
    system : array_like or (b, a) tuple
        FIR taps, second-order sections, or transfer coefficients.
    sps : float, optional
        Samples per symbol.  Without a sampling rate, time and group delay
        are in symbol periods and frequency in symbol rates; with one, it
        only places the symbol guides of ``annotations``.  ``None`` counts
        samples and cycles per sample.
    sampling_rate : float, optional
        Sampling rate in Hz, for time in seconds and frequency in hertz.
    causal : bool, default False
        Draw an FIR filter as ``fir_filter(..., causal=causal)`` applies it:
        aligned on tap ``(L - 1) // 2`` by default, the time axes starting
        at ``-(L - 1) // 2`` and the phase and group delay measured from
        that tap; ``True`` for the causal convolution from tap 0.  IIR
        filters are always causal.
    ax : matplotlib.axes.Axes or array_like of Axes, optional
        One axis for a selected quantity; four for the default dashboard.
    num_impulse_samples : int, optional
        Number of samples for impulse and step plots. ``None`` derives the
        length from the filter: all taps for an FIR impulse response, the
        taps plus a settling margin for an FIR step response, and the decay
        of the slowest pole for an IIR filter. An explicit integer is always
        honoured, counted from tap 0.
    quantity : {"impulse", "step", "magnitude", "phase", "group_delay"}, optional
        A single response to plot. ``None`` plots the four-panel dashboard.
    nfft : int, default 2048
        Number of points in the frequency response, from DC to Nyquist for
        real coefficients and over ``[-fs/2, fs/2)`` for complex ones (see
        :func:`~commkit.filtering.filter_response`).
    frequencies : array_like, optional
        Frequency grid on the system's device, in Hz with a sampling rate,
        otherwise in cycles per sample. ``None`` uses the uniform
        ``nfft``-point grid.
    relative : bool, default False
        Draw the impulse response relative to its peak magnitude, and the
        step response and magnitude relative to the peak gain, the maximum
        of ``|H(f)|`` on the frequency grid, so that the magnitude peaks at
        0 dB. Phase and group delay are unchanged. An all-zero filter stays
        zero.
    annotations : bool, default False
        Draw guides, dashed in the theme's accent color and once per place
        on an axis: on the magnitude, a line 3 dB below its peak (at -3 dB
        with ``relative``, shared by the overlays) and, with ``sps``, one at
        half the symbol rate, the Nyquist frequency of the symbols, about
        which a Nyquist pulse's spectrum is symmetric (an RC is at -6 dB
        there, an RRC at -3 dB); on the impulse response, with an integer
        ``sps`` above 1, markers in the curve's color at the symbol instants,
        every ``sps`` samples from the centre tap of an FIR filter (from tap
        0 for an IIR filter), where a Nyquist pulse has its zero crossings;
        on the step response, a line at its final value. ``False`` leaves
        only the responses.
    label : str, optional
        Label for the plotted response, for comparisons on the same axes.
    legend : bool, optional
        Show (``True``) or hide (``False``) the legend; ``None`` keeps the
        default, a legend only where the plot labels its parts.
    title : str, optional
        Title for a single selected quantity; ``None`` uses its default title.
    xlim, ylim : tuple of float, optional
        Limits for a single selected quantity, in the displayed axis units.
    show : bool, default False
        Show the figure and return ``None``.

    Returns
    -------
    (fig, ax) or None
        Figure and one axis for a selected quantity, or four axes for the
        default dashboard; ``None`` with ``show=True``.
    """
    _select(
        quantity,
        ("impulse", "step", "magnitude", "phase", "group_delay"),
        title=title,
        xlim=xlim,
        ylim=ylim,
    )
    if sps is not None:
        require_finite(sps, "plot_filter_response(): sps", low=0.0)
    if num_impulse_samples is not None:
        require_int(num_impulse_samples, "num_impulse_samples", low=1)
    if quantity is None:
        selected: tuple[str, ...] = ("impulse", "magnitude", "phase", "group_delay")
        fig, grid = _panel_grid(ax, 2, 2)
    else:
        selected = (quantity,)
        fig, grid = _panel_grid(ax, 1, 1)
    axes = list(grid.flat)

    if isinstance(system, tuple):
        is_fir = dispatch(system[1])[0].size == 1
        num_taps = dispatch(system[0])[0].size
    else:
        coefficients = dispatch(system)[0]
        is_fir = coefficients.ndim == 1
        num_taps = coefficients.shape[-1]
    centre = (num_taps - 1) // 2 if is_fir else 0  # the pulse's centre tap
    units = _Units(
        sampling_rate=sampling_rate,
        sps=sps,
        centre=centre,
        origin=0 if causal or not is_fir else centre,  # sample drawn at t = 0
    )

    response = None
    gain = 1.0  # divides the step response and the magnitude
    if any(q in selected for q in ("magnitude", "phase", "group_delay")) or (
        relative and "step" in selected
    ):
        response = filter_response(
            system, nfft=nfft, sampling_rate=sampling_rate, frequencies=frequencies
        )
        if relative:
            xp = dispatch(response.response)[1]
            peak = float(xp.max(xp.abs(response.response)))
            gain = peak if peak > 0 else 1.0
    style = _Style(label=label, relative=relative, annotations=annotations)
    for q, axis in zip(selected, axes, strict=True):
        if q in ("impulse", "step"):
            y = (
                impulse_response(system, num_samples=num_impulse_samples)
                if q == "impulse"
                else step_response(system, num_samples=num_impulse_samples)
            )
            default_title, is_complex = _time_panel(
                axis, q, to_device(y, "cpu"), units, gain=gain, style=style
            )
        else:
            assert response is not None
            default_title, is_complex = _frequency_panel(
                axis, q, response, units, gain=gain, fit=quantity is None, style=style
            )
        axis.set_title(title if title is not None else default_title)
        if legend is None and is_complex:
            axis.legend()
    return _finish(
        (fig, tuple(axes) if quantity is None else axes[0]),
        show,
        xlim=xlim,
        ylim=ylim,
        legend=legend,
    )


@dataclass(frozen=True)
class _Units:
    """Axis units and time reference of :func:`plot_filter_response`.

    Seconds and hertz with a sampling rate, symbol periods and symbol rates
    with ``sps`` alone, samples and cycles per sample with neither.
    """

    sampling_rate: float | None
    sps: float | None
    centre: int  # the pulse's centre tap
    origin: int  # the sample drawn at t = 0

    @property
    def per_sample(self) -> float:
        """Samples per displayed time unit (seconds, symbol periods, samples)."""
        if self.sampling_rate is not None:
            return self.sampling_rate
        return self.sps or 1.0

    @property
    def freq_scale(self) -> float:
        """Displayed frequency unit per hertz or cycle per sample."""
        return 1.0 if self.sampling_rate is not None else (self.sps or 1.0)

    def label(self, seconds: str, symbols: str, samples: str) -> str:
        """The one of the three labels that matches the units."""
        if self.sampling_rate is not None:
            return seconds
        return symbols if self.sps is not None else samples


@dataclass(frozen=True)
class _Style:
    """The caller's ``label``, ``relative`` and ``annotations``."""

    label: str | None
    relative: bool
    annotations: bool


def _time_panel(
    axis: Any,
    q: str,
    y: np.ndarray,
    units: _Units,
    *,
    gain: float,
    style: _Style,
) -> tuple[str, bool]:
    """Draw the impulse or step response ``y`` (host); return the default
    title and whether ``y`` is complex (drawn as I and Q)."""
    count = y.size
    n = np.arange(count)
    t = (n - units.origin) / units.per_sample
    if style.relative and q == "impulse":
        peak = float(np.max(np.abs(y)))
        y = y / peak if peak > 0 else y
    elif q == "step":
        y = y / gain
    is_complex = bool(np.iscomplexobj(y))
    parts = (
        [(y.real, f"{style.label} I" if style.label else "Real"),
         (y.imag, f"{style.label} Q" if style.label else "Imag")]
        if is_complex
        else [(y, style.label)]
    )  # fmt: skip
    for part, part_label in parts:
        (line,) = axis.plot(t, part, label=part_label)
        if style.annotations and q == "impulse":
            _mark_symbol_instants(axis, t, part, n, units.centre, units.sps, line)
        elif style.annotations and q == "step":
            _guide(axis, float(part[-1]), gid=_GUIDE_FINAL)
    axis.set_xlabel(units.label("Time [s]", "Time [Symbol Periods]", "Time [Samples]"))
    axis.set_ylabel("Relative Amplitude" if style.relative else "Amplitude")
    if units.sampling_rate is not None:
        _set_eng_formatter(axis, "x")
    elif count > 1 and t[-1] - t[0] >= 2:
        axis.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    title = "Impulse Response" if q == "impulse" else "Step Response"
    return title, is_complex


def _frequency_panel(
    axis: Any,
    q: str,
    response: Any,
    units: _Units,
    *,
    gain: float,
    fit: bool,
    style: _Style,
) -> tuple[str, bool]:
    """Draw the magnitude, phase or group delay of ``response``; return the
    default title and ``False`` (never complex).  ``fit`` sets the x-limits
    to the frequency grid."""
    fs = units.sampling_rate
    f_host = to_device(response.frequencies, "cpu")
    h = to_device(response.response, "cpu")
    if q == "magnitude":
        y = 20 * np.log10(np.abs(h) / gain + 1e-12)
        ylabel = "Relative Magnitude [dB]" if style.relative else "Magnitude [dB]"
        title = "Frequency Response (Magnitude)"
    elif q == "phase":
        # Cycles per sample, for the phase of the time reference.
        f_cycles = f_host / fs if fs is not None else f_host
        aligned = h * np.exp(2j * np.pi * units.origin * f_cycles)
        # Unwrapping twice the phase and halving it removes the jumps of π
        # where the amplitude changes sign (the stopband zeros of a
        # linear-phase filter), which np.unwrap would turn up or down by
        # rounding; true wraps of 2π go as well.
        y = np.unwrap(2 * np.angle(aligned).astype(np.float64)) / 2
        ylabel, title = "Phase [rad]", "Frequency Response (Phase)"
    else:
        delay = to_device(response.group_delay, "cpu").astype(np.float64)
        # Seconds with a sampling rate, otherwise samples.
        y = delay - units.origin / (fs or 1.0)
        if fs is None:
            y = y / (units.sps or 1.0)
        ylabel = units.label(
            "Group Delay [s]", "Group Delay [Symbol Periods]", "Group Delay [Samples]"
        )
        title = "Group Delay"
    x = f_host * units.freq_scale
    axis.plot(x, y, label=style.label)
    # One sample in the displayed delay unit.
    floor = {"magnitude": 0.1, "phase": 0.01}.get(q, 0.01 / units.per_sample)
    _span_floor(axis, x, y, floor)
    if style.annotations and q == "magnitude":
        _guide(axis, float(np.max(y)) - 3.0, gid=_GUIDE_3DB)
        if units.sps is not None:
            half_rate = fs / (2 * units.sps) if fs is not None else 0.5
            for edge in (-half_rate, half_rate):
                if x[0] <= edge <= x[-1]:
                    _guide(axis, edge, gid=_GUIDE_NYQUIST, vertical=True)
    if fit:
        axis.set_xlim(x[0], x[-1])
    axis.set_xlabel(
        units.label(
            "Frequency [Hz]", "Frequency [Symbol Rates]", "Frequency [Cycles/Sample]"
        )
    )
    axis.set_ylabel(ylabel)
    if fs is not None:
        _set_eng_formatter(axis, "x")
        if q == "group_delay":
            _set_eng_formatter(axis, "y")
    return title, False


def _mark_symbol_instants(
    axis: Any,
    t: np.ndarray,
    y: np.ndarray,
    n: np.ndarray,
    centre: int,
    sps: float | None,
    line: Any,
) -> None:
    """Markers on the samples ``centre + k * sps`` of an impulse response,
    in ``line``'s color; nothing unless ``sps`` is an integer above 1."""
    if sps is None or sps <= 1 or float(sps) != int(sps):
        return
    on = (n - centre) % int(sps) == 0
    axis.plot(
        t[on],
        y[on],
        "o",
        color=line.get_color(),
        linestyle="none",
        gid=_SYMBOL_INSTANTS,
    )


def _span_floor(axis: Any, x: np.ndarray, y: np.ndarray, floor: float) -> None:
    """Widen the data limits of ``axis`` to at least ``floor`` around ``y``.

    Autoscaling a curve that is flat up to rounding (a constant group delay,
    an all-pass magnitude) would zoom into the rounding.  The extra extent
    goes into the data limits, so it holds through later overlays and
    redraws, and an explicit ``ylim`` still wins.
    """
    finite = y[np.isfinite(y)]
    if not finite.size:
        return
    lo, hi = float(finite.min()), float(finite.max())
    if hi - lo >= floor:
        return
    centre = (lo + hi) / 2
    axis.update_datalim(
        [(float(x[0]), centre - floor / 2), (float(x[0]), centre + floor / 2)],
        updatex=False,
    )
    axis.autoscale_view(scalex=False)
