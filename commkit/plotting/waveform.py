"""Time-domain waveform plots: :func:`plot_time_domain`."""

from typing import Any

from ..backend import ArrayType, dispatch
from ..core._signal_input import SignalInput
from ..core.signal import Signal
from ..logger import logger
from .theme import (
    _draw_channels,
    _finish,
    _set_eng_formatter,
    _trace,
)

__all__ = ["plot_time_domain"]


def plot_time_domain(
    samples: ArrayType | Signal,
    *,
    sampling_rate: float | None = None,
    start_symbol: int = 0,
    num_symbols: int | None = None,
    sps: float | None = None,
    max_points: int | None = 10_000,
    ax: Any | None = None,
    title: str | None = "Waveform",
    label: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend: bool | None = None,
    show: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any] | None:
    """Plot a signal against time.

    Complex samples are drawn as their in-phase (I) and quadrature (Q)
    components; the time axis uses SI prefixes.  ``(C, N)`` input gets one
    panel per channel.

    Parameters
    ----------
    samples : array_like or Signal
        Input samples, ``(N,)`` or ``(C, N)``.
    sampling_rate : float, optional
        Sampling rate in Hz.  Taken from the Signal; required for array
        input.
    start_symbol : int, default 0
        First symbol (or sample, without ``sps``) drawn.
    num_symbols : int, optional
        Number of symbol periods drawn; needs ``sps``.
    sps : float, optional
        Samples per symbol (a property): taken from a Signal; for arrays, needed
        to count in symbols, otherwise ``start_symbol`` counts samples.
    max_points : int or None, default 10000
        A longer view is drawn as its min/max envelope: the samples are cut
        into ``max_points // 2`` buckets and each bucket is drawn as its
        minimum and maximum, computed on the input's device before the
        transfer.  At screen resolution this looks like the full trace.
        ``None`` (or ``<= 0``) draws every sample.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; ``None`` creates a figure.
    title : str or None, default "Waveform"
        Title of the figure; ``None`` for none.
    label : str, optional
        Curve label, with I and Q suffixes for complex input.
    xlim, ylim : tuple of float, optional
        Limits applied to the displayed axes.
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
    inp = SignalInput(samples, "plot_time_domain()")
    x = inp.samples
    sampling_rate = inp.sampling_rate(sampling_rate)
    sps = inp.sps(sps, required=False)
    if num_symbols is not None and sps is None:
        raise ValueError("plot_time_domain(): num_symbols requires sps.")
    logger.debug("Generating time-domain plot.")
    x, xp, _ = dispatch(x)

    def draw(ax: Any, row: Any, title: str | None) -> None:
        start_idx = int(start_symbol * sps) if sps is not None else int(start_symbol)

        # Slice on the device: only the viewed row are transferred.
        if num_symbols is not None and sps is not None:
            limit = start_idx + int(num_symbols * sps)
            if limit > row.shape[-1]:
                limit = row.shape[-1]
                logger.warning(
                    "Limit exceeds number of symbols. Plotting up to last symbol."
                )
            view = row[start_idx:limit]
        else:
            view = row[start_idx:]

        parts = (
            [("I", view.real), ("Q", view.imag)]
            if xp.iscomplexobj(view)
            else [(None, view)]
        )
        for component, part in parts:
            t, y = _trace(part, max_points, dx=1.0 / sampling_rate)
            line_label = (
                f"{label} {component}" if label and component else (label or component)
            )
            ax.plot(t, y, label=line_label, **kwargs)
        if legend is None and len(parts) > 1:
            ax.legend()
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Amplitude")
        _set_eng_formatter(ax, "x")
        if title is not None:
            ax.set_title(title)

    return _finish(
        _draw_channels(x, ax, title, draw), show, xlim=xlim, ylim=ylim, legend=legend
    )
