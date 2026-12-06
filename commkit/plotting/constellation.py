"""Constellation diagrams.

:func:`plot_constellation` draws the density of received samples (a smoothed
2-D histogram); :func:`plot_ideal_constellation` draws the points of a
:class:`Constellation` with their bit labels.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from ..backend import ArrayType, _to_host, dispatch, to_device
from ..core._signal_input import SignalInput, require_value
from ..core.signal import Signal
from ..logger import logger
from ..mapping import Constellation
from ..math import _blind_gain, _data_aided_gain, rms
from ..smoothing import smooth_density_2d
from .theme import (
    _background,
    _density_image,
    _draw_channels,
    _finish,
    _foreground,
    _line_width,
    _marker_area,
    _square_figsize,
)

__all__ = ["plot_constellation", "plot_ideal_constellation"]


def plot_ideal_constellation(
    constellation: Any,
    *,
    ax: Any | None = None,
    title: str | None = None,
    size: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    show: bool = False,
) -> tuple[Any, Any] | None:
    """Plot the points of a constellation with their bit labels.

    Concentric rings and the axes through the origin are drawn for
    reference.  A shaped constellation (one with a ``pmf``) is drawn by
    probability: each marker's color encodes the symbol's probability, and
    the bit labels are left out so that high orders stay readable.

    Parameters
    ----------
    constellation : Constellation
        The constellation, e.g. ``Constellation.qam(16)`` or
        ``Constellation.qam(64).shaped(nu=0.05)``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; ``None`` creates a figure.
    title : str, optional
        Title of the figure; defaults to the constellation's description.
    size : float, optional
        Side of the square figure in inches; defaults to the theme's square
        panel size.
    xlim, ylim : tuple of float, optional
        Axis limits; ``None`` uses the automatic view.
    show : bool, default False
        Call ``plt.show()`` and return ``None``.

    Returns
    -------
    (fig, ax) or None
        The figure and its axes; ``None`` with ``show=True``, which
        shows the figure instead.
    """

    require_value(
        constellation,
        "constellation",
        "plot_ideal_constellation()",
        kind=Constellation,
    )
    logger.debug("Plotting ideal constellation %r.", constellation)

    if ax is None:
        figsize = (size, size) if size is not None else _square_figsize()
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    const = np.asarray(constellation.points).astype(np.complex128)
    real = const.real
    imag = const.imag
    pmf = constellation.pmf

    if pmf is not None:
        sc = ax.scatter(
            real,
            imag,
            s=_marker_area(10 / 6),
            c=np.asarray(pmf, dtype=np.float64),
            edgecolors=_foreground(),
            linewidths=_line_width(0.25),
            zorder=10,
        )
        plt.colorbar(sc, ax=ax, label="P(sₘ)")
    else:
        ax.scatter(real, imag, s=_marker_area(10 / 6), zorder=10)
        for point, bits in zip(const, constellation.bit_labels, strict=True):
            label = "".join(str(int(b)) for b in bits)
            ax.annotate(
                label,
                (point.real, point.imag),
                xytext=(5, 5),
                textcoords="offset points",
            )

    if title is None:
        title = f"Constellation: {constellation!r}"
    ax.set_title(title)
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")

    # Center lines
    ax.grid(False)
    ax.axhline(0, color=_foreground(), alpha=0.4, zorder=0)
    ax.axvline(0, color=_foreground(), alpha=0.4, zorder=0)

    # Limits and Aspect
    max_range = np.max(np.abs(const))
    limit = max_range * 1.1 if max_range > 0 else 1
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")

    # Concentric rings at the point magnitudes (the origin excluded).
    radii = np.unique(np.round(np.abs(const), 6))
    radii = radii[radii > 1e-6]
    for r in radii:
        circle = plt.Circle(
            (0, 0),
            r,
            fill=False,
            color="gray",
            linestyle="-",
            alpha=0.4,
            zorder=-5,
        )
        ax.add_artist(circle)

    return _finish((fig, ax), show, xlim=xlim, ylim=ylim)


def plot_constellation(
    samples: ArrayType | Signal,
    *,
    bins: int = 100,
    cmap: str | None = None,
    ax: Any | None = None,
    overlay_ideal: bool = False,
    overlay_reference: bool = False,
    constellation: Any | None = None,
    title: str | None = "Constellation",
    vmin: float | None = None,
    vmax: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    show: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any] | None:
    """Plot the density of received samples in the complex plane.

    A 2-D histogram of the samples, smoothed with a Gaussian
    (:func:`commkit.smoothing.smooth_density_2d`): for large records it shows
    the noise distribution, which a scatter plot saturates.

    Parameters
    ----------
    samples : array_like or Signal
        Received complex samples, ``(N,)`` or ``(C, N)`` (one panel per
        channel).
    bins : int, default 100
        Histogram bins per axis.
    cmap : str, optional
        Colormap of the density; ``None`` uses the theme's ``image.cmap``.
        Empty cells are left clear, showing the background.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; ``None`` creates a figure.
    overlay_ideal : bool, default False
        Overlay the constellation's points ``p`` at ``g·p``, with ``g`` the
        gain of the samples on the constellation's scale (as
        :func:`~commkit.equalization.estimate_gain`): data-aided against a
        Signal's ``reference.symbols`` when they pair with the samples, the
        blind moment estimate otherwise.  Both are unbiased at any SNR, so
        the points sit on the cluster centres; a scaling to the samples' RMS
        would count the noise as signal and put them ``sqrt(1 + 1/SNR)``
        outside.
    overlay_reference : bool, default False
        Overlay a Signal's ``reference.symbols`` as given.
    constellation : Constellation, optional
        Constellation for ``overlay_ideal``.  Defaults to the Signal's.
    title : str or None, default "Constellation"
        Title of the figure; ``None`` for none.
    vmin, vmax : float, optional
        Color limits of the normalized density, ``[0, 1]`` by default.
    xlim, ylim : tuple of float, optional
        Axis limits; ``None`` uses the automatic view.
    show : bool, default False
        Call ``plt.show()`` and return ``None``.
    **kwargs : Any
        Passed to ``ax.imshow``.

    Returns
    -------
    (fig, ax) or None
        The figure and the Axes (an array of Axes for several panels);
        ``None`` with ``show=True``, which shows the figure instead.
    """
    inp = SignalInput(samples, "plot_constellation()")
    constellation = inp.constellation(
        constellation, required=overlay_ideal, purpose=" for overlay_ideal"
    )
    ref_symbols = inp.reference_symbols(required=True) if overlay_reference else None
    logger.debug("Generating constellation density plot.")
    x, xp, _ = dispatch(inp.samples)

    def draw(ax: Any, row: Any, title: str | None) -> None:
        # Ensure row are complex
        if not xp.iscomplexobj(row):
            logger.debug("Real row plotted as complex, on the in-phase axis.")
            row = row.astype(xp.complex64)

        # Bin on the device and transfer only the (bins, bins) counts.  The view
        # spans 2x the RMS (robust to noise outliers).
        i_data = row.real.ravel()
        q_data = row.imag.ravel()
        signal_rms = float(rms(row))
        limit = signal_rms * 2.0
        if limit == 0:
            limit = 1.0  # Default view range for zero signal
        h = _density(i_data, q_data, bins, limit, xp)

        # Transpose for imshow (rows=y, cols=x)
        h = h.T

        # Apply Gaussian smoothing for nicer visuals
        h = smooth_density_2d(h, sigma=1.0)

        # Normalize histogram to [0, 1] for consistent colormap scaling
        h_max = np.max(h)
        if h_max > 0:
            h = h / h_max

        # Plot using imshow
        imshow_kwargs: dict[str, Any] = {
            "origin": "lower",
            "extent": [-limit, limit, -limit, limit],
            "aspect": "equal",
            "cmap": cmap,
            "interpolation": "bilinear",
        }
        if vmin is not None:
            imshow_kwargs["vmin"] = vmin
        if vmax is not None:
            imshow_kwargs["vmax"] = vmax
        imshow_kwargs.update(kwargs)

        ax.imshow(_density_image(h), **imshow_kwargs)

        # Add center lines
        ax.grid(False)
        ax.axhline(0, color=_foreground(), alpha=0.4, zorder=0)
        ax.axvline(0, color=_foreground(), alpha=0.4, zorder=0)

        ax.set_xlabel("In-Phase (I)")
        ax.set_ylabel("Quadrature (Q)")
        if title is not None:
            ax.set_title(title)

        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)

    result = _draw_channels(x, ax, title, draw, panel=_square_figsize())

    if overlay_ideal:
        assert result is not None and constellation is not None
        x2 = x[None] if x.ndim == 1 else x
        ref = inp.reference_symbols()
        if ref is not None and ref.shape[-1] == x2.shape[-1]:
            ref2 = xp.asarray(to_device(ref, "cpu" if xp is np else "gpu"))
            ref2 = xp.broadcast_to(ref2, x2.shape) if ref2.ndim == 1 else ref2
            gain = _data_aided_gain(x2, ref2, xp, dtype=xp.float64)
        else:
            gain = _blind_gain(
                x2, xp, constellation._kurtosis, constellation.power(), dtype=xp.float64
            )
        gains = to_device(gain[:, 0], "cpu")
        points = np.asarray(constellation.points).astype(np.complex128)
        for axis, g in zip(np.asarray(result[1]).flat, gains, strict=False):
            axis.scatter(
                (g * points).real,
                (g * points).imag,
                c=_foreground(),
                edgecolors=_background(),
                linewidths=_line_width(0.75),
                s=_marker_area(0.9),
                zorder=10,
                marker="o",
            )

    if overlay_reference:
        assert result is not None and ref_symbols is not None
        _, axes = result
        # Each distinct symbol once: a scatter of every reference symbol
        # draws the same few points thousands of times.
        ref, xp_ref, _ = dispatch(ref_symbols)
        src: Any = (
            [to_device(xp_ref.unique(row), "cpu") for row in ref]
            if ref.ndim > 1
            else to_device(xp_ref.unique(ref), "cpu")
        )

        def _scatter_source(axis: Any, symbols: Any) -> None:
            axis.scatter(
                symbols.real,
                symbols.imag,
                c=_foreground(),
                edgecolors=_background(),
                linewidths=_line_width(0.75),
                s=_marker_area(0.9),
                zorder=10,
                marker="o",
            )

        if isinstance(src, list):
            ax_list = list(np.asarray(axes).flat)
            for ch in range(min(len(src), len(ax_list))):
                _scatter_source(ax_list[ch], src[ch])
        else:
            _scatter_source(axes, src)

    return _finish(result, show, xlim=xlim, ylim=ylim)


def _density(i_data: Any, q_data: Any, bins: int, limit: float, xp: Any) -> np.ndarray:
    """2-D histogram over ``[-limit, limit]^2`` as ``(bins, bins)`` host counts.

    ``bincount`` of the flattened bin index on the input's device, with
    ``numpy.histogram2d``'s edges: equal bins, the last one closed.
    """
    scale = bins / (2.0 * limit)
    ii = xp.floor((i_data + limit) * scale).astype(xp.int64)
    qq = xp.floor((q_data + limit) * scale).astype(xp.int64)
    # The upper edge belongs to the last bin, as in numpy.histogram2d.
    ii = xp.where(i_data == limit, bins - 1, ii)
    qq = xp.where(q_data == limit, bins - 1, qq)
    inside = (ii >= 0) & (ii < bins) & (qq >= 0) & (qq < bins)
    flat = (ii * bins + qq)[inside]
    counts = xp.bincount(flat, minlength=bins * bins)
    return _to_host(counts, np.float64).reshape(bins, bins)
