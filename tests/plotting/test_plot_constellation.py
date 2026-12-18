"""Tests for constellation diagram plotting and decision overlay."""

import logging
from typing import Any
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest

from commkit.core import Reference, Signal
from commkit.mapping import Constellation
from commkit.plotting import (
    plot_constellation,
    plot_decision_regions,
    plot_ideal_constellation,
)


class TestPlotConstellation:
    """Tests for constellation diagram plotting and decision overlay."""

    def test_constellation_1d(self, xp: Any) -> None:
        """Verify basic constellation density plot generation."""
        samples = xp.random.randn(1000) + 1j * xp.random.randn(1000)
        fig, ax = plot_constellation(samples, bins=50, show=False)
        assert fig is not None
        assert ax is not None

    def test_constellation_overlay_ideal(self, xp: Any) -> None:
        """Verify constellation plot with theoretical overlay enabled."""
        samples = xp.random.randn(1000) + 1j * xp.random.randn(1000)
        fig, ax = plot_constellation(
            samples,
            bins=50,
            overlay_ideal=True,
            constellation=Constellation.qam(16),
            show=False,
        )
        assert fig is not None

    def test_constellation_mimo(self, xp: Any) -> None:
        """Verify MIMO constellation plotting uses an optimized grid layout."""
        samples = xp.random.randn(4, 1000) + 1j * xp.random.randn(4, 1000)
        fig, axes = plot_constellation(samples, bins=50, show=False)
        assert fig is not None
        assert axes.shape == (2, 2)

    def test_ideal_constellation_basic(self, xp: Any) -> None:
        """Verify ideal constellation plotting."""
        fig, ax = plot_ideal_constellation(Constellation.qam(16), show=False)
        assert fig is not None

        with pytest.raises(TypeError, match="Constellation"):
            plot_ideal_constellation("qam", show=False)

    def test_ideal_constellation_labels_are_the_bit_labels(self) -> None:
        """Each point is annotated with its own bit label."""
        c = Constellation.qam(16)
        _, ax = plot_ideal_constellation(c)
        labels = {t.get_text(): t.xy for t in ax.texts}
        for point, bits in zip(c.points, c.bit_labels, strict=True):
            xy = labels["".join(map(str, bits))]
            assert xy == pytest.approx((point.real, point.imag))

    def test_ideal_constellation_shaped(self) -> None:
        """A shaped constellation is coloured by its pmf, without labels."""
        _, ax = plot_ideal_constellation(Constellation.qam(16).shaped(nu=0.1))
        assert not ax.texts
        assert len(ax.collections[0].get_array()) == 16

    def test_constellation_overlay_without_constellation_raises(self, xp: Any) -> None:
        """overlay_ideal needs a constellation (argument or Signal)."""
        with pytest.raises(ValueError, match="needs a constellation"):
            plot_constellation(xp.ones(10) + 1j, bins=10, overlay_ideal=True)

    def test_constellation_overlay_reference(self, xp: Any) -> None:
        """overlay_reference scatters the Signal's reference symbols."""
        ref = xp.asarray(Constellation.qam(4).points)
        sig = Signal(
            samples=ref,
            sampling_rate=1e6,
            symbol_rate=1e6,
            reference=Reference(symbols=ref),
        )
        _, ax = plot_constellation(sig, overlay_reference=True)
        assert ax.collections[0].get_offsets().shape == (4, 2)
        with pytest.raises(ValueError, match="reference"):
            plot_constellation(ref, overlay_reference=True)

    def test_constellation_real_samples(self, xp: Any) -> None:
        """Constellation with real (non-complex) samples warns and converts to complex."""
        samples = xp.ones(100, dtype=xp.float32)
        with patch("commkit.plotting.constellation.logger.warning"):
            result = plot_constellation(samples, show=False)
        assert result is not None

    def test_constellation_multichannel_single_axis_warning(
        self, xp: Any, caplog: Any
    ) -> None:
        """Constellation multichannel with single axis warns and overlays all channels."""
        samples = xp.ones((2, 100), dtype=xp.complex64)
        fig0, ax0 = plt.subplots()
        caplog.set_level(logging.WARNING)
        result = plot_constellation(samples, ax=ax0, show=False)
        assert result is not None
        assert "Overlaying plots" in caplog.text

    def test_constellation_multichannel_axes_array(self, xp: Any) -> None:
        """Constellation multichannel with axes array normalizes to 2D layout."""
        samples = xp.ones((2, 100), dtype=xp.complex64)
        fig0, axes0 = plt.subplots(1, 2)
        result = plot_constellation(samples, ax=axes0, show=False)
        assert result is not None

    def test_constellation_multichannel_show(self, xp: Any) -> None:
        """Constellation multichannel with show=True calls plt.show() and returns None."""
        samples = xp.ones((2, 100), dtype=xp.complex64)
        with patch("matplotlib.pyplot.show"):
            result = plot_constellation(samples, show=True)
        assert result is None

    def test_constellation_siso_show(self, xp: Any) -> None:
        """Constellation SISO with show=True calls plt.show() and returns None."""
        samples = xp.ones(100, dtype=xp.complex64)
        with patch("matplotlib.pyplot.show"):
            result = plot_constellation(samples, show=True)
        assert result is None

    def test_ideal_constellation_custom_ax(self, xp: Any) -> None:
        """plot_ideal_constellation() with provided ax uses that axis's figure."""
        fig0, ax0 = plt.subplots()
        result = plot_ideal_constellation(Constellation.psk(4), ax=ax0, show=False)
        assert result is not None

    def test_ideal_constellation_show(self, xp: Any) -> None:
        """plot_ideal_constellation() with show=True calls plt.show() and returns None."""
        with patch("matplotlib.pyplot.show"):
            result = plot_ideal_constellation(Constellation.qam(16), show=True)
        assert result is None

    def test_constellation_vmin_vmax(self, xp: Any) -> None:
        """plot_constellation() with vmin/vmax sets color scale bounds on histogram."""
        samples = (xp.random.randn(500) + 1j * xp.random.randn(500)).astype(
            xp.complex64
        )
        result = plot_constellation(samples, vmin=0.0, vmax=1.0, show=False)
        assert result is not None

    @pytest.mark.parametrize("channels", [1, 2])
    def test_constellation_overlay_uses_signal_constellation(
        self, xp: Any, channels: int
    ) -> None:
        """overlay_ideal uses the Signal's constellation by default."""
        samples = xp.asarray([0.0, 1.0] * 50, dtype=xp.complex64)
        if channels == 2:
            samples = xp.stack([samples, samples])
        sig = Signal(
            samples=samples,
            sampling_rate=1e6,
            symbol_rate=1e6,
            constellation=Constellation.pam(2, unipolar=True),
        )
        fig, axes = plot_constellation(sig, overlay_ideal=True)
        for ax in np.asarray(axes).flat:
            assert len(ax.collections) == 1
            points = ax.collections[0].get_offsets()
            assert points.shape == (2, 2)
            assert np.min(points[:, 0]) == 0.0
            assert np.max(points[:, 0]) > 0.0

    def test_overlay_sits_on_the_cluster_centres(self, xp: Any) -> None:
        """16-QAM at gain 2.5 and Es/N0 = 3 dB, 2^15 symbols: the overlay is
        at 2.5·p within 2 %, data-aided for a Signal with its reference and
        blind for the array (spreads about 0.3 % and 0.7 %).  Scaling to the
        RMS, the baseline, puts it sqrt(1 + 1/SNR) = 1.22 times outside."""
        rng = np.random.default_rng(4)
        c = Constellation.qam(16)
        s = np.asarray(c.points)[rng.integers(0, 16, 2**15)]
        sigma = np.sqrt(10 ** (-3 / 10) / 2)
        r = 2.5 * (s + sigma * (rng.normal(size=s.size) + 1j * rng.normal(size=s.size)))
        r = xp.asarray(r.astype(np.complex64))
        sig = Signal(
            samples=r,
            sampling_rate=1e6,
            symbol_rate=1e6,
            constellation=c,
            reference=Reference(symbols=xp.asarray(s.astype(np.complex64))),
        )
        for data in (sig, r):
            _, ax = plot_constellation(data, overlay_ideal=True, constellation=c)
            offsets = ax.collections[-1].get_offsets()
            ratio = np.abs(offsets[:, 0] + 1j * offsets[:, 1]) / np.abs(c.points)
            np.testing.assert_allclose(ratio, 2.5, rtol=0.02)
            plt.close("all")
        rms_scale = float(
            np.sqrt(
                np.mean(np.abs(np.asarray(r.get() if hasattr(r, "get") else r)) ** 2)
            )
        )
        assert abs(rms_scale / 2.5 - 1.0) > 0.15

    def test_density_matches_numpy_histogram2d(self, xp: Any) -> None:
        """The device bincount reproduces numpy.histogram2d, upper edge
        included and points outside the view dropped."""
        from commkit.plotting.constellation import _density

        rng = np.random.default_rng(3)
        limit, bins = 1.5, 64
        i = rng.normal(0, 0.8, 20000)
        q = rng.normal(0, 0.8, 20000)
        i[:3] = [limit, -limit, 2 * limit]  # edges and an outlier
        q[:3] = [0.1, limit, 0.0]
        expected, _, _ = np.histogram2d(
            i, q, bins=bins, range=[[-limit, limit], [-limit, limit]]
        )
        got = _density(xp.asarray(i), xp.asarray(q), bins, limit, xp)
        np.testing.assert_array_equal(got, expected)

    def test_overlay_reference_draws_each_symbol_once(self, xp: Any) -> None:
        pts = xp.asarray(Constellation.qam(16).points)
        ref = xp.tile(pts, 500)  # 8000 symbols, 16 distinct
        sig = Signal(
            samples=ref,
            sampling_rate=1e6,
            symbol_rate=1e6,
            reference=Reference(symbols=ref),
        )
        _, ax = plot_constellation(sig, overlay_reference=True)
        assert ax.collections[0].get_offsets().shape == (16, 2)


def test_constellation_axis_limits(xp: Any) -> None:
    """A comparison can use the same I/Q window for different records."""
    from commkit.plotting import plot_constellation

    x = xp.asarray([1 + 1j, -1 - 1j], dtype=xp.complex64)
    _, ax = plot_constellation(x, xlim=(-3, 3), ylim=(-2, 2))
    assert ax.get_xlim() == (-3, 3)
    assert ax.get_ylim() == (-2, 2)


def test_constellation_has_no_grid(xp: Any) -> None:
    """Constellation axes draw no grid, whatever the theme's ``axes.grid``."""
    import matplotlib as mpl

    from commkit.plotting import plot_constellation, plot_ideal_constellation

    x = xp.asarray([1 + 1j, -1 - 1j], dtype=xp.complex64)
    with mpl.rc_context({"axes.grid": True}):
        _, ax = plot_constellation(x)
        assert ax.get_xgridlines()[0].get_visible() is False
        assert ax.get_ygridlines()[0].get_visible() is False
        _, ax = plot_ideal_constellation(Constellation.qam(16))
        assert ax.get_xgridlines()[0].get_visible() is False


class TestPlotDecisionRegions:
    """plot_decision_regions: nearest-point and MAP regions."""

    def test_map_regions_sit_where_the_prior_moves_them(self) -> None:
        """Along a row of the filled grid of shaped 16-QAM at σ² = 0.3, the
        region of the more probable inner level ends at ``(a + b)/2 +
        σ² log(P(a)/P(b)) / (2(b - a))`` (the MAP boundary), not at the
        midpoint where the nearest-point region ends; within two grid
        steps."""
        from matplotlib.collections import QuadMesh

        c = Constellation.qam(16).shaped(entropy=3.5)
        axis = c._axes[0]
        nv = 0.3
        _, ax = plot_decision_regions(c, noise_var=nv, resolution=2001)
        (mesh,) = [m for m in ax.collections if isinstance(m, QuadMesh)]
        image = np.asarray(mesh.get_array()).reshape(2001, 2001)
        x = np.linspace(*ax.get_xlim(), 2001)
        row = image[np.argmin(np.abs(x - axis.levels[2]))]  # rows: Q
        edges = (x[1:] + x[:-1])[np.flatnonzero(np.diff(row))] / 2
        a, b, p = axis.levels[2], axis.levels[3], axis.pmf
        theory = (a + b) / 2 + nv * np.log(p[2] / p[3]) / (2 * (b - a))
        step = x[1] - x[0]
        assert np.min(np.abs(edges - theory)) < 2 * step
        assert np.min(np.abs(edges - (a + b) / 2)) > 20 * step
        assert len(ax.get_legend().get_texts()) == 2

    def test_uniform_constellation_has_no_fill(self) -> None:
        """Without a prior the MAP regions are the nearest-point ones: no
        fill, no reference boundaries, no legend."""
        from matplotlib.collections import QuadMesh

        _, ax = plot_decision_regions(Constellation.qam(16), esn0_db=8.0)
        assert not [m for m in ax.collections if isinstance(m, QuadMesh)]
        assert ax.get_legend() is None
        assert ax.get_title() == "MAP regions, Es/N0 = 8 dB"

    def test_real_and_psk_constellations(self) -> None:
        fig, _ = plot_decision_regions(
            Constellation.pam(4).shaped(entropy=1.6), esn0_db=6.0, resolution=64
        )
        assert fig is not None
        _, ax = plot_decision_regions(Constellation.psk(8), resolution=64)
        assert ax.get_title() == "Nearest-point regions"

    def test_validation(self) -> None:
        c = Constellation.qam(16).shaped(entropy=3.5)
        with pytest.raises(TypeError, match="Constellation"):
            plot_decision_regions("qam")
        with pytest.raises(ValueError, match="one of noise_var and esn0_db"):
            plot_decision_regions(c, noise_var=0.1, esn0_db=10.0)
        with pytest.raises(ValueError, match="resolution"):
            plot_decision_regions(c, resolution=1)
