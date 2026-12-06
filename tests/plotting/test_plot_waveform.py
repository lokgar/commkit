"""Tests for time-domain waveform rendering."""

from typing import Any
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest

from commkit.plotting import plot_psd, plot_time_domain


class TestPlotTimeDomain:
    """Tests for time-domain waveform rendering."""

    def test_time_domain(self, xp: Any) -> None:
        """Verify time-domain waveform plotting."""
        samples = xp.arange(100)
        fig, ax = plot_time_domain(samples, sampling_rate=10.0, show=False)
        assert fig is not None

    def test_time_domain_mimo_grid(self, xp: Any) -> None:
        """Verify MIMO time-domain plotting uses an optimized grid layout."""
        samples = xp.random.randn(4, 100)
        fig, axes = plot_time_domain(samples, sampling_rate=10.0, show=False)
        assert fig is not None
        assert axes.shape == (2, 2)

    @pytest.mark.parametrize("plot_func", [plot_psd, plot_time_domain])
    def test_multichannel_plots(self, xp: Any, plot_func: Any) -> None:
        """Verify multichannel plotting for PSD and Time-Domain."""
        samples = xp.random.randn(2, 256)
        fig, axes = plot_func(samples, sampling_rate=1.0, show=False)
        assert fig is not None
        assert axes.size == 2

    def test_time_domain_limits(self, caplog: Any, xp: Any) -> None:
        """Verify symbol limit warnings in time_domain."""
        sig = xp.ones(100)
        with patch("matplotlib.pyplot.show"):
            plot_time_domain(sig, sampling_rate=1.0, num_symbols=200, sps=1.0)
        assert "Limit exceeds number of symbols" in caplog.text

    def test_time_domain_auto_scale(self, xp: Any) -> None:
        """The time axis carries one SI prefix, in the label's unit."""
        sig = xp.ones(100)
        fig, ax = plot_time_domain(sig, sampling_rate=1e10)
        fig.canvas.draw()
        assert ax.get_xlabel() == "Time [ns]"
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert "0" in labels and not any("n" in t for t in labels)

    def test_time_domain_multichannel_axes_array(self, xp: Any) -> None:
        """plot_time_domain() multichannel with axes array normalizes axes to 2D layout."""
        samples = xp.random.randn(2, 1000).astype(xp.float32)
        fig0, axes0 = plt.subplots(1, 2)
        result = plot_time_domain(samples, sampling_rate=1e6, ax=axes0, show=False)
        assert result is not None

    def test_time_domain_multichannel_show(self, xp: Any) -> None:
        """plot_time_domain() multichannel with show=True calls plt.show() and returns None."""
        samples = xp.random.randn(2, 1000).astype(xp.float32)
        with patch("matplotlib.pyplot.show"):
            result = plot_time_domain(samples, sampling_rate=1e6, show=True)
        assert result is None

    def test_time_domain_siso_show(self, xp: Any) -> None:
        """plot_time_domain() 1D with show=True calls plt.show() and returns None."""
        samples = xp.random.randn(500).astype(xp.float32)
        with patch("matplotlib.pyplot.show"):
            result = plot_time_domain(samples, sampling_rate=1e6, show=True)
        assert result is None


class TestTimeDomainEnvelope:
    """Long views are drawn as a min/max envelope reduced on the device."""

    def test_envelope_keeps_every_extreme(self, xp: Any) -> None:
        from commkit.plotting.theme import _trace

        rng = np.random.default_rng(1)
        y = rng.standard_normal(100_003)
        y[-1] = 50.0  # a spike in the trailing short bucket
        y[12_345] = -40.0
        t, env = _trace(xp.asarray(y), 1000, dx=1e-3)
        assert env.size <= 1000 + 2 and t.shape == env.shape
        assert env.max() == 50.0 and env.min() == -40.0
        assert np.all(np.diff(t) >= 0)
        # Each bucket's pair is its true minimum and maximum, at their times.
        width = -(-y.size // 500)
        for b in (0, 7, env.size // 2 - 1):
            bucket = y[b * width : (b + 1) * width]
            pair = env[2 * b : 2 * b + 2]
            np.testing.assert_array_equal(np.sort(pair), [bucket.min(), bucket.max()])
            idx = np.rint(t[2 * b : 2 * b + 2] * 1e3).astype(int)
            np.testing.assert_array_equal(y[idx], pair)

    def test_short_view_is_drawn_as_is(self, xp: Any) -> None:
        from commkit.plotting.theme import _trace

        y = np.arange(50.0)
        for max_points in (1000, None, 0):
            t, env = _trace(xp.asarray(y), max_points, dx=0.1)
            np.testing.assert_array_equal(env, y)
            np.testing.assert_allclose(t, np.arange(50) / 10.0)

    def test_plot_slices_before_reducing(self, xp: Any) -> None:
        """A symbol window is cut first; max_points=None draws every sample."""
        x = xp.asarray(np.arange(40_000, dtype=np.float64))
        _, ax = plot_time_domain(
            x, sampling_rate=1.0, sps=4, start_symbol=10, num_symbols=100
        )
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), np.arange(40, 440))
        _, ax = plot_time_domain(x, sampling_rate=1.0, max_points=None)
        assert ax.lines[0].get_ydata().size == 40_000


def test_waveform_comparison_labels(xp: Any) -> None:
    """Complex waveform labels distinguish both curves and both components."""
    x = xp.ones(20, dtype=xp.complex64)
    fig, ax = plot_time_domain(x, sampling_rate=10, label="before")
    _, ax = plot_time_domain(x, sampling_rate=10, ax=ax, label="after", legend=True)
    assert [line.get_label() for line in ax.lines] == [
        "before I",
        "before Q",
        "after I",
        "after Q",
    ]
    assert len(ax.get_legend().get_texts()) == 4


@pytest.mark.parametrize("n", [4001, 5999, 123_457])
def test_decimation_bounds_the_points(xp: Any, n: int) -> None:
    """At most max_points + 2 points whatever the remainder (the raw tail
    kept before drew all 5999 points of a 5999-sample trace)."""
    from commkit.plotting.theme import _decimate_minmax

    y = xp.asarray(np.random.default_rng(n).standard_normal(n))
    x = xp.arange(n, dtype=xp.float64)
    xd, yd = _decimate_minmax(x, y, 4000)
    assert yd.size <= 4002 and xd.shape == yd.shape
    assert float(yd.max()) == float(y.max()) and float(yd.min()) == float(y.min())
