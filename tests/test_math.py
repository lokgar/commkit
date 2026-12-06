"""Tests for commkit.math (normalization, RMS, dB conversions)."""

import numpy as np
import pytest

from commkit import math as ckmath
from commkit.backend import to_device
from commkit.math import (
    _linear_trend_slope,
    _moment_gain,
    _moments,
    _remove_linear_trend,
)


class TestNormalization:
    """Normalization modes and RMS computation."""

    def test_normalize(self, xp):
        """Verify peak and average-power normalization modes."""
        data = xp.array([1.0, 2.0, 0.5])
        norm = ckmath.normalize(data, mode="peak")
        assert xp.isclose(xp.max(xp.abs(norm)), 1.0)

        norm_power = ckmath.normalize(data, mode="average_power")
        assert xp.isclose(float(xp.mean(xp.abs(norm_power) ** 2)), 1.0)

    def test_normalize_peak_complex_envelope(self, xp):
        """peak mode normalizes by complex envelope, not per-component I/Q."""
        data = xp.array([0.6 + 0.8j, -0.3 + 0.4j, 0.1 - 0.2j])
        norm = ckmath.normalize(data, mode="peak")

        assert xp.isclose(xp.max(xp.abs(norm)), 1.0)
        assert float(xp.max(xp.abs(norm.real))) <= 1.0 + 1e-6
        assert float(xp.max(xp.abs(norm.imag))) <= 1.0 + 1e-6

        rotated = norm * np.exp(1j * np.pi / 4)
        assert float(xp.max(xp.abs(rotated.real))) <= 1.0 + 1e-6
        assert float(xp.max(xp.abs(rotated.imag))) <= 1.0 + 1e-6

    def test_normalize_dac_peak(self, xp, xpt):
        """dac_peak mode normalizes by max(peak_|Re|, peak_|Im|), not complex envelope."""
        data = xp.array([0.6 + 0.8j, -0.3 + 0.4j, 0.1 - 0.2j])
        norm = ckmath.normalize(data, mode="dac_peak")

        assert xp.isclose(xp.max(xp.abs(norm.real)), 0.6 / 0.8)
        assert xp.isclose(xp.max(xp.abs(norm.imag)), 1.0)

        data_2d = xp.array([[1.0 + 2.0j, 0.5 + 0.5j], [4.0 + 1.0j, 1.0 + 1.0j]])
        norm_2d = ckmath.normalize(data_2d, mode="dac_peak", axis=-1)
        row_max = xp.maximum(
            xp.max(xp.abs(norm_2d.real), axis=-1), xp.max(xp.abs(norm_2d.imag), axis=-1)
        )
        xpt.assert_allclose(row_max, 1.0)

    def test_normalize_unity_gain(self, xp):
        """unity_gain normalizes by sum of elements."""
        data = xp.array([1.0, 2.0, 3.0])
        norm = ckmath.normalize(data, mode="unity_gain")
        assert xp.isclose(xp.sum(norm), 1.0)

    @pytest.mark.parametrize(
        "mode",
        ["unity_gain", "unit_energy", "peak", "average_power", "symbol_power",
         "dac_peak"],
    )  # fmt: skip
    def test_normalize_zeros(self, xp, xpt, mode):
        """An all-zero slice stays zero without NaN; the others are normalized."""
        data = xp.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=xp.complex64)
        norm = ckmath.normalize(data, mode=mode, axis=-1)
        xpt.assert_array_equal(norm[0], 0)
        assert bool(xp.all(norm[1] != 0))

    def test_normalize_unity_gain_zero_sum(self, xp, xpt):
        """unity_gain sets a slice that sums to zero to zero."""
        data = xp.array([[1.0, -1.0, 0.0], [1.0, 1.0, 2.0]], dtype=xp.float32)
        norm = ckmath.normalize(data, mode="unity_gain", axis=-1)
        xpt.assert_array_equal(norm[0], 0)
        xpt.assert_allclose(norm[1], xp.asarray([0.25, 0.25, 0.5], dtype=xp.float32))

    def test_normalize_invalid_mode(self, xp):
        """Invalid mode raises ValueError."""
        data = xp.array([1.0, 2.0])
        with pytest.raises(ValueError, match="Unknown normalization mode"):
            ckmath.normalize(data, mode="invalid_mode")

    def test_normalize_preserves_float32_dtype(self, xp):
        """normalize: float32 input -> float32 output across all modes."""
        x = xp.asarray(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        for mode in ("unity_gain", "unit_energy", "peak", "average_power"):
            out = ckmath.normalize(x, mode=mode)
            assert out.dtype == xp.float32, (
                f"mode={mode!r}: expected float32, got {out.dtype}"
            )

    def test_rms_preserves_float32_dtype(self, xp):
        """rms: float32 input -> float32 output."""
        x = xp.asarray(np.ones(64, dtype=np.float32))
        out = ckmath.rms(x)
        assert out.dtype == xp.float32, f"Expected float32, got {out.dtype}"

    def test_normalize_preserves_complex64_dtype(self, xp):
        """normalize: complex64 input -> complex64 output."""
        x = xp.asarray(np.array([1 + 1j, 2 + 2j], dtype=np.complex64))
        for mode in ("unit_energy", "peak", "average_power"):
            out = ckmath.normalize(x, mode=mode)
            assert out.dtype == xp.complex64, (
                f"mode={mode!r}: expected complex64, got {out.dtype}"
            )

    def test_rms_axis(self, xp, xpt):
        """Verify RMS over all elements and per-row."""
        x = xp.array([[1.0, 1.0], [2.0, 2.0]])
        xpt.assert_allclose(ckmath.rms(x), xp.sqrt(2.5))
        xpt.assert_allclose(ckmath.rms(x, axis=1), [1.0, 2.0])


class TestDecibels:
    """dB / linear conversions."""

    def test_db_to_linear_power_vs_amplitude(self, xp):
        """power=True uses 10x convention; power=False uses 20x."""
        assert ckmath.db_to_linear(10.0, power=True) == pytest.approx(10.0)
        assert ckmath.db_to_linear(20.0, power=False) == pytest.approx(10.0)

    def test_linear_to_db_is_inverse_of_db_to_linear(self, xp):
        """linear_to_db and db_to_linear are inverses of each other."""
        val = 15.5
        assert ckmath.linear_to_db(
            ckmath.db_to_linear(val, power=True), power=True
        ) == pytest.approx(val)
        assert ckmath.linear_to_db(
            ckmath.db_to_linear(val, power=False), power=False
        ) == pytest.approx(val)

    def test_linear_to_db_zero_is_negative_inf_no_warning(self, xp):
        """linear_to_db(0) returns -inf cleanly without warning."""
        res = ckmath.linear_to_db(0.0)
        assert np.isneginf(res)


class TestLinearTrend:
    """Estimation and removal of linear phase/carrier ramps."""

    def test_linear_trend_slope_per_sample(self, xp, xpt):
        """_linear_trend_slope: recovers a known per-channel slope in units/sample."""
        n = 512
        idx = np.arange(n, dtype=np.float64)
        y = np.stack([0.25 * idx + 3.0, -0.75 * idx - 11.0])
        slope = _linear_trend_slope(xp.asarray(y))
        xpt.assert_allclose(slope, xp.asarray(np.array([0.25, -0.75])), rtol=1e-9)

    def test_linear_trend_slope_with_explicit_axis(self, xp, xpt):
        """_linear_trend_slope: a non-uniform x axis gives a slope per unit x."""
        x = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
        y = (2.0 * x + 5.0)[None, :]
        slope = _linear_trend_slope(xp.asarray(y), x=xp.asarray(x))
        xpt.assert_allclose(slope, xp.asarray(np.array([2.0])), rtol=1e-9)

    def test_linear_trend_slope_stays_on_device(self, xp):
        """_linear_trend_slope: the result is a device array (no implicit transfer)."""
        y = xp.asarray(np.random.default_rng(1).normal(size=(2, 64)))
        assert isinstance(_linear_trend_slope(y), xp.ndarray)

    def test_remove_linear_trend_strips_ramp_and_keeps_mean(self, xp, xpt):
        """_remove_linear_trend: ramp removed, mean preserved, slope reported."""
        n = 1024
        idx = np.arange(n, dtype=np.float64)
        rng = np.random.default_rng(7)
        fluct = rng.normal(scale=0.01, size=n)
        y = 0.05 * idx + 2.0 + fluct
        y2 = xp.asarray(y[None, :])

        detrended, slope = _remove_linear_trend(y2)
        xpt.assert_allclose(slope, xp.asarray(np.array([0.05])), atol=1e-4)
        assert float(xp.mean(detrended)) == pytest.approx(float(np.mean(y)), abs=1e-9)
        xpt.assert_allclose(
            detrended[0] - float(np.mean(y)),
            xp.asarray(fluct - fluct.mean()),
            atol=5e-3,
        )

    def test_remove_linear_trend_degenerate_length(self, xp):
        """_remove_linear_trend: a single-sample record does not divide by zero."""
        y = xp.asarray(np.array([[4.0]]))
        detrended, slope = _remove_linear_trend(y)
        assert np.isfinite(float(slope[0]))
        assert float(detrended[0, 0]) == 4.0


class TestMoments:
    """``_moments``: the fused GPU reduction against the plain NumPy sums."""

    @pytest.mark.parametrize("dtype", ["complex64", "complex128", "float32", "float64"])
    def test_matches_the_host_reference(self, xp, dtype):
        """``<|x|²>`` and ``<|x|⁴>`` per channel in float64, within float32
        rounding of the double-precision host sums (3 channels, a different
        power per channel): 2^17 + 5 samples take the two-stage GPU path with
        a remainder, 3000 the single stage."""
        rng = np.random.default_rng(0)
        for n in (2**17 + 5, 3000):
            x = rng.standard_normal((3, n)) * np.array([[0.5], [1.0], [3.0]])
            if dtype.startswith("complex"):
                x = x + 1j * rng.standard_normal(x.shape)
            x = x.astype(dtype)
            p = np.abs(x.astype(np.complex128)) ** 2
            m2, m4 = _moments(xp.asarray(x), xp)
            assert m2.dtype == np.float64 and m2.shape == (3, 1)
            rtol = 1e-6 if dtype in ("complex64", "float32") else 1e-12
            m2, m4 = to_device(m2, "cpu")[:, 0], to_device(m4, "cpu")[:, 0]
            np.testing.assert_allclose(m2, p.mean(axis=-1), rtol=rtol)
            np.testing.assert_allclose(m4, (p * p).mean(axis=-1), rtol=rtol)

    @pytest.mark.parametrize("kurtosis", [1.0, 1.32, 1.95])
    def test_gain_matches_the_host_formula(self, xp, kurtosis):
        """The fused GPU gain equals the NumPy formula: moment estimate,
        clipped to ``[0, M2]``, the power gain without moment contrast
        (``kurtosis`` 1.95, within ``_MOMENT_GAP`` of 2) or without a moment
        estimate (the third channel, ``2 M2² < M4``), and 1 without power."""
        m2 = np.array([[1.3], [0.7], [1.0], [0.0]])
        m4 = np.array([[2.1], [0.8], [2.5], [0.0]])
        want = _moment_gain(m2, m4, np, kurtosis, 2.0, True, np.float32)
        got = _moment_gain(xp.asarray(m2), xp.asarray(m4), xp, kurtosis, 2.0, True,
                           np.float32)  # fmt: skip
        assert got.dtype == np.float32
        np.testing.assert_allclose(to_device(got, "cpu"), want, rtol=1e-7)
