"""Field recovery after square-law detection: correct_square_law."""

import numpy as np
import pytest

from commkit import Signal
from commkit.equalization import KramersKronig, SSBICancellation, correct_square_law
from tests.common.conversions import to_numpy


def _one_sided(n, oversampling, seed, lower=False):
    """A unit-power signal whose spectrum fills ``(0, B]`` exactly (``[-B,
    0)`` for the lower sideband), sampled at ``oversampling · B``."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n, 1 / oversampling)
    band = (f < 0) & (f >= -1.0) if lower else (f > 0) & (f <= 1.0)
    spectrum = np.where(band, rng.standard_normal(n) + 1j * rng.standard_normal(n), 0)
    s = np.fft.ifft(spectrum)
    return s / np.sqrt(np.mean(np.abs(s) ** 2))


def _error_db(got, s):
    return 10 * np.log10(np.mean(np.abs(to_numpy(got) - s) ** 2))


class TestKramersKronig:
    @pytest.mark.parametrize(
        ("cspr_db", "upsampling", "bound_db"), [(16, 4, -150), (12, 8, -120)]
    )
    def test_exact_above_the_minimum_phase_condition(
        self, xp, cspr_db, upsampling, bound_db
    ):
        """A Gaussian single sideband sampled at 4 times its bandwidth: above
        the minimum-phase condition (``|E|`` stays above 0.27 of the carrier
        at 12 dB, 0.53 at 16 dB) the field comes back exactly once the
        intensity is interpolated before the logarithm, whose aliasing the
        return to the input's rate discards: measured -188 dB at 16 dB
        (``upsampling=4``) and -144 dB at 12 dB (8), against -38 dB and
        -29 dB without interpolation."""
        s = _one_sided(2**15, 4, seed=3)
        a = 10 ** (cspr_db / 20)
        intensity = xp.asarray(np.abs(a + s) ** 2)
        got = correct_square_law(intensity, KramersKronig(upsampling=upsampling))
        assert got.dtype == xp.complex128
        assert _error_db(got, s) < bound_db
        plain = _error_db(correct_square_law(intensity, KramersKronig()), s)
        assert -40 < plain < -28

    def test_fails_below_it(self, xp):
        """At a carrier-to-signal power ratio of 2 dB the field winds around
        the origin (``|E|`` down to 0.01 of the carrier), the logarithm's
        phase is no longer its Hilbert transform, and the error stays near
        -10 dB however finely the intensity is interpolated."""
        s = _one_sided(2**15, 4, seed=1)
        intensity = xp.asarray(np.abs(10**0.1 + s) ** 2)
        got = correct_square_law(intensity, KramersKronig(upsampling=8))
        assert _error_db(got, s) > -15

    @pytest.mark.parametrize("n", [2**14, 2**14 + 1])
    def test_single_precision_and_lower_sideband(self, xp, n):
        """float32 intensity gives complex64, accurate to its precision
        (16 dB, 4 times the band, ``upsampling=4``: measured -111 to -120 dB,
        bound -100 dB), for even and odd records; the lower sideband takes
        the conjugate phase, and the wrong sideband fails."""
        s = _one_sided(n, 4, seed=2, lower=True)
        intensity = xp.asarray((np.abs(10**0.8 + s) ** 2).astype(np.float32))
        method = KramersKronig(upsampling=4)
        got = correct_square_law(intensity, method, sideband="lower")
        assert got.dtype == xp.complex64
        assert _error_db(got, s) < -100
        assert _error_db(correct_square_law(intensity, method), s) > 0


class TestInterpolation:
    @pytest.mark.parametrize("n", [16, 17])
    def test_fourier_interpolation_is_exact(self, xp, xpt, n):
        """The intensity's interpolation before the logarithm reproduces a
        band-limited periodic record between its samples, a tone at the
        Nyquist frequency of an even record included (its bin splits
        between ``±fs/2``), and the return to the input's rate inverts it
        for a field without a Nyquist component (the KK field lies inside
        the band)."""
        from commkit.equalization.square_law import _decimate, _interpolate

        k = np.arange(n)
        tone = 2.0 + np.cos(np.pi * k) * (n % 2 == 0) + np.sin(2 * np.pi * 3 * k / n)
        dense = _interpolate(xp.asarray(tone), 4)
        t = np.arange(4 * n) / 4
        expected = (2.0 + np.cos(np.pi * t) * (n % 2 == 0)
                    + np.sin(2 * np.pi * 3 * t / n))  # fmt: skip
        xpt.assert_allclose(dense, xp.asarray(expected), atol=1e-12)
        inside = 2.0 + np.exp(2j * np.pi * 3 * k / n)
        dense_field = xp.asarray(2.0 + np.exp(2j * np.pi * 3 * t / n))
        xpt.assert_allclose(_decimate(dense_field, n, 4, xp), xp.asarray(inside),
                            atol=1e-12)  # fmt: skip


class TestSSBICancellation:
    def test_converges_where_the_carrier_dominates(self, xp):
        """16 dB carrier, 4 times the band.  The linear receiver
        (``num_iterations=0``) keeps the beat, whose analytic signal has power
        ``2 var(|s|²) / (4 A²) = 1 / (2 A²)`` for a Gaussian sideband
        (``|s|²`` exponential): -19.0 dB, measured -19.0.  Iterations remove
        it, measured -31.3 dB after 1 and -49.3 dB after 3, but KK with
        interpolation is exact (-188 dB)."""
        s = _one_sided(2**15, 4, seed=3)
        a2 = 10**1.6
        intensity = xp.asarray(np.abs(a2**0.5 + s) ** 2)
        errors = [
            _error_db(
                correct_square_law(intensity, SSBICancellation(num_iterations=k)), s
            )
            for k in (0, 1, 3)
        ]
        assert errors[0] == pytest.approx(10 * np.log10(1 / (2 * a2)), abs=0.5)
        assert errors[1] < errors[0] - 8
        assert errors[2] < errors[0] - 25
        kk = correct_square_law(intensity, KramersKronig(upsampling=4))
        assert _error_db(kk, s) < errors[2] - 100


class TestSignal:
    def test_signal_roundtrip(self, xp):
        sig = Signal(samples=xp.asarray(np.ones(64, np.float32) * 4), sampling_rate=1e9)
        out = correct_square_law(sig, KramersKronig())
        assert isinstance(out, Signal) and out.samples.dtype == xp.complex64


class TestValidation:
    def test_errors(self, xp):
        x = xp.ones(64, dtype=xp.float32)
        with pytest.raises(TypeError, match="how"):
            correct_square_law(x, "kk")
        with pytest.raises(TypeError, match="real"):
            correct_square_law(x + 0j, KramersKronig())
        with pytest.raises(ValueError, match="sideband"):
            correct_square_law(x, KramersKronig(), sideband="both")
        with pytest.raises(ValueError, match="num_iterations"):
            SSBICancellation(num_iterations=-1)
        with pytest.raises(ValueError, match="positive"):
            correct_square_law(0 * x, KramersKronig())
