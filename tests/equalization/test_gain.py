"""Tests for commkit.equalization.gain: estimate_gain and correct_gain."""

import numpy as np
import pytest

from commkit import equalization
from commkit.core import Signal
from tests.common.conversions import to_numpy


class TestDataAidedGain:
    """estimate_gain / correct_gain: the amplitude of the reference in the
    symbols, scored against the true gain and against oracle LLRs."""

    N = 100_000

    def _received(self, xp, gains, esn0_db, seed=0):
        """16-QAM ``a·e^{j0.3}·s + n`` per channel with ``E|n|^2 = a^2/SNR``."""
        from commkit.mapping import Constellation

        rng = np.random.default_rng(seed)
        c = Constellation.qam(16)
        idx = rng.integers(0, 16, (len(gains), self.N))
        s = c.points[idx].astype(np.complex64)
        a = np.asarray(gains)[:, None]
        sigma = a * np.sqrt(10 ** (-esn0_db / 10) / 2)
        n = sigma * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape))
        r = (a * np.exp(0.3j) * s + n).astype(np.complex64)
        return c, idx, xp.asarray(s), xp.asarray(r)

    def test_gain_is_unbiased_at_low_snr(self, xp):
        """At Es/N0 = 0 dB the gain error is ``Re<n s*>/<|s|^2>``, of
        relative std ``sqrt(1 / (2 N SNR)) = 2.2e-3``: the estimate stays
        within 5 sigma of the true gains (measured 0.08 %), and a rotation does
        not touch it.  A power normalization, the baseline, reads
        ``a sqrt(1 + 1/SNR) = 1.41 a`` and fails the same bound."""
        gains = [0.37, 1.9]
        _, _, s, r = self._received(xp, gains, 0.0)
        g = to_numpy(equalization.estimate_gain(r, s).value)
        bound = 5 * np.sqrt(1 / (2 * self.N))
        np.testing.assert_allclose(g / gains, 1.0, atol=bound)
        power_gain = np.sqrt(np.mean(np.abs(to_numpy(r)) ** 2, axis=-1))
        assert np.all(np.abs(power_gain / gains - 1.0) > bound)

    def test_blind_gain_is_unbiased_under_any_phase(self, xp):
        """``blind=True`` at Es/N0 = 0 dB, with the constant rotation and a
        frequency offset of 1e-3 cycles per symbol on top: the moment (M2M4)
        estimate ignores the phase.  Its relative spread on 1e5 symbols of
        16-QAM is about 0.3 % (0.06 dB measured on 2^14), so the bound is 1.5 %;
        the power normalization's 1.41 a fails it."""
        from commkit.mapping import Constellation

        gains = [0.37, 1.9]
        c, _, _, r = self._received(xp, gains, 0.0)
        ramp = xp.exp(2j * np.pi * 1e-3 * xp.arange(self.N)).astype(xp.complex64)
        g = equalization.estimate_gain(r * ramp, blind=True, constellation=c).value
        np.testing.assert_allclose(to_numpy(g) / gains, 1.0, atol=0.015)
        with pytest.raises(ValueError, match="drop reference"):
            equalization.estimate_gain(r, r, blind=True, constellation=c)
        with pytest.raises(ValueError, match="constellation"):
            equalization.estimate_gain(r, blind=True)
        # A near-Gaussian (shaped) constellation has no moment contrast and
        # gets the power normalization's gain, as documented.
        shaped = Constellation.qam(64).shaped(entropy=4.5)
        g = equalization.estimate_gain(r, blind=True, constellation=shaped).value
        power = np.sqrt(np.mean(np.abs(to_numpy(r)) ** 2, axis=-1))
        np.testing.assert_allclose(to_numpy(g), power, rtol=1e-6)

    def test_corrected_llrs_reach_the_oracle_gmi(self, xp):
        """LLRs of normalized symbols after ``correct_gain``, with
        ``noise_variance``, give the GMI of the oracle LLRs (true gain, true
        noise variance) on the same noise: both errors are O(1/sqrt N) and
        the GMI is stationary in the scale and the variance, so the loss is
        second order (bound 5e-3 bit, measured 6e-4).  Without the gain
        correction the normalized symbols sit at ``1/sqrt(2)`` of the
        constellation's scale and lose 0.1 bit (measured 0.764 against
        0.865 bit)."""
        from commkit.mapping import compute_llr
        from commkit.math import normalize
        from commkit.metrics import noise_variance

        c, idx, s, r = self._received(xp, [0.37], 0.0, seed=4)
        r, s = r[0], s[0]
        r = r * np.complex64(np.exp(-0.3j))  # carrier recovery is not under test
        bits = c.bit_labels[idx[0]].reshape(-1)

        def gmi(llrs):
            sign = 1.0 - 2.0 * bits
            loss = np.log2(1.0 + np.exp(-sign * to_numpy(llrs).reshape(-1)))
            return (
                c.bits_per_symbol - loss.reshape(-1, c.bits_per_symbol).sum(-1).mean()
            )

        oracle = gmi(compute_llr(r / np.float32(0.37), constellation=c, noise_var=1.0))
        y = normalize(r, mode="average_power")
        corrected = equalization.correct_gain(y, equalization.estimate_gain(y, s))
        nv = noise_variance(corrected, s)
        assert gmi(compute_llr(corrected, constellation=c, noise_var=nv)) == (
            pytest.approx(oracle, abs=5e-3)
        )
        baseline = gmi(compute_llr(y, constellation=c, noise_var=noise_variance(y, s)))
        assert oracle - baseline > 0.05

    def test_correct_gain_keeps_precision_and_signal(self, xp, xpt):
        """``samples / g`` per channel, in the samples' precision; a Signal
        stays a Signal with its properties, and a 0-d gain serves every
        channel."""
        x = xp.asarray(
            (np.ones((2, 8)) * np.array([[2.0], [0.5]])).astype(np.complex64)
        )
        est = equalization.GainEstimate(value=xp.asarray([2.0, 0.5]))
        y = equalization.correct_gain(x, est)
        assert y.dtype == xp.complex64
        xpt.assert_allclose(y, xp.ones((2, 8), dtype=xp.complex64), rtol=1e-7)
        sig = Signal(samples=x, sampling_rate=2e9, symbol_rate=1e9)
        out = equalization.correct_gain(
            sig, equalization.GainEstimate(value=xp.asarray(2.0))
        )
        assert isinstance(out, Signal) and out.sampling_rate == 2e9
        xpt.assert_allclose(out.samples, x / 2)

    def test_estimate_gain_keeps_double_precision(self, xp) -> None:
        """The gain is accumulated and returned in float64 (it was rounded
        to the symbols' float32 first)."""
        rng = np.random.default_rng(1)
        s = (rng.standard_normal(1000) + 1j * rng.standard_normal(1000)).astype(
            np.complex64
        )
        r = (s * np.float32(0.7) + np.complex64(0.01)).astype(np.complex64)
        g = float(
            to_numpy(equalization.estimate_gain(xp.asarray(r), xp.asarray(s)).value)
        )
        s64, r64 = s.astype(np.complex128), r.astype(np.complex128)
        expect = abs(np.mean(r64 * np.conj(s64))) / np.mean(np.abs(s64) ** 2)
        # Products in complex64, means in complex128: ~4e-9 measured; the
        # float32 result was off by 3.7e-8 here.
        assert g == pytest.approx(expect, rel=1e-8)

    def test_validation(self, xp):
        x = xp.ones((2, 8), dtype=xp.complex64)
        with pytest.raises(TypeError, match="GainEstimate"):
            equalization.correct_gain(x, 2.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="channel"):
            equalization.correct_gain(x, equalization.GainEstimate(value=xp.ones(3)))
        with pytest.raises(ValueError, match="finite and > 0"):
            equalization.correct_gain(
                x, equalization.GainEstimate(value=xp.asarray([1.0, 0.0]))
            )
        with pytest.raises(ValueError, match="reference"):
            equalization.estimate_gain(x)
        with pytest.raises(ValueError, match="leaves no symbol"):
            equalization.estimate_gain(x, x, num_skip_symbols=8)
        with pytest.raises(ValueError, match="shape mismatch"):
            equalization.estimate_gain(x, x[:, :4])
