"""Intensity-modulation metrics: extinction_ratio, q_factor, eye_opening."""

import numpy as np
import pytest

from commkit import Constellation, generate
from commkit.impairments import apply_intensity_modulation
from commkit.metrics import extinction_ratio, eye_opening, q_factor


def _levels(num_levels, n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, num_levels, n)


class TestExtinctionRatio:
    def test_modulator_extinction(self, xp):
        """A Mach-Zehnder modulator driven from peak to null (bias at
        quadrature, drive ∓0.5 Vπ: the phase difference π(b + v) runs from 0
        to π) puts out exactly its own extinction ratio, 25 dB; the opposite
        drive inverts the levels and reads -25 dB."""
        bits = _levels(2, 4096, seed=1)
        ref = xp.asarray(bits.astype(np.float32))
        for sign in (1, -1):
            drive = xp.asarray((sign * (0.5 - bits)).astype(np.float32))
            field = apply_intensity_modulation(drive, extinction_ratio_db=25.0)
            er = extinction_ratio(xp.abs(field) ** 2, ref)
            assert er == pytest.approx(sign * 25.0, abs=1e-3)

    def test_zero_mean_noise_and_offsets(self, xp):
        """Zero-mean noise leaves the ratio of the level means: ER 10 dB
        (levels 0.1 and 1) with noise of standard deviation 0.05 reads within
        5 standard errors (0.05 / sqrt(N/2) relative to 0.1: 0.06 dB for
        2^14 symbols) of 10 dB; an offset of 0.1, a dark current, lowers it
        to 10 log10(1.1 / 0.2) = 7.40 dB."""
        rng = np.random.default_rng(2)
        bits = _levels(2, 2**14, seed=3)
        x = np.where(bits == 1, 1.0, 0.1) + 0.05 * rng.standard_normal(bits.size)
        ref = xp.asarray(bits.astype(np.float32))
        er = extinction_ratio(xp.asarray(x.astype(np.float32)), ref)
        assert er == pytest.approx(10.0, abs=5 * 4.343 * 0.05 / np.sqrt(2**13) / 0.1)
        offset = extinction_ratio(xp.asarray((x + 0.1).astype(np.float32)), ref)
        assert offset == pytest.approx(7.40, abs=0.1)

    def test_channels_and_inversion(self, xp):
        """Per channel, levels ordered by the reference: an inverted
        channel reads the negative ratio."""
        bits = _levels(2, 1024, seed=4)
        up = np.where(bits == 1, 1.0, 0.1)
        x = xp.asarray(np.stack([up, 1.1 - up]).astype(np.float32))
        ref = xp.asarray(np.stack([bits, bits]).astype(np.float32))
        er = extinction_ratio(x, ref)
        assert isinstance(er, np.ndarray) and er.shape == (2,)
        np.testing.assert_allclose(er, [10.0, -10.0], atol=1e-4)


class TestQFactor:
    def test_level_dependent_noise(self, xp):
        """On-off keying with σ_0 = 0.05 and σ_1 = 0.15 (signal-dependent
        noise): Q = 1 / 0.2 = 5, 13.98 dB, measured within 5 standard errors
        (relative sqrt(1/(2n)) on each σ, n = 2^15 per level: 0.03 dB); and
        the threshold where the tails meet, μ_0 + Q σ_0, errs on Q(Q) =
        2.9e-7 of the symbols, as the Gaussian model says.  Pooling the
        noise of both levels, (σ_0² + σ_1²)/2, would read 0.97 dB lower."""
        rng = np.random.default_rng(5)
        bits = _levels(2, 2**16, seed=6)
        x = np.where(bits == 1, 1.0 + 0.15 * rng.standard_normal(bits.size),
                     0.05 * rng.standard_normal(bits.size))  # fmt: skip
        q = q_factor(
            xp.asarray(x.astype(np.float32)), xp.asarray(bits.astype(np.float32))
        )
        assert q == pytest.approx(20 * np.log10(5.0), abs=5 * 0.03)

    def test_worst_eye_of_pam4(self, xp):
        """PAM-4 with a compressed top level (levels 0, 1, 2, 2.6, noise 0.1
        on all): the eyes' Q are 5, 5 and 3; the result is the top one,
        9.54 dB, against 13.98 dB for the equally spaced levels.  An
        inverted eye gives nan."""
        rng = np.random.default_rng(7)
        idx = _levels(4, 2**16, seed=8)
        ref = xp.asarray((2.0 * idx - 3).astype(np.float32))
        noise = 0.1 * rng.standard_normal(idx.size)
        for levels, expected in (([0, 1, 2, 2.6], 3.0), ([0, 1, 2, 3], 5.0)):
            x = xp.asarray((np.asarray(levels)[idx] + noise).astype(np.float32))
            q = q_factor(x, ref)
            assert q == pytest.approx(20 * np.log10(expected), abs=0.1), levels
        x = xp.asarray((np.asarray([0, 2, 1, 3])[idx] + noise).astype(np.float32))
        assert np.isnan(q_factor(x, ref))

    def test_signal_from_generate(self, xp):
        """A Signal carries its reference: unipolar PAM-4 symbols read their
        own levels exactly (a noiseless eye: inf)."""
        sig = generate(Constellation.pam(4), num_symbols=256, symbol_rate=1e9,
                       device="gpu" if xp is not np else "cpu")  # fmt: skip
        detected = sig.replace(samples=(sig.samples.real + 2).astype(xp.float32))
        assert q_factor(detected) == np.inf
        assert eye_opening(detected) == pytest.approx(1.0, abs=1e-5)


class TestEyeOpening:
    def test_peak_distortion(self, xp):
        """Noiseless PAM-4 through h = [1, 0.1, -0.05]: every eye opens by
        h_0 d - 3 d (|h_1| + |h_2|), relative 1 - 3 · 0.15 = 0.55, once the
        record holds the worst patterns (each of the 8 per eye edge has
        probability 1/64: 2^14 symbols hold them all).  The level means
        that set the spacing carry the record's own mean ISI, about
        Σ|h_k| · 2.24 / sqrt(4096) = 5e-3 of a spacing at most (measured
        3e-4): tolerance 5e-3."""
        idx = _levels(4, 2**14, seed=9)
        a = 2.0 * idx - 3
        x = np.convolve(a, [1.0, 0.1, -0.05])[: a.size]
        got = eye_opening(xp.asarray(x[2:].astype(np.float32)),
                          xp.asarray(a[2:].astype(np.float32)))  # fmt: skip
        assert got == pytest.approx(0.55, abs=5e-3)

    def test_closed_eye(self, xp):
        """Two ISI taps of 0.25 close a PAM-4 eye: 1 - 3 · 0.5 = -0.5 (the
        spacing as above, within 0.01)."""
        idx = _levels(4, 2**14, seed=10)
        a = 2.0 * idx - 3
        x = np.convolve(a, [1.0, 0.25, 0.25])[: a.size]
        got = eye_opening(xp.asarray(x[2:]), xp.asarray(a[2:]))
        assert got == pytest.approx(-0.5, abs=0.01)


class TestValidation:
    def test_errors(self, xp):
        x = xp.ones(16, dtype=xp.float32)
        ref = xp.asarray(np.tile([0.0, 1.0], 8).astype(np.float32))
        with pytest.raises(TypeError, match="real"):
            q_factor(x + 0j, ref)
        with pytest.raises(ValueError, match="reference"):
            q_factor(x)
        with pytest.raises(ValueError, match="levels"):
            q_factor(x, xp.zeros(16, dtype=xp.float32))
        with pytest.raises(ValueError, match="real"):
            extinction_ratio(x, ref + 1j)
        with pytest.raises(ValueError, match="shape"):
            eye_opening(x[:8], ref)
        with pytest.raises(ValueError, match="missing"):
            ref2 = xp.asarray(
                np.stack([np.tile([0.0, 1.0], 8), np.tile([0.0, 2.0], 8)])
            )
            q_factor(xp.stack([x, x]), ref2.astype(xp.float32))
