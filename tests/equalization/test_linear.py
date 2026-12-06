"""Linear equalizers: channel estimate, zero-forcing / MMSE correction
(estimate_channel, correct_channel) and apply_taps."""

import numpy as np
import pytest

from commkit import equalization
from commkit.core import Signal
from tests.common import theory
from tests.common.conversions import to_numpy


def _peak_lag(xp, y, x):
    """Lag in samples of the circular cross-correlation peak of ``y`` against ``x``."""
    c = xp.fft.ifft(xp.fft.fft(y) * xp.conj(xp.fft.fft(x)))
    k = int(xp.argmax(xp.abs(c)))
    return k if k < c.size // 2 else k - c.size


class TestZFEqualizer:
    """Tests for the Zero-Forcing / MMSE block equalizer."""

    def test_identity_channel(self, xp, xpt):
        """ZF should be a no-op for a unit impulse channel."""
        n = 128
        channel = xp.array([1.0 + 0j], dtype=xp.complex64)

        rng = xp.random.RandomState(0)
        symbols = (rng.randn(n) + 1j * rng.randn(n)).astype(xp.complex64)

        equalized = equalization.correct_channel(symbols, channel)

        xpt.assert_allclose(equalized, symbols, atol=1e-5)

    def test_simple_channel_inversion(self, xp, xpt):
        """ZF should invert a simple 2-tap channel."""
        n = 256
        channel = xp.array([1.0, 0.5], dtype=xp.complex64)

        # Generate known signal and apply channel via FFT
        rng = xp.random.RandomState(42)
        tx = (rng.randn(n) + 1j * rng.randn(n)).astype(xp.complex64)

        # Apply Channel
        rx = xp.convolve(tx, channel, mode="full")[:n]

        equalized = equalization.correct_channel(rx, channel)

        xpt.assert_allclose(equalized, tx, atol=1e-4)

    def test_center_inverts_noncausal_channel(self, xp, xpt):
        """center=c marks lag 0 at index c: taps before it are precursors."""
        n = 256
        channel = xp.array([0.25, 1.0, 0.4j], dtype=xp.complex64)
        rng = xp.random.RandomState(7)
        tx = (rng.randn(n) + 1j * rng.randn(n)).astype(xp.complex64)

        # rx[k] = 0.25 tx[k + 1] + tx[k] + 0.4j tx[k - 1]
        rx = xp.convolve(tx, channel, mode="full")[1 : n + 1]

        equalized = equalization.correct_channel(rx, channel, center_tap=1)

        # The last sample lacks the precursor of tx[n], so skip the edges.
        xpt.assert_allclose(equalized[8:-8], tx[8:-8], atol=1e-4)

    @pytest.mark.parametrize("estimate_dtype", ["float64", "complex128"])
    def test_samples_set_the_precision(self, xp, xpt, estimate_dtype):
        """A double-precision estimate does not promote complex64 samples,
        SISO or MIMO (whose 2x2 path runs its own inversion)."""
        rng = xp.random.RandomState(3)
        tx = (rng.randn(2, 256) + 1j * rng.randn(2, 256)).astype(xp.complex64)
        siso = xp.asarray([1.0, 0.5], dtype=estimate_dtype)
        rx = xp.convolve(tx[0], siso.astype(xp.complex64), mode="full")[:256]
        out = equalization.correct_channel(rx, siso)
        assert out.dtype == xp.complex64
        xpt.assert_allclose(out, tx[0], atol=1e-4)
        mimo = xp.zeros((2, 2, 2), dtype=estimate_dtype)
        mimo[0, 0, 0] = mimo[1, 1, 0] = 1.0
        mimo[0, 1, 1] = mimo[1, 0, 1] = 0.3
        assert equalization.correct_channel(tx, mimo).dtype == xp.complex64

    def test_batches_do_not_change_the_output(self, xp, xpt, monkeypatch):
        """MIMO ZF over batches of 3 blocks equals the one-batch result."""
        import commkit._overlap_save as ols

        rng = xp.random.RandomState(4)
        tx = (rng.randn(2, 10_000) + 1j * rng.randn(2, 10_000)).astype(xp.complex64)
        h = xp.zeros((2, 2, 3), dtype=xp.complex64)
        h[0, 0, 0] = h[1, 1, 0] = 1.0
        h[0, 1, 2] = h[1, 0, 1] = 0.3j
        whole = equalization.correct_channel(tx, h)
        monkeypatch.setattr(ols, "_OLS_ELEMENTS", 2 * 1024 * 3)
        xpt.assert_allclose(equalization.correct_channel(tx, h), whole, atol=1e-5)

    @pytest.mark.parametrize("center", [-1, 3])
    def test_center_out_of_range_raises(self, xp, center):
        channel = xp.array([0.25, 1.0, 0.4j], dtype=xp.complex64)
        samples = xp.ones(64, dtype=xp.complex64)
        with pytest.raises(ValueError, match="center"):
            equalization.correct_channel(samples, channel, center_tap=center)

    @pytest.mark.parametrize(
        "taps", [[1.0, -0.9, 0.1], [0.2, 1.0, 0.2]], ids=["near-null", "two-sided"]
    )
    def test_mse_matches_theory(self, xp, taps):
        """On a unit-power white input with white noise σ², the equalized
        MSE is the theoretical per-bin value: MMSE ``mean σ²/(|H|² + σ²)``,
        ZF ``mean σ²/|H|²``, within 10 % (2e4 samples, several overlap-save
        blocks).  So MMSE beats ZF, by a factor ~5 near the spectral null."""
        n, sigma2 = 20000, 0.01
        rng = np.random.default_rng(42)
        tx = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
        noise = np.sqrt(sigma2 / 2) * (
            rng.standard_normal(n) + 1j * rng.standard_normal(n)
        )
        rx = (np.convolve(tx, taps)[:n] + noise).astype(np.complex64)
        h_fft = np.fft.fft(taps, 4096)
        interior = slice(100, n - 100)
        for nv, expected in (
            (sigma2, theory.mmse_mse(h_fft, sigma2, 1.0)),
            (0.0, float(np.mean(sigma2 / np.abs(h_fft) ** 2))),
        ):
            out = to_numpy(
                equalization.correct_channel(
                    xp.asarray(rx),
                    xp.asarray(np.asarray(taps, np.complex64)),
                    noise_var=nv,
                )
            )
            mse = float(np.mean(np.abs(out[interior] - tx[interior]) ** 2))
            assert mse == pytest.approx(expected, rel=0.1), (nv, mse, expected)

    def test_identity_channel_returns_the_input(self, xp, xpt):
        """A unit impulse channel: ZF returns the samples, SISO and per
        channel of a (C, N) record."""
        rng = np.random.default_rng(0)
        for shape in ((64,), (2, 64)):
            rx = xp.asarray((rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
                            .astype(np.complex64))  # fmt: skip
            out = equalization.correct_channel(
                rx, xp.asarray([1.0 + 0j], dtype=xp.complex64)
            )
            xpt.assert_allclose(out, rx, rtol=1e-5, atol=1e-6)

    def test_signal_input_returns_signal(self, xp, xpt):
        """Signal input returns a Signal with the equalized samples."""
        n = 128
        channel = xp.array([1.0 + 0j], dtype=xp.complex64)
        data = xp.ones(n, dtype=xp.complex64)
        sig = Signal(samples=data, sampling_rate=1.0, symbol_rate=1.0)

        out_sig = equalization.correct_channel(sig, channel)
        out_arr = equalization.correct_channel(data, channel)

        assert isinstance(out_sig, Signal)
        xpt.assert_allclose(out_sig.samples, out_arr)


class TestApplyTaps:
    """Tests for apply_taps (frozen-weight inference pass)."""

    def test_signal_input_returns_signal_at_symbol_rate(self, xp, xpt):
        """Signal input: sps is taken from the signal and sampling_rate is
        set to symbol_rate on the returned Signal."""
        n = 256
        sps = 2
        weights = xp.array([1.0 + 0j], dtype=xp.complex64)  # single-tap identity
        data = xp.ones(n, dtype=xp.complex64)
        sig = Signal(samples=data, sampling_rate=sps * 1e6, symbol_rate=1e6)

        out_sig = equalization.apply_taps(sig, weights, normalize=False)
        out_arr = equalization.apply_taps(data, weights, sps=sps, normalize=False)

        assert isinstance(out_sig, Signal)
        assert out_sig.sampling_rate == 1e6
        xpt.assert_allclose(out_sig.samples, out_arr)

    @staticmethod
    def _direct(x, w, sps, pad_mode, prefix):
        """The documented sum, window by window, in complex128."""
        num_ch, n = x.shape
        num_taps = w.shape[-1]
        c = num_taps // 2
        n_sym = n // sps
        right = n_sym * sps - n + num_taps - 1 - c
        if prefix is not None:
            # The last c prefix samples (prefix[:, -c:] takes all at c = 0).
            left = prefix[:, prefix.shape[1] - c :]
            p = np.concatenate([left, x, np.zeros((num_ch, right))], axis=1)
        else:
            mode = "constant" if pad_mode == "zeros" else pad_mode
            p = np.pad(x, ((0, 0), (c, right)), mode=mode)
        return np.stack(
            [np.einsum("ijt,jt->i", w.conj(), p[:, k * sps : k * sps + num_taps])
             for k in range(n_sym)], axis=1,
        )  # fmt: skip

    @pytest.mark.parametrize("pad_mode", ["zeros", "edge", "reflect", "prefix"])
    @pytest.mark.parametrize(
        ("num_ch", "num_taps", "sps", "n"),
        [(1, 1, 1, 100), (2, 21, 2, 5000), (2, 22, 3, 4001), (3, 300, 1, 3000)],
    )
    def test_matches_the_direct_sum(self, xp, xpt, pad_mode, num_ch, num_taps, sps, n):
        """The overlap-save path equals the butterfly sum of the docstring
        at every symbol, edges included, odd and even tap counts and an sps
        that does not divide the FFT block (measured -134 dB, complex64)."""
        rng = np.random.default_rng(num_taps)
        x = rng.standard_normal((num_ch, n)) + 1j * rng.standard_normal((num_ch, n))
        w = rng.standard_normal((num_ch, num_ch, num_taps)) + 1j * rng.standard_normal(
            (num_ch, num_ch, num_taps)
        )
        x, w = x.astype(np.complex64), w.astype(np.complex64)
        prefix = x[:, -num_taps:] if pad_mode == "prefix" else None
        y = equalization.apply_taps(
            xp.asarray(x),
            xp.asarray(w),
            sps=sps,
            normalize=False,
            pad_mode="zeros" if prefix is not None else pad_mode,
            samples_prefix=None if prefix is None else xp.asarray(prefix),
        )
        ref = self._direct(x.astype(complex), w.astype(complex), sps, pad_mode, prefix)
        assert y.dtype == np.complex64 and y.shape == ref.shape
        xpt.assert_allclose(y, xp.asarray(ref), rtol=0, atol=1e-5 * np.abs(ref).max())

    def test_weights_of_another_channel_count_raise(self, xp):
        with pytest.raises(ValueError, match="weights must be"):
            equalization.apply_taps(
                xp.ones((2, 64), np.complex64), xp.ones((3, 3, 5), np.complex64), sps=1
            )


class TestZF3x3:
    """Tests for the ZF/MMSE equalizer with 3+ channel MIMO (uses linalg.inv)."""

    def test_zf_3x3_identity(self, xp, xpt):
        """ZF on 3x3 identity channel should be a no-op (linalg.inv path)."""
        n = 256
        rng = xp.random.RandomState(0)
        symbols = (rng.randn(3, n) + 1j * rng.randn(3, n)).astype(xp.complex64)

        # 3x3 identity impulse response
        channel = xp.zeros((3, 3, 1), dtype=xp.complex64)
        for i in range(3):
            channel[i, i, 0] = 1.0

        equalized = equalization.correct_channel(symbols, channel)

        assert equalized.shape == (3, n)
        xpt.assert_allclose(equalized, symbols, atol=1e-4)

    def test_zf_3x3_inversion(self, xp, xpt):
        """ZF should invert a non-trivial 3x3 single-tap MIMO channel."""
        n = 256
        rng = xp.random.RandomState(42)
        tx = (rng.randn(3, n) + 1j * rng.randn(3, n)).astype(xp.complex64)

        # Single-tap 3x3 mixing matrix
        H = xp.array(
            [[[1.0], [0.3], [0.0]], [[0.0], [1.0], [0.2]], [[0.1], [0.0], [1.0]]],
            dtype=xp.complex64,
        )

        # Apply channel: rx[i] = sum_j H[i,j] * tx[j]
        rx = xp.zeros_like(tx)
        for i in range(3):
            for j in range(3):
                rx[i] += H[i, j, 0] * tx[j]

        equalized = equalization.correct_channel(rx, H, noise_var=0.0)

        assert equalized.shape == (3, n)
        xpt.assert_allclose(equalized, tx, atol=1e-3)

    def test_mimo_3x3_inverts_the_channel(self, xp, xpt):
        """A 3x3 two-tap channel with cross-coupling (``rx_i = Σ_j
        convolve(tx_j, H[i, j])[:N]``): ZF recovers the noiseless input, and
        with noise MMSE (noise_var = σ²) has a lower MSE than ZF."""
        h = np.zeros((3, 3, 2), np.complex64)
        for i in range(3):
            h[i, i] = [1.0, 0.2]
        h[0, 1, 0], h[2, 0, 1] = 0.3, -0.25j
        rng = np.random.default_rng(0)
        tx = ((rng.standard_normal((3, 512)) + 1j * rng.standard_normal((3, 512)))
              / np.sqrt(2)).astype(np.complex64)  # fmt: skip
        rx = np.array([sum(np.convolve(tx[j], h[i, j])[:512] for j in range(3))
                       for i in range(3)]).astype(np.complex64)  # fmt: skip
        out = equalization.correct_channel(xp.asarray(rx), xp.asarray(h))
        xpt.assert_allclose(out, xp.asarray(tx), atol=1e-5)
        noise = rng.standard_normal(rx.shape) + 1j * rng.standard_normal(rx.shape)
        noisy = xp.asarray((rx + noise * np.sqrt(0.01 / 2)).astype(np.complex64))
        mse = [
            float(np.mean(np.abs(to_numpy(equalization.correct_channel(noisy, xp.asarray(h), noise_var=nv)) - tx) ** 2))
            for nv in (0.0, 0.01)
        ]  # fmt: skip
        assert mse[1] < mse[0], mse


class TestEstimateChannel:
    """Welch-H1 data-aided (MIMO) channel estimator."""

    def test_flat_gain_siso(self, xp, xpt):
        """A flat complex-gain channel y=g·x -> B(f) ≈ g at every bin."""
        rng = xp.random.RandomState(0)
        n = 1 << 16
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(xp.complex64)
        g = 2.0 - 1.0j
        y = (g * x).astype(xp.complex64)
        B = equalization.estimate_channel(y, x, nfft=256, regularization=1e-3).response
        assert B.shape == (256,)
        xpt.assert_allclose(B, xp.full_like(B, g), rtol=2e-2, atol=2e-2)

    def test_instantaneous_mimo_mix(self, xp, xpt):
        """A memoryless 2x2 mixing matrix -> B(f) ≈ M at every bin (incl. crosstalk)."""
        rng = xp.random.RandomState(1)
        n = 1 << 16
        x = (rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))).astype(
            xp.complex64
        )
        M = xp.asarray([[1.0, 0.3j], [-0.2, 0.9]], dtype=xp.complex64)
        y = (M @ x).astype(xp.complex64)
        B = equalization.estimate_channel(y, x, nfft=256, regularization=1e-3).response
        assert B.shape == (256, 2, 2)
        xpt.assert_allclose(B[64], M, rtol=3e-2, atol=3e-2)

    def test_siso_memory_frequency_response(self, xp, xpt):
        """A short FIR channel -> B(f) ≈ H(f) = fft(h)."""
        rng = xp.random.RandomState(2)
        n = 1 << 16
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(xp.complex64)
        h = xp.asarray([1.0, 0.5, -0.25], dtype=xp.complex64)
        y = xp.convolve(x, h)[:n].astype(xp.complex64)
        B = equalization.estimate_channel(y, x, nfft=256, regularization=1e-3).response
        Hf = xp.fft.fft(h, n=256)
        xpt.assert_allclose(B, Hf, rtol=0.1, atol=0.05)

    def test_taps_form_centered_impulse(self, xp, xpt):
        """num_taps returns a centred, Hann-tapered impulse response (delta for flat)."""
        rng = xp.random.RandomState(3)
        n = 1 << 16
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(xp.complex64)
        y = (1.5 * x).astype(xp.complex64)
        est = equalization.estimate_channel(
            y, x, nfft=256, regularization=1e-3, num_taps=65
        )
        taps = est.taps
        assert est.center_tap == 32
        assert taps.shape == (65,)
        peak = int(xp.argmax(xp.abs(taps)))
        assert peak == 32  # centre of 65 taps
        xpt.assert_allclose(taps[peak], xp.asarray(1.5 + 0j), rtol=0.1, atol=0.1)

    def test_even_num_taps_returns_exactly_num_taps(self, xp, xpt):
        """An even num_taps returns num_taps taps with an untapered lag 0 at L // 2."""
        rng = xp.random.RandomState(3)
        n = 1 << 16
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(xp.complex64)
        y = (1.5 * x).astype(xp.complex64)
        est = equalization.estimate_channel(
            y, x, nfft=256, regularization=1e-3, num_taps=16
        )
        taps = est.taps
        assert est.center_tap == 8
        assert taps.shape == (16,)
        assert int(xp.argmax(xp.abs(taps))) == 8
        xpt.assert_allclose(taps[8], xp.asarray(1.5 + 0j), rtol=0.01, atol=0.01)

    @pytest.mark.parametrize("num_taps", [15, 16, 31])
    def test_estimate_composes_with_correct_channel(self, xp, num_taps):
        """correct_channel(rx, estimate) reproduces tx at lag 0, as the raw
        taps do with center_tap=L // 2."""
        rng = xp.random.RandomState(5)
        n = 1 << 15
        tx = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / 2**0.5
        tx = tx.astype(xp.complex64)
        h = xp.asarray([0.25, 1.0, 0.4j], dtype=xp.complex64)
        rx = xp.convolve(tx, h)[:n].astype(xp.complex64)

        est = equalization.estimate_channel(rx, tx, num_taps=num_taps)
        out = equalization.correct_channel(rx, est)
        raw = equalization.correct_channel(rx, est.taps, center_tap=num_taps // 2)
        assert bool(xp.all(out == raw))

        assert _peak_lag(xp, out, tx) == 0
        # The Hann taper attenuates the off-centre taps, so the inversion is
        # approximate: about -20 dB at 15 taps, -30 dB at 31.
        err = float(xp.mean(xp.abs(out[64:-64] - tx[64:-64]) ** 2))
        assert err < 10 ** (-1.5)

    def test_mimo_estimate_composes_with_correct_channel(self, xp, xpt):
        """MIMO taps come back as (C, C, L) and invert the channel with center."""
        rng = xp.random.RandomState(4)
        n = 1 << 14
        x = (rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))).astype(
            xp.complex64
        )
        M = xp.asarray([[1.0, 0.1], [0.0, 1.0]], dtype=xp.complex64)
        y = (M @ x).astype(xp.complex64)
        est = equalization.estimate_channel(y, x, nfft=128, num_taps=63)
        assert est.taps.shape == (2, 2, 63) and est.response.shape == (128, 2, 2)
        out = equalization.correct_channel(y, est, noise_var=1e-2)
        assert out.shape == (2, n)
        xpt.assert_allclose(out[:, 64:-64], x[:, 64:-64], atol=0.1)

    def test_signal_input_unwraps_both_arguments(self, xp, xpt):
        """Signal input for either/both arguments unwraps to .samples; output
        stays an estimate of arrays (a channel is not signal-domain data)."""
        rng = xp.random.RandomState(0)
        n = 1 << 14
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(xp.complex64)
        g = 2.0 - 1.0j
        y = (g * x).astype(xp.complex64)
        ref_sig = Signal(samples=x, sampling_rate=1.0, symbol_rate=1.0)
        rx_sig = Signal(samples=y, sampling_rate=1.0, symbol_rate=1.0)

        B_sig = equalization.estimate_channel(
            rx_sig, ref_sig, nfft=256, regularization=1e-3
        ).response
        B_arr = equalization.estimate_channel(
            y, x, nfft=256, regularization=1e-3
        ).response

        assert not isinstance(B_sig, Signal)
        xpt.assert_allclose(B_sig, B_arr)

    def test_default_taps_span_the_welch_segment(self, xp):
        """num_taps=None gives nfft taps centred on nfft // 2."""
        rng = xp.random.RandomState(6)
        x = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(
            xp.complex64
        )
        est = equalization.estimate_channel(x, x, nfft=128)
        assert est.taps.shape == (128,) and est.center_tap == 64
        assert int(xp.argmax(xp.abs(est.taps))) == 64

    def test_center_tap_with_an_estimate_raises(self, xp):
        x = xp.ones(256, dtype=xp.complex64)
        est = equalization.ChannelEstimate(
            xp.asarray([1.0 + 0j], dtype=xp.complex64), 0, xp.ones(8, xp.complex64)
        )
        with pytest.raises(ValueError, match="center_tap"):
            equalization.correct_channel(x, est, center_tap=0)

    def test_correct_channel_validation(self, xp):
        x = xp.ones(64, dtype=xp.complex64)
        h = xp.asarray([1.0 + 0j], dtype=xp.complex64)
        with pytest.raises(ValueError, match="noise_var"):
            equalization.correct_channel(x, h, noise_var=-0.1)
        with pytest.raises(ValueError, match="noise_var"):
            equalization.correct_channel(x, h, noise_var=float("nan"))
        with pytest.raises(ValueError, match="non-empty"):
            equalization.correct_channel(x, xp.zeros(0, dtype=xp.complex64))
        with pytest.raises(ValueError, match="shape"):
            equalization.correct_channel(x, xp.ones((2, 3), dtype=xp.complex64))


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


class TestReviewEdgeCases:
    """Edge cases of the 2026-12 review: near-singular MIMO channels, one
    sample, gain precision, a silent channel."""

    def test_singular_mimo_channel_stays_finite(self, xp) -> None:
        """Both receivers see the same mixture: H H^H is singular in every
        bin.  In complex64 the 1e-12 regularization vanished and the 2x2
        Cramer inverse divided 0 by 0; designed in complex128 it is finite."""
        rng = np.random.default_rng(0)
        x = (
            rng.standard_normal((2, 4096)) + 1j * rng.standard_normal((2, 4096))
        ).astype(np.complex64)
        h = np.zeros((2, 2, 3), dtype=np.complex64)
        h[:, :, 0] = 1.0  # rank 1
        y = equalization.correct_channel(xp.asarray(x), xp.asarray(h))
        assert np.all(np.isfinite(to_numpy(y)))

    def test_estimate_channel_needs_two_samples(self, xp) -> None:
        one = xp.ones(1, dtype=xp.complex64)
        with pytest.raises(ValueError, match="at least 2 samples"):
            equalization.estimate_channel(one, one)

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

    def test_silent_channel_raises(self, xp) -> None:
        x = xp.zeros((2, 512), dtype=xp.complex64)
        x[0] = 1.0
        with pytest.raises(ValueError, match="no power"):
            equalization.cma(x, num_taps=7, sps=1)
