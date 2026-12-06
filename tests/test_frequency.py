"""Tests for Frequency Offset Estimation (FOE) algorithms in commkit.frequency."""

import numpy as np
import pytest

from commkit import frequency, generate, spectral
from commkit.core import Signal
from commkit.filtering import RRC
from commkit.impairments import apply_awgn, apply_frequency_offset
from commkit.mapping import Constellation
from tests.common import theory
from tests.common.conversions import device_of, to_numpy
from tests.common.signals import make_test_psk_signal, make_test_qam_signal

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

FS = 1e6  # 1 MHz sampling rate, common to all tests


def _tone(xp, n, frequency_hz, fs=FS):
    """Unit complex64 tone exp(j2πfn/fs), n = 0 at the first sample."""
    ones = xp.ones(n, dtype=xp.complex64)
    return apply_frequency_offset(ones, offset=frequency_hz, sampling_rate=fs)


SNR_DB = 30  # generous SNR so numerical algorithms converge reliably


def _qam_signal(xp, order, n_symbols, fo_hz=0.0, snr_db=SNR_DB, fs=FS, seed=42):
    """Generate a 1-SPS QAM signal with optional frequency offset and AWGN."""
    return make_test_qam_signal(
        order=order,
        num_symbols=n_symbols,
        sps=1,
        symbol_rate=fs,
        fo_hz=fo_hz,
        snr_db=snr_db,
        seed=seed,
        xp=xp,
    )


def _psk_signal(xp, order, n_symbols, fo_hz=0.0, snr_db=SNR_DB, fs=FS, seed=42):
    """Generate a 1-SPS PSK signal with optional frequency offset and AWGN."""
    return make_test_psk_signal(
        order=order,
        num_symbols=n_symbols,
        sps=1,
        symbol_rate=fs,
        fo_hz=fo_hz,
        snr_db=snr_db,
        seed=seed,
        xp=xp,
    )


# -----------------------------------------------------------------------------
# FOE - M-th Power
# -----------------------------------------------------------------------------


class TestFoeMthPower:
    @pytest.mark.parametrize("order", [4, 16, 64])
    @pytest.mark.parametrize("fo_hz", [5_000.0, -8_000.0, 15_000.0, 1_234.5])
    def test_accuracy_qam(self, xp, order, fo_hz):
        """QAM at 30 dB, 4096 symbols: the 4th power's self-noise (absent for
        QPSK) sets the error, which stays under 2 % of the FFT bin f_s/N
        (4.9 Hz; measured up to 2.3 Hz for 64-QAM), so the sub-bin
        interpolation does its job; QPSK is held to its bound below."""
        sig = _qam_signal(xp, order, 4096, fo_hz=fo_hz)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(),
            sampling_rate=FS,
            constellation=Constellation.qam(order),
        ).value
        bound = 1.5 * 4 * np.sqrt(theory.tone_frequency_crb(10**3, 4096)) * FS
        assert abs(float(est) - fo_hz) < (bound if order == 4 else 0.02 * FS / 4096)

    @pytest.mark.parametrize("search_range", [None, (-30e3, -10e3), (-5e3, 20e3)])
    def test_spectrum_covers_the_search_range(self, xp, xpt, search_range):
        """The diagnostic spectrum is |FFT(x^4)| at the bins of the search
        range (all bins without one, a range across 0 Hz included), in
        ascending frequency, and its peak is the estimate's bin."""
        sig = _qam_signal(xp, 4, 4096, fo_hz=-15_000.0)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(search_range=search_range),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        )
        full = np.abs(np.fft.fft(to_numpy(sig.samples).astype(complex) ** 4))
        f_all = np.fft.fftfreq(4096, 1 / FS)
        lo, hi = (-np.inf, np.inf) if search_range is None else search_range
        sel = np.flatnonzero((f_all >= 4 * lo) & (f_all <= 4 * hi))
        sel = sel[np.argsort(f_all[sel])]
        f = est.spectrum_frequencies
        assert isinstance(f, np.ndarray) and np.all(np.diff(f) > 0)
        np.testing.assert_allclose(f, f_all[sel])
        atol = 1e-5 * full.max()  # float32 FFT
        xpt.assert_allclose(est.spectrum, xp.asarray(full[sel]), rtol=0, atol=atol)
        k = int(np.argmax(to_numpy(est.spectrum)))
        assert abs(f[k] / 4 - float(est.value)) <= FS / 4096 / 4

    @pytest.mark.parametrize("order", [4, 8])
    @pytest.mark.parametrize("fo_hz", [3_000.0, -6_000.0, 777.7])
    def test_accuracy_psk(self, xp, order, fo_hz):
        """M-PSK at 30 dB: the M-th power multiplies the phase noise by M
        (SNR_eff ≈ SNR/M² at high SNR), so the error stays under 1.5x
        M·sqrt(CRB) of a tone at Es/N0 over 4096 samples (QPSK: 0.28 Hz;
        measured 0.11)."""
        sig = _psk_signal(xp, order, 4096, fo_hz=fo_hz)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(),
            sampling_rate=FS,
            constellation=Constellation.psk(order),
        ).value
        bound = 1.5 * order * np.sqrt(theory.tone_frequency_crb(10**3, 4096)) * FS
        assert abs(float(est) - fo_hz) < bound

    def test_zero_offset_within_lock_range(self, xp):
        """No offset: QPSK gives zero within its bound (not merely a value
        inside the lock range ±f_s/8, which is every possible output)."""
        sig = _psk_signal(xp, 4, 4096, fo_hz=0.0)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(),
            sampling_rate=FS,
            constellation=Constellation.psk(4),
        ).value
        bound = 1.5 * 4 * np.sqrt(theory.tone_frequency_crb(10**3, 4096)) * FS
        assert abs(float(est)) < bound

    @pytest.mark.parametrize("qam", [False, True], ids=["qpsk", "16qam"])
    def test_small_offset_inside_one_bin(self, xp, qam):
        """A 10 Hz offset (inside half a bin of the 4th power, 61 Hz here) is
        estimated within the bound like any other, also for 16-QAM, whose
        4th-power tone sits on the mean of ``x^4`` (it was subtracted, and
        bin 0 zeroed, so every offset under half a bin read 30.5 Hz)."""
        if qam:
            sig = _qam_signal(xp, 16, 4096, fo_hz=10.0)
            est = frequency.estimate_frequency_offset(
                sig.samples, frequency.MthPower(), sampling_rate=FS,
                constellation=Constellation.qam(16),
            ).value  # fmt: skip
            assert abs(float(est) - 10.0) < 0.02 * FS / 4096
            return
        sig = _psk_signal(xp, 4, 4096, fo_hz=10.0)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(),
            sampling_rate=FS,
            constellation=Constellation.psk(4),
        ).value
        bound = 1.5 * 4 * np.sqrt(theory.tone_frequency_crb(10**3, 4096)) * FS
        assert abs(float(est) - 10.0) < bound

    def test_search_range_rejects_out_of_range(self, xp):
        """A 20 kHz offset is found precisely by a window around it, and a
        window that excludes it does not return it (the estimate stays in
        the window)."""
        sig = _qam_signal(xp, 4, 8192, fo_hz=20_000.0)
        c = Constellation.qam(4)

        def est(window):
            return float(
                frequency.estimate_frequency_offset(
                    sig.samples, frequency.MthPower(search_range=window),
                    sampling_rate=FS, constellation=c,
                ).value
            )  # fmt: skip

        assert est((15_000.0, 25_000.0)) == pytest.approx(20_000.0, abs=1.0)
        outside = est((-5_000.0, 5_000.0))
        assert -5_000.0 - 200.0 <= outside <= 5_000.0 + 200.0

    @pytest.mark.parametrize(
        ("n_sym", "nfft"), [(1000, None), (3000, None), (1024, 4096)]
    )
    def test_jacobsen_handles_zero_padding(self, xp, n_sym, nfft):
        """Non-power-of-two N and explicit nfft > N stay accurate under zero-padding."""
        fo = 123_456.0
        sig = _qam_signal(xp, 4, n_sym, fo_hz=fo)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(nfft=nfft, interpolation="jacobsen"),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        )
        assert float(est.value) == pytest.approx(fo, abs=250.0)

    def test_search_range_empty_raises(self, xp):
        """Empty search_range raises ValueError."""
        sig = _qam_signal(xp, 4, 1024, fo_hz=0.0)
        with pytest.raises(ValueError, match="empty search window"):
            frequency.estimate_frequency_offset(
                sig.samples,
                frequency.MthPower(search_range=(400_000.0, 500_000.0)),
                sampling_rate=FS,
                constellation=Constellation.qam(4),
            )

    def test_mimo_returns_per_channel(self, xp):
        """MIMO input (C, N) gives one estimate per channel."""
        sig_a = _qam_signal(xp, 4, 2048, fo_hz=5_000.0)
        sig_b = _qam_signal(xp, 4, 2048, fo_hz=5_000.0)
        mimo = xp.stack([sig_a.samples, sig_b.samples], axis=0)  # (2, N)
        est = frequency.estimate_frequency_offset(
            mimo,
            frequency.MthPower(),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        ).value
        assert est.ndim == 1
        assert est.shape == (2,)
        assert all(abs(e - 5_000.0) / 5_000.0 < 0.05 for e in est)

    def test_mimo_combine_channels_returns_scalar(self, xp):
        """MIMO + combined() gives one 0-d estimate."""
        sig_a = _qam_signal(xp, 4, 2048, fo_hz=5_000.0)
        sig_b = _qam_signal(xp, 4, 2048, fo_hz=5_000.0)
        mimo = xp.stack([sig_a.samples, sig_b.samples], axis=0)
        est = (
            frequency.estimate_frequency_offset(
                mimo,
                frequency.MthPower(),
                sampling_rate=FS,
                constellation=Constellation.qam(4),
            )
            .combined()
            .value
        )
        assert est.ndim == 0
        assert abs(est - 5_000.0) / 5_000.0 < 0.05

    def test_circular_neighbors_near_lock_edge(self, xp):
        """Peak near the lock-range boundary uses circular neighbors without clamping bias."""
        # For QPSK (M=4), lock range is ±fs/8. Place tone at 90% of the boundary so
        # the M-th power tone lands near bin nfft-2 (high-frequency edge of spectrum).
        fo_hz = 0.90 * (FS / 8)
        sig = _qam_signal(xp, 4, 4096, fo_hz=fo_hz, snr_db=40)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        ).value
        assert abs(est - fo_hz) / abs(fo_hz) < 0.10

    def test_vectorised_subbin_matches_scalar_c2(self, xp):
        """Vectorised sub-bin path: C=2 channels with same offset, both estimated accurately.

        MIMO accumulates channels coherently (shared k_safe); the vectorisation changes
        only how mu is computed per-channel, not the shared argmax.  Use different seeds
        so each channel has independent noise while sharing the same carrier offset.
        """
        fo_hz = 8_000.0
        sig_a = _qam_signal(xp, 4, 4096, fo_hz=fo_hz, seed=42)
        sig_b = _qam_signal(xp, 4, 4096, fo_hz=fo_hz, seed=99)
        mimo = xp.stack([sig_a.samples, sig_b.samples], axis=0)
        est = frequency.estimate_frequency_offset(
            mimo,
            frequency.MthPower(),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        ).value
        assert abs(est[0] - fo_hz) / abs(fo_hz) < 0.05
        assert abs(est[1] - fo_hz) / abs(fo_hz) < 0.05


# -----------------------------------------------------------------------------
# FOE - Correction functions (frequency half)
# -----------------------------------------------------------------------------


class TestCorrectionFunctions:
    def test_correct_static_frequency_offset_dtype_preserved(self, xp):
        """correct_static_frequency_offset: complex64 input -> complex64 output."""
        sig = _qam_signal(xp, 4, 1024)
        assert sig.samples.dtype == xp.complex64
        corrected = frequency.correct_frequency_offset(
            sig.samples, 5_000.0, sampling_rate=FS
        )
        assert corrected.dtype == xp.complex64

    def test_correct_static_frequency_offset_roundtrip(self, xp):
        """Applying +Δf then correcting with -Δf restores the signal."""
        sig = _qam_signal(xp, 4, 1024)
        original = sig.samples.copy()
        # shift_frequency quantizes to the nearest bin; capture actual offset so
        # the correction can cancel it exactly (no residual due to quantization)
        shifted = spectral.shift_frequency(
            sig.samples, frequency=10_000.0, sampling_rate=FS
        )
        actual_fo = spectral.grid_frequency(
            10_000.0, sampling_rate=FS, num_samples=sig.samples.shape[-1]
        )
        restored = frequency.correct_frequency_offset(
            shifted, actual_fo, sampling_rate=FS
        )
        assert float(xp.max(xp.abs(restored - original))) < 1e-4

    def test_correct_static_frequency_offset_size_one_array(self, xp):
        """A size-1 (non-0-d) offset array (e.g. a single-channel per-channel
        estimate, shape (1,)) must not crash the scalar float() cast - every
        size-1 shape is equivalent to a plain scalar offset."""
        sig = _qam_signal(xp, 4, 1024)
        scalar = frequency.correct_frequency_offset(
            sig.samples, 5_000.0, sampling_rate=FS
        )
        one_d = frequency.correct_frequency_offset(
            sig.samples, xp.asarray([5_000.0]), sampling_rate=FS
        )
        zero_d = frequency.correct_frequency_offset(
            sig.samples, xp.asarray(5_000.0), sampling_rate=FS
        )
        assert float(xp.max(xp.abs(one_d - scalar))) < 1e-9
        assert float(xp.max(xp.abs(zero_d - scalar))) < 1e-9


# -----------------------------------------------------------------------------
# FOE - Scattered Pilots (phase slope)
# -----------------------------------------------------------------------------


class TestFoePilots:
    """Tests for estimate_frequency_offset_pilot_symbols (least-squares phase slope)."""

    N_SAMPLES = 4096
    PILOT_PERIOD = 16  # one pilot every 16 samples -> lock range ±31.25 kHz

    @staticmethod
    def _setup(xp, fo_hz, n_samples=4096, pilot_period=16, snr_db=SNR_DB, fs=FS):
        """
        Build a QPSK-like signal with BPSK (+1) pilots inserted at a regular
        grid, apply an exact frequency offset, and return everything needed
        by the estimator.
        """
        rng = np.random.default_rng(seed=7)
        # Random QPSK-like data (4-point alphabet, unit power)
        symbols = (
            rng.choice([-1, 1], size=n_samples)
            + 1j * rng.choice([-1, 1], size=n_samples)
        ).astype(np.complex64) / np.sqrt(2)

        pilot_indices = np.arange(0, n_samples, pilot_period, dtype=np.intp)
        pilot_values = np.ones(len(pilot_indices), dtype=np.complex64)  # BPSK pilots
        symbols[pilot_indices] = pilot_values  # overwrite data with known pilots

        if snr_db < 100:
            noise_power = 10 ** (-snr_db / 10)
            noise = (
                rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)
            ).astype(np.complex64) * np.sqrt(noise_power / 2)
            symbols = (symbols + noise).astype(np.complex64)

        samples = xp.asarray(symbols)
        samples = apply_frequency_offset(samples, offset=fo_hz, sampling_rate=fs)
        return samples, pilot_indices, pilot_values

    @pytest.mark.parametrize("fo_hz", [1_000.0, 5_000.0, -3_000.0])
    def test_accuracy(self, xp, fo_hz):
        """Estimated offset within 1 % of true offset at 30 dB SNR."""
        samples, pilot_indices, pilot_values = self._setup(xp, fo_hz)
        est = frequency.estimate_frequency_offset(
            samples,
            frequency.PilotSlope(pilot_indices, pilot_values),
            sampling_rate=FS,
        ).value
        assert abs(est - fo_hz) < 0.01 * abs(fo_hz) + 1.0

    def test_zero_offset(self, xp):
        """Zero frequency offset: estimate is within ±20 Hz."""
        samples, pilot_indices, pilot_values = self._setup(xp, fo_hz=0.0)
        est = frequency.estimate_frequency_offset(
            samples,
            frequency.PilotSlope(pilot_indices, pilot_values),
            sampling_rate=FS,
        ).value
        assert abs(est) < 20.0

    def test_mimo_returns_per_channel(self, xp):
        """MIMO input returns ndarray(C,) by default."""
        fo_hz = 2_000.0
        s0, pilot_indices, pilot_values = self._setup(xp, fo_hz)
        s1, _, _ = self._setup(xp, fo_hz)
        samples_mimo = xp.stack([s0, s1], axis=0)  # (2, N)
        est = frequency.estimate_frequency_offset(
            samples_mimo,
            frequency.PilotSlope(pilot_indices, pilot_values),
            sampling_rate=FS,
        ).value
        assert est.ndim == 1
        assert est.shape == (2,)
        assert all(abs(e - fo_hz) < 0.01 * fo_hz + 1.0 for e in est)

    def test_mimo_combine_channels_returns_scalar(self, xp):
        """MIMO + combined() gives one 0-d estimate."""
        fo_hz = 2_000.0
        s0, pilot_indices, pilot_values = self._setup(xp, fo_hz)
        s1, _, _ = self._setup(xp, fo_hz)
        samples_mimo = xp.stack([s0, s1], axis=0)
        est = (
            frequency.estimate_frequency_offset(
                samples_mimo,
                frequency.PilotSlope(pilot_indices, pilot_values),
                sampling_rate=FS,
            )
            .combined()
            .value
        )
        assert est.ndim == 0
        assert abs(est - fo_hz) < 0.01 * fo_hz + 1.0


# -----------------------------------------------------------------------------
# FOE - Mengali-Morelli multi-lag
# -----------------------------------------------------------------------------


class TestFoeMengaliMorelli:
    """Tests for estimate_frequency_offset_mengali_morelli."""

    @pytest.mark.parametrize("fo_hz", [5_000.0, -12_000.0, 30_000.0])
    @pytest.mark.parametrize("order", [4, 16])
    def test_blind_qam_accuracy(self, xp, fo_hz, order):
        """Blind QAM mode: estimate within 2 % of true offset at 30 dB SNR."""
        sig = _qam_signal(xp, order, 4096, fo_hz=0.0)  # generate without offset
        sig = sig.replace(
            samples=apply_frequency_offset(sig.samples, offset=fo_hz, sampling_rate=FS)
        )
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MengaliMorelli(),
            sampling_rate=FS,
            constellation=Constellation.qam(order),
        ).value
        assert abs(est - fo_hz) / abs(fo_hz) < 0.02

    @pytest.mark.parametrize("fo_hz", [4_000.0, -8_000.0])
    def test_data_aided_accuracy(self, xp, fo_hz):
        """Data-aided mode: estimate within 1 % using known reference (exact mixing)."""
        sig = generate(
            Constellation.psk(4),
            num_symbols=4096,
            symbol_rate=FS,
            sps=1,
            pulse=RRC(0.35),
        ).to(device_of(xp))
        ideal = sig.samples.copy()
        sig = sig.replace(samples=apply_awgn(sig.samples, esn0_db=25, sps=1))
        sig = sig.replace(
            samples=apply_frequency_offset(sig.samples, offset=fo_hz, sampling_rate=FS)
        )
        est = frequency.estimate_frequency_offset(
            sig.samples * xp.conj(ideal),
            frequency.MengaliMorelli(power=1),
            sampling_rate=FS,
        ).value
        assert abs(est - fo_hz) / abs(fo_hz) < 0.01

    def test_large_offset_near_nyquist(self, xp):
        """M&M lock range [-fs/2, fs/2]: succeeds at 40 % of Nyquist where Kay wraps."""
        N = 4096
        fo_hz = 0.40 * FS  # 40 % of sampling rate
        tone = _tone(xp, N, fo_hz)
        # Generic blind mode (no modulation - pure tone)
        est = frequency.estimate_frequency_offset(
            tone, frequency.MengaliMorelli(), sampling_rate=FS
        ).value
        assert abs(est - fo_hz) < 0.02 * fo_hz

    def test_generic_blind_pure_tone(self, xp):
        """Generic mode (no modulation): pure tone estimated accurately."""
        N = 2048
        fo_hz = 7_500.0
        tone = _tone(xp, N, fo_hz)
        est = frequency.estimate_frequency_offset(
            tone, frequency.MengaliMorelli(), sampling_rate=FS
        ).value
        assert abs(est - fo_hz) < 500.0

    def test_mimo_returns_per_channel(self, xp):
        """MIMO (C, N) input returns ndarray(C,) by default."""
        fo_hz = 6_000.0
        sig_a = _qam_signal(xp, 4, 2048, fo_hz=0.0)
        sig_b = _qam_signal(xp, 4, 2048, fo_hz=0.0)
        mimo = apply_frequency_offset(
            xp.stack([sig_a.samples, sig_b.samples], axis=0),
            offset=fo_hz,
            sampling_rate=FS,
        )
        est = frequency.estimate_frequency_offset(
            mimo,
            frequency.MengaliMorelli(),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        ).value
        assert est.ndim == 1
        assert est.shape == (2,)
        assert all(abs(e - fo_hz) / fo_hz < 0.02 for e in est)

    def test_mimo_combine_channels_returns_scalar(self, xp):
        """MIMO + combined() gives one 0-d estimate."""
        fo_hz = 6_000.0
        sig_a = _qam_signal(xp, 4, 2048, fo_hz=0.0)
        sig_b = _qam_signal(xp, 4, 2048, fo_hz=0.0)
        mimo = apply_frequency_offset(
            xp.stack([sig_a.samples, sig_b.samples], axis=0),
            offset=fo_hz,
            sampling_rate=FS,
        )
        est = (
            frequency.estimate_frequency_offset(
                mimo,
                frequency.MengaliMorelli(),
                sampling_rate=FS,
                constellation=Constellation.qam(4),
            )
            .combined()
            .value
        )
        assert est.ndim == 0
        assert abs(est - fo_hz) / fo_hz < 0.02

    def test_custom_max_lag(self, xp):
        """Custom max_lag parameter: still converges to correct estimate (exact mixing)."""
        fo_hz = 3_000.0
        sig = _qam_signal(xp, 4, 2048, fo_hz=0.0)
        sig = sig.replace(
            samples=apply_frequency_offset(sig.samples, offset=fo_hz, sampling_rate=FS)
        )
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MengaliMorelli(max_lag=16),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        ).value
        assert abs(est - fo_hz) / fo_hz < 0.05


# -----------------------------------------------------------------------------
# FOE - Regression: Jacobsen interpolation, WLSQ pilots
# -----------------------------------------------------------------------------


class TestFoeRegression:
    def test_jacobsen_vs_parabolic_accuracy(self, xp):
        """Jacobsen interpolation accuracy is at least as good as parabolic for N=256."""
        fo_hz = 7_777.0  # non-round number to stress sub-bin interpolation
        sig = _qam_signal(xp, 4, 256, fo_hz=fo_hz)
        est_j = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(interpolation="jacobsen"),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        ).value
        est_p = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(interpolation="parabolic"),
            sampling_rate=FS,
            constellation=Constellation.qam(4),
        ).value
        # Jacobsen error must be ≤ parabolic error (with generous 20 % slack for noise)
        assert abs(est_j - fo_hz) <= abs(est_p - fo_hz) * 1.2 + 100.0

    def test_mth_power_short_signal_raises(self, xp):
        """M-th power FOE raises ValueError for signals shorter than 8 samples."""
        short = xp.ones(5, dtype=xp.complex64)
        with pytest.raises(ValueError, match="too short"):
            frequency.estimate_frequency_offset(
                short,
                frequency.MthPower(),
                sampling_rate=FS,
                constellation=Constellation.qam(4),
            )

    def test_pilot_wlsq_vs_ols_at_snr(self, xp):
        """WLSQ pilot FOE returns a valid estimate; result within 2% of true offset."""
        fo_hz = 5_000.0
        n_samples = 2048
        pilot_period = 8
        rng = np.random.default_rng(42)
        symbols = (
            rng.choice([-1, 1], size=n_samples)
            + 1j * rng.choice([-1, 1], size=n_samples)
        ).astype(np.complex64) / np.sqrt(2)
        pilot_indices = np.arange(0, n_samples, pilot_period, dtype=np.intp)
        pilot_values = np.ones(len(pilot_indices), dtype=np.complex64)
        symbols[pilot_indices] = pilot_values
        noise = (
            rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)
        ).astype(np.complex64) * np.sqrt(10 ** (-SNR_DB / 10) / 2)
        symbols = (symbols + noise).astype(np.complex64)
        samples = apply_frequency_offset(
            xp.asarray(symbols), offset=fo_hz, sampling_rate=FS
        )
        est = frequency.estimate_frequency_offset(
            samples,
            frequency.PilotSlope(pilot_indices, pilot_values, snr_weighted=True),
            sampling_rate=FS,
        ).value
        assert abs(est - fo_hz) / fo_hz < 0.02


# =============================================================================
# CORRECT FREQUENCY OFFSET - REAL AND MIMO BRANCHES
# =============================================================================


class TestFoeScaleInvariance:
    """The power-law estimators do not depend on the record's scale."""

    @pytest.mark.parametrize(
        "method",
        [frequency.MthPower(), frequency.MengaliMorelli()],
        ids=["mth-power", "mengali-morelli"],
    )
    @pytest.mark.parametrize("scale", [1e-12, 1e10], ids=["weak", "adc-counts"])
    def test_estimate_survives_extreme_scales(self, xp, method, scale) -> None:
        """x^4 of a complex64 record at 1e-12 underflows (1e-48) and at 1e10
        overflows (1e40); the record scaled by a power of two first gives
        the unit-scale estimate (to the float32 rounding of the scaling)."""
        sig = _qam_signal(xp, 4, 4096, fo_hz=12_000.0)
        kw = {"sampling_rate": FS, "constellation": Constellation.qam(4)}
        ref = frequency.estimate_frequency_offset(sig.samples, method, **kw)
        x = (sig.samples * scale).astype(xp.complex64)
        got = frequency.estimate_frequency_offset(x, method, **kw)
        assert float(got.value) == pytest.approx(float(ref.value), abs=1.0)

    def test_mengali_morelli_needs_two_samples(self, xp) -> None:
        with pytest.raises(ValueError, match="at least 2 samples"):
            frequency.estimate_frequency_offset(
                xp.ones(1, dtype=xp.complex64),
                frequency.MengaliMorelli(power=1),
                sampling_rate=FS,
            )


class TestCorrectFrequencyOffsetBranches:
    """Branches for real-valued and MIMO input in correct_static_frequency_offset."""

    def test_real_float32_input(self, xp):
        """Real float32 input is cast to complex64 and frequency-corrected."""

        N = 256
        t = xp.arange(N, dtype=xp.float32) / 1e6
        # Simple real cosine as stand-in for a real-baseband signal
        sig = xp.cos(t)
        sig = sig.astype(xp.float32)
        out = frequency.correct_frequency_offset(sig, 5000.0, sampling_rate=1e6)
        assert out.dtype == xp.complex64
        assert out.shape == sig.shape


# -----------------------------------------------------------------------------
# FOE - find_bias_tone
# -----------------------------------------------------------------------------


class TestFindBiasTone:
    """Tests for find_bias_tone (log-parabolic CW tone locator)."""

    @pytest.mark.parametrize(
        "fs,tone_hz",
        [
            (1e6, 100e3),  # 100 kHz at 1 MHz  -> bin ~409  (well away from DC/Nyquist)
            (1e9, 250e6),  # 250 MHz at 1 GHz  -> bin ~1024
            (2.5e9, 500e6),  # 500 MHz at 2.5 GHz -> bin ~819
            (2.5e9, -400e6),  # -400 MHz at 2.5 GHz -> bin ~3424 (negative freq)
        ],
    )
    def test_pure_cw_within_one_bin(self, xp, fs, tone_hz):
        """Recovered frequency is within 1 FFT bin of the true tone (N=4096)."""
        N = 4096
        nfft = 1 << int(np.ceil(np.log2(N)))
        bin_width = fs / nfft
        seg = _tone(xp, N, tone_hz, fs)
        est = frequency.estimate_frequency_offset(
            seg, frequency.SpectralPeak(), sampling_rate=fs
        ).value
        assert abs(est - tone_hz) < bin_width

    def test_log_parabolic_beats_argmax(self, xp):
        """Log-parabolic interpolation is more accurate than argmax-only for a mid-bin tone."""
        fs = 1e6
        N = 4096
        nfft = 1 << int(np.ceil(np.log2(N)))
        bin_width = fs / nfft
        # Place tone at 0.3 bins above an integer bin (maximal argmax bias region)
        tone_hz = 10.0 * bin_width + 0.3 * bin_width
        seg_np = _tone(np, N, tone_hz, fs)

        # Argmax-only reference (nearest bin centre, no interpolation)
        X_np = np.fft.fft(seg_np, n=nfft)
        freqs_np = np.fft.fftfreq(nfft, d=1.0 / fs)
        k_peak = int(np.argmax(np.abs(X_np)))
        est_argmax = float(freqs_np[k_peak])

        seg_xp = xp.asarray(seg_np)
        est_interp = frequency.estimate_frequency_offset(
            seg_xp, frequency.SpectralPeak(), sampling_rate=fs
        ).value

        assert abs(est_interp - tone_hz) < abs(est_argmax - tone_hz)

    def test_search_window_rejects_stronger_interferer(self, xp):
        """target_frequency + search_band rejects a 10x stronger out-of-band tone."""
        fs = 1e9
        N = 4096
        seg = _tone(xp, N, 100e6, fs) + 10.0 * _tone(xp, N, 400e6, fs)
        est = frequency.estimate_frequency_offset(
            seg,
            frequency.SpectralPeak(target_frequency=100e6, search_band=50e6),
            sampling_rate=fs,
        ).value
        assert abs(est - 100e6) < 10e6

    def test_partial_search_params_raises(self, xp):
        """Providing only one of target_frequency / search_band raises ValueError."""
        N = 256
        seg = _tone(xp, N, 1e5, 1e6)
        with pytest.raises(ValueError, match="both be given or both omitted"):
            frequency.estimate_frequency_offset(
                seg, frequency.SpectralPeak(target_frequency=1e5), sampling_rate=1e6
            )
        with pytest.raises(ValueError, match="both be given or both omitted"):
            frequency.estimate_frequency_offset(
                seg, frequency.SpectralPeak(search_band=10e3), sampling_rate=1e6
            )

    def test_empty_search_window_raises(self, xp):
        """Search window outside the FFT grid raises ValueError."""
        N = 128
        seg = _tone(xp, N, 1e5, 1e6)
        with pytest.raises(ValueError, match="empty search window"):
            # beyond Nyquist for fs=1 MHz
            frequency.estimate_frequency_offset(
                seg,
                frequency.SpectralPeak(target_frequency=2e6, search_band=100.0),
                sampling_rate=1e6,
            )

    @pytest.mark.parametrize("tone_hz", [50e3, 200e3])
    def test_gpu_matches_cpu_within_1hz(self, xp, tone_hz):
        """GPU and CPU backends agree to within 1 Hz on the same segment."""
        fs = 1e6
        N = 4096
        seg_np = _tone(np, N, tone_hz, fs)
        est_cpu = frequency.estimate_frequency_offset(
            seg_np, frequency.SpectralPeak(), sampling_rate=fs
        ).value
        est_dev = frequency.estimate_frequency_offset(
            xp.asarray(seg_np), frequency.SpectralPeak(), sampling_rate=fs
        ).value
        assert abs(est_cpu - est_dev) < 1.0

    def test_circular_neighbors_at_nyquist_edge(self, xp):
        """Tone near the Nyquist edge (bin nfft-2) is estimated without clamping bias."""
        fs = 1e6
        N = 512
        nfft = 1 << int(np.ceil(np.log2(N)))
        bin_width = fs / nfft
        # Place tone 2 bins below Nyquist - peak at nfft-2, neighbors wrap to nfft-3 and nfft-1
        tone_hz = -(fs / 2) + 2 * bin_width
        seg = _tone(xp, N, tone_hz, fs)
        est = frequency.estimate_frequency_offset(
            seg, frequency.SpectralPeak(), sampling_rate=fs
        ).value
        assert abs(est - tone_hz) < 2 * bin_width


# -----------------------------------------------------------------------------
# FOE - correct_frequency_offset_blockwise
# -----------------------------------------------------------------------------


def _block_estimate(n, block_size, overlap, values, sampling_rate=1e6):
    """A BlockwiseFrequencyEstimate with given per-block values."""
    starts, length = frequency._block_starts(n, block_size, overlap)
    centers = np.array([st + (length - 1) / 2.0 for st in starts])
    block_values = np.asarray(values(len(starts)), dtype=np.float64)
    return frequency.BlockwiseFrequencyEstimate(
        value=np.asarray(block_values.mean(axis=-1)),
        weights=np.ones(block_values.shape[:-1]),
        sampling_rate=sampling_rate,
        block_centers=centers,
        block_values=block_values,
        num_samples=n,
    )


class TestCorrectFrequencyOffsetBlockwise:
    """Blockwise estimation (block_size=) and its PCHIP correction."""

    FS = 1e6

    def test_corrects_constant_offset(self, xp):
        """Known constant block estimates of a 10 kHz offset remove it: the
        corrected record equals the offset-free one up to one constant
        phase (the integration start), to float32 accuracy."""
        fs = self.FS
        fo_hz = 10_000.0
        N = 4096
        clean = _qam_signal(xp, 4, N, fo_hz=0.0).samples
        sig = _qam_signal(xp, 4, N, fo_hz=fo_hz)
        est = _block_estimate(N, 512, 0.5, lambda b: np.full(b, fo_hz))
        corrected = to_numpy(
            frequency.correct_frequency_offset(sig.samples, est, sampling_rate=fs)
        )
        clean = to_numpy(clean)
        rot = np.vdot(clean, corrected) / abs(np.vdot(clean, corrected))
        np.testing.assert_allclose(corrected, clean * rot, atol=1e-4)

    @pytest.mark.parametrize("rows", [1, 2], ids=["shared", "per-channel"])
    def test_phase_is_the_integrated_pchip_of_the_blocks(self, xp, xpt, rows):
        """The removed phase is ``2π/fs · cumsum`` of the PCHIP-interpolated
        block values, anchored at ``theta[0] = 0`` and held constant outside
        the block centers."""
        from scipy.interpolate import PchipInterpolator

        N = 6000
        rng = np.random.default_rng(5)
        est = _block_estimate(
            N, 1024, 0.5, lambda b: rng.uniform(-2e4, 2e4, (rows, b) if rows > 1 else b)
        )
        out = frequency.correct_frequency_offset(
            xp.ones((2, N), dtype=xp.complex64), est, sampling_rate=self.FS
        )
        centers = est.block_centers
        n = np.clip(np.arange(N, dtype=np.float64), centers[0], centers[-1])
        df = PchipInterpolator(centers, np.atleast_2d(est.block_values), axis=-1)(n)
        theta = 2 * np.pi / self.FS * np.cumsum(df, axis=-1)
        theta = np.broadcast_to(theta - theta[:, :1], (2, N))
        xpt.assert_allclose(out, xp.asarray(np.exp(-1j * theta)), atol=2e-6)

    def test_constant_blockwise_matches_static_phase_origin(self, xp, xpt):
        """A constant blockwise estimate matches static correction (theta[0] == 0)."""
        N = 4096
        fo_hz = 10_000.0
        sig = _qam_signal(xp, 4, N, fo_hz=fo_hz).samples
        est = _block_estimate(N, 512, 0.5, lambda b: np.full(b, fo_hz))
        out_block = frequency.correct_frequency_offset(sig, est, sampling_rate=self.FS)
        out_static = frequency.correct_frequency_offset(
            sig, fo_hz, sampling_rate=self.FS
        )
        xpt.assert_allclose(out_block, out_static, atol=2e-5)

    def test_output_on_same_device(self, xp):
        """Output array is on the same backend as the input."""
        sig = xp.ones(2048, dtype=xp.complex64)
        est = _block_estimate(2048, 512, 0.5, lambda b: np.zeros(b))
        out = frequency.correct_frequency_offset(sig, est, sampling_rate=self.FS)
        assert type(out) is type(sig)
        assert out.shape == sig.shape

    def test_one_estimate_per_block(self, xp):
        """A blockwise method gives one value per block, centred in the block."""
        N, block_size, overlap = 4096, 512, 0.5
        step = max(1, round(block_size * (1.0 - overlap)))
        starts = list(range(0, N - block_size + 1, step))
        sig = _qam_signal(xp, 4, N, fo_hz=6_000.0)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(block_size=block_size, overlap=overlap),
            sampling_rate=self.FS,
            constellation=Constellation.qam(4),
        )
        assert est.block_values.shape == (len(starts),)
        np.testing.assert_allclose(
            est.block_centers, np.array(starts) + (block_size - 1) / 2
        )
        values = to_numpy(est.block_values)
        assert np.all(np.abs(values - 6_000.0) < 600.0)

    def test_pchip_no_overshoot_monotone_input(self, xp):
        """Monotone block estimates -> finite output (no blow-up from overshoot)."""
        N = 4096
        est = _block_estimate(N, 512, 0.5, lambda b: np.arange(b) * 500.0)
        out = frequency.correct_frequency_offset(
            xp.ones(N, dtype=xp.complex64), est, sampling_rate=self.FS
        )
        np.testing.assert_array_equal(np.isfinite(to_numpy(out)), True)

    def test_overlap_zero(self, xp):
        """overlap=0: output has correct shape and is finite."""
        est = _block_estimate(4096, 512, 0.0, lambda b: np.full(b, 1000.0))
        out = frequency.correct_frequency_offset(
            xp.ones(4096, dtype=xp.complex64), est, sampling_rate=self.FS
        )
        assert out.shape == (4096,)
        np.testing.assert_array_equal(np.isfinite(to_numpy(out)), True)

    def test_single_block_fallback(self, xp):
        """Record shorter than block_size: one block, output shape matches input."""
        N = 200
        sig = _qam_signal(xp, 4, N, fo_hz=3_000.0)
        est = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(block_size=512),
            sampling_rate=self.FS,
            constellation=Constellation.qam(4),
        )
        assert est.block_values.shape == (1,)
        out = frequency.correct_frequency_offset(
            sig.samples, est, sampling_rate=self.FS
        )
        assert out.shape == (N,)
        np.testing.assert_array_equal(np.isfinite(to_numpy(out)), True)

    def test_mimo_combined_is_shared(self, xp, xpt):
        """combined() applies one shared correction to every channel."""
        C, N = 2, 4096
        fo_hz = 7_000.0
        sig_a = _qam_signal(xp, 4, N, fo_hz=fo_hz)
        sig_b = _qam_signal(xp, 4, N, fo_hz=fo_hz)
        mimo = xp.stack([sig_a.samples, sig_b.samples], axis=0)
        est = frequency.estimate_frequency_offset(
            mimo, frequency.MthPower(power=4, block_size=512), sampling_rate=self.FS
        ).combined()
        assert est.block_values.ndim == 1
        out = frequency.correct_frequency_offset(mimo, est, sampling_rate=self.FS)
        assert out.shape == (C, N)
        xpt.assert_allclose(
            np.abs(to_numpy(out[0])), np.abs(to_numpy(out[1])), rtol=1e-5
        )

    def test_bias_tone_tracking(self, xp):
        """A SpectralPeak method with block_size tracks a CW tone."""
        fs = 1e9
        N = 8192
        tone_hz = 100e6
        sig = _tone(xp, N, tone_hz, fs)
        method = frequency.SpectralPeak(
            target_frequency=tone_hz, search_band=20e6, block_size=1024
        )
        est = frequency.estimate_frequency_offset(sig, method, sampling_rate=fs)
        quarter_bin = fs / 1024 / 4  # three-bin fit bias stays below this
        assert np.all(np.abs(to_numpy(est.block_values) - tone_hz) < quarter_bin)
        out = frequency.correct_frequency_offset(sig, est, sampling_rate=fs)
        assert out.shape == sig.shape
        np.testing.assert_array_equal(np.isfinite(to_numpy(out)), True)


class TestSignalInputFrequency:
    """Signal-awareness across all frequency.py estimators/correctors."""

    def test_mth_power_signal_input(self, xp):
        """Signal input: sampling_rate/modulation/order come from the signal."""
        sig = _qam_signal(xp, 16, 2048, fo_hz=10_000.0)
        est_sig = frequency.estimate_frequency_offset(sig, frequency.MthPower()).value
        est_arr = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MthPower(),
            sampling_rate=FS,
            constellation=Constellation.qam(16),
        ).value
        assert float(est_sig) == pytest.approx(float(est_arr))

    def test_mengali_morelli_signal_input(self, xp):
        sig = _qam_signal(xp, 16, 2048, fo_hz=10_000.0)
        est_sig = frequency.estimate_frequency_offset(
            sig, frequency.MengaliMorelli()
        ).value
        est_arr = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.MengaliMorelli(),
            sampling_rate=FS,
            constellation=Constellation.qam(16),
        ).value
        assert float(est_sig) == pytest.approx(float(est_arr))

    def test_pilot_symbols_signal_input(self, xp):
        sig = _qam_signal(xp, 16, 512, fo_hz=1_000.0)
        pilot_indices = np.arange(0, 512, 8)
        pilot_values = xp.asarray(sig.reference.symbols)[pilot_indices]
        est_sig = frequency.estimate_frequency_offset(
            sig, frequency.PilotSlope(pilot_indices, pilot_values)
        ).value
        est_arr = frequency.estimate_frequency_offset(
            sig.samples,
            frequency.PilotSlope(pilot_indices, pilot_values),
            sampling_rate=FS,
        ).value
        assert float(est_sig) == pytest.approx(float(est_arr))

    def test_find_bias_tone_signal_input(self, xp):
        fs = 1e9
        N = 8192
        tone_hz = 100e6
        tone = _tone(xp, N, tone_hz, fs)
        sig = Signal(samples=tone, sampling_rate=fs, symbol_rate=fs / 2)

        est_sig = frequency.estimate_frequency_offset(
            sig, frequency.SpectralPeak()
        ).value
        est_arr = frequency.estimate_frequency_offset(
            tone, frequency.SpectralPeak(), sampling_rate=fs
        ).value
        assert float(est_sig) == pytest.approx(float(est_arr))

    def test_correct_frequency_offset_blockwise_signal_input(self, xp, xpt):
        sig = _qam_signal(xp, 16, 2048, fo_hz=5_000.0)
        method = frequency.MthPower(block_size=256)
        out_sig = frequency.correct_frequency_offset(sig, method)
        est = frequency.estimate_frequency_offset(
            sig.samples, method, sampling_rate=FS, constellation=Constellation.qam(16)
        )
        out_arr = frequency.correct_frequency_offset(sig.samples, est, sampling_rate=FS)

        assert isinstance(out_sig, Signal)
        xpt.assert_allclose(out_sig.samples, out_arr, atol=1e-4)

    def test_correct_static_frequency_offset_signal_input(self, xp, xpt):
        sig = _qam_signal(xp, 4, 1024)

        out_sig = frequency.correct_frequency_offset(sig, 5_000.0)
        out_arr = frequency.correct_frequency_offset(
            sig.samples, 5_000.0, sampling_rate=FS
        )

        assert isinstance(out_sig, Signal)
        xpt.assert_allclose(out_sig.samples, out_arr)


def test_pilot_symbols_from_frame(xp):
    """PilotSlope.from_frame: the frame's pilots at the symbol-centered
    samples of a record at sps samples per symbol."""
    from commkit.core import SingleCarrierFrame

    frame = SingleCarrierFrame(
        payload_num_symbols=1800, pilot_pattern="comb", pilot_period=10, payload_rng=2
    )
    method = frequency.PilotSlope.from_frame(frame, sps=2)
    one = frequency.PilotSlope.from_frame(frame)
    np.testing.assert_array_equal(method.indices, 2 * one.indices)
    sig = frame.to_signal(symbol_rate=1e6).to(device_of(xp))
    shifted = apply_frequency_offset(sig, offset=1e3)
    est = frequency.estimate_frequency_offset(shifted, one)
    assert float(to_numpy(est.value)) == pytest.approx(1e3, rel=1e-3)


@pytest.mark.parametrize(
    "case",
    ["mth_power", "mengali_morelli", "pilot_slope", "spectral_peak", "blockwise"],
)
def test_each_method_returns_its_result_class(xp, case):
    """The estimate is the subclass holding its method's diagnostics, none
    of them None, and finds the applied 1 kHz offset (QPSK at 30 dB,
    2^14 symbols: errors of a few Hz)."""
    import dataclasses

    fo = 1e3
    sig = _psk_signal(xp, 4, 1 << 14, fo_hz=fo)
    x = sig
    if case == "mth_power":
        method, result = frequency.MthPower(), frequency.MthPowerEstimate
    elif case == "mengali_morelli":
        method, result = frequency.MengaliMorelli(), frequency.MengaliMorelliEstimate
    elif case == "pilot_slope":
        idx = np.arange(0, 1 << 14, 8)
        ref = to_numpy(sig.reference.symbols)[idx]
        method, result = frequency.PilotSlope(idx, ref), frequency.PilotSlopeEstimate
    elif case == "spectral_peak":
        x = _tone(xp, 1 << 14, fo)
        method, result = frequency.SpectralPeak(), frequency.FrequencyOffsetEstimate
    else:
        method = frequency.MthPower(block_size=4096)
        result = frequency.BlockwiseFrequencyEstimate
    est = frequency.estimate_frequency_offset(x, method, sampling_rate=FS)
    assert type(est) is result
    assert all(getattr(est, f.name) is not None for f in dataclasses.fields(est))
    assert abs(float(est.value) - fo) < 20.0
    assert est.combined() is est  # one channel: nothing to combine
