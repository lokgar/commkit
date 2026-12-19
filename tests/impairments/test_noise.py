"""Tests for additive noise: apply_awgn and apply_ase."""

import numpy as np
import pytest

from commkit import RRC, Constellation, generate
from commkit.core import Preamble, Signal, SingleCarrierFrame
from commkit.impairments import (
    apply_ase,
    apply_awgn,
    apply_balanced_photodetection,
    apply_coherent_detection,
    apply_intensity_noise,
    apply_photodetection,
)
from tests.common.conversions import to_numpy


class TestAddAWGN:
    """Tests for apply_awgn."""

    def test_awgn_adds_noise(self, xp):
        """Output should differ from input."""
        samples = xp.ones(1000, dtype=xp.complex64)
        noisy = apply_awgn(samples, esn0_db=10, sps=1)

        diff = float(xp.max(xp.abs(noisy - samples)))
        assert diff > 0.001

    def test_awgn_noise_power(self, xp):
        """Noise power should match 10^(-SNR/10) for a unit-power signal."""
        data = xp.ones(1000, dtype=complex)
        noisy = apply_awgn(data, esn0_db=10.0, sps=1)
        noise = noisy - data
        measured = float(xp.mean(xp.abs(noise) ** 2))
        # Signal power = 1, SNR = 10 dB -> noise power = 10^(-1) = 0.1
        assert 0.08 < measured < 0.12, (
            f"Noise power {measured:.4f} outside expected range"
        )

    def test_awgn_real_data(self, xp):
        """apply_awgn should handle real-valued input and return a real output."""
        data = xp.ones(1000, dtype="float32")
        noisy = apply_awgn(data, esn0_db=10, sps=1)

        assert xp.isrealobj(noisy)
        assert not xp.allclose(noisy, data)

    def test_awgn_low_snr(self, xp):
        """Extremely low SNR should produce very high noise power."""
        data = xp.ones(100, dtype=complex)
        noisy = apply_awgn(data, esn0_db=-300, sps=1)
        measured_power = float(xp.mean(xp.abs(noisy) ** 2))
        assert measured_power > 1e15

    def test_awgn_signal_input_returns_signal(self, xp, xpt):
        """Signal input: sps is taken from the signal and a Signal is returned."""
        data = xp.ones(1000, dtype=xp.complex64)
        sig = Signal(samples=data, sampling_rate=4e9, symbol_rate=1e9)  # sps=4

        noisy_sig = apply_awgn(sig, esn0_db=10, rng=1)
        noisy_arr = apply_awgn(data, esn0_db=10, sps=4, rng=1)

        assert isinstance(noisy_sig, Signal)
        xpt.assert_allclose(noisy_sig.samples, noisy_arr)
        xpt.assert_allclose(sig.samples, data)  # original Signal untouched


class TestAWGNRandomness:
    """rng: reproducible per device, independent draws, sample precision."""

    def test_same_rng_reproduces_and_generator_advances(self, xp, xpt):
        x = xp.ones(1000, dtype=xp.complex64)
        a = apply_awgn(x, sps=1, esn0_db=10, rng=7)
        xpt.assert_array_equal(a, apply_awgn(x, sps=1, esn0_db=10, rng=7))
        gen = np.random.default_rng(7)
        first = apply_awgn(x, sps=1, esn0_db=10, rng=gen)
        second = apply_awgn(x, sps=1, esn0_db=10, rng=gen)
        assert not bool(xp.allclose(first, second))

    @pytest.mark.parametrize("dtype", ["complex64", "complex128", "float32"])
    def test_noise_keeps_precision_and_variance(self, xp, dtype):
        x = xp.zeros(200_000, dtype=dtype)
        expected = 2 / 10**0.3
        y = apply_awgn(x, noise_var=expected, rng=1)
        assert y.dtype == x.dtype
        assert float(xp.mean(xp.abs(y) ** 2)) == pytest.approx(expected, rel=0.02)
        if y.dtype.kind == "c":
            assert float(xp.mean(y.real**2)) == pytest.approx(expected / 2, rel=0.02)


def _noise_var(xp, noisy, x):
    """Measured noise variance per channel."""
    return xp.mean(xp.abs(_samples(noisy) - _samples(x)) ** 2, axis=-1)


def _samples(x):
    return x.samples if isinstance(x, Signal) else x


class TestNoiseVar:
    """noise_var: an absolute variance, whatever the signal."""

    def test_absolute_level_on_a_silent_record(self, xp):
        dark = xp.zeros(1 << 16, dtype=xp.complex64)
        assert float(_noise_var(xp, apply_awgn(dark, noise_var=0.1, rng=3), dark)) == (
            pytest.approx(0.1, rel=0.03)
        )

    def test_independent_of_the_signal_scale(self, xp):
        x = xp.ones(1 << 16, dtype=xp.complex64)
        a = _noise_var(xp, apply_awgn(x, noise_var=0.01, rng=1), x)
        b = _noise_var(xp, apply_awgn(10 * x, noise_var=0.01, rng=1), 10 * x)
        assert float(a) == pytest.approx(float(b), rel=1e-4)

    def test_per_channel(self, xp):
        x = xp.zeros((2, 1 << 16), dtype=xp.complex64)
        var = _noise_var(xp, apply_awgn(x, noise_var=[0.2, 0.05], rng=1), x)
        assert xp.allclose(var, xp.asarray([0.2, 0.05]), rtol=0.03)
        with pytest.raises(ValueError, match="one entry per channel"):
            apply_awgn(x, noise_var=[1.0, 1.0, 1.0])

    def test_exactly_one_specification(self, xp):
        x = xp.ones(64, dtype=xp.complex64)
        message = "exactly one of esn0_db, snr_db and noise_var"
        with pytest.raises(ValueError, match=message):
            apply_awgn(x, sps=1)
        with pytest.raises(ValueError, match=message):
            apply_awgn(x, sps=1, esn0_db=10.0, noise_var=0.1)
        with pytest.raises(ValueError, match=message):
            apply_awgn(x, esn0_db=10.0, snr_db=10.0)
        for removed in ({"signal_power": 1.0}, {"osnr_db": 20.0}):
            with pytest.raises(TypeError):
                apply_awgn(x, sps=1, esn0_db=10.0, **removed)


class TestRealAndComplex:
    """Es/N0 describes the channel: real samples get the in-phase half of
    the noise, so a constellation's error rates at an Es/N0 do not depend
    on the dtype.  SNR is a power ratio in the samples."""

    def test_esn0_real_samples_get_half_the_variance(self, xp):
        """Unit-energy samples at 10 dB: N0 = 0.1, so 0.1 per complex sample
        and 0.05 per real one (2e5 samples: 0.3 % standard error)."""
        n = 200_000
        for dtype, expected in ((xp.complex64, 0.1), (xp.float32, 0.05)):
            x = xp.ones(n, dtype=dtype)
            var = float(_noise_var(xp, apply_awgn(x, esn0_db=10.0, sps=1, rng=2), x))
            assert var == pytest.approx(expected, rel=0.02), dtype

    def test_snr_is_the_power_ratio_in_the_samples(self, xp):
        """snr_db sets mean(|x|^2) / E|n|^2 for real and complex samples alike,
        per channel, and does not need sps."""
        rng = np.random.default_rng(3)
        for dtype in (np.complex64, np.float32):
            x = rng.standard_normal((2, 100_000)) * np.array([[1.0], [3.0]])
            if dtype is np.complex64:
                x = x + 1j * rng.standard_normal(x.shape)
            x = xp.asarray(x.astype(dtype))
            power = xp.mean(xp.abs(x) ** 2, axis=-1)
            var = _noise_var(xp, apply_awgn(x, snr_db=20.0, rng=4), x)
            assert xp.allclose(power / var, 100.0, rtol=0.02), dtype

    def test_bpsk_ber_does_not_depend_on_the_dtype(self, xp):
        """2-PAM at Es/N0 = 4 dB: BER = Q(sqrt(2 Es/N0)) = 0.0125, whether
        the symbols are stored real or complex (4 sigma of 4e5 bits)."""
        from tests.common.scoring import binomial_margin
        from tests.common.theory import bpsk_ber

        rng = np.random.default_rng(5)
        bits = rng.integers(0, 2, 400_000)
        s = (1.0 - 2.0 * bits).astype(np.float32)
        p = bpsk_ber(10**0.4)
        for x in (s, s.astype(np.complex64)):
            noisy = apply_awgn(xp.asarray(x), esn0_db=4.0, sps=1, rng=6)
            ber = float(xp.mean((noisy.real < 0) != xp.asarray(bits.astype(bool))))
            assert abs(ber - p) < binomial_margin(p, bits.size), (x.dtype, ber, p)


class TestSymbolEnergy:
    """esn0_db measures Es as energy per symbol, so silence changes nothing."""

    def test_es_scales_with_the_signal(self, xp):
        x = xp.ones(1 << 16, dtype=xp.complex64)
        a = _noise_var(xp, apply_awgn(x, esn0_db=10, sps=1, rng=1), x)
        b = _noise_var(xp, apply_awgn(3 * x, esn0_db=10, sps=1, rng=1), 3 * x)
        assert float(b) == pytest.approx(9 * float(a), rel=1e-4)

    def test_zero_padding_keeps_the_noise_level(self, xp):
        tx = generate(
            Constellation.qam(16),
            num_symbols=1 << 14,
            symbol_rate=1e9,
            sps=2,
            pulse=RRC(rolloff=0.1),
            rng=1,
            device="gpu" if xp.__name__ == "cupy" else "cpu",
        )
        pad = xp.zeros(3000, dtype=tx.samples.dtype)
        padded = tx.replace(samples=xp.concatenate([pad, tx.samples, pad]))
        plain = float(_noise_var(xp, apply_awgn(tx, esn0_db=15, rng=1), tx))
        both = float(_noise_var(xp, apply_awgn(padded, esn0_db=15, rng=1), padded))
        assert both == pytest.approx(plain, rel=0.03)
        # Es of unit-energy symbols is 1: σ² = 1 / Es/N0.
        assert plain == pytest.approx(10**-1.5, rel=0.03)
        # An array has no symbol count: the padding counts as signal.
        arr = float(
            _noise_var(
                xp, apply_awgn(padded.samples, esn0_db=15, sps=2, rng=1), padded.samples
            )
        )
        n = tx.samples.shape[-1]
        assert arr == pytest.approx(plain * n / (n + 6000), rel=0.03)

    def test_frame_length_and_zero_guard(self, xp):
        frame = SingleCarrierFrame(
            payload_num_symbols=4096,
            payload_constellation=Constellation.qam(16),
            payload_rng=1,
            preamble=Preamble(sequence_type="zc", num_symbols=127),
            guard_type="zero",
            guard_num_symbols=500,
        )
        device = "gpu" if xp.__name__ == "cupy" else "cpu"
        tx = frame.to_signal(symbol_rate=1e9, device=device)
        pad = xp.zeros(2000, dtype=tx.samples.dtype)
        padded = tx.replace(samples=xp.concatenate([pad, tx.samples]))
        var = float(_noise_var(xp, apply_awgn(padded, esn0_db=10, rng=2), padded))
        active = tx.samples[: frame.num_symbols - 500]
        es = float(xp.mean(xp.abs(active) ** 2))
        assert var == pytest.approx(es / 10, rel=0.03)

    def test_shorter_record_counts_its_own_length(self, xp):
        x = xp.ones(1 << 15, dtype=xp.complex64)
        sig = Signal(samples=x, sampling_rate=1e9, symbol_rate=1e9)
        ref = generate(
            Constellation.qam(4), num_symbols=1 << 16, symbol_rate=1e9, rng=1
        )
        sig = sig.replace(reference=ref.reference.to(sig.device))
        var = float(_noise_var(xp, apply_awgn(sig, esn0_db=10, rng=1), sig))
        assert var == pytest.approx(0.1, rel=0.03)


class TestPerChannel:
    """per_channel: each channel's own Es, or one floor from the mean."""

    def test_each_channel_gets_its_esn0(self, xp):
        x = xp.ones((2, 1 << 16), dtype=xp.complex64)
        x[1] *= 2.0  # 6 dB stronger
        var = _noise_var(xp, apply_awgn(x, esn0_db=10.0, sps=1, rng=1), x)
        assert xp.allclose(var, xp.asarray([0.1, 0.4]), rtol=0.03)

    def test_shared_floor_from_the_mean(self, xp):
        x = xp.ones((2, 1 << 16), dtype=xp.complex64)
        x[1] *= 2.0
        noisy = apply_awgn(x, esn0_db=10.0, sps=1, per_channel=False, rng=1)
        var = _noise_var(xp, noisy, x)
        assert xp.allclose(var, xp.asarray([0.25, 0.25]), rtol=0.03)


class TestASE:
    """apply_ase: ASE at an OSNR over the guided modes."""

    RS = 32e9

    def _field(self, xp, num_channels, sps=2):
        x = xp.ones((num_channels, 1 << 16), dtype=xp.complex64)
        return Signal(
            samples=x,
            sampling_rate=sps * self.RS,
            symbol_rate=self.RS,
            domain="OPT",
            center_frequency=193.4e12,
        )

    def _esn0(self, xp, sig, osnr_db=20.0, **kwargs):
        noisy = apply_ase(sig, osnr_db=osnr_db, rng=2, **kwargs)
        return sig.sps / float(xp.mean(_noise_var(xp, noisy, sig)))

    @pytest.mark.parametrize("sps", [1, 2, 4])
    def test_textbook_relation_at_any_oversampling(self, xp, sps):
        """Dual-pol: Es/N0 = OSNR · 2 B_ref / (2 R_s)."""
        sig = self._field(xp, 2, sps=sps)
        assert self._esn0(xp, sig, osnr_db=15.0) == pytest.approx(
            10**1.5 * 12.5e9 / self.RS, rel=0.02
        )
        wide = self._esn0(xp, sig, osnr_db=15.0, reference_bandwidth=25e9)
        assert wide == pytest.approx(2 * 10**1.5 * 12.5e9 / self.RS, rel=0.02)

    def test_single_polarization_counts_both(self, xp):
        """One polarization at the same OSNR: half the ASE, all the power."""
        single = self._esn0(xp, self._field(xp, 1))
        dual = self._esn0(xp, self._field(xp, 2))
        assert single == pytest.approx(2 * dual, rel=0.02)

    def test_mode_division_default_counts_every_channel(self, xp):
        """Six channels in a 3-mode fiber: the dual-polarization Es/N0."""
        assert self._esn0(xp, self._field(xp, 6)) == pytest.approx(
            self._esn0(xp, self._field(xp, 2)), rel=0.02
        )

    def test_unexcited_modes_still_carry_ase(self, xp):
        sig = self._field(xp, 4)
        assert self._esn0(xp, sig, noise_modes=6) == pytest.approx(
            1.5 * self._esn0(xp, sig), rel=0.02
        )

    def test_unequal_powers_share_one_ase_level(self, xp):
        sig = self._field(xp, 2)
        x = sig.samples.copy()
        x[1] *= 2.0
        sig = sig.replace(samples=x)
        var = _noise_var(xp, apply_ase(sig, osnr_db=20.0, rng=2), sig)
        assert float(var[1]) == pytest.approx(float(var[0]), rel=0.03)
        # Total power 1 + 4 = 5 over two modes: 5 · f_s / (2 B_ref OSNR).
        expected = 5 * 2 * self.RS / (2 * 12.5e9 * 100)
        assert float(var[0]) == pytest.approx(expected, rel=0.03)

    def test_silence_does_not_lower_the_power(self, xp):
        sig = self._field(xp, 2)
        sig = sig.replace(
            reference=generate(
                Constellation.qam(4),
                num_symbols=1 << 15,
                symbol_rate=self.RS,
                num_channels=2,
                rng=1,
            ).reference.to(sig.device)
        )
        pad = xp.zeros((2, 4000), dtype=xp.complex64)
        padded = sig.replace(samples=xp.concatenate([pad, sig.samples], axis=-1))
        assert self._esn0(xp, padded) == pytest.approx(self._esn0(xp, sig), rel=0.03)

    def test_validation(self, xp):
        x = xp.ones(64, dtype=xp.complex64)
        sig = Signal(samples=x, sampling_rate=2.0, symbol_rate=1.0)
        for bad in (sig, sig.replace(domain="OPT", samples=x.real)):
            with pytest.raises(ValueError, match="optical Signal"):
                apply_ase(bad, osnr_db=10.0)
        opt = self._field(xp, 4)
        for bad in (0.0, -12.5e9, float("nan")):
            with pytest.raises(ValueError, match="reference_bandwidth"):
                apply_ase(opt, osnr_db=10.0, reference_bandwidth=bad)
        for bad, error in (
            (3, ValueError),
            (0, ValueError),
            (4.0, TypeError),
            (True, TypeError),
        ):
            with pytest.raises(error, match="noise_modes"):
                apply_ase(opt, osnr_db=20.0, noise_modes=bad)
        for bad, error in (
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            (True, TypeError),
        ):
            with pytest.raises(error, match="osnr_db"):
                apply_ase(opt, osnr_db=bad)


class TestCoherentDetection:
    """Noise of a phase-diversity coherent receiver at absolute powers."""

    Q = 1.602176634e-19
    H = 6.62607015e-34
    NU = 299792458.0 / 1550e-9
    RS = 32e9

    def _rx(self, xp, *, num_channels=1, num_symbols=2**15, rng=1):
        return generate(
            Constellation.qam(16),
            num_symbols=num_symbols,
            symbol_rate=self.RS,
            sps=2,
            pulse=RRC(rolloff=0.1),
            num_channels=num_channels,
            rng=rng,
            device="gpu" if xp is not np else "cpu",
        )

    def _snr_db(self, sig):
        from commkit.filtering import matched_filter
        from commkit.metrics import snr
        from commkit.multirate import decimate_to_symbol_rate

        return snr(decimate_to_symbol_rate(matched_filter(sig)))

    def test_shot_noise_limit(self, xp):
        """A strong LO, no thermal noise and a responsivity of q/(hν)
        (quantum efficiency 1): Es/N0 = n_p P_LO / (P_s + P_LO), n_p = P_s T /
        (hν) photons per symbol, counted independently of the noise formula
        (each quadrature of a phase-diversity receiver gets half the photons'
        information).  At -45 dBm and 32 GBd n_p = 24.6 (13.9 dB).  The SNR
        of 2^15 symbols has a standard error of 0.04 dB; bound 0.15 dB."""
        p_s = 1e-3 * 10 ** (-45 / 10)
        out = apply_coherent_detection(
            self._rx(xp),
            received_power_dbm=-45.0,
            lo_power_dbm=13.0,
            responsivity=self.Q / (self.H * self.NU),
            rng=2,
        )
        n_p = p_s / self.RS / (self.H * self.NU)
        p_lo = 1e-3 * 10**1.3
        expected = 10 * np.log10(n_p * p_lo / (p_s + p_lo))
        assert abs(self._snr_db(out) - expected) < 0.15

    def test_thermal_noise_yields_to_the_lo(self, xp):
        """With 20 pA/sqrt(Hz) thermal noise at -30 dBm received: at a weak
        LO the thermal term dominates and the SNR rises 1 dB per dB of LO
        (measured slope from -20 to -10 dBm); at a strong LO it approaches
        the shot limit R P_c T / q within 0.3 dB."""
        sig = self._rx(xp)
        kw = {"received_power_dbm": -30.0, "responsivity": 1.0}
        snr = {}
        for lo in (-20.0, -10.0, 20.0):
            out = apply_coherent_detection(
                sig, lo_power_dbm=lo, thermal_noise_density=20e-12, rng=3, **kw
            )
            snr[lo] = self._snr_db(out)
        assert abs((snr[-10.0] - snr[-20.0]) / 10.0 - 1.0) < 0.05
        shot = 10 * np.log10(1e-6 / self.RS / self.Q)
        assert abs(snr[20.0] - shot) < 0.3

    def test_ber_against_received_power(self, xp):
        """QPSK BER against the AWGN closed form at the Es/N0 the powers
        give: within 5 binomial standard deviations over 2^16 symbols."""
        from commkit.metrics import awgn_ber, ber

        qpsk = generate(
            Constellation.psk(4),
            num_symbols=2**16,
            symbol_rate=self.RS,
            rng=4,
            device="gpu" if xp is not np else "cpu",
        )
        for p_dbm in (-40.0, -37.0):
            out = apply_coherent_detection(
                qpsk,
                received_power_dbm=p_dbm,
                lo_power_dbm=10.0,
                thermal_noise_density=10e-12,
                rng=5,
            )
            p_c, p_lo = 1e-3 * 10 ** (p_dbm / 10), 1e-2
            snr = p_c * p_lo / (self.RS * (self.Q * (p_c + p_lo) + 1e-22))
            p = awgn_ber(Constellation.psk(4), esn0_db=10 * np.log10(snr))
            n = 2 * 2**16
            assert abs(ber(out) - p) < 5 * np.sqrt(p / n) + 1e-5

    def test_channels_share_the_received_power(self, xp):
        """Two polarizations at equal power each get half of it: their SNR
        is that of one channel at 3 dB less received power."""
        both = apply_coherent_detection(
            self._rx(xp, num_channels=2),
            received_power_dbm=-27.0,
            lo_power_dbm=0.0,
            thermal_noise_density=20e-12,
            rng=6,
        )
        one = apply_coherent_detection(
            self._rx(xp),
            received_power_dbm=-30.0,
            lo_power_dbm=0.0,
            thermal_noise_density=20e-12,
            rng=7,
        )
        assert np.all(np.abs(self._snr_db(both) - self._snr_db(one)) < 0.15)

    def test_real_input_becomes_complex(self, xp):
        x = xp.ones(256, dtype=xp.float32)
        y = apply_coherent_detection(
            x, received_power_dbm=-20.0, lo_power_dbm=10.0, sampling_rate=64e9, rng=1
        )
        assert y.dtype == xp.complex64

    def test_validation(self, xp):
        x = xp.ones(64, dtype=xp.complex64)
        kw = {"received_power_dbm": -20.0, "lo_power_dbm": 10.0}
        with pytest.raises(ValueError, match="sampling_rate"):
            apply_coherent_detection(x, **kw)
        with pytest.raises(ValueError, match="responsivity"):
            apply_coherent_detection(x, responsivity=0.0, sampling_rate=1e9, **kw)
        with pytest.raises(ValueError, match="thermal"):
            apply_coherent_detection(
                x, thermal_noise_density=-1.0, sampling_rate=1e9, **kw
            )
        with pytest.raises(ValueError, match="zeros"):
            apply_coherent_detection(
                xp.zeros(64, xp.complex64), sampling_rate=1e9, **kw
            )
        for name, bad, error in (
            ("received_power_dbm", float("nan"), ValueError),
            ("received_power_dbm", float("inf"), ValueError),
            ("received_power_dbm", True, TypeError),
            ("lo_power_dbm", float("nan"), ValueError),
            ("lo_power_dbm", float("inf"), ValueError),
            ("lo_power_dbm", True, TypeError),
            ("lo_rin_db_hz", float("nan"), ValueError),
            ("lo_rin_db_hz", float("inf"), ValueError),
            ("lo_rin_db_hz", True, TypeError),
        ):
            call_kw = {**kw, "sampling_rate": 1e9, name: bad}
            with pytest.raises(error, match=name):
                apply_coherent_detection(x, **call_kw)


class TestDetectionImbalance:
    """Common-mode leak of a coherent receiver: finite CMRR, LO RIN and
    single-ended detection."""

    Q = TestCoherentDetection.Q
    RS = TestCoherentDetection.RS
    FS = 2 * TestCoherentDetection.RS

    def _rx(self, xp, rng=1):
        return TestCoherentDetection()._rx(xp, rng=rng)

    def _snr_db(self, sig):
        return TestCoherentDetection()._snr_db(sig)

    def test_rin_through_finite_cmrr(self, xp):
        """LO RIN of -140 dB/Hz through a 20 dB CMRR, at -20 dBm received
        and 15 dBm LO: the leak κ sqrt(P_LO/P_c) r(t), κ = δ/2,
        δ = 10^(-1), adds white noise of 2 κ² (P_LO/P_c) RIN f_s/2 to the
        shot noise f_s q (P_c + P_LO)/(R P_c P_LO), and Es/N0 = 2 / (sum)
        at 2 samples per symbol (25.17 dB predicted).  Perfect balance
        rejects the RIN: the shot limit, 32.9 dB.  Both with the clean record's
        44.5 dB floor added.  Bound 0.15 dB."""
        p_c, p_lo, rin = 1e-5, 10**1.5 * 1e-3, 1e-14
        kw = {"received_power_dbm": -20.0, "lo_power_dbm": 15.0, "lo_rin_db_hz": -140.0}
        shot = self.FS * self.Q * (p_c + p_lo) / (p_c * p_lo)
        leak = 2 * 0.05**2 * (p_lo / p_c) * rin * self.FS / 2
        sig = self._rx(xp)
        # The matched filter and slicer of the clean record give a 44.5 dB
        # floor (the pulse's truncation), which adds to the noise.
        floor = 10 ** (-self._snr_db(sig) / 10)

        def expected(white):
            return -10 * np.log10(white / 2 + floor)

        with_rin = self._snr_db(
            apply_coherent_detection(sig, cmrr_db=20.0, rng=2, **kw)
        )
        assert abs(with_rin - expected(shot + leak)) < 0.15
        rejected = self._snr_db(apply_coherent_detection(sig, rng=2, **kw))
        assert abs(rejected - expected(shot)) < 0.15

    def test_signal_signal_leak_coefficient(self, xp):
        """The deterministic leak of |s|²: regressing the added part of both
        quadratures on (|x̃|² - 1) sqrt(P) gives κ sqrt(P_c/P_LO) = 0.0281
        (20 dB CMRR, -10 dBm received, -5 dBm LO) within 3 %."""
        sig = self._rx(xp)
        out = apply_coherent_detection(
            sig, received_power_dbm=-10.0, lo_power_dbm=-5.0, cmrr_db=20.0, rng=3
        )
        x = np.asarray(to_numpy(sig.samples), dtype=np.complex128)
        y = np.asarray(to_numpy(out.samples), dtype=np.complex128)
        p = np.mean(np.abs(x) ** 2)
        basis = (np.abs(x) ** 2 / p - 1) * np.sqrt(p)
        d = (y - x).real + (y - x).imag
        coef = np.dot(d, basis) / (2 * np.dot(basis, basis))
        assert coef == pytest.approx(0.05 * np.sqrt(10 ** (-0.5)), rel=0.03)

    def test_single_ended_shot_limit(self, xp):
        """A single diode per quadrature loses half the signal light: the
        shot-limited Es/N0 is n_p/2, 3 dB below the balanced receiver
        (10.9 dB at -45 dBm, quantum efficiency 1; bound 0.15 dB)."""
        h, nu = TestCoherentDetection.H, TestCoherentDetection.NU
        kw = {
            "received_power_dbm": -45.0,
            "lo_power_dbm": 13.0,
            "responsivity": self.Q / (h * nu),
        }
        sig = self._rx(xp)
        single = self._snr_db(
            apply_coherent_detection(sig, balanced=False, rng=4, **kw)
        )
        n_p = 10 ** (-4.5) * 1e-3 / self.RS / (h * nu)
        assert abs(single - 10 * np.log10(n_p / 2)) < 0.15

    def test_signal_signal_beat_falls_with_the_lo(self, xp):
        """Single-ended, no thermal noise or RIN, -10 dBm received: the
        signal-signal beat dominates when the LO is close to the signal and
        fades as the LO-to-signal ratio rises (SNR rising monotonically from
        0 to 20 dB of ratio, by more than 15 dB)."""
        sig = self._rx(xp)
        snr = [
            self._snr_db(
                apply_coherent_detection(
                    sig, received_power_dbm=-10.0, lo_power_dbm=-10.0 + ratio,
                    balanced=False, rng=5,
                )
            )
            for ratio in (0.0, 10.0, 20.0)
        ]  # fmt: skip
        assert snr[0] < snr[1] < snr[2]
        assert snr[2] - snr[0] > 15.0

    def test_ideal_balance_ignores_rin(self, xp, xpt):
        """Baseline: without a CMRR the LO's RIN draws nothing and changes
        nothing, to the bit."""
        sig = self._rx(xp)
        kw = {"received_power_dbm": -20.0, "lo_power_dbm": 10.0, "rng": 6}
        a = apply_coherent_detection(sig, **kw)
        b = apply_coherent_detection(sig, lo_rin_db_hz=-120.0, **kw)
        xpt.assert_allclose(a.samples, b.samples, atol=0)


class TestPhotodetection:
    """apply_photodetection: the square law, shot and thermal noise."""

    Q = TestCoherentDetection.Q
    FS = 64e9

    def test_square_law(self, xp, xpt):
        """Without noise the output is |x|², real in the input's precision,
        its mean the input's mean power."""
        rng = xp.random.default_rng(1)
        x = (rng.standard_normal(1024) + 1j * rng.standard_normal(1024)).astype(
            xp.complex64
        )
        y = apply_photodetection(
            x, received_power_dbm=-10.0, shot_noise=False, sampling_rate=self.FS
        )
        assert y.dtype == xp.float32
        xpt.assert_allclose(y, xp.abs(x) ** 2, rtol=1e-5)

    def test_shot_noise_of_a_constant_field(self, xp):
        """A constant field at -10 dBm, R = 0.8 A/W: I = 80 µA and shot
        noise of variance 2qI · f_s/2 per sample, in output units divided
        by (R k)², k = P / E|x|²; sample variance within 5 relative standard
        errors (sqrt(2/N), 2^16 samples)."""
        n, r = 2**16, 0.8
        x = xp.full(n, 0.5 + 0j, dtype=xp.complex64)  # E|x|² = 0.25
        y = apply_photodetection(
            x, received_power_dbm=-10.0, responsivity=r, sampling_rate=self.FS, rng=2
        )
        p, power = 1e-4, 0.25
        current = r * p
        expected = 2 * self.Q * current * self.FS / 2 / (r * p / power) ** 2
        assert abs(float(xp.var(y)) / expected - 1) < 5 * np.sqrt(2 / n)
        assert float(xp.mean(y)) == pytest.approx(power, rel=1e-3)

    def test_numpy_scalar_power_keeps_single_precision(self, xp, xpt):
        """A NumPy scalar power computes as a Python float does: under NEP 50
        it would promote the float32 record to float64, whose rounding
        changes the output bits."""
        rng = xp.random.default_rng(1)
        x = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(
            xp.complex64
        )
        kw = {"sampling_rate": self.FS, "thermal_noise_density": 15e-12, "rng": 3}
        python = apply_photodetection(x, received_power_dbm=-10.3, **kw)
        numpy = apply_photodetection(x, received_power_dbm=np.float64(-10.3), **kw)
        xpt.assert_array_equal(numpy, python)
        with pytest.raises(ValueError, match="received_power_dbm"):
            apply_photodetection(x, received_power_dbm=float("nan"), **kw)

    @pytest.mark.parametrize("p_dbm", [-17.0, -15.0])
    def test_thermal_limited_ook(self, xp, p_dbm):
        """On-off keying at 1 sample per symbol with only thermal noise
        (20 pA/sqrt(Hz) at 64 GS/s, σ = 3.58 µA): intensity levels 0 and 2P,
        threshold at P, BER = Q((I1 - I0)/(σ1 + σ0)) = Q(R P / σ) (9e-3 and
        5e-4).  Within 5 binomial standard deviations over 2^18 bits."""
        from commkit.metrics.awgn import _q

        n = 2**18
        bits = np.random.default_rng(3).integers(0, 2, n)
        x = xp.asarray(np.sqrt(2.0 * bits).astype(np.complex64))
        y = apply_photodetection(
            x,
            received_power_dbm=p_dbm,
            thermal_noise_density=20e-12,
            shot_noise=False,
            sampling_rate=self.FS,
            rng=4,
        )
        decided = to_numpy(y) > 1.0
        measured = float(np.mean(decided != bits.astype(bool)))
        sigma = 20e-12 * np.sqrt(self.FS / 2)
        p = float(_q(1e-3 * 10 ** (p_dbm / 10) / sigma))
        assert abs(measured - p) < 5 * np.sqrt(p / n) + 1e-5

    def test_noiseless_ook_is_error_free(self, xp):
        """Baseline: both noises off, the same OOK decides every bit."""
        bits = np.random.default_rng(3).integers(0, 2, 4096)
        x = xp.asarray(np.sqrt(2.0 * bits).astype(np.complex64))
        y = apply_photodetection(
            x, received_power_dbm=-30.0, shot_noise=False, sampling_rate=self.FS
        )
        assert np.array_equal(to_numpy(y) > 1.0, bits.astype(bool))

    def test_dark_current_and_saturation(self, xp):
        """The dark current adds its equivalent I_d / (R k) to the mean; the
        saturation limits the output at I_sat / (R k)."""
        x = xp.asarray(np.array([0.0, 1.0, 2.0, 3.0] * 256, dtype=np.complex64))
        kw = {
            "received_power_dbm": -10.0,
            "shot_noise": False,
            "sampling_rate": self.FS,
        }
        k = 1e-4 / float(np.mean(np.abs(to_numpy(x)) ** 2))
        dark = apply_photodetection(x, dark_current=1e-6, **kw)
        assert float(xp.mean(dark)) == pytest.approx(3.5 + 1e-6 / k, rel=1e-5)
        sat = apply_photodetection(x, saturation_current=4.0 * k, **kw)
        assert float(xp.max(sat)) == pytest.approx(4.0, rel=1e-5)

    def test_sum_channels_and_signal(self, xp):
        """One diode for two polarizations: (N,) output Σ|x_c|²; a Signal
        becomes digital baseband and drops its two-stream reference, while
        per-channel detection keeps it."""
        sig = generate(
            Constellation.qam(4),
            num_symbols=256,
            symbol_rate=1e9,
            num_channels=2,
            rng=5,
            device="gpu" if xp is not np else "cpu",
        ).replace(domain="OPT", center_frequency=193.4e12)
        kw = {"received_power_dbm": 0.0, "shot_noise": False}
        one = apply_photodetection(sig, sum_channels=True, **kw)
        assert one.samples.shape == (256,)
        assert one.domain == "DIG" and one.center_frequency == 0.0
        assert one.reference is None
        x = to_numpy(sig.samples)
        np.testing.assert_allclose(
            to_numpy(one.samples), np.sum(np.abs(x) ** 2, axis=0), rtol=1e-5
        )
        both = apply_photodetection(sig, **kw)
        assert both.samples.shape == (2, 256) and both.reference is sig.reference

    def test_validation(self, xp):
        x = xp.ones(64, dtype=xp.complex64)
        kw = {"received_power_dbm": -10.0, "sampling_rate": self.FS}
        for bad in (
            {"responsivity": 0.0},
            {"dark_current": -1.0},
            {"thermal_noise_density": -1.0},
            {"saturation_current": 0.0},
            {"avalanche_gain": 0.5},
            {"ionization_ratio": -0.1},
            {"ionization_ratio": 1.5},
        ):
            with pytest.raises(ValueError):
                apply_photodetection(x, **kw, **bad)
        with pytest.raises(ValueError, match="zeros"):
            apply_photodetection(xp.zeros(64, xp.complex64), **kw)

    def test_integer_input_returns_float64(self, xp):
        bits = xp.asarray([0, 1, 0, 1, 1, 0, 1, 0], dtype=xp.int64)
        y = apply_photodetection(
            bits,
            received_power_dbm=-10.0,
            sampling_rate=self.FS,
            thermal_noise_density=1e-10,
            rng=1,
        )
        assert y.dtype == xp.float64
        assert not bool(xp.all(y == xp.floor(y)))

    def test_numpy_scalar_params_keep_float32(self, xp, monkeypatch):
        import commkit.impairments.noise as noise_mod

        seen = []
        orig = noise_mod._photocurrent

        def capture(*args, **kwargs):
            res = orig(*args, **kwargs)
            seen.append(res.dtype)
            return res

        monkeypatch.setattr(noise_mod, "_photocurrent", capture)
        x = xp.ones(64, dtype=xp.complex64)
        kw = {
            "received_power_dbm": np.float64(-10.0),
            "sampling_rate": self.FS,
            "rng": 1,
        }
        for extra in (
            {"responsivity": np.float64(0.8)},
            {"dark_current": np.float64(1e-9)},
            {"thermal_noise_density": np.float64(1e-11)},
            {"saturation_current": np.float64(1.0)},
        ):
            y = apply_photodetection(x, **kw, **extra)
            assert y.dtype == xp.float32
        assert seen == [xp.float32] * 4


class TestAvalanchePhotodiode:
    """apply_photodetection with avalanche gain: McIntyre excess noise
    against the amplifier's thermal noise (Agrawal sec. 4.4).

    R = 0.9 A/W, InGaAs-like ``k = 0.5``, ``i_n`` = 20 pA/sqrt(Hz) at 10 GS/s.
    """

    Q = TestCoherentDetection.Q
    FS, R, K, I_N = 10e9, 0.9, 0.5, 20e-12

    def _excess(self, m):
        return self.K * m + (1 - self.K) * (2 - 1 / m)

    def _detect(self, x, p_dbm, m, rng):
        return apply_photodetection(
            x, received_power_dbm=p_dbm, responsivity=self.R, avalanche_gain=m,
            ionization_ratio=self.K, thermal_noise_density=self.I_N,
            sampling_rate=self.FS, rng=rng,
        )  # fmt: skip

    def test_snr_and_optimum_gain(self, xp):
        """A constant -24 dBm: the electrical SNR
        ``(RP)² / (q F R P f_s + i_n² f_s / (2 M²))`` peaks at the root of
        ``k M³ + (1 - k) M = i_n² / (q R P)``, M = 11.14, at 23.80 dB against
        8.06 dB for a PIN diode.  Measured within 0.05 dB of it at 1, M/4,
        the optimum and 4 M (the variance of 4·10^5 samples has a relative
        standard error of sqrt(2/N): 0.01 dB; measured 0.02 dB), the optimum
        the best of the three gains, and the mean the input's (the output is
        referred back to the optical input).  Without the excess noise the
        SNR would grow with the gain to the shot-noise limit, 4 M beating
        the optimum."""
        from scipy.optimize import brentq

        p_dbm = -24.0
        rp = self.R * 1e-3 * 10 ** (p_dbm / 10)
        m_opt = brentq(
            lambda m: self.K * m**3 + (1 - self.K) * m - self.I_N**2 / (self.Q * rp),
            1.0, 1e3,
        )  # fmt: skip
        x = xp.ones(400_000, dtype=xp.complex64)
        snr = {}
        for m in (1.0, m_opt / 4, m_opt, 4 * m_opt):
            y = self._detect(x, p_dbm, m, rng=1)
            noise = self.Q * self._excess(m) * rp * self.FS
            noise += self.I_N**2 * self.FS / (2 * m**2)
            theory = 10 * np.log10(rp**2 / noise)
            snr[m] = 10 * np.log10(float(xp.mean(y)) ** 2 / float(xp.var(y)))
            assert abs(snr[m] - theory) < 0.05, (m, snr[m], theory)
            assert float(xp.mean(y)) == pytest.approx(1.0, abs=2e-3)
        assert m_opt == pytest.approx(11.14, abs=0.01)
        assert max(snr, key=snr.__getitem__) == m_opt

    def test_ook_sensitivity(self, xp):
        """On-off keying (ones at twice the mean power) at the threshold
        that equalizes the two error tails: BER = Q(Q),
        ``Q = I_1 / (σ_1 + σ_0)``.  At BER 1e-3 (Q = 3.09) a PIN diode needs
        -23.13 dBm and the APD -35.29 dBm at its best gain, M = 33.8: 12.2 dB
        better.  Both measured within 15 % of 1e-3 over 10^6 bits (about
        1000 errors, a standard error of 3 %; measured 1.065e-3 and
        1.064e-3); the PIN diode at the APD's power fails (BER > 0.3)."""
        rng = np.random.default_rng(3)
        bits = rng.integers(0, 2, 1_000_000)
        x = xp.asarray(np.sqrt(2.0 * bits).astype(np.complex64))
        cases = ((-23.13, 1.0, 1e-3), (-35.29, 33.79, 1e-3), (-35.29, 1.0, None))
        for p_dbm, m, expected in cases:
            mean = 1e-3 * 10 ** (p_dbm / 10)
            i_1 = 2 * self.R * mean
            s_0 = self.I_N * np.sqrt(self.FS / 2) / m
            s_1 = np.sqrt(self.Q * self._excess(m) * i_1 * self.FS + s_0**2)
            threshold = s_0 * i_1 / (s_0 + s_1) / (self.R * mean)
            y = to_numpy(self._detect(x, p_dbm, m, rng=2))
            ber = np.mean((y > threshold) != bits)
            if expected is None:
                assert ber > 0.3, ber
            else:
                assert ber == pytest.approx(expected, rel=0.15), (p_dbm, ber)

    def test_gain_multiplies_the_primary_current(self, xp, xpt):
        """The dark current is multiplied with the photocurrent, so the
        output's mean stays ``|x|² + I_d / (R k)`` whatever the gain, while
        the saturation limits the multiplied current: at M = 10 a limit of
        half ``M R P`` clips the output to 0.5 of the input; the excess
        noise factor has no effect at unit gain."""
        x = xp.ones(1024, dtype=xp.complex64)
        kw = {"received_power_dbm": -20.0, "responsivity": 1.0,
              "sampling_rate": self.FS, "shot_noise": False}  # fmt: skip
        dark = apply_photodetection(x, avalanche_gain=10.0, dark_current=1e-6, **kw)
        xpt.assert_allclose(dark, xp.full(1024, 1.1, dtype=xp.float32), rtol=1e-6)
        clipped = apply_photodetection(
            x, avalanche_gain=10.0, saturation_current=5e-5, **kw
        )
        xpt.assert_allclose(clipped, xp.full(1024, 0.5, dtype=xp.float32), rtol=1e-6)
        kw.update(shot_noise=True, rng=4)
        unity = apply_photodetection(x, ionization_ratio=0.9, **kw)
        xpt.assert_array_equal(unity, apply_photodetection(x, **kw))


class TestPreamplifiedDetection:
    """An optical amplifier before the photodiode: apply_ase, then
    apply_photodetection on both polarizations (no polarizer), shot and
    thermal noise left out to isolate the beat noises.

    ASE white over ``f_s`` has complex variance ``σ² = P f_s / (2 B_ref
    OSNR)`` per polarization (``apply_ase``), so a detected sample
    ``|s + n_x|² + |n_y|²`` has mean ``P + 2σ²``, the signal-ASE beat
    ``2 Re(s n_x*)`` of variance ``2 P σ²`` and the ASE-ASE beat of
    variance ``σ⁴`` per polarization.
    """

    RS, B_REF = 10e9, 12.5e9

    def _field(self, xp, x):
        return Signal(samples=xp.asarray(x), sampling_rate=self.RS, symbol_rate=self.RS,
                      domain="OPT", center_frequency=193.4e12)  # fmt: skip

    def _detect(self, field, osnr_db, rng):
        noisy = apply_ase(field, osnr_db=osnr_db, rng=rng)
        return apply_photodetection(
            noisy, received_power_dbm=0.0, shot_noise=False, sum_channels=True
        ).samples

    @pytest.mark.parametrize("polarizations", [2, 1])
    def test_beat_noise_of_a_constant_field(self, xp, polarizations):
        """A constant field of power 1 at OSNR 10 dB: ``σ² = 0.04``; mean
        1.08 and variance 0.0832 with the orthogonal polarization's ASE,
        1.04 and 0.0816 without it (the signal-ASE beat, 0.08, is the
        same).  4·10^5 samples: the variance within 2 % (a relative standard
        error of about sqrt(2/N) = 0.2 %; measured 0.5 %), the mean within
        5·10^-3 (its standard error 4.5·10^-4)."""
        n, sigma2 = 400_000, 1.0 * self.RS / (2 * self.B_REF * 10.0)
        x = np.zeros((polarizations, n), np.complex64)
        x[0] = 1.0
        y = self._detect(self._field(xp, x), 10.0, rng=1)
        mean = 1.0 + polarizations * sigma2
        var = 2 * sigma2 + polarizations * sigma2**2
        assert float(xp.mean(y)) == pytest.approx(mean, abs=5e-3)
        assert float(xp.var(y)) == pytest.approx(var, rel=0.02)

    def test_ook_error_rate_is_chi_square(self, xp):
        """On-off keying (ones at twice the mean power) at OSNR 6 dB, one
        sample per bit: a one is a noncentral chi-square of 4 degrees of
        freedom in units of ``σ²/2``, a zero a central one.  At the threshold
        that minimizes their tails, 0.787, the exact BER is 3.76e-3, measured
        within 10 % over 10^6 bits (3700 errors, a standard error of 1.6 %;
        measured -2.4 %).  The Gaussian Q-factor model predicts 5.8e-3 and
        puts its threshold at 0.560, where the measured BER is 3.4 times the
        exact one: the ASE-ASE beat on the zeros has an exponential tail."""
        from scipy import stats
        from scipy.optimize import minimize_scalar

        sigma2 = 1.0 * self.RS / (2 * self.B_REF * 10**0.6)
        h = sigma2 / 2  # the variance of one real dimension

        def exact(threshold):
            one = stats.ncx2.cdf(threshold / h, 4, 2.0 / h)
            return 0.5 * (one + stats.chi2.sf(threshold / h, 4))

        best = minimize_scalar(exact, bounds=(1e-6, 2.0), method="bounded")
        i_1, i_0 = 2.0 + 2 * sigma2, 2 * sigma2
        s_1 = np.sqrt(4 * sigma2 + 2 * sigma2**2)
        s_0 = np.sqrt(2 * sigma2**2)
        gauss_ber = stats.norm.sf((i_1 - i_0) / (s_1 + s_0))
        assert gauss_ber == pytest.approx(5.8e-3, rel=0.01)
        rng = np.random.default_rng(4)
        bits = rng.integers(0, 2, 1_000_000)
        x = np.zeros((2, bits.size), np.complex64)
        x[0] = np.sqrt(2.0 * bits)
        y = to_numpy(self._detect(self._field(xp, x), 6.0, rng=5))
        ber = np.mean((y > best.x) != bits)
        assert best.fun == pytest.approx(3.76e-3, rel=0.01)
        assert ber == pytest.approx(best.fun, rel=0.1)
        gauss_threshold = (s_0 * i_1 + s_1 * i_0) / (s_0 + s_1)
        assert np.mean((y > gauss_threshold) != bits) > 2.5 * best.fun


class TestHeterodyneDetection:
    """One photodiode on the field plus an LO offset by ``f_IF``, then a
    digital downconversion, against the phase-diversity receiver.

    The diode current carries the beat ``2 R sqrt(P_s P_LO) Re(x̃ e^{jωt})``
    and shot noise of two-sided density ``q R (P_s + P_LO)``.  Multiplying
    by ``e^{-jωt}`` leaves ``R sqrt(P_s P_LO) x̃`` (the other half of the beat
    goes to ``2 f_IF``) in complex noise of the same density, so ``Es/N0 =
    R P_s T / q · P_LO / (P_s + P_LO)``: that of the balanced phase-diversity
    receiver, not 3 dB below it.  Both measure two quadratures; the noise
    of the image band at ``f_LO - f_IF`` plays the part of the hybrid's
    vacuum ports.  The 3 dB appears when the LO joins the signal through a
    50/50 coupler and one output is detected: half of both lights is lost,
    the beat's power falls by 4 and the shot noise by 2, as for a
    single-ended phase-diversity receiver.

    16-QAM at 8 GBd and 8 samples per symbol, ``f_IF = 16`` GHz: the beat
    occupies 11.6 to 20.4 GHz, clear of the signal-signal beat (up to
    8.8 GHz) and of Nyquist (32 GHz).  -45 dBm received, a 13 dBm LO and
    quantum efficiency 1: ``n_p = P_s T / (hν) = 30.8`` photons per symbol
    (14.9 dB), counted independently of either noise formula.  The SNR of
    2^15 symbols has a standard error of 0.04 dB; bound 0.15 dB (the clean
    record's 42.7 dB floor costs 0.01 dB)."""

    Q = TestCoherentDetection.Q
    H = TestCoherentDetection.H
    NU = TestCoherentDetection.NU
    RS, SPS, F_IF = 8e9, 8, 16e9
    P_S, P_LO = 1e-3 * 10**-4.5, 1e-3 * 10**1.3

    def _signal(self, xp):
        return generate(
            Constellation.qam(16),
            num_symbols=2**15,
            symbol_rate=self.RS,
            sps=self.SPS,
            pulse=RRC(rolloff=0.1),
            rng=1,
            device="gpu" if xp is not np else "cpu",
        )

    def _heterodyne_snr_db(self, sig, *, coupler: bool, rng: int) -> float:
        """Es/N0 of one diode on ``x e^{jωt} + LO``, through one output of a
        50/50 coupler when ``coupler``."""
        xp = sig.xp
        x = sig.samples.astype(xp.complex128)
        ramp = xp.exp(2j * np.pi * self.F_IF / (self.RS * self.SPS) * xp.arange(x.size))
        lo = np.sqrt(self.P_LO / self.P_S * float(xp.mean(xp.abs(x) ** 2)))
        field, power = x * ramp + lo, self.P_S + self.P_LO
        if coupler:
            field, power = field / np.sqrt(2), power / 2
        y = apply_photodetection(
            sig.replace(samples=field.astype(xp.complex64)),
            received_power_dbm=10 * np.log10(power / 1e-3),
            responsivity=self.Q / (self.H * self.NU),
            rng=rng,
        )
        z = (y.samples - xp.mean(y.samples)) * xp.conj(ramp)
        return TestCoherentDetection()._snr_db(
            y.replace(samples=z.astype(xp.complex64))
        )

    def _phase_diversity_snr_db(self, sig, *, balanced: bool, rng: int) -> float:
        out = apply_coherent_detection(
            sig,
            received_power_dbm=10 * np.log10(self.P_S / 1e-3),
            lo_power_dbm=10 * np.log10(self.P_LO / 1e-3),
            responsivity=self.Q / (self.H * self.NU),
            balanced=balanced,
            rng=rng,
        )
        return TestCoherentDetection()._snr_db(out)

    def _photons_per_symbol(self) -> float:
        return self.P_S / self.RS / (self.H * self.NU)

    def test_one_diode_matches_phase_diversity(self, xp):
        """Lossless combination: both at ``n_p P_LO / (P_s + P_LO)``
        (14.89 dB)."""
        sig = self._signal(xp)
        n_p = self._photons_per_symbol()
        expected = 10 * np.log10(n_p * self.P_LO / (self.P_S + self.P_LO))
        heterodyne = self._heterodyne_snr_db(sig, coupler=False, rng=2)
        balanced = self._phase_diversity_snr_db(sig, balanced=True, rng=2)
        assert abs(heterodyne - expected) < 0.15, heterodyne
        assert abs(balanced - expected) < 0.15, balanced

    def test_coupler_port_matches_single_ended(self, xp):
        """One output of a 50/50 coupler: both at ``n_p / 2`` (11.88 dB),
        3 dB below the lossless case."""
        sig = self._signal(xp)
        expected = 10 * np.log10(self._photons_per_symbol() / 2)
        heterodyne = self._heterodyne_snr_db(sig, coupler=True, rng=3)
        single = self._phase_diversity_snr_db(sig, balanced=False, rng=3)
        assert abs(heterodyne - expected) < 0.15, heterodyne
        assert abs(single - expected) < 0.15, single


class TestBalancedPhotodetection:
    """Two diodes into one amplifier: the difference of the square laws,
    the sum of the shot noises."""

    Q = TestCoherentDetection.Q
    FS = 10e9
    N = 2**18

    def _fields(self, xp, shape=(4096,), lo=3.0):
        """A weak random field ``s`` and a strong CW ``l`` through a 50/50
        coupler: ``a, b = (s ± l) / sqrt(2)``."""
        rng = np.random.default_rng(1)
        s = 0.1 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        s = xp.asarray(s.astype(np.complex64))
        a, b = (s + lo) / np.float32(np.sqrt(2)), (s - lo) / np.float32(np.sqrt(2))
        return s, a, b

    @pytest.mark.parametrize("cmrr_db", [None, 20.0])
    def test_difference_of_the_square_laws(self, xp, xpt, cmrr_db):
        """Noiseless, the output is ``(1 + δ)|a|² - (1 - δ)|b|²`` in the input's
        power units, whatever ``received_power_dbm`` (it only scales the
        currents); for identical diodes the beat ``2 Re(s l*)``, the power of
        both fields cancelled, and the dark currents cancel too."""
        s, a, b = self._fields(xp)
        y = apply_balanced_photodetection(
            a, b, received_power_dbm=-3.0, cmrr_db=cmrr_db, shot_noise=False,
            dark_current=1e-6, sampling_rate=self.FS,
        )  # fmt: skip
        assert y.dtype == xp.float32
        d = 0.0 if cmrr_db is None else 10 ** (-cmrr_db / 20)
        expected = (1 + d) * xp.abs(a) ** 2 - (1 - d) * xp.abs(b) ** 2
        # Each term is ~4.5, the beat ~0.6: float32 cancellation of 1e-6.
        xpt.assert_allclose(y, expected, atol=2e-5)
        if cmrr_db is None:
            xpt.assert_allclose(y, 2 * 3.0 * s.real, atol=2e-5)

    @pytest.mark.parametrize(
        ("dark", "thermal"), [(0.0, 0.0), (2e-5, 0.0), (0.0, 30e-12)]
    )
    def test_shot_noise_of_the_total_light(self, xp, dark, thermal):
        """Equal CW light on both diodes: the difference current is noise
        alone, of variance ``q f_s (I_a + I_b) + i_n² f_s / 2``, with
        ``I_a + I_b = R P_rx + 2 I_d``: the shot noise of all the light,
        not of the (zero) difference.  ``P_rx = 1`` mW, ``R = 0.8``.  The
        variance of 2^18 samples has a relative standard error of
        sqrt(2/N) = 0.28 %; bound 1.5 %."""
        port = xp.ones(self.N, dtype=xp.complex64)
        r, p_rx = 0.8, 1e-3
        y = apply_balanced_photodetection(
            port, port, received_power_dbm=0.0, responsivity=r, dark_current=dark,
            thermal_noise_density=thermal, sampling_rate=self.FS, rng=1,
        )  # fmt: skip
        # Output in units of |x|², whose total over the ports is 2.
        current = y * (r * p_rx / 2)
        expected = self.Q * self.FS * (r * p_rx + 2 * dark) + thermal**2 * self.FS / 2
        measured = float(xp.var(current.astype(xp.float64)))
        assert measured == pytest.approx(expected, rel=0.015)
        assert abs(float(xp.mean(current))) < 5 * np.sqrt(expected / self.N)

    def test_skew_leaks_a_common_tone(self, xp, xpt):
        """An intensity tone common to both ports, ``P (1 + m cos ωn)`` on
        a whole number of cycles, cancels for matched paths and leaks as
        ``P m (cos ωn - cos ω(n - τ f_s))`` through a skew ``τ``: amplitude
        ``2 P m sin(ω τ f_s / 2)``, here 0.0126 against the 0.2 modulation
        (-24 dB) at 1 GHz and 10 ps."""
        n = xp.arange(4000)
        omega = 2 * np.pi * 400 / 4000  # 1 GHz at 10 GS/s, 400 whole cycles
        tone = 1 + 0.2 * xp.cos(omega * n)
        port = xp.sqrt(tone).astype(xp.complex64)
        kw = {"received_power_dbm": 0.0, "shot_noise": False, "sampling_rate": self.FS}
        matched = apply_balanced_photodetection(port, port, **kw)
        xpt.assert_allclose(matched, xp.zeros(4000), atol=1e-6)
        skewed = apply_balanced_photodetection(port, port, skew=10e-12, **kw)
        delay = 10e-12 * self.FS
        expected = 0.2 * (xp.cos(omega * n) - xp.cos(omega * (n - delay)))
        xpt.assert_allclose(skewed, expected, atol=1e-5)
        amplitude = (
            2 * float(xp.abs(xp.fft.rfft(skewed.astype(xp.float64))[400])) / 4000
        )
        assert amplitude == pytest.approx(0.4 * np.sin(omega * delay / 2), rel=1e-4)

    def test_saturation_is_per_diode(self, xp, xpt):
        """A diode at its saturation current gives ``I_sat`` whatever the
        light, so the difference no longer cancels a common strong field:
        ``(I_sat - R k |b|²) / (R k)``."""
        a = xp.full(64, 2.0, dtype=xp.complex64)
        b = xp.full(64, 1.0, dtype=xp.complex64)
        # 5 mW over a total |x|² of 5: k = 1e-3 W per unit, R = 1.
        y = apply_balanced_photodetection(
            a, b, received_power_dbm=10 * np.log10(5.0), saturation_current=3e-3,
            shot_noise=False, sampling_rate=self.FS,
        )  # fmt: skip
        xpt.assert_allclose(y, xp.full(64, 3.0 - 1.0), rtol=1e-6)

    def test_channels_and_signal(self, xp, xpt):
        """``(C, N)`` ports are detected pair by pair or, with
        ``sum_channels``, on one pair; a Signal ``port_a`` lends its rate and
        becomes digital baseband with its reference."""
        _, a, b = self._fields(xp, shape=(2, 4096))
        kw = {"received_power_dbm": 0.0, "shot_noise": False, "sampling_rate": self.FS}
        pairs = apply_balanced_photodetection(a, b, **kw)
        assert pairs.shape == (2, 4096)
        one = apply_balanced_photodetection(a, b, sum_channels=True, **kw)
        xpt.assert_allclose(one, pairs.sum(axis=0), atol=5e-5)
        sig = generate(
            Constellation.qam(4), num_symbols=512, symbol_rate=1e9, sps=4,
            device="gpu" if xp is not np else "cpu",
        )  # fmt: skip
        out = apply_balanced_photodetection(
            sig, sig.samples * 0.5, received_power_dbm=0.0, shot_noise=False
        )
        assert out.domain == "DIG" and out.sampling_rate == sig.sampling_rate
        assert out.reference is sig.reference
        xpt.assert_allclose(out.samples, 0.75 * xp.abs(sig.samples) ** 2, atol=1e-6)

    def test_validation(self, xp):
        a = xp.ones(64, dtype=xp.complex64)
        kw = {"received_power_dbm": 0.0, "sampling_rate": self.FS}
        with pytest.raises(ValueError, match="shape"):
            apply_balanced_photodetection(a, a[:32], **kw)
        with pytest.raises(ValueError, match="cmrr_db"):
            apply_balanced_photodetection(a, a, cmrr_db=-1.0, **kw)
        with pytest.raises(ValueError, match="skew"):
            apply_balanced_photodetection(a, a, skew=-1e-12, **kw)
        with pytest.raises(ValueError, match="all zeros"):
            apply_balanced_photodetection(0 * a, 0 * a, **kw)
        with pytest.raises(ValueError, match="sampling"):
            apply_balanced_photodetection(a, a, received_power_dbm=0.0)
        if xp is not np:
            with pytest.raises(TypeError, match="devices"):
                apply_balanced_photodetection(a, np.ones(64, np.complex64), **kw)

    def test_integer_input_returns_float64(self, xp):
        a = xp.asarray([1, 2, 1, 2, 1, 2], dtype=xp.int64)
        b = xp.asarray([1, 1, 2, 1, 2, 1], dtype=xp.int64)
        y = apply_balanced_photodetection(
            a,
            b,
            received_power_dbm=-10.0,
            sampling_rate=self.FS,
            thermal_noise_density=1e-10,
            rng=1,
        )
        assert y.dtype == xp.float64
        assert not bool(xp.all(y == xp.floor(y)))

    def test_port_b_signal_sampling_rate(self, xp):
        sa = Signal(samples=xp.ones(16, xp.complex64), sampling_rate=10e9)
        sb_ok = Signal(samples=xp.ones(16, xp.complex64), sampling_rate=10e9)
        sb_bad = Signal(samples=xp.ones(16, xp.complex64), sampling_rate=5e9)
        out = apply_balanced_photodetection(
            sa, sb_ok, received_power_dbm=0.0, shot_noise=False
        )
        assert out.sampling_rate == 10e9
        with pytest.raises(ValueError, match="sampling_rate"):
            apply_balanced_photodetection(sa, sb_bad, received_power_dbm=0.0)

    def test_numpy_scalar_params_keep_float32(self, xp, monkeypatch):
        import commkit.impairments.noise as noise_mod

        seen = []
        orig = noise_mod._photocurrent

        def capture(*args, **kwargs):
            res = orig(*args, **kwargs)
            seen.append(res.dtype)
            return res

        monkeypatch.setattr(noise_mod, "_photocurrent", capture)
        a = xp.ones(64, dtype=xp.complex64)
        y = apply_balanced_photodetection(
            a,
            a,
            received_power_dbm=np.float64(-10.0),
            responsivity=np.float64(0.8),
            cmrr_db=np.float64(20.0),
            skew=np.float64(1e-12),
            dark_current=np.float64(1e-9),
            thermal_noise_density=np.float64(1e-11),
            saturation_current=np.float64(1.0),
            sampling_rate=self.FS,
            rng=1,
        )
        assert y.dtype == xp.float32
        assert seen == [xp.float32]


class TestFieldLevelCoherentReceiver:
    """A 90° hybrid and two balanced pairs built from fields reproduce the
    closed-form noise of :func:`apply_coherent_detection`.

    The hybrid sends ``(s ± l)/2`` and ``(s ± j l)/2`` to the diodes, so the
    pairs give ``Re(s l*)`` and ``Im(s l*)``: ``s · sqrt(P_LO)`` for a real
    CW LO.  Each pair receives half of all the light, ``(P_c + P_LO)/2``.
    16-QAM at 32 GBd and 2 samples per symbol, -20 dBm received, a 15 dBm
    LO, ``R = 1``, the setting of :class:`TestDetectionImbalance`, whose
    expectations (and the clean record's 44.5 dB floor) these reuse.
    2^15 symbols: SNR standard error 0.04 dB, bound 0.15 dB."""

    Q = TestCoherentDetection.Q
    FS = 2 * TestCoherentDetection.RS
    P_C, P_LO = 1e-5, 10**1.5 * 1e-3

    def _field_level_snr_db(self, sig, *, cmrr_db=None, rin_db_hz=None, thermal=0.0):
        xp = sig.xp
        x = sig.samples
        s = x * np.float32(np.sqrt(self.P_C / float(xp.mean(xp.abs(x) ** 2))))
        lo = xp.full(x.shape, np.sqrt(self.P_LO), dtype=xp.complex64)
        if rin_db_hz is not None:
            lo = apply_intensity_noise(
                lo, rin_db_hz=rin_db_hz, sampling_rate=self.FS, rng=7
            )
        kw = {
            "received_power_dbm": 10 * np.log10((self.P_C + self.P_LO) / 2 / 1e-3),
            "cmrr_db": cmrr_db, "thermal_noise_density": thermal,
            "sampling_rate": self.FS,
        }  # fmt: skip
        i = apply_balanced_photodetection((s + lo) / 2, (s - lo) / 2, rng=3, **kw)
        q = apply_balanced_photodetection(
            (s + 1j * lo) / 2, (s - 1j * lo) / 2, rng=4, **kw
        )
        # AC coupled as the closed form's receiver: the common-mode DC that
        # leaks, δ (P_c + P_LO) / 2, comes off (not the measured mean, which
        # would take the record's own DC, ~0.004 of 2^15 symbols, with it).
        dc = (
            0.0
            if cmrr_db is None
            else 10 ** (-cmrr_db / 20) * (self.P_C + self.P_LO) / 2
        )
        z = (i - dc) + 1j * (q - dc)
        z = z / np.float32(
            np.sqrt(self.P_LO * self.P_C / float(xp.mean(xp.abs(x) ** 2)))
        )
        return TestCoherentDetection()._snr_db(
            sig.replace(samples=z.astype(xp.complex64))
        )

    def _closed_form_snr_db(self, sig, **kw):
        out = apply_coherent_detection(
            sig, received_power_dbm=-20.0, lo_power_dbm=15.0, rng=2, **kw
        )
        return TestCoherentDetection()._snr_db(out)

    def _expected(self, sig, white):
        floor = 10 ** (-TestCoherentDetection()._snr_db(sig) / 10)
        return -10 * np.log10(white / 2 + floor)

    def test_shot_and_thermal_noise(self, xp):
        """Ideal pairs and a 15 pA/sqrt(Hz) amplifier: ``1/SNR = f_s (q (P_c +
        P_LO) + i_n²) / (P_c P_LO)`` per sample, 32.43 dB with the floor
        (measured 32.41 dB from the fields, 32.46 dB closed form)."""
        sig = TestCoherentDetection()._rx(xp)
        i_n = 15e-12
        white = (
            self.FS
            * (self.Q * (self.P_C + self.P_LO) + i_n**2)
            / (self.P_C * self.P_LO)
        )
        expected = self._expected(sig, white)
        field = self._field_level_snr_db(sig, thermal=i_n)
        closed = self._closed_form_snr_db(sig, thermal_noise_density=i_n)
        assert abs(field - expected) < 0.15, field
        assert abs(closed - expected) < 0.15, closed

    def test_rin_through_finite_cmrr(self, xp):
        """A 20 dB CMRR and -140 dB/Hz of LO RIN: the leak ``2 κ² (P_LO/P_c)
        RIN f_s/2``, ``κ = δ/2``, as in the closed form (25.12 dB with the
        floor, measured 25.12 dB).  The fields also carry what the closed
        form leaves out, the RIN on the beat itself, ``s · r/2``:
        ``RIN f_s / 8`` more, 25.06 dB (measured 24.99 dB)."""
        sig = TestCoherentDetection()._rx(xp)
        rin = 1e-14
        shot = self.FS * self.Q * (self.P_C + self.P_LO) / (self.P_C * self.P_LO)
        leak = 2 * 0.05**2 * (self.P_LO / self.P_C) * rin * self.FS / 2
        beat = rin * self.FS / 8
        field = self._field_level_snr_db(sig, cmrr_db=20.0, rin_db_hz=-140.0)
        closed = self._closed_form_snr_db(sig, cmrr_db=20.0, lo_rin_db_hz=-140.0)
        assert abs(field - self._expected(sig, shot + leak + beat)) < 0.15, field
        assert abs(closed - self._expected(sig, shot + leak)) < 0.15, closed
        # Without the leak the fields would sit at the shot limit, 32.6 dB.
        assert field < self._expected(sig, shot) - 5.0
