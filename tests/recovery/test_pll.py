"""Decision-directed PLL carrier phase recovery."""

import numpy as np
import pytest

from commkit import recovery
from commkit.core import Signal
from commkit.mapping import Constellation
from tests.common.conversions import to_numpy
from tests.common.signals import (
    make_test_mimo_samples,
    make_test_qam_signal,
    make_test_symbols,
)

FS = 1e6  # 1 MHz sampling rate, common to all tests
SNR_DB = 30  # generous SNR so numerical algorithms converge reliably


class TestDDPLLEnhancements:
    """DD-PLL joint_channels and cycle_slip_correction parameters."""

    N = 4096
    PHASE = 0.4  # rad constant phase offset

    def _make_mimo(self, xp, order=16, phase=PHASE, snr_db=SNR_DB):
        mimo, _ = make_test_mimo_samples(
            num_channels=2,
            order=order,
            num_symbols=self.N,
            sps=1,
            snr_db=snr_db,
            seed=10,
            xp=xp,
        )
        return mimo * xp.exp(1j * phase).astype(mimo.dtype)

    def test_joint_rows_identical(self, xp, xpt):
        """PI loop + joint_channels=True: both phi_full rows are bitwise identical."""
        mimo = self._make_mimo(xp)
        phi = recovery.estimate_carrier_phase(
            mimo,
            recovery.PLL(proportional_gain=1e-2, joint_channels=True),
            constellation=Constellation.qam(16),
        ).value
        assert phi.shape == (2, self.N)
        xpt.assert_array_equal(phi[0], phi[1])

    def test_siso_joint_noop(self, xp, xpt):
        """joint_channels=True on SISO returns identical result to False."""
        sig = make_test_qam_signal(
            order=16, num_symbols=self.N, sps=1, snr_db=SNR_DB, seed=12, xp=xp
        )
        phi_a = recovery.estimate_carrier_phase(
            sig.samples,
            recovery.PLL(proportional_gain=1e-2, joint_channels=False),
            constellation=Constellation.qam(16),
        ).value
        phi_b = recovery.estimate_carrier_phase(
            sig.samples,
            recovery.PLL(proportional_gain=1e-2, joint_channels=True),
            constellation=Constellation.qam(16),
        ).value
        xpt.assert_allclose(phi_a, phi_b, atol=1e-10)

    def test_joint_cycle_slip_mimo_rows_identical(self, xp, xpt):
        """joint_channels=True + cycle_slip_correction=True: rows remain identical."""
        mimo = self._make_mimo(xp)
        phi = recovery.estimate_carrier_phase(
            mimo,
            recovery.PLL(
                proportional_gain=1e-2,
                joint_channels=True,
                cycle_slip=recovery.CycleSlip(history=1000),
            ),
            constellation=Constellation.qam(16),
        ).value
        assert phi.shape == (2, self.N)
        xpt.assert_array_equal(phi[0], phi[1])


class TestDDPLL:
    """Tests for recover_carrier_phase_pll."""

    def _qpsk_symbols(self, xp, N=512, seed=10):
        return make_test_symbols(scheme="psk", order=4, num_symbols=N, seed=seed, xp=xp)

    def test_siso_output_shape(self, xp):
        """SISO: output is (N,) float64."""
        syms = self._qpsk_symbols(xp)
        phi = recovery.estimate_carrier_phase(
            syms,
            recovery.PLL(proportional_gain=1e-2),
            constellation=Constellation.psk(4),
        ).value
        assert phi.shape == syms.shape
        assert phi.dtype == xp.float64

    def test_second_order_loop_removes_the_ramp_lag(self, xp):
        """A frequency offset (a phase ramp of 1e-3 rad/symbol, noiseless):
        the first-order loop settles with the lag Δω/μ = 0.05 rad, the
        second-order loop (beta > 0, an integrator) with none."""
        s = to_numpy(self._qpsk_symbols(xp, N=4000))
        truth = 1e-3 * np.arange(4000)
        x = xp.asarray((s * np.exp(1j * truth)).astype(np.complex64))
        c = Constellation.psk(4)
        first = recovery.estimate_carrier_phase(
            x, recovery.PLL(proportional_gain=0.02), constellation=c
        )
        second = recovery.estimate_carrier_phase(
            x, recovery.PLL(proportional_gain=0.02, integral_gain=1e-4), constellation=c
        )
        lag1 = truth[-1000:] - to_numpy(first.value)[-1000:]
        lag2 = truth[-1000:] - to_numpy(second.value)[-1000:]
        np.testing.assert_allclose(lag1, 0.05, rtol=1e-3)
        np.testing.assert_allclose(lag2, 0.0, atol=1e-5)

    def test_phase_init_applied(self, xp):
        """phase_init is the phase applied to the first symbol."""
        syms = self._qpsk_symbols(xp, N=256)
        phi = recovery.estimate_carrier_phase(
            syms,
            recovery.PLL(proportional_gain=1e-2, phase_init=0.5),
            constellation=Constellation.psk(4),
        ).value
        assert float(phi[0]) == pytest.approx(0.5, abs=1e-12)

    def test_bandwidth_shortcut_equals_raw_gains(self, xp, xpt):
        """Bandwidth B is identical to raw gains 4B and 4B² (the resolver mapping)."""
        N = 512
        syms = self._qpsk_symbols(xp, N=N, seed=7)
        syms = syms * xp.exp(1j * 0.2).astype(syms.dtype)

        B = 1e-3
        phi_bw = recovery.estimate_carrier_phase(
            syms,
            recovery.PLL(normalized_bandwidth=B),
            constellation=Constellation.psk(4),
        ).value
        phi_raw = recovery.estimate_carrier_phase(
            syms,
            recovery.PLL(proportional_gain=4.0 * B, integral_gain=4.0 * B**2),
            constellation=Constellation.psk(4),
        ).value
        xpt.assert_allclose(phi_bw, phi_raw, rtol=1e-6, atol=1e-9)

    def test_first_vs_second_order_under_frequency_offset(self, xp):
        """Under a frequency offset Δω, a 1st-order loop (beta=0) settles to
        the constant lag Δω/μ (0.05 rad here, within 5 %); a 2nd-order loop
        (beta>0) nulls it to under 1 % of that."""
        N = 4000
        clean = self._qpsk_symbols(xp, N=N, seed=5)
        df = 1e-3
        n = xp.arange(N, dtype=xp.float64)
        ramp = xp.exp(1j * df * n).astype(clean.dtype)
        syms = clean * ramp

        true_phase = to_numpy(df * n)
        tail = slice(N // 2, N)

        phi1 = recovery.estimate_carrier_phase(
            syms,
            recovery.PLL(proportional_gain=0.02, integral_gain=0.0),
            constellation=Constellation.psk(4),
        ).value
        phi2 = recovery.estimate_carrier_phase(
            syms,
            recovery.PLL(proportional_gain=0.02, integral_gain=2e-4),
            constellation=Constellation.psk(4),
        ).value
        phi1_np = to_numpy(phi1)
        phi2_np = to_numpy(phi2)

        lag1 = abs(float(np.mean(np.unwrap(phi1_np[tail]) - true_phase[tail])))
        lag2 = abs(float(np.mean(np.unwrap(phi2_np[tail]) - true_phase[tail])))
        assert lag1 == pytest.approx(df / 0.02, rel=0.05)
        assert lag2 < lag1 / 100.0

    def test_invalid_bandwidth_raises(self):
        """A bandwidth outside (0, 0.5) raises on construction."""
        with pytest.raises(ValueError, match="bandwidth"):
            recovery.PLL(normalized_bandwidth=0.6)

    def test_integral_without_proportional_gain_raises(self):
        """An integral gain without a proportional gain is ambiguous and raises."""
        with pytest.raises(
            ValueError, match="integral_gain requires proportional_gain"
        ):
            recovery.PLL(integral_gain=1e-3)

    def test_gains_are_plain_floats_in_both_modes(self):
        """Both normalized_bandwidth and explicit gains return Python floats."""
        for pll in (
            recovery.PLL(normalized_bandwidth=1e-3),
            recovery.PLL(proportional_gain=1e-2, integral_gain=1e-4),
        ):
            mu, beta = pll.gains
            assert type(mu) is float and type(beta) is float


class TestSignalInputPll:
    """Signal-awareness for recover_carrier_phase_pll."""

    def test_signal_input_uses_metadata(self, xp, xpt):
        """Signal input: modulation/order come from the signal's metadata."""
        sig = make_test_qam_signal(order=16, num_symbols=512, sps=1, xp=xp)

        phi_sig = recovery.estimate_carrier_phase(
            sig, recovery.PLL(proportional_gain=1e-2)
        ).value
        phi_arr = recovery.estimate_carrier_phase(
            sig.samples,
            recovery.PLL(proportional_gain=1e-2),
            constellation=Constellation.qam(16),
        ).value

        assert not isinstance(phi_sig, Signal)  # phase estimate stays a raw array
        xpt.assert_allclose(phi_sig, phi_arr)


class TestPllScale:
    def test_any_scale_of_symbols_or_constellation(self, xp):
        """The PLL decides on the constellation's scale, found blindly from
        the moments: the same trajectory for symbols 37 times larger and for
        a constellation at power 9 (a power normalization compared unit-power
        symbols with it and decided on the inner points)."""
        rng = np.random.default_rng(8)
        c = Constellation.qam(16)
        s = np.asarray(c.points)[rng.integers(0, 16, 4096)]
        phase = np.cumsum(rng.normal(0.0, 0.01, s.size))
        n = 0.05 * (rng.normal(size=s.size) + 1j * rng.normal(size=s.size))
        r = xp.asarray((s * np.exp(1j * phase) + n).astype(np.complex64))
        big = Constellation(points=3 * np.asarray(c.points), bit_labels=c.bit_labels)
        pll = recovery.PLL(normalized_bandwidth=1e-2)
        ref = to_numpy(recovery.estimate_carrier_phase(r, pll, constellation=c).value)
        assert np.sqrt(np.mean((ref - phase) ** 2)) < 0.1
        for x, cc in ((r * 37, c), (r, big)):
            phi = recovery.estimate_carrier_phase(x, pll, constellation=cc).value
            np.testing.assert_allclose(to_numpy(phi), ref, atol=1e-5)
