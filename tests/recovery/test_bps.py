"""Blind phase search (BPS) carrier phase recovery."""

import numpy as np
import pytest

from commkit import recovery
from commkit.core import Signal
from commkit.mapping import Constellation
from tests.common import scoring
from tests.common.conversions import to_numpy
from tests.common.signals import (
    make_test_qam_signal,
    make_test_symbols,
)

FS = 1e6  # 1 MHz sampling rate, common to all tests
SNR_DB = 30  # generous SNR so numerical algorithms converge reliably


class TestCprBps:
    @pytest.mark.parametrize("order", [16, 64])
    def test_phase_residual(self, xp, order):
        """A static 0.2 rad offset (inside the principal branch ±π/4) is
        estimated per symbol within 0.05 rad RMS of the truth at 30 dB, and
        the corrected symbols match the transmitted ones."""
        sig = make_test_qam_signal(
            order=order, num_symbols=1024, sps=1, symbol_rate=FS, xp=xp
        )
        phi_true = 0.2
        rotated = sig.samples * xp.exp(1j * phi_true).astype(sig.samples.dtype)
        c = Constellation.qam(order)
        est = recovery.estimate_carrier_phase(rotated, recovery.BPS(), constellation=c)
        assert scoring.phase_rms(est.value, np.full(1024, phi_true)) < 0.05
        corrected = recovery.correct_carrier_phase(rotated, est)
        assert scoring.ser(corrected, sig.reference.symbols, c) == 0.0

    def test_too_short_raises(self, xp):
        """BPS CPR: signal shorter than block_size raises ValueError."""
        sig = make_test_qam_signal(
            order=16, num_symbols=20, sps=1, symbol_rate=FS, xp=xp
        )
        with pytest.raises(ValueError, match="shorter than block_size"):
            recovery.estimate_carrier_phase(
                sig.samples[:10],
                recovery.BPS(block_size=32),
                constellation=Constellation.qam(16),
            )


class TestBPS:
    """Tests for recover_carrier_phase_bps."""

    def _qam16_symbols(self, xp, N=512, seed=2):
        return make_test_symbols(
            scheme="qam", order=16, num_symbols=N, seed=seed, xp=xp
        )

    def test_siso_qam16_output_shape(self, xp):
        """SISO QAM16 (square QAM fast path): output is (N,) float64."""
        syms = self._qam16_symbols(xp)
        phi_est = recovery.estimate_carrier_phase(
            syms,
            recovery.BPS(test_phases=32, block_size=32),
            constellation=Constellation.qam(16),
        ).value
        assert phi_est.shape == syms.shape
        assert phi_est.dtype == xp.float64

    def test_siso_qam16_recovers_static_phase(self, xp):
        """BPS should estimate a static QAM16 phase offset to within π/8 tolerance."""

        phi_true = 0.25
        syms = self._qam16_symbols(xp, N=512)
        rotated = syms * xp.asarray(np.complex64(np.exp(1j * phi_true)))
        phi_est = recovery.estimate_carrier_phase(
            rotated,
            recovery.BPS(test_phases=64, block_size=32),
            constellation=Constellation.qam(16),
        ).value
        phi_mean = float(xp.mean(phi_est))
        # 4-fold ambiguity: allow ±π/8 residual
        residual = (phi_mean - phi_true + np.pi / 4) % (np.pi / 2) - np.pi / 4
        assert abs(residual) < 0.15, (
            f"Residual phase error too large: {residual:.3f} rad"
        )

    def test_block_size_too_large_raises(self, xp):
        """block_size > N should raise ValueError."""
        syms = self._qam16_symbols(xp, N=16)
        with pytest.raises(ValueError, match="block_size"):
            recovery.estimate_carrier_phase(
                syms, recovery.BPS(block_size=64), constellation=Constellation.qam(16)
            )


class TestRotationalSymmetry:
    """BPS searches one ambiguity interval 2π/M of the constellation."""

    @staticmethod
    def _ambiguity_free_error(phi, truth, quantum):
        err = phi - truth
        return err - np.round(np.median(err) / quantum) * quantum

    def test_8psk_tracks_wiener_phase(self, xp):
        """8-PSK's metric has period π/4; a π/2 search held two minima."""
        rng = np.random.default_rng(1)
        n = 8192
        pts = Constellation.psk(8).points
        walk = np.cumsum(rng.normal(0.0, 0.01, n)) + 0.2
        noise = 0.03 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        x = pts[rng.integers(0, 8, n)] * np.exp(1j * walk) + noise
        for cycle_slip in (None, recovery.CycleSlip()):
            phi = recovery.estimate_carrier_phase(
                xp.asarray(x.astype(np.complex64)),
                recovery.BPS(cycle_slip=cycle_slip),
                constellation=Constellation.psk(8),
            ).value
            err = self._ambiguity_free_error(np.asarray(to_numpy(phi)), walk, np.pi / 4)
            assert np.sqrt(np.mean(err**2)) < 0.05

    def test_bpsk_reaches_phases_beyond_half_pi(self, xp):
        """BPSK is 2-fold: a phase of 2.0 rad lies outside [0, π/2)."""
        rng = np.random.default_rng(2)
        n = 2048
        x = np.sign(rng.standard_normal(n)) * np.exp(1j * 2.0)
        x = x + 0.05 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        est = recovery.estimate_carrier_phase(
            xp.asarray(x.astype(np.complex64)),
            recovery.BPS(),
            constellation=Constellation.psk(2),
        )
        err = self._ambiguity_free_error(np.asarray(to_numpy(est.value)), 2.0, np.pi)
        assert np.max(np.abs(err)) < 0.05

    @pytest.mark.parametrize(
        "constellation",
        [Constellation.psk(4), Constellation.qam(16), Constellation.psk(8)],
        ids=["qpsk", "16qam", "8psk"],
    )
    @pytest.mark.parametrize("fraction", [-0.4, 0.0, 0.4])
    def test_principal_branch(self, xp, constellation, fraction):
        """The trajectory starts on the branch nearest zero, [-π/M, π/M): a
        static phase inside it is returned as is, with no 2π/M rotation.
        Zero sat on the edge of the old range [0, 2π/M) and came back
        rotated by 2π/M for about half the seeds."""
        M = constellation.rotational_symmetry
        truth = fraction * np.pi / M
        for seed in range(6):
            rng = np.random.default_rng(seed)
            s = constellation.points[rng.integers(0, constellation.order, 4096)]
            noise = 0.05 * (
                rng.standard_normal(s.size) + 1j * rng.standard_normal(s.size)
            )
            x = (s * np.exp(1j * truth) + noise).astype(np.complex64)
            phi = recovery.estimate_carrier_phase(
                xp.asarray(x), recovery.BPS(), constellation=constellation
            ).value
            assert abs(float(np.median(to_numpy(phi))) - truth) < 0.05


class TestSignalInputBpsAndCorrectCarrierPhase:
    """Signal-awareness for recover_carrier_phase_bps and correct_carrier_phase."""

    def test_bps_signal_input_uses_metadata(self, xp, xpt):
        """Signal input: modulation/order come from the signal's metadata."""
        sig = make_test_qam_signal(
            order=16, num_symbols=512, sps=1, symbol_rate=FS, xp=xp
        )

        phi_sig = recovery.estimate_carrier_phase(sig, recovery.BPS()).value
        phi_arr = recovery.estimate_carrier_phase(
            sig.samples, recovery.BPS(), constellation=Constellation.qam(16)
        ).value

        assert not isinstance(phi_sig, Signal)  # phase estimate stays a raw array
        xpt.assert_allclose(phi_sig, phi_arr)

    def test_correct_carrier_phase_signal_input_returns_signal(self, xp, xpt):
        """Signal input returns a Signal with the phase-corrected samples."""
        sig = make_test_qam_signal(
            order=16, num_symbols=256, sps=1, symbol_rate=FS, xp=xp
        )
        phase = xp.full(256, 0.3)

        out_sig = recovery.correct_carrier_phase(sig, phase)
        out_arr = recovery.correct_carrier_phase(sig.samples, phase)

        assert isinstance(out_sig, Signal)
        xpt.assert_allclose(out_sig.samples, out_arr)


class TestBPSNumbaTable:
    """The CPU kernel for non-square constellations."""

    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    def test_block_metric_matches_brute_force(self, dtype):
        from commkit.recovery import _numba_loops

        rng = np.random.default_rng(5)
        points = Constellation.qam(32).points
        C, n_blocks, K, B = 2, 6, 8, 16
        x = (points[rng.integers(0, 32, (C, n_blocks * K))] * np.exp(0.3j)).astype(
            dtype
        )
        x += 0.05 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
        theta = np.arange(B) * (2 * np.pi / 4 / B)
        ph = np.exp(-1j * theta)
        real = np.float32 if dtype == np.complex64 else np.float64
        out = np.empty((C, n_blocks, B))
        _numba_loops.bps_table(
            np.ascontiguousarray(x.real, real),
            np.ascontiguousarray(x.imag, real),
            ph.real.astype(real),
            ph.imag.astype(real),
            points.real.astype(real),
            points.imag.astype(real),
            K,
            out,
        )
        rot = x[:, :, None] * ph  # (C, N, B)
        d = np.abs(rot[..., None] - points) ** 2  # (C, N, B, M)
        expected = d.min(axis=-1).reshape(C, n_blocks, K, B).sum(axis=2)
        rtol = 1e-5 if dtype == np.complex64 else 1e-12
        np.testing.assert_allclose(out, expected, rtol=rtol)


class TestWienerTracking:
    def test_bps_beats_viterbi_viterbi_on_16qam(self, xp):
        """16-QAM under a Wiener phase (2πΔνT = 2π·1e-5, Es/N0 20 dB): BPS's
        minimum-distance metric has no QAM self-noise, so it tracks within
        0.05 rad RMS of the truth and under half the 4th-power estimator's
        error (measured 0.020 vs 0.090 rad), without a slip (one quantum
        removed for the whole record)."""
        rng = np.random.default_rng(1)
        n, c = 20000, Constellation.qam(16)
        s = c.points.astype(np.complex64)[rng.integers(0, 16, n)]
        phase = np.cumsum(rng.standard_normal(n) * np.sqrt(2 * np.pi * 1e-5))
        noise = np.sqrt(10**-2 / 2) * (
            rng.standard_normal(n) + 1j * rng.standard_normal(n)
        )
        x = xp.asarray((s * np.exp(1j * phase) + noise).astype(np.complex64))
        bps = recovery.estimate_carrier_phase(x, recovery.BPS(), constellation=c).value
        vv = recovery.estimate_carrier_phase(
            x, recovery.ViterbiViterbi(block_size=32), constellation=c
        ).value
        rms_bps = scoring.phase_rms(bps, phase, symmetry=4)
        assert rms_bps < 0.05
        assert rms_bps < 0.5 * scoring.phase_rms(vv, phase, symmetry=4)


def test_complex128_keeps_the_lattice_in_double(xp) -> None:
    """Symbols on the 256-QAM lattice, rotated by none of the candidates but
    the first, are at distance 0 in double precision: the square-lattice
    slicer's levels were rounded to float32, which left 4.9e-14 per block
    (measured)."""
    from commkit.recovery.bps import _bps_metrics

    c = Constellation.qam(256)
    s = xp.asarray(c.points[np.random.default_rng(0).integers(0, 256, (1, 512))])
    phasors = xp.exp(1j * xp.linspace(0.0, 0.1, 4))
    metrics = to_numpy(_bps_metrics(s, phasors, c, 64, 8))
    assert metrics.dtype == np.float64
    assert float(metrics[..., 0].max()) < 1e-24


class TestScale:
    """BPS compares the symbols with the constellation on its scale, which it
    finds blindly from the moments of the symbols."""

    @staticmethod
    def _noisy_qam16(xp, esn0_db: float = 8.0, phase: float = 0.2):
        rng = np.random.default_rng(5)
        pts = np.asarray(Constellation.qam(16).points)
        s = pts[rng.integers(0, 16, 2**16)]
        sigma = np.sqrt(10 ** (-esn0_db / 10) / 2)
        n = sigma * (rng.normal(size=s.size) + 1j * rng.normal(size=s.size))
        return xp.asarray((s * np.exp(1j * phase) + n).astype(np.complex64))

    def _phase_error(self, r, constellation) -> float:
        est = recovery.estimate_carrier_phase(
            r, recovery.BPS(test_phases=64, block_size=64), constellation=constellation
        )
        # Modulo the 4-fold symmetry: the accuracy of each block, which the
        # scale sets, apart from the slips of the unwrapping at 8 dB.
        err = np.angle(np.exp(4j * (to_numpy(est.value) - 0.2))) / 4
        return float(np.sqrt(np.mean(err**2)))

    def test_noise_is_not_counted_as_signal(self, xp, monkeypatch):
        """16-QAM at Es/N0 = 8 dB, 2^16 symbols: 0.128 rad RMS (7.4 degrees)
        measured on the constellation's scale; a power normalization, which
        shrinks the symbols by 1/sqrt(1 + 1/SNR) = -0.64 dB, gives 0.147 rad
        (8.4 degrees).  Over 1024 blocks the RMS varies by about 2 %, so
        0.138 separates the two."""
        r = self._noisy_qam16(xp)
        c = Constellation.qam(16)
        assert self._phase_error(r, c) < 0.138

        from commkit.recovery import bps

        def power_gain(x, xp_, kurtosis, power, dtype=None):
            m2 = xp_.mean(xp_.abs(x) ** 2, axis=-1, keepdims=True)
            return xp_.sqrt(m2 / power).astype(x.real.dtype)

        monkeypatch.setattr(bps, "_blind_gain", power_gain)
        assert self._phase_error(r, c) > 0.138

    def test_any_scale_of_symbols_or_constellation(self, xp):
        """The same phases for symbols 37 times larger, and for a
        constellation at power 9 (a power normalization compared unit-power
        symbols with it)."""
        r = self._noisy_qam16(xp, esn0_db=14.0)
        c = Constellation.qam(16)
        big = Constellation(points=3 * np.asarray(c.points), bit_labels=c.bit_labels)
        bps = recovery.BPS(test_phases=64, block_size=64)
        ref = to_numpy(recovery.estimate_carrier_phase(r, bps, constellation=c).value)
        for x, cc in ((r * 37, c), (r, big)):
            phi = recovery.estimate_carrier_phase(x, bps, constellation=cc).value
            np.testing.assert_allclose(to_numpy(phi), ref, atol=1e-6)
