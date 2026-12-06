"""Tests for the metrics' quality (metrics/quality.py): EVM, SNR and the noise variance."""

import logging
import re
from typing import Any

import numpy as np
import pytest

from commkit import generate, metrics, multirate
from commkit.impairments import apply_awgn
from commkit.mapping import Constellation, compute_llr, map_bits


class TestErrorVectorMagnitude:
    """Tests for Error Vector Magnitude (EVM) in data-aided and blind modes."""

    def test_evm_perfect_signal(self, xp: Any) -> None:
        """EVM should be 0% for identical tx/rx symbols."""
        symbols = xp.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j])
        evm_pct = metrics.evm(symbols, symbols)
        assert evm_pct < 1e-10

    def test_evm_with_known_error(self, xp: Any) -> None:
        """A constant error 0.1 on unit-power points is exactly 10 % EVM."""
        tx = xp.array([1.0 + 0j, 0.0 + 1j, -1.0 + 0j, 0.0 - 1j])
        assert metrics.evm(tx + 0.1, tx) == pytest.approx(10.0, rel=1e-6)

    @pytest.mark.allow_warnings
    def test_evm_near_zero_ref(self, xp: Any) -> None:
        """Verify EVM behavior when reference signal is near zero."""
        tx = xp.zeros(10)
        rx = xp.ones(10)
        assert metrics.evm(rx, tx) == float("inf")

    def test_evm_shape_mismatch(self, xp: Any) -> None:
        """Verify error on shape mismatch in evm."""
        with pytest.raises(ValueError, match="shape mismatch"):
            metrics.evm(xp.zeros(10), xp.zeros(11))

    @pytest.mark.allow_warnings
    def test_evm_array_handling(self, xp: Any, xpt: Any) -> None:
        """Verify evm multichannel array handling."""
        rx = xp.array([[1.0, 1.0], [1.0, 0.8]])
        tx = xp.array([[1.0, 1.0], [1.1, 1.1]])

        ep = metrics.evm(rx, tx)
        assert isinstance(ep, np.ndarray)
        assert ep.shape == (2,)
        assert ep[0] == 0
        assert ep[1] > 0

        # Low power mask for array
        tx_zero = xp.zeros((2, 2))
        np.testing.assert_array_equal(metrics.evm(rx, tx_zero), float("inf"))

    def test_evm_normalized_scaling(self, xp: Any) -> None:
        """Identical shape with scalar scale factor normalizes to 0% EVM."""
        ref = xp.array([1.0, 1.0])
        rx = xp.array([1.1, 1.1])
        assert metrics.evm(rx, ref) < 1e-5

    def test_evm_blind_perfect_signal(self, xp: Any) -> None:
        """Blind EVM should be near 0% when rx sits exactly on constellation points."""
        const = xp.asarray(Constellation.qam(16).points)
        rx = xp.tile(const, 32)
        pct = metrics.evm(rx, blind=True, constellation=Constellation.qam(16))
        assert pct < 1e-6

    def test_evm_blind_decreases_with_snr(self, xp: Any) -> None:
        """Blind EVM at high SNR should be lower than at low SNR."""
        const = np.asarray(Constellation.qam(16).points)
        rng = np.random.default_rng(7)
        tx = const[rng.integers(0, 16, 2000)]

        rx_high = apply_awgn(xp.asarray(tx), esn0_db=30.0, sps=1)
        rx_low = apply_awgn(xp.asarray(tx), esn0_db=10.0, sps=1)

        c16 = Constellation.qam(16)
        pct_high = metrics.evm(rx_high, blind=True, constellation=c16)
        pct_low = metrics.evm(rx_low, blind=True, constellation=c16)
        assert pct_high < pct_low

    def test_evm_blind_vs_data_aided_converge(self, xp: Any) -> None:
        """At high SNR blind and data-aided EVM should agree closely."""
        rng = np.random.default_rng(42)
        bits = rng.integers(0, 2, 4000).astype("int32")
        tx = map_bits(xp.asarray(bits), constellation=Constellation.qam(16))
        rx = apply_awgn(tx, esn0_db=30.0, sps=1)

        pct_da = metrics.evm(rx, tx)
        pct_bl = metrics.evm(rx, blind=True, constellation=Constellation.qam(16))
        assert abs(pct_da - pct_bl) < 0.5

    def test_evm_blind_shaped_matches_data_aided(self, xp: Any) -> None:
        """At high SNR blind EVM equals data-aided EVM on a shaped
        constellation too: both are relative to its average power."""
        c = Constellation.qam(64).shaped(nu=0.075)
        sig = generate(
            c,
            num_symbols=20000,
            symbol_rate=1e9,
            rng=2,
            device="cpu" if xp is np else "gpu",
        )
        rx = apply_awgn(sig.samples, esn0_db=35.0, sps=1, rng=3)
        sig = multirate.decimate_to_symbol_rate(sig.replace(samples=rx))
        pct_da = metrics.evm(sig)
        pct_bl = metrics.evm(sig, blind=True)
        assert pct_bl == pytest.approx(pct_da, rel=0.02)

    def test_evm_blind_is_relative_to_the_decided_power(self, xp: Any) -> None:
        """Blind EVM of a constellation at power 4 equals the data-aided EVM
        (10 % at 20 dB), not twice it: the error is relative to the
        constellation's power."""
        c = Constellation(2.0 * Constellation.qam(16).points)
        sig = generate(c, num_symbols=40000, symbol_rate=1e9, rng=5)
        tx = xp.asarray(sig.reference.symbols)
        rx = apply_awgn(tx, esn0_db=20.0, sps=1, rng=6)
        pct_da = metrics.evm(rx, tx)
        pct_bl = metrics.evm(rx, blind=True, constellation=c)
        assert pct_da == pytest.approx(10.0, rel=0.02)
        assert pct_bl == pytest.approx(pct_da, rel=0.02)

    def test_evm_blind_multichannel(self, xp: Any, xpt: Any) -> None:
        """Blind EVM returns array of shape (N_ch,) for MIMO input."""
        const = xp.asarray(Constellation.qam(4).points)
        rng = np.random.default_rng(1)
        rx = xp.stack([const[rng.integers(0, 4, 200)] for _ in range(3)])

        pct = metrics.evm(rx, blind=True, constellation=Constellation.qam(4))
        assert pct.shape == (3,)
        np.testing.assert_allclose(pct, 0.0, atol=1e-6)

    def test_evm_blind_missing_constellation_raises(self, xp: Any) -> None:
        """Blind EVM without a constellation raises ValueError."""
        with pytest.raises(ValueError, match="constellation"):
            metrics.evm(xp.zeros(10), blind=True)

    def test_evm_data_aided_missing_reference_raises(self, xp: Any) -> None:
        """Data-aided EVM without a reference raises ValueError."""
        with pytest.raises(ValueError, match="reference"):
            metrics.evm(xp.zeros(10))

    def test_evm_blind_with_reference_raises(self, xp: Any) -> None:
        """blind=True and a reference contradict each other."""
        with pytest.raises(ValueError, match="blind"):
            metrics.evm(xp.ones(10), xp.ones(10), blind=True)

    def test_evm_skip_symbols(self, xp: Any) -> None:
        """num_skip_symbols leaves out leading symbols; skipping all raises."""
        tx = xp.ones(20, dtype=xp.complex64)
        rx = tx.copy()
        rx[:5] = -1  # wrong only during "training"
        assert metrics.evm(rx, tx, num_skip_symbols=5) < 1e-6
        with pytest.raises(ValueError, match="nothing to measure"):
            metrics.evm(rx, tx, num_skip_symbols=20)


class TestSignalToNoiseRatio:
    """Tests for Signal-to-Noise Ratio (SNR) estimation."""

    def test_snr_matches_applied(self, xp: Any) -> None:
        """The SNR of 20 dB AWGN on 20000 QPSK symbols is estimated within
        0.15 dB: the noise-power estimate has a relative spread of
        1/sqrt(N) = 0.7 %, 0.03 dB."""
        bits = np.random.default_rng(42).integers(0, 2, 40000, dtype="int8")
        symbols = xp.asarray(Constellation.qam(4).map(bits))
        noisy = apply_awgn(symbols, esn0_db=20.0, sps=1, rng=3)
        assert metrics.snr(noisy, symbols) == pytest.approx(20.0, abs=0.15)

    def test_snr_high_snr(self, xp: Any) -> None:
        """Very high SNR should return very high estimate."""
        symbols = xp.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j])
        snr_db = metrics.snr(symbols, symbols)
        assert snr_db > 100

    def test_snr_shape_mismatch(self, xp: Any) -> None:
        """Verify error on shape mismatch in snr."""
        with pytest.raises(ValueError, match="shape mismatch"):
            metrics.snr(xp.zeros(10), xp.zeros(11))

    def test_snr_divide_by_zero(self, xp: Any) -> None:
        """SNR with all zeros reference and received returns inf."""
        zero = xp.zeros(10)
        snr_val = metrics.snr(zero, zero)
        assert snr_val == float("inf")

    def test_snr_scalar_low_power(self, xp: Any) -> None:
        """Verify snr returns -inf when reference power is zero."""
        rx = xp.ones(10)
        tx = xp.zeros(10)
        assert metrics.snr(rx, tx) == float("-inf")

    def test_snr_array_low_power(self, xp: Any, xpt: Any) -> None:
        """Verify snr array handling returns -inf per channel when reference power is zero."""
        rx = xp.ones((2, 10))
        tx = xp.zeros((2, 10))
        res = metrics.snr(rx, tx)
        np.testing.assert_array_equal(res, float("-inf"))

        # Mixed case
        tx_mixed = xp.array([xp.ones(10), xp.zeros(10)])
        res = metrics.snr(rx, tx_mixed)
        assert res[0] == float("inf")
        assert res[1] == float("-inf")

    @pytest.mark.parametrize("ref_scale", [1.0, 1.0004, 3.0, 1e-3])
    def test_quality_metrics_ignore_both_scales(
        self, xp: Any, ref_scale: float
    ) -> None:
        """EVM and SNR read the error relative to the reference's power, so
        scaling the symbols (by 0.4 e^{j0}) or the reference (by any factor,
        one just inside the former 1e-3 shortcut included) changes nothing
        beyond rounding.  The noise variance ignores the symbols' scale and
        is on the reference's, ``a^2`` times larger for a reference scaled
        by ``a``.

        At Es/N0 = 15 dB on 20 000 QPSK symbols the SNR is 15 dB within
        0.15 dB (relative spread of the noise power sqrt(1/N) = 0.7 %, 0.03
        dB; measured 14.99 dB), and the three agree:
        ``(EVM/100)^2 = sigma^2 / a^2 = 10^(-SNR/10)`` (QPSK points have
        unit magnitude, so the reference's power is ``a^2`` up to float32
        rounding).
        """
        rng = np.random.default_rng(11)
        tx = Constellation.qam(4).points[rng.integers(0, 4, 20000)].astype(np.complex64)
        rx = apply_awgn(xp.asarray(tx), esn0_db=15.0, sps=1, rng=5)
        reference = metrics.snr(rx, xp.asarray(tx))
        assert reference == pytest.approx(15.0, abs=0.15)
        scaled_tx = xp.asarray((tx * ref_scale).astype(np.complex64))
        scaled_rx = rx * np.float32(0.4)
        s = metrics.snr(scaled_rx, scaled_tx)
        e = metrics.evm(scaled_rx, scaled_tx)
        nv = metrics.noise_variance(scaled_rx, scaled_tx)
        assert s == pytest.approx(reference, abs=1e-5)
        assert nv == pytest.approx(ref_scale**2 * 10.0 ** (-s / 10.0), rel=1e-6)
        assert (e / 100.0) ** 2 == pytest.approx(10.0 ** (-s / 10.0), rel=1e-9)


class TestNoiseVariance:
    """``noise_variance`` is the ``noise_var`` of ``compute_llr`` and the
    information rates: the noise in the gain-corrected symbols on the
    constellation's scale."""

    Q16 = Constellation.qam(16)
    # Off unit power: every factory constellation has power 1, which hides
    # a variance read on the unit-power scale.
    Q16_POWER9 = Constellation(points=3 * Q16.points, bit_labels=Q16.bit_labels)

    def _received(self, xp: Any, c: Constellation) -> tuple[Any, Any, Any]:
        """20 000 symbols of ``c`` at Es/N0 = 10 dB: received, sent, bits."""
        rng = np.random.default_rng(21)
        idx = rng.integers(0, c.order, 20000)
        tx = xp.asarray(c.points[idx].astype(np.complex64))
        rx = apply_awgn(tx, esn0_db=10.0, sps=1, rng=22)
        return rx, tx, xp.asarray(c.bit_labels[idx].reshape(-1))

    @pytest.mark.parametrize("c", [Q16, Q16_POWER9], ids=["unit", "power9"])
    def test_is_the_variance_esn0_db_implies(self, xp: Any, c: Constellation) -> None:
        """``noise_variance`` is ``P_c 10^(-SNR/10)`` for the constellation's
        power ``P_c``, the variance ``compute_llr(esn0_db=snr)`` puts into
        the LLRs, so both give the same LLRs; and it is the applied
        ``N0 = P_c / 10`` within 3 % (relative spread of the noise power
        1/sqrt(N) = 0.7 %; measured 0.3 %).  For the power-9 constellation
        a variance on the unit-power scale would be 9 times too small."""
        rx, tx, _ = self._received(xp, c)
        nv = metrics.noise_variance(rx, tx, constellation=c)
        s = metrics.snr(rx, tx)
        assert nv == pytest.approx(c.power() * 10.0 ** (-s / 10.0), rel=1e-9)
        assert nv == pytest.approx(c.power() / 10.0, rel=0.03)
        by_variance = compute_llr(rx, constellation=c, noise_var=nv)
        by_esn0 = compute_llr(rx, constellation=c, esn0_db=s)
        assert float(xp.max(xp.abs(by_variance - by_esn0))) < 1e-3

    def test_without_constellation_reads_the_reference_scale(self, xp: Any) -> None:
        """Without a constellation the variance is on the reference's own
        scale, ``E|r/g - s|^2``: the same as with the constellation when the
        reference holds its points (the sample power of 20 000 power-9
        16-QAM symbols is 9 within 1 %), and 9 times the unit-scale
        variance."""
        c = self.Q16_POWER9
        rx, tx, _ = self._received(xp, c)
        nv = metrics.noise_variance(rx, tx)
        assert nv == pytest.approx(
            metrics.noise_variance(rx, tx, constellation=c), rel=0.01
        )
        unit = metrics.noise_variance(rx, tx / np.float32(3.0))
        assert nv == pytest.approx(9.0 * unit, rel=1e-5)

    def test_signal_gmi_with_it_matches_theory(self, xp: Any) -> None:
        """A Signal's own constellation sets the scale: the GMI of power-9
        16-QAM at Es/N0 = 10 dB with ``noise_var=noise_variance(sig)`` is
        the AWGN GMI within 0.02 bit (Monte Carlo spread on 20 000 symbols
        about 3e-3 bit; measured 3.1605 against 3.1636).  With the
        unit-scale variance the LLRs were 9 times too confident and the
        GMI fell to 0.02 bit."""
        c = self.Q16_POWER9
        sig = generate(c, num_symbols=20000, symbol_rate=1e9, rng=1)
        sig = sig.to("gpu" if xp is not np else "cpu")
        y = apply_awgn(sig, esn0_db=10.0, rng=2)
        nv = metrics.noise_variance(y)
        assert metrics.gmi(y, noise_var=nv) == pytest.approx(
            metrics.awgn_gmi(c, esn0_db=10.0), abs=0.02
        )

    def test_reference_off_the_constellation_raises(self, xp: Any) -> None:
        """A constellation the reference symbols are not points of raises,
        as for ``evm``: its scale would not be theirs."""
        rx, tx, _ = self._received(xp, self.Q16)
        with pytest.raises(ValueError, match="not points"):
            metrics.noise_variance(rx, tx, constellation=self.Q16_POWER9)


class TestRotationWarning:
    """The data-aided metrics count a common rotation against the reference
    as error, and say so: a 90° rotation reads -3.01 dB at any SNR, easily
    taken for noise."""

    C = Constellation.qam(16)

    def _signal(self, xp: Any, esn0_db: float, degrees: float, n: int = 20000) -> Any:
        sig = generate(self.C, num_symbols=n, symbol_rate=1e9, rng=1)
        sig = sig.to("gpu" if xp is not np else "cpu")
        y = apply_awgn(sig, esn0_db=esn0_db, rng=2)
        turn = np.complex64(np.exp(1j * np.deg2rad(degrees)))
        return y.replace(samples=y.samples * turn)

    @staticmethod
    def _warnings(caplog: Any) -> list[str]:
        return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]

    @pytest.mark.parametrize(
        "metric",
        [
            metrics.snr,
            metrics.evm,
            metrics.noise_variance,
            lambda y: metrics.mi(y, esn0_db=20.0),
            lambda y: metrics.gmi(y, esn0_db=20.0),
        ],
        ids=["snr", "evm", "noise_variance", "mi", "gmi"],
    )
    def test_quadrant_rotation_is_flagged(
        self, xp: Any, caplog: Any, metric: Any
    ) -> None:
        """16-QAM at 20 dB turned by 90°: every metric that fits the gain
        against reference symbols warns, naming the angle."""
        with caplog.at_level(logging.WARNING, logger="commkit"):
            metric(self._signal(xp, 20.0, 90.0))
        (message,) = self._warnings(caplog)
        assert "rotated" in message and "90.0" in message

    def test_rotation_caps_the_snr(self, xp: Any, caplog: Any) -> None:
        """The rotation is kept as error: ``-10 log10(2 - 2 cos θ)`` caps the
        SNR, -3.01 dB at 90° and -6.02 dB at 180° (20 dB of noise lowers
        them by 0.02 dB; measured -3.03 and -6.03)."""
        with caplog.at_level(logging.WARNING, logger="commkit"):
            assert metrics.snr(self._signal(xp, 20.0, 90.0)) == pytest.approx(
                -3.03, abs=0.02
            )
            assert metrics.snr(self._signal(xp, 20.0, 180.0)) == pytest.approx(
                -6.03, abs=0.02
            )
        assert len(self._warnings(caplog)) == 2

    @pytest.mark.parametrize(
        ("esn0_db", "degrees"), [(20.0, 10.0), (-10.0, 0.0), (20.0, -20.0)]
    )
    def test_small_or_insignificant_rotations_pass(
        self, xp: Any, caplog: Any, esn0_db: float, degrees: float
    ) -> None:
        """A residual rotation under π/8 (22.5°) is not flagged, nor is the
        angle's noise at -10 dB (standard deviation 1/sqrt(2 N SNR) = 0.016
        rad on 20 000 symbols)."""
        with caplog.at_level(logging.WARNING, logger="commkit"):
            metrics.snr(self._signal(xp, esn0_db, degrees))
        assert self._warnings(caplog) == []

    def test_noise_alone_is_not_flagged(self, xp: Any, caplog: Any) -> None:
        """Symbols that hold no signal have a uniformly random angle against
        the reference, but their correlation ``N rho^2 ~ Exp(1)`` stays
        below the presence gate of 30, so 200 short records of noise alone
        (256 symbols each) raise no warning, while their SNR is about
        -10 log10(256) = -24 dB.  Without the presence gate, the angle's
        deviation estimated from the same correlation let about 10 % of
        them through."""
        rng = np.random.default_rng(5)
        tx = xp.asarray(self.C.points[rng.integers(0, 16, (200, 256))])
        noise = rng.standard_normal((2, 200, 256)).astype(np.float32)
        rx = xp.asarray(noise[0] + 1j * noise[1])
        with caplog.at_level(logging.WARNING, logger="commkit"):
            s = metrics.snr(rx, tx)
        assert self._warnings(caplog) == []
        assert np.median(s) < -15.0

    def test_sign_flip_of_real_symbols_is_flagged(self, xp: Any, caplog: Any) -> None:
        """Real symbols can only be flipped: PAM-4 negated reads -6.02 dB
        and warns at 180°."""
        rng = np.random.default_rng(6)
        c = Constellation.pam(4)
        tx = xp.asarray(c.points[rng.integers(0, 4, 5000)].real.astype(np.float32))
        with caplog.at_level(logging.WARNING, logger="commkit"):
            assert metrics.snr(-tx, tx) == pytest.approx(-6.02, abs=0.01)
        (message,) = self._warnings(caplog)
        assert "180.0" in message

    def test_channels_are_named(self, xp: Any, caplog: Any) -> None:
        """For ``(C, N)`` input the warning names each rotated channel."""
        y = self._signal(xp, 20.0, 0.0)
        two = xp.stack([y.samples, y.samples * np.complex64(1j)])
        ref = xp.asarray(y.reference.symbols)
        with caplog.at_level(logging.WARNING, logger="commkit"):
            metrics.snr(two, xp.stack([ref, ref]))
        (message,) = self._warnings(caplog)
        assert "ch1" in message and "ch0" not in message


class TestBlindMetrics:
    """``blind=True``: the maximum-likelihood fit of the symbols as the
    constellation plus Gaussian noise, scored against the truth."""

    @staticmethod
    def _awgn(c: Constellation, esn0_db: float, n: int = 2**15, seed: int = 0):
        rng = np.random.default_rng(seed)
        pts = np.asarray(c.points)
        s = pts[rng.choice(pts.size, n, p=c.pmf)]
        var = c.power() * 10 ** (-esn0_db / 10)
        if c.is_complex:
            noise = np.sqrt(var / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
            dtype: Any = np.complex64
        else:
            noise = np.sqrt(var) * rng.normal(size=n)
            dtype = np.float32
        return (s + noise).astype(dtype), s.astype(dtype)

    @pytest.mark.parametrize("order", [4, 16, 64])
    @pytest.mark.parametrize("esn0_db", [0.0, 10.0, 25.0])
    def test_unbiased_against_the_data_aided_reading(
        self, xp: Any, order: int, esn0_db: float
    ) -> None:
        """On the same symbols the blind SNR matches the data-aided one.  The
        difference spreads by about 0.2 dB at 0 dB (more for 64-QAM, whose
        clusters overlap), 0.07 dB at 10 dB and 0.02 dB at 25 dB on 2^15
        symbols (measured over 8 seeds), so the bounds are about 4 of it.
        Hard decisions at the true scale, the former blind EVM, read 1.7, 4.6
        and 6.3 dB high at 0 dB for QPSK, 16- and 64-QAM, and 1.6 and 5.7 dB
        high for 16- and 64-QAM at 10 dB."""
        c = Constellation.psk(4) if order == 4 else Constellation.qam(order)
        r, s = self._awgn(c, esn0_db, seed=order)
        r, s = xp.asarray(r), xp.asarray(s)
        tol = {0.0: 0.8, 10.0: 0.3, 25.0: 0.1}[esn0_db]
        blind = metrics.snr(r, blind=True, constellation=c)
        assert blind == pytest.approx(metrics.snr(r, s), abs=tol)

        # The failing baseline: the error to the nearest point.
        x = np.asarray(r.get() if hasattr(r, "get") else r)
        d = np.asarray(c.points)[np.argmin(np.abs(x[:, None] - c.points), axis=1)]
        decided = -10 * np.log10(np.mean(np.abs(x - d) ** 2) / c.power())
        if esn0_db == 0.0 or (esn0_db == 10.0 and order > 4):
            assert decided - metrics.snr(r, s) > 2 * tol

    def test_metrics_agree_and_ignore_the_scales(self, xp: Any) -> None:
        """For a constellation at power 9 and symbols 37 times larger: the
        same SNR as at unit scale, EVM = 100·10^(-SNR/20) and the noise
        variance on the constellation's scale, 9·10^(-SNR/10)."""
        c = Constellation.qam(16)
        r, _ = self._awgn(c, 12.0, seed=3)
        big = Constellation(points=3 * np.asarray(c.points), bit_labels=c.bit_labels)
        ref = metrics.snr(xp.asarray(r), blind=True, constellation=c)
        rb = xp.asarray(37 * r)
        s = metrics.snr(rb, blind=True, constellation=big)
        assert s == pytest.approx(ref, abs=1e-3)
        e = metrics.evm(rb, blind=True, constellation=big)
        nv = metrics.noise_variance(rb, blind=True, constellation=big)
        assert e == pytest.approx(100 * 10 ** (-s / 20), rel=1e-9)
        assert nv == pytest.approx(9 * 10 ** (-s / 10), rel=1e-9)

    def test_real_and_generic_constellations(self, xp: Any) -> None:
        """Real PAM-4 (one histogram, real noise: 3.01 dB above Es/N0) and
        8-PSK (a 2-D histogram) at 8 dB agree with the data-aided reading
        within 0.4 dB (spread about 0.1)."""
        for c in (Constellation.pam(4), Constellation.psk(8)):
            r, s = self._awgn(c, 8.0, seed=4)
            blind = metrics.snr(xp.asarray(r), blind=True, constellation=c)
            assert blind == pytest.approx(
                metrics.snr(xp.asarray(r), xp.asarray(s)), abs=0.4
            )
        assert metrics.snr(xp.asarray(r), xp.asarray(s)) == pytest.approx(8.0, abs=0.1)

    def test_per_channel(self, xp: Any) -> None:
        """Two channels at 6 and 20 dB are fitted separately."""
        c = Constellation.qam(16)
        r = np.stack([self._awgn(c, e, seed=k)[0] for k, e in enumerate((6.0, 20.0))])
        out = metrics.snr(xp.asarray(r), blind=True, constellation=c)
        assert out.shape == (2,)
        np.testing.assert_allclose(out, [6.0, 20.0], atol=0.4)

    @pytest.mark.parametrize(
        ("constellation", "esn0_db", "n", "seed"),
        [
            # Clusters overlap: the curvature gives a standard error of
            # 3.9 dB (0.5 dB allowed).
            (Constellation.psk(8), -12.0, 2**15, 1),
            # Shaped 256-QAM (H = 6 bits) far below its operating point: the
            # fit reads 11.2 dB at 0 dB with a standard error of only 0.33 dB,
            # but noise alone explains the symbols within 1.4 nats of it.
            (Constellation.qam(256).shaped(entropy=6.0), 0.0, 2**16, 8),
        ],
        ids=["8psk-overlap", "shaped-ridge"],
    )
    @pytest.mark.allow_warnings
    def test_warns_where_the_snr_cannot_be_identified(
        self,
        xp: Any,
        caplog: Any,
        monkeypatch: Any,
        constellation: Constellation,
        esn0_db: float,
        n: int,
        seed: int,
    ) -> None:
        """A blind SNR the symbols cannot pin down is reported, never silent:
        either its standard error is large or the symbols barely show the
        constellation.  The second case defeats the curvature alone, which the
        monkeypatched check shows."""
        r, _ = self._awgn(constellation, esn0_db, n=n, seed=seed)
        r = xp.asarray(r)
        with caplog.at_level(logging.WARNING, logger="commkit"):
            metrics.snr(r, blind=True, constellation=constellation)
        assert "blind SNR of channel 0 is unreliable" in caplog.text

        if seed == 8:
            monkeypatch.setattr("commkit.metrics._blind._MIN_LOGLIK_RATIO", -np.inf)
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="commkit"):
                metrics.snr(r, blind=True, constellation=constellation)
            assert "unreliable" not in caplog.text

    def test_bins_follow_the_noise(self, xp: Any, caplog: Any) -> None:
        """The fit runs on bins sized to the noise, 4 per standard deviation
        on the 2-D histogram of 8-PSK, whose occupied bins set its cost: the
        coarse 64 per axis at -5 dB, 226 at 25 dB (``4·range/σ``), and the
        cap of 512 at 45 dB."""
        c = Constellation.psk(8)
        counts = []
        for esn0_db in (-5.0, 25.0, 45.0):
            r, _ = self._awgn(c, esn0_db, seed=3)
            caplog.clear()
            with caplog.at_level(logging.DEBUG, logger="commkit"):
                metrics.snr(xp.asarray(r), blind=True, constellation=c)
            counts += [int(m) for m in re.findall(r"on (\d+) bins", caplog.text)]
        assert counts[0] == 64
        assert 180 < counts[1] < 280
        assert counts[2] == 512

    def test_noise_below_the_resolution_reads_no_error(self, xp: Any) -> None:
        """Symbols exactly on the points: SNR inf, EVM and variance 0."""
        c = Constellation.qam(16)
        r = xp.asarray(np.tile(c.points, 64).astype(np.complex64))
        assert metrics.snr(r, blind=True, constellation=c) == np.inf
        assert metrics.noise_variance(r, blind=True, constellation=c) == 0.0

    def test_invalid_input_raises(self, xp: Any) -> None:
        c = Constellation.qam(16)
        r = xp.ones(64, dtype=xp.complex64)
        with pytest.raises(ValueError, match="drop reference"):
            metrics.snr(r, r, blind=True, constellation=c)
        with pytest.raises(ValueError, match="constellation"):
            metrics.snr(r, blind=True)
        with pytest.raises(ValueError, match="real symbols"):
            metrics.snr(xp.ones(64, dtype=xp.float32), blind=True, constellation=c)
        with pytest.raises(TypeError, match="blind"):
            metrics.snr(r, blind=1, constellation=c)  # type: ignore[arg-type]


class TestSpectralEsN0:
    """``esn0``: the channel's Es/N0 off the spectrum, scored against the
    value ``apply_awgn`` applied."""

    @staticmethod
    def _waveform(xp: Any, c: Constellation, sps: int, esn0_db: float, seed: int = 1):
        from commkit.filtering import RRC

        sig = generate(
            c,
            num_symbols=2**15,
            symbol_rate=1e9,
            sps=sps,
            pulse=RRC(rolloff=0.1),
            rng=seed,
            device="cpu" if xp is np else "gpu",
        )
        return apply_awgn(sig, esn0_db=esn0_db, rng=seed + 1)

    @pytest.mark.parametrize("sps", [2, 4, 8])
    @pytest.mark.parametrize("esn0_db", [0.0, 15.0, 30.0])
    def test_reads_back_the_applied_value(
        self, xp: Any, sps: int, esn0_db: float
    ) -> None:
        """Unbiased within 0.03 dB over 20 seeds; the spread is 0.11 dB at
        0 dB and 2 samples per symbol (the band leaves a third of the
        spectrum to the noise), 0.07 dB at 4, and 0.04 and 0.014 dB at
        30 dB, set by the noise in the band.  The bounds are 4 of it."""
        y = self._waveform(xp, Constellation.qam(16), sps, esn0_db)
        tol = (0.45 if sps == 2 else 0.3) if esn0_db == 0.0 else 0.15
        assert metrics.esn0(y) == pytest.approx(esn0_db, abs=tol)

    def test_frequency_offset_and_channels(self, xp: Any) -> None:
        """A 0.9 GHz offset at 4 GHz sampling moves the band, not the value;
        two channels at 5 and 20 dB are read separately."""
        from commkit.spectral import shift_frequency

        y = self._waveform(xp, Constellation.qam(16), 4, 12.0)
        assert metrics.esn0(shift_frequency(y, frequency=0.9e9)) == pytest.approx(
            metrics.esn0(y), abs=0.03
        )
        a = self._waveform(xp, Constellation.qam(16), 4, 5.0, seed=3)
        b = self._waveform(xp, Constellation.qam(16), 4, 20.0, seed=5)
        two = xp.stack([a.samples, b.samples])
        out = metrics.esn0(two, symbol_rate=1e9, sampling_rate=4e9, signal_band=0.55e9)
        np.testing.assert_allclose(out, [5.0, 20.0], atol=0.25)

    def test_real_samples_carry_half_the_noise(self, xp: Any) -> None:
        """Real PAM-4 reads its Es/N0, not the 3.01 dB higher sample SNR."""
        y = self._waveform(xp, Constellation.pam(4), 4, 12.0)
        assert metrics.esn0(y) == pytest.approx(12.0, abs=0.1)

    def test_a_spur_outside_the_band_is_ignored(self, xp: Any) -> None:
        """A tone 20 dB above the noise floor at 1.5 GHz leaves the reading
        within 0.08 dB: the floor is the median of the noise bins.  Their
        mean, the baseline, reads it as noise and falls by more than 0.5 dB."""
        from commkit.spectral import welch_psd

        y = self._waveform(xp, Constellation.qam(16), 4, 15.0)
        t = xp.arange(y.samples.shape[-1]) / y.sampling_rate
        # Noise variance per sample N0 = 10^-1.5 (Es = 1); a tone of power
        # 100·N0·1.5/1024 fills its Hann bins (1.5 bins wide) at 100 times
        # the density N0/fs.
        tone_power = 100 * 10 ** (-15 / 10) * 1.5 / 1024
        tone = np.sqrt(tone_power) * xp.exp(2j * np.pi * 1.5e9 * t)
        ys = y.replace(samples=(y.samples + tone).astype(y.samples.dtype))
        assert metrics.esn0(ys) == pytest.approx(metrics.esn0(y), abs=0.03)
        f, p = welch_psd(ys, nperseg=1024)
        f, p = (
            np.asarray(f.get() if hasattr(f, "get") else f),
            np.asarray(p.get() if hasattr(p, "get") else p),
        )
        noise = np.abs(f) > 0.55 * 1.1e9 + 0.05e9
        mean_floor = p[noise].mean()
        median_floor = np.median(p[noise])
        assert 10 * np.log10(mean_floor / median_floor) > 0.5

    def test_invalid_input_raises(self, xp: Any) -> None:
        y = self._waveform(xp, Constellation.qam(16), 4, 10.0)
        with pytest.raises(ValueError, match="signal_band"):
            metrics.esn0(y.samples, symbol_rate=1e9, sampling_rate=4e9)
        with pytest.raises(ValueError, match="signal_band"):
            metrics.esn0(y, signal_band=0.0)
        with pytest.raises(ValueError, match="oversample"):
            metrics.esn0(y, signal_band=1.99e9)
