"""Tests for the metrics' error rates (metrics/error_rates.py): BER, FER and SER."""

import logging
from typing import Any

import numpy as np
import pytest

from commkit import generate, metrics, multirate
from commkit.backend import to_device
from commkit.coding import LinearBlockCode, decode
from commkit.impairments import apply_awgn
from commkit.mapping import Constellation, demap_symbols, map_bits
from tests.common import scoring, theory
from tests.common.coding import coded_awgn


class TestBitErrorRate:
    """Tests for Bit Error Rate (BER) computation."""

    def test_ber_no_errors(self, xp: Any) -> None:
        """BER = 0 for identical bit sequences."""
        bits = xp.array([0, 1, 0, 1, 1, 0, 0, 1])
        ber_val = metrics.ber(bits, bits)
        assert ber_val == 0.0

    def test_ber_known_errors(self, xp: Any) -> None:
        """BER calculation with known error count."""
        bits_tx = xp.array([0, 1, 0, 1, 1, 0, 0, 1])
        bits_rx = xp.array([1, 1, 0, 1, 0, 0, 0, 1])  # 2 errors (positions 0 and 4)
        ber_val = metrics.ber(bits_rx, bits_tx)
        expected_ber = 2 / 8  # 0.25
        assert abs(ber_val - expected_ber) < 1e-10

    def test_ber_all_errors(self, xp: Any) -> None:
        """BER = 1 when all bits are flipped."""
        bits_tx = xp.array([0, 0, 0, 0])
        bits_rx = xp.array([1, 1, 1, 1])
        ber_val = metrics.ber(bits_rx, bits_tx)
        assert ber_val == 1.0

    def test_ber_empty_raises(self, xp: Any) -> None:
        """Nothing to measure raises; it is never reported as zero errors."""
        with pytest.raises(ValueError, match="nothing to measure"):
            metrics.ber(xp.array([]), xp.array([]))

    def test_ber_skip_symbols(self, xp: Any) -> None:
        """num_skip_symbols drops k bits per symbol (k from the constellation)."""
        tx = xp.array([0, 1, 0, 1, 1, 0, 0, 1])
        rx = xp.array([1, 1, 0, 1, 1, 0, 0, 0])  # errors in symbols 0 and 3
        c = Constellation.qam(4)
        assert metrics.ber(rx, tx, constellation=c, num_skip_symbols=1) == 1 / 6
        with pytest.raises(ValueError, match="constellation"):
            metrics.ber(rx, tx, num_skip_symbols=1)

    def test_ber_length_mismatch(self, xp: Any) -> None:
        """Verify error on bit length mismatch."""
        with pytest.raises(ValueError, match="shape mismatch"):
            metrics.ber(xp.array([1, 0]), xp.array([1, 0, 1]))

    def test_ber_multichannel(self, xp: Any) -> None:
        """Verify multi-channel BER returns per-channel error rates."""
        # 2 channels, each with 10 bits
        tx = xp.array([[0, 1, 0, 1, 1, 0, 0, 1, 0, 1], [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]])
        # Channel 0: 1 error at position 0, Channel 1: 2 errors at positions 0,1
        rx = xp.array([[1, 1, 0, 1, 1, 0, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1, 0, 1, 0]])

        ber_values = metrics.ber(rx, tx)
        assert ber_values.shape == (2,)
        assert float(ber_values[0]) == pytest.approx(1 / 10)
        assert float(ber_values[1]) == pytest.approx(2 / 10)


class TestSymbolErrorRate:
    """Tests for Symbol Error Rate (SER) computation."""

    def test_ser_perfect_signal(self, xp: Any) -> None:
        """SER = 0 when rx equals tx exactly."""
        rng = np.random.default_rng(0)
        bits = rng.integers(0, 2, 800).astype("int32")
        tx = map_bits(xp.asarray(bits), constellation=Constellation.qam(16))
        assert metrics.ser(tx, tx, constellation=Constellation.qam(16)) == 0.0

    @pytest.mark.parametrize(
        ("order", "esn0_db"), [(4, 6.0), (4, 9.0), (16, 12.0), (64, 18.0)]
    )
    def test_ser_and_ber_follow_awgn_theory(
        self, backend_device: str, order: int, esn0_db: float
    ) -> None:
        """generate -> apply_awgn -> ser/ber of square QAM at Es/N0 match the
        closed forms: SER 1 - (1 - 2(1 - 1/√M) Q(sqrt(3 Es/N0/(M-1))))², and
        for Gray QPSK BER Q(sqrt(Es/N0)), within 4 binomial standard
        deviations over 2e5 symbols.  This checks the symbol energy, the
        noise scale, the demapper and the metric together."""
        n = 200_000
        sig = generate(
            Constellation.qam(order),
            num_symbols=n,
            symbol_rate=1e9,
            rng=1,
            device=backend_device,
        )
        rx = apply_awgn(sig, esn0_db=esn0_db, rng=2)
        esn0 = 10 ** (esn0_db / 10)
        p_s = theory.qam_ser(order, esn0)
        assert metrics.ser(rx) == pytest.approx(
            p_s, abs=scoring.binomial_margin(p_s, n)
        )
        if order == 4:
            p_b = theory.qpsk_ber(esn0)
            assert metrics.ber(rx) == pytest.approx(
                p_b, abs=scoring.binomial_margin(p_b, 2 * n)
            )

    @pytest.mark.parametrize(("order", "esn0_db"), [(4, 3.0), (16, 10.0)])
    def test_mi_follows_awgn_theory(self, xp: Any, order: int, esn0_db: float) -> None:
        """MI at mid SNR equals the Gauss-Hermite integral of the AWGN mutual
        information (QPSK 3 dB: 1.70 bit; 16-QAM 10 dB: 2.97 bit) within
        0.01 bit (2e5 symbols)."""
        c = Constellation.qam(order)
        sig = apply_awgn(
            generate(c, num_symbols=200_000, symbol_rate=1e9, rng=4),
            esn0_db=esn0_db,
            rng=5,
        )
        nv = 10 ** (-esn0_db / 10)
        mi = metrics.mi(
            xp.asarray(sig.samples),
            xp.asarray(sig.reference.symbols),
            noise_var=nv,
            constellation=c,
        )
        assert mi == pytest.approx(theory.awgn_mi(c.points, nv), abs=0.01)

    def test_ser_multichannel(self, xp: Any) -> None:
        """SER returns array (N_ch,) for 2D input."""
        rng = np.random.default_rng(2)
        bits = rng.integers(0, 2, 400).astype("int32")
        tx_row = map_bits(xp.asarray(bits), constellation=Constellation.qam(4))
        tx = xp.stack([tx_row, tx_row])

        result = metrics.ser(tx, tx, constellation=Constellation.qam(4))
        assert result.shape == (2,)
        assert float(result[0]) == 0.0
        assert float(result[1]) == 0.0

    def test_ser_shaped_clean_signal_is_zero(self, xp: Any) -> None:
        """A noiseless shaped signal has no symbol errors: received and
        reference symbols are both decided at unit power."""
        c = Constellation.qam(64).shaped(nu=0.075)  # E_PS ~ 0.31 on the 1.x grid
        sig = generate(c, num_symbols=2000, symbol_rate=1e9, rng=1).to(
            "gpu" if xp is not np else "cpu"
        )
        assert metrics.ser(multirate.decimate_to_symbol_rate(sig)) == 0.0

    def test_ser_shape_mismatch_raises(self, xp: Any) -> None:
        """SER raises ValueError on shape mismatch."""
        with pytest.raises(ValueError, match="shape mismatch"):
            metrics.ser(xp.zeros(10), xp.zeros(11), constellation=Constellation.qam(4))


class TestMapDecisions:
    """ser and ber with a noise level decide as demap_symbols does: MAP
    under the constellation's prior."""

    SHAPED = Constellation.qam(64).shaped(entropy=5.0)

    def _rx(self, xp: Any, constellation: Constellation = SHAPED) -> Any:
        sig = generate(
            constellation,
            num_symbols=20000,
            symbol_rate=1e9,
            rng=1,
            device="gpu" if xp is not np else "cpu",
        )
        return apply_awgn(sig, esn0_db=8.0, rng=2)

    def test_counts_the_map_decisions(self, xp: Any) -> None:
        """The SER and BER counted from the MAP bits of ``demap_symbols``
        against the labels on the air, independently of the metrics' own
        decisions; MAP below the nearest point (at 8 dB on PS-64-QAM by
        about 7 % of the symbol errors, far beyond the paired difference's
        binomial error)."""
        rx = self._rx(xp)
        k = self.SHAPED.bits_per_symbol
        sent = to_device(rx.reference.bits, "cpu").reshape(-1, k)
        bits = to_device(demap_symbols(rx, esn0_db=8.0), "cpu").reshape(-1, k)
        assert metrics.ser(rx, esn0_db=8.0) == pytest.approx(
            np.mean(np.any(bits != sent, axis=1))
        )
        assert metrics.ber(rx, esn0_db=8.0) == pytest.approx(np.mean(bits != sent))
        nv = self.SHAPED.power() / 10**0.8
        assert metrics.ser(rx, noise_var=nv) == metrics.ser(rx, esn0_db=8.0)
        assert metrics.ser(rx, esn0_db=8.0) < 0.97 * metrics.ser(rx)

    def test_uniform_prior_changes_nothing(self, xp: Any) -> None:
        rx = self._rx(xp, Constellation.qam(16))
        assert metrics.ser(rx, esn0_db=8.0).errors == metrics.ser(rx).errors
        assert metrics.ber(rx, esn0_db=8.0).errors == metrics.ber(rx).errors

    def test_validation(self, xp: Any) -> None:
        rx = self._rx(xp)
        with pytest.raises(ValueError, match="one of noise_var and esn0_db"):
            metrics.ser(rx, noise_var=0.1, esn0_db=8.0)
        with pytest.raises(ValueError, match="need a Signal"):
            metrics.ber(rx.reference.bits, rx.reference.bits, esn0_db=8.0)


class TestFrameErrorRate:
    """fer: the fraction of blocks with at least one wrong bit."""

    def test_known_counts(self, xp: Any) -> None:
        tx = xp.zeros((2, 12), dtype=xp.int8)
        rx = tx.copy()
        rx[0, 0] = 1  # block 0 of channel 0
        rx[0, 1] = 1  # same block: still one block error
        rx[1, 11] = 1  # last block of channel 1
        rx[1, 5] = 1  # block 1 of channel 1
        out = metrics.fer(rx, tx, info_bits=4)
        np.testing.assert_allclose(out, [1 / 3, 2 / 3])
        assert metrics.fer(rx[0], tx[0], info_bits=4) == pytest.approx(1 / 3)
        assert metrics.fer(tx[0], tx[0], info_bits=12) == 0.0

    def test_errors(self, xp: Any) -> None:
        bits = xp.zeros(8, dtype=xp.int8)
        with pytest.raises(ValueError, match="multiple of info_bits"):
            metrics.fer(bits, bits, info_bits=3)
        with pytest.raises(ValueError, match="nothing to measure"):
            metrics.fer(bits[:0], bits[:0], info_bits=4)
        with pytest.raises(ValueError, match="shape mismatch"):
            metrics.fer(bits, bits[:4], info_bits=4)
        with pytest.raises(ValueError, match="info_bits"):
            metrics.fer(bits, bits, info_bits=0)
        with pytest.raises(TypeError, match="info_bits"):
            metrics.fer(bits, bits, info_bits=2.0)


class TestPostFEC:
    """The coded chain end to end: generate -> AWGN -> LLRs -> decode -> metrics."""

    def test_hamming_chain(self, backend_device: str) -> None:
        code = LinearBlockCode.hamming(3)
        rx, llrs = coded_awgn(
            code,
            Constellation.qam(16),
            num_symbols=7000,
            esn0_db=13.0,
            backend_device=backend_device,
            num_channels=2,
        )
        ref = rx.reference
        res = decode(llrs, code=code)
        pre = metrics.ber(rx)
        post = metrics.ber(res.bits, ref.info_bits)
        fer = metrics.fer(res.bits, ref.info_bits, info_bits=ref.code_block[1])
        assert np.all(post < pre / 2)
        assert np.all(fer > post) and np.all(fer < 1)
        # A DecodeResult with the Signal or its Reference: info_bits and k
        # come from the reference.
        np.testing.assert_array_equal(metrics.ber(res, rx), post)
        np.testing.assert_array_equal(metrics.ber(res, ref), post)
        np.testing.assert_array_equal(metrics.fer(res, rx), fer)
        np.testing.assert_array_equal(metrics.fer(res, ref, info_bits=4), fer)
        with pytest.raises(ValueError, match="disagrees"):
            metrics.fer(res, rx, info_bits=7)
        with pytest.raises(ValueError, match="give info_bits"):
            metrics.fer(res.bits, ref.info_bits)
        with pytest.raises(ValueError, match="needs the transmitted Signal"):
            metrics.ber(res)
        with pytest.raises(ValueError, match="num_skip_symbols"):
            metrics.ber(res, rx, num_skip_symbols=2)

    def test_estimate_noise_variance(self, xp: Any) -> None:
        """σ² on the constellation's scale, 10^(-SNR/10), near 10^(-Es/N0/10)."""
        sig = apply_awgn(
            generate(Constellation.qam(16), num_symbols=20_000, symbol_rate=1e9, rng=3),
            esn0_db=12.0,
            rng=4,
        ).to("gpu" if xp is not np else "cpu")
        nv = metrics.noise_variance(sig)
        assert isinstance(nv, float)
        assert nv == pytest.approx(10 ** (-metrics.snr(sig) / 10), rel=1e-9)
        assert nv == pytest.approx(10**-1.2, rel=0.05)

    def test_uncoded_post_fec_equals_pre_fec(self, xp: Any) -> None:
        """info_bits is bits: the post-FEC call measures the same BER."""
        sig = apply_awgn(
            generate(Constellation.qam(16), num_symbols=2000, symbol_rate=1e9, rng=3),
            esn0_db=10.0,
            rng=4,
        ).to("gpu" if xp is not np else "cpu")
        hard = sig.constellation.demap(sig.samples)
        assert metrics.ber(sig) == metrics.ber(hard, sig.reference.info_bits)


class TestReport:
    """The returned rates keep their counts and display them, and the INFO
    line says the same, however few errors a short record holds."""

    def test_counts_and_readout_per_channel(self, xp: Any, caplog: Any) -> None:
        """One error in 300 000 bits next to none: a fixed-point or
        two-decimal format would show both as zero.  The rates are the exact
        float64 ratios, carry their counts, and read in powers of ten; the
        error-free channel reads 0 with its resolution 1/N."""
        tx = np.zeros((2, 300_000), dtype=np.uint8)
        rx = tx.copy()
        rx[0, 7] = 1
        with caplog.at_level(logging.INFO, logger="commkit"):
            out = metrics.ber(xp.asarray(rx), xp.asarray(tx))
        assert isinstance(out, metrics.ErrorRates) and out.dtype == np.float64
        assert out[0] == 1 / 300_000 and out[1] == 0.0
        np.testing.assert_array_equal(out.errors, [1, 0])
        np.testing.assert_array_equal(out.total, [300_000, 300_000])
        assert repr(out) == (
            "BER ch0  3.3333 × 10⁻⁶ (1 of 300,000 bits)\n"
            "    ch1  0 (0 of 300,000 bits; resolution 3.3333 × 10⁻⁶)"
        )
        assert repr(out[0]) == "BER 3.3333 × 10⁻⁶ (1 of 300,000 bits)"
        assert (
            "BER: ch0 3.3333 × 10⁻⁶ (1 of 300,000 bits), "
            "ch1 0 (0 of 300,000 bits; resolution 3.3333 × 10⁻⁶)"
        ) in caplog.text

    def test_units_and_labels_of_each_rate(self, xp: Any, caplog: Any) -> None:
        """BER counts bits, SER symbols, FER blocks; 1-D input gives one
        :class:`ErrorRate`, logged as it displays."""
        c = Constellation.qam(4)
        ref = xp.asarray(c.points[np.arange(1000) % 4])
        rx = ref.copy()
        rx[:3] = -rx[:3]  # three symbol errors
        bits = xp.zeros(1000, dtype=xp.uint8)
        wrong = bits.copy()
        wrong[[0, 1, 150]] = 1  # two of ten 100-bit blocks
        with caplog.at_level(logging.INFO, logger="commkit"):
            ser = metrics.ser(rx, ref, constellation=c)
            fer = metrics.fer(wrong, bits, info_bits=100)
        assert isinstance(ser, metrics.ErrorRate) and ser == 3e-3
        assert repr(ser) == "SER 3 × 10⁻³ (3 of 1,000 symbols)"
        assert repr(fer) == "FER 2 × 10⁻¹ (2 of 10 blocks)"
        assert repr(ser) in caplog.text and repr(fer) in caplog.text

    def test_fec_labels(self, backend_device: str) -> None:
        """A coded Signal's BER is labelled pre-FEC and counts the bits on
        the air, a DecodeResult's post-FEC and counts the information bits
        (7000 16-QAM symbols carry 4000 7-bit Hamming words of 4)."""
        code = LinearBlockCode.hamming(3)
        rx, llrs = coded_awgn(
            code,
            Constellation.qam(16),
            num_symbols=7000,
            esn0_db=13.0,
            backend_device=backend_device,
        )
        out = metrics.ber(decode(llrs, code=code), rx)
        assert out.label == "post-FEC BER" and out.total == 4000 * code.k
        assert repr(out).startswith("post-FEC BER ")
        pre = metrics.ber(rx)
        assert pre.label == "pre-FEC BER" and pre.total == 4000 * code.n
