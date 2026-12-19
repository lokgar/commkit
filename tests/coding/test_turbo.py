"""Tests for the LTE turbo code (coding/turbo.py)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from commkit import generate, mapping, metrics
from commkit.backend import to_device
from commkit.coding import (
    TurboCode,
    TurboIterations,
    decode,
    decoder_exit_curve,
    encode,
)
from commkit.coding.turbo import _QPP
from commkit.impairments import apply_awgn
from tests.common.coding import random_bits
from tests.common.scoring import binomial_margin
from tests.common.theory import qpsk_ber

STANDARDS_DIR = Path(__file__).resolve().parents[1] / "data" / "standards"


def _load_qpp_standard() -> tuple[tuple[int, int, int], ...]:
    rows = [
        tuple(int(tok) for tok in line.split())
        for raw in (STANDARDS_DIR / "3gpp_ts_36_212_lte_qpp.txt")
        .read_text()
        .splitlines()
        if (line := raw.strip()) and not line.startswith("#")
    ]
    assert [row[0] for row in rows] == list(range(1, 189))
    return tuple((k, f1, f2) for _, k, f1, f2 in rows)


def _rsc(bits: np.ndarray) -> tuple[list[int], list[tuple[int, int]]]:
    """Plain LTE constituent encoder: g0 = 1 + D^2 + D^3, g1 = 1 + D + D^3."""
    s = [0, 0, 0]  # a_(t-1), a_(t-2), a_(t-3)
    parity = []
    for u in bits:
        a = int(u) ^ s[1] ^ s[2]
        parity.append(a ^ s[0] ^ s[2])
        s = [a, s[0], s[1]]
    tail = []
    for _ in range(3):
        x = s[1] ^ s[2]  # the input that makes a = 0
        tail.append((x, 0 ^ s[0] ^ s[2]))
        s = [0, s[0], s[1]]
    return parity, tail


class TestTables:
    def test_qpp_parameters(self) -> None:
        """TS 36.212 V18.1.0 Table 5.1.3-3: all 188 rows match and permute."""
        expected = _load_qpp_standard()
        assert len(expected) == 188
        assert _QPP == expected
        for k, f1, f2 in expected:
            i = np.arange(k, dtype=np.int64)
            perm = (f1 * i + f2 * i * i) % k
            np.testing.assert_array_equal(TurboCode.lte(k).interleaver, perm)
            assert np.unique(perm).size == k


class TestEncoding:
    def test_matches_the_constituent_encoders(self, xp: Any) -> None:
        code = TurboCode.lte(40)
        u = to_device(random_bits(40, xp, seed=1), "cpu")
        d = to_device(encode(xp.asarray(u), code=code), "cpu")
        d0, d1, d2 = d[:44], d[44:88], d[88:]
        p1, t1 = _rsc(u)
        p2, t2 = _rsc(u[code.interleaver])
        np.testing.assert_array_equal(d0[:40], u)
        np.testing.assert_array_equal(d1[:40], p1)
        np.testing.assert_array_equal(d2[:40], p2)
        # Clause 5.1.3.2.2: x_K, z_K+1, x'_K, z'_K+1 / z_K, x_K+2, z'_K, x'_K+2 / ...
        (x0, z0), (x1, z1), (x2, z2) = t1
        (y0, w0), (y1, w1), (y2, w2) = t2
        np.testing.assert_array_equal(d0[40:], [x0, z1, y0, w1])
        np.testing.assert_array_equal(d1[40:], [z0, x2, w0, y2])
        np.testing.assert_array_equal(d2[40:], [x1, z2, y1, w2])


class TestDecoding:
    def test_noiseless(self, xp: Any, xpt: Any) -> None:
        code = TurboCode.lte(104)
        u = random_bits((4, 104), xp, seed=2)
        res = decode(
            encode(u, code=code), code=code, method=TurboIterations(max_iterations=2)
        )
        xpt.assert_array_equal(res.bits, u)

    @staticmethod
    def _llrs(code: TurboCode, mean: float, num: int, xp: Any, seed: int) -> Any:
        """Information bits, codewords and consistent Gaussian LLRs (mean
        ``mean``, variance ``2 mean``): BPSK at Es/N0 = mean / 4."""
        u = random_bits((num, code.k), xp, seed=seed)
        c = encode(u, code=code)
        noise = np.random.default_rng(seed).standard_normal(c.shape)
        llrs = mean * (1 - 2 * c) + xp.asarray(np.sqrt(2 * mean) * noise)
        return u, c, llrs.astype(xp.float32)

    def test_soft_output_matches_the_decisions(self, xp: Any, xpt: Any) -> None:
        """At Es/N0 = -2 dB (Eb/N0 = 3.2 dB) every K = 104 frame decodes, and
        the sign of every a-posteriori LLR, the 24 tail bits included, is
        the bit of the re-encoded decision; the output is more reliable
        than the channel (mean |LLR| above it)."""
        code = TurboCode.lte(104)
        u, c, llrs = self._llrs(code, 2.5, 40, xp, seed=6)
        res = decode(llrs, code=code)
        xpt.assert_array_equal(res.bits, u)
        assert res.llrs.shape == c.shape and res.llrs.dtype == np.float32
        xpt.assert_array_equal((res.llrs < 0).astype(np.int8), c)
        assert float(xp.abs(res.llrs).mean()) > 3 * float(xp.abs(llrs).mean())

    def test_stops_once_the_decoders_agree(self, xp: Any) -> None:
        """K = 1024 at Eb/N0 = 1.5 dB (LLR mean 1.88): every frame decodes,
        in 2.8 iterations on average (measured; fixed 8 before), so the mean
        stays below 4.  At -0.3 dB (mean 1.24) most frames fail and run all
        8: a frame whose decoders disagree never stops.  Against fixed 8
        iterations the FER was unchanged from K = 40 to 6144 (2^15 frames at
        K = 128 and 2 dB: 121 failures against 115)."""
        code = TurboCode.lte(1024)
        u, _, llrs = self._llrs(code, 1.88, 64, xp, seed=8)
        res = decode(llrs, code=code)
        assert bool(xp.all(res.bits == u))
        used = to_device(res.iterations, "cpu")
        assert used.dtype == np.int32 and used.min() >= 1
        assert used.mean() < 4.0, used.mean()
        u, _, llrs = self._llrs(code, 1.24, 64, xp, seed=9)
        res = decode(llrs, code=code)
        failed = to_device(xp.any(res.bits != u, axis=1), "cpu")
        assert failed.mean() > 0.5
        assert np.median(to_device(res.iterations, "cpu")[failed]) == 8

    def test_early_stop_toggle_and_second_iteration(self, xp: Any) -> None:
        """Noiseless frames agree after one iteration already, yet stop only
        after the second (the first one's decoders share little more than
        the systematic LLRs); ``early_stop=False`` runs every iteration."""
        code = TurboCode.lte(104)
        u, _, llrs = self._llrs(code, 8.0, 8, xp, seed=3)
        res = decode(llrs, code=code)
        assert bool(xp.all(res.bits == u))
        np.testing.assert_array_equal(to_device(res.iterations, "cpu"), 2)
        full = decode(
            llrs, code=code, method=TurboIterations(max_iterations=5, early_stop=False)
        )
        np.testing.assert_array_equal(to_device(full.iterations, "cpu"), 5)
        with pytest.raises(TypeError, match="early_stop"):
            TurboIterations(early_stop=1)

    def test_soft_output_in_failing_frames(self, xp: Any, xpt: Any) -> None:
        """At Es/N0 = -6 dB most frames fail; the systematic LLRs still give
        the decisions (the second decoder's, deinterleaved)."""
        code = TurboCode.lte(104)
        u, c, llrs = self._llrs(code, 1.0, 40, xp, seed=7)
        res = decode(llrs, code=code)
        assert float(xp.mean(xp.any(res.bits != u, axis=1))) > 0.5
        systematic = res.llrs[:, : code.k]
        xpt.assert_array_equal((systematic < 0).astype(np.int8), res.bits)

    def test_has_an_exit_curve(self) -> None:
        """As the outer code of a serial concatenation: I_E rises from 0 to 1
        (measured 0, 0.12, 0.98, 1, 1 at I_A = 0, 0.25, ..., 1)."""
        curve = decoder_exit_curve(
            TurboCode.lte(40), num_blocks=200, num_points=5, rng=1
        )
        assert curve.extrinsic[0] < 0.05 and curve.extrinsic[-1] > 0.99
        assert np.all(np.diff(curve.extrinsic) >= 0)

    @pytest.mark.parametrize("num_frames", [
        pytest.param(30, id="smoke"),
        pytest.param(300, id="validation", marks=pytest.mark.slow),
    ])  # fmt: skip
    def test_waterfall(self, backend_device: str, num_frames: int) -> None:
        """K = 1024, rate 1/3, 8 iterations: the LTE code reaches FER 1e-2
        near Eb/N0 = 0.7 dB; all decode at 1.2 dB, most fail at -0.3 dB.  The
        pre-FEC BER is first checked against Gray QPSK theory (4 sigma).

        Smoke run: 0 failures in 30 frames bounds the FER below 0.1 (95 %);
        the slow run's 300 frames bound it below 0.01."""
        code = TurboCode.lte(1024)
        c = mapping.Constellation.qam(4)
        sig = generate(c, num_symbols=code.n // 2 * num_frames, symbol_rate=1e9, code=code,
                       rng=3, device=backend_device)  # fmt: skip
        for ebn0, check in ((1.2, lambda f: f == 0.0), (-0.3, lambda f: f > 0.5)):
            esn0 = ebn0 + 10 * np.log10(2 * code.rate)
            rx = apply_awgn(sig, esn0_db=esn0, rng=4)
            p = qpsk_ber(10 ** (esn0 / 10))
            assert abs(metrics.ber(rx) - p) < binomial_margin(p, code.n * num_frames)
            res = decode(
                mapping.compute_llr(rx, noise_var=10 ** (-esn0 / 10)), code=code
            )
            fer = metrics.fer(res.bits, sig.reference.info_bits, info_bits=code.k)
            assert check(fer), (ebn0, fer)

    @pytest.mark.parametrize("num_frames", [
        pytest.param(60, id="smoke"),
        pytest.param(600, id="validation", marks=pytest.mark.slow),
    ])  # fmt: skip
    def test_log_map_is_better(self, num_frames: int) -> None:
        """At Eb/N0 = 0.5 dB, in the waterfall, exact log-MAP decodes more
        frames than max-log (both 4 iterations).  The operating point is
        checked first: max-log's FER inside (0.05, 0.95), else both would sit
        at 0 or 1 and the comparison would be empty.

        Smoke run (60 frames, about 0.6 against 0.4): only the ordering.  The
        slow run (600 frames, about 0.52 against 0.37) requires the gap to
        exceed 4 sigma of the difference of two binomial estimates."""
        code = TurboCode.lte(512)
        sig = generate(mapping.Constellation.qam(4), num_symbols=code.n // 2 * num_frames,
                       symbol_rate=1e9, code=code, rng=5)  # fmt: skip
        esn0 = 0.5 + 10 * np.log10(2 * code.rate)
        llrs = mapping.compute_llr(
            apply_awgn(sig, esn0_db=esn0, rng=6), noise_var=10 ** (-esn0 / 10)
        )
        maxlog, exact = (
            metrics.fer(
                decode(llrs, code=code, method=m).bits,
                sig.reference.info_bits,
                info_bits=code.k,
            )  # fmt: skip
            for m in (TurboIterations(4), TurboIterations(4, method="exact"))
        )
        assert 0.05 < maxlog < 0.95, maxlog
        if num_frames < 600:
            assert exact < maxlog, (exact, maxlog)
        else:
            margin = np.hypot(binomial_margin(maxlog, num_frames),
                              binomial_margin(exact, num_frames))  # fmt: skip
            assert maxlog - exact > margin, (exact, maxlog, margin)

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="Table 5.1.3-3"):
            TurboCode(41)
        with pytest.raises(TypeError, match="info_bits must be an integer"):
            TurboCode(40.0)
        with pytest.raises(TypeError, match="info_bits must be an integer"):
            TurboCode(True)
        assert TurboCode(np.int64(40)) == TurboCode(40)
        with pytest.raises(ValueError, match="max_iterations"):
            TurboIterations(0)
        with pytest.raises(ValueError, match="scale"):
            TurboIterations(scale=1.5)
        with pytest.raises(ValueError, match="method"):
            TurboIterations(method="exact-ish")
        assert repr(TurboCode.lte(40)) == "TurboCode.lte(40)"
