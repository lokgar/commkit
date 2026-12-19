"""Tests for polar codes (coding/polar.py)."""

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from commkit import generate, mapping, metrics
from commkit.backend import to_device
from commkit.coding import CRC, SC, SCL, PolarCode, decode, encode
from commkit.coding.polar import _NR_SEQUENCE
from commkit.impairments import apply_awgn
from tests.common.coding import random_bits
from tests.common.reference_impl import polar_sc_reference

STANDARDS_DIR = Path(__file__).resolve().parents[1] / "data" / "standards"


def _load_nr_sequence_standard() -> np.ndarray:
    pairs = [
        tuple(int(tok) for tok in line.split())
        for raw in (STANDARDS_DIR / "3gpp_ts_38_212_polar_sequence.txt")
        .read_text()
        .splitlines()
        if (line := raw.strip()) and not line.startswith("#")
    ]
    assert [w for w, _ in pairs] == list(range(1024))
    return np.asarray([q for _, q in pairs], dtype=np.int32)


def _generator(n: int) -> np.ndarray:
    g = np.array([[1]])
    while g.shape[0] < n:
        g = np.kron(g, np.array([[1, 0], [1, 1]]))
    return g


class TestConstruction:
    def test_nr_sequence(self) -> None:
        """TS 38.212 V18.8.0 Table 5.3.1.2-1: all 1024 entries match."""
        expected = _load_nr_sequence_standard()
        np.testing.assert_array_equal(_NR_SEQUENCE, expected)
        np.testing.assert_array_equal(np.sort(_NR_SEQUENCE), np.arange(1024))

    def test_nr_information_set(self) -> None:
        expected = _load_nr_sequence_standard()
        code = PolarCode.nr(k=40, n=128, crc="11")
        assert (code.n, code.k) == (128, 40)
        reliable = expected[expected < 128][-51:]
        np.testing.assert_array_equal(code.info_positions, np.sort(reliable))
        assert code._frozen.sum() == 128 - 51

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="power of two"):
            PolarCode(12, [0, 1])
        with pytest.raises(ValueError, match="distinct"):
            PolarCode(8, [1, 1])
        with pytest.raises(ValueError, match="integers in"):
            PolarCode(8, [9])
        with pytest.raises(ValueError, match="information positions"):
            PolarCode(8, [5, 6, 7], crc=CRC.nr("6", info_bits=2))
        with pytest.raises(TypeError, match="CRC"):
            PolarCode(8, [7], crc="6")
        with pytest.raises(ValueError, match="n must be"):
            PolarCode.nr(k=10, n=100)
        with pytest.raises(ValueError, match="fewer"):
            PolarCode.nr(k=30, n=32, crc="6")
        with pytest.raises(ValueError, match="1-D"):
            PolarCode.from_frozen(np.ones((2, 4)))
        with pytest.raises(ValueError, match="list_size"):
            SCL(0)
        assert repr(PolarCode.nr(k=20, n=64, crc="6")) == "PolarCode(n=64, k=20, crc=6)"


class TestEncoding:
    def test_matches_the_kronecker_power(self, xp: Any) -> None:
        code = PolarCode.nr(k=20, n=64)
        u_info = random_bits((5, 20), xp, seed=1)
        x = to_device(encode(u_info, code=code), "cpu")
        u = np.zeros((5, 64), dtype=int)
        u[:, code.info_positions] = to_device(u_info, "cpu")
        np.testing.assert_array_equal(x, (u @ _generator(64)) % 2)

    def test_crc_is_appended(self, xp: Any, xpt: Any) -> None:
        code = PolarCode.nr(k=30, n=64, crc="6")
        u = random_bits((4, 30), xp, seed=2)
        x = encode(u, code=code)
        res = decode(x, code=code)
        xpt.assert_array_equal(res.bits, u)
        assert bool(res.valid.all())


class TestDecoding:
    @pytest.mark.parametrize("n", [32, 64])
    def test_sc_matches_the_recursive_reference(self, xp: Any, n: int) -> None:
        code = PolarCode.nr(k=n // 2, n=n)
        llrs = (
            np.random.default_rng(n).standard_normal((50, n)).astype(np.float32) + 0.5
        )
        got = to_device(decode(xp.asarray(llrs), code=code, method=SC()).bits, "cpu")
        for row in range(50):
            u, _ = polar_sc_reference(llrs[row], code._frozen)
            np.testing.assert_array_equal(
                got.reshape(50, -1)[row], u[code.info_positions]
            )
        one = to_device(decode(xp.asarray(llrs), code=code, method=SCL(1)).bits, "cpu")
        np.testing.assert_array_equal(one, got)

    def test_full_list_is_maximum_likelihood(self, xp: Any) -> None:
        """With every path kept, SCL returns the best-correlating codeword."""
        code = PolarCode.from_frozen([1, 1, 1, 0, 1, 0, 0, 0])
        words = np.array(
            [to_device(encode(np.array(w, np.int8), code=code), "cpu")
             for w in itertools.product([0, 1], repeat=code.k)]
        )  # fmt: skip
        llrs = np.random.default_rng(3).standard_normal((300, 8)).astype(np.float32)
        best = np.argmax(llrs @ (1 - 2 * words).T, axis=1)
        ml = np.array(list(itertools.product([0, 1], repeat=code.k)))[best]
        got = decode(xp.asarray(llrs), code=code, method=SCL(16)).bits
        np.testing.assert_array_equal(to_device(got, "cpu").reshape(300, -1), ml)

    def test_crc_failure_keeps_the_best_path(self, xp: Any) -> None:
        """Where no list entry passes the CRC, SCL returns the most likely
        path, as the same list without a CRC does, and flags the block."""
        code = PolarCode.nr(k=16, n=64, crc="6")
        plain = PolarCode(64, code.info_positions)
        llrs = np.random.default_rng(6).standard_normal((40, 64)).astype(np.float32)
        res = decode(xp.asarray(llrs), code=code, method=SCL(4))
        ref = decode(xp.asarray(llrs), code=plain, method=SCL(4))
        failed = ~to_device(res.valid, "cpu").reshape(-1)
        assert failed.sum() > 30  # pure noise: 4 candidates pass 6 checks rarely
        bits = to_device(res.bits, "cpu").reshape(40, -1)
        ref_bits = to_device(ref.bits, "cpu").reshape(40, -1)
        np.testing.assert_array_equal(bits[failed], ref_bits[failed, : code.k])

    def test_list_and_crc_help(self, backend_device: str) -> None:
        code = PolarCode.nr(k=64, n=128, crc="11")
        sig = generate(
            mapping.Constellation.qam(4), num_symbols=64 * 300, symbol_rate=1e9, code=code, rng=4,
            device=backend_device,
        )  # fmt: skip
        rx = apply_awgn(sig, esn0_db=1.5, rng=5)
        llrs = mapping.compute_llr(rx, noise_var=10**-0.15)
        fer = {}
        for name, method in (("sc", SC()), ("scl", SCL(8))):
            res = decode(llrs, code=code, method=method)
            assert (
                type(res.bits).__module__.split(".")[0]
                == type(llrs).__module__.split(".")[0]
            )
            fer[name] = metrics.fer(res.bits, sig.reference.info_bits, info_bits=code.k)
        assert fer["scl"] < 0.6 * fer["sc"]
        assert 0 < fer["scl"] < 0.5
