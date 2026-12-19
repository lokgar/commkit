"""Structure of the standard LDPC codes against their standards."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from commkit.backend import to_device
from commkit.coding import LDPCCode, encode
from commkit.coding._ldpc_tables import DVBS2, PON_BASE

STANDARDS_DIR = Path(__file__).resolve().parents[1] / "data" / "standards"


def _load_dvbs2_standard() -> dict[
    tuple[str, str], tuple[int, int, int, tuple[tuple[int, ...], ...]]
]:
    tables: dict[
        tuple[str, str], tuple[int, int, int, tuple[tuple[int, ...], ...]]
    ] = {}
    key: tuple[str, str] | None = None
    n = k = q = 0
    rows: list[tuple[int, ...]] = []
    for raw in (
        (STANDARDS_DIR / "etsi_en_302_307_1_dvbs2_ldpc.txt").read_text().splitlines()
    ):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            if key is not None:
                tables[key] = (n, k, q, tuple(rows))
            meta = dict(tok.split("=") for tok in line[1:-1].split()[1:])
            key = (meta["frame"], meta["rate"])
            n, k, q = int(meta["n"]), int(meta["k"]), int(meta["q"])
            rows = []
        else:
            rows.append(tuple(int(tok) for tok in line.split()))
    if key is not None:
        tables[key] = (n, k, q, tuple(rows))
    return tables


def _load_pon_base_standard() -> np.ndarray:
    rows = [
        [int(tok) for tok in line.split()]
        for raw in (STANDARDS_DIR / "itu_t_g9804_2_pon_ldpc.txt")
        .read_text()
        .splitlines()
        if (line := raw.strip()) and not line.startswith("#")
    ]
    transposed = np.asarray(rows, dtype=np.int64)
    assert transposed.shape == (69, 12)
    return transposed.T


def _load_pon_golden_vector() -> bytes:
    hex_str = "".join(
        line.replace("_", "")
        for raw in (STANDARDS_DIR / "itu_t_g9804_2_pon_golden_vector.txt")
        .read_text()
        .splitlines()
        if (line := raw.strip()) and not line.startswith("#")
    )
    data = bytes.fromhex(hex_str)
    assert len(data) == 2160
    return data


DVBS2_STANDARD = _load_dvbs2_standard()
K_NORMAL = {r: k for (f, r), (_, k, _, _) in DVBS2_STANDARD.items() if f == "normal"}
K_SHORT = {r: k for (f, r), (_, k, _, _) in DVBS2_STANDARD.items() if f == "short"}


def test_dvbs2_tables_match_standard() -> None:
    """All 21 ETSI EN 302 307-1 V1.4.1 Annex B/C tables match entry for entry."""
    assert len(DVBS2_STANDARD) == 21
    assert set(DVBS2) == set(DVBS2_STANDARD)
    for key, (n, k, q, rows) in DVBS2_STANDARD.items():
        assert len(rows) * 360 == k
        assert (n - k) // 360 == q
        assert DVBS2[key] == rows


@pytest.mark.parametrize(
    ("frame", "rate"),
    [("normal", r) for r in K_NORMAL] + [("short", r) for r in K_SHORT],
)
def test_dvbs2_dimensions_and_accumulator(frame: str, rate: str) -> None:
    code = LDPCCode.dvbs2(rate, frame=frame)
    n, k, q, table = DVBS2_STANDARD[(frame, rate)]
    m = n - k
    assert (code.n, code.k, code.num_checks) == (n, k, m)
    assert code._encoder.kind == "accumulate"
    degree = np.bincount(code.variables, minlength=n)
    # Parity bits: degree 2, the last 1 (clause 5.3.2).
    np.testing.assert_array_equal(degree[k:-1], 2)
    assert degree[-1] == 1
    # Information bits: two degrees, in whole groups of 360 (Table 7a/7b).
    info = degree[:k].reshape(-1, 360)
    assert np.all(info == info[:, :1])
    assert np.unique(info).size <= 2
    # Exact Tanner graph edges against the ETSI fixture.
    j = np.arange(360)
    exp_rows, exp_cols = [], []
    for g, addresses in enumerate(table):
        x = np.asarray(addresses)
        exp_rows.append(((x[:, None] + j * q) % m).ravel())
        exp_cols.append(np.broadcast_to(360 * g + j, (x.size, 360)).ravel())
    p = np.arange(m)
    exp_rows += [p, p[:-1] + 1]
    exp_cols += [k + p, k + p[:-1]]
    ec = np.concatenate(exp_rows).astype(np.int32)
    ev = np.concatenate(exp_cols).astype(np.int32)
    order = np.lexsort((ev, ec))
    np.testing.assert_array_equal(code.checks, ec[order])
    np.testing.assert_array_equal(code.variables, ev[order])


@pytest.mark.parametrize(
    ("rate", "high", "count"), [("1/2", 8, 12960), ("3/4", 12, 5400)]
)
def test_dvbs2_degree_distribution(rate: str, high: int, count: int) -> None:
    """ETSI EN 302 307-1, Table 7a: bits of the high degree; the rest have 3."""
    code = LDPCCode.dvbs2(rate)
    degree = np.bincount(code.variables, minlength=64800)[: code.k]
    assert np.count_nonzero(degree == high) == count
    assert np.count_nonzero(degree == 3) == code.k - count


def test_dvbs2_codewords() -> None:
    code = LDPCCode.dvbs2("2/3", frame="short")
    u = np.random.default_rng(0).integers(0, 2, (3, code.k)).astype(np.int8)
    c = encode(u, code=code).astype(np.int64)
    assert not ((code.parity_check().astype(np.int64) @ c.T) % 2).any()


def test_pon_base_matrix_matches_standard() -> None:
    """ITU-T G.9804.2 (09/2021) clause B.1.2: exact 12 x 69 base matrix."""
    base = _load_pon_base_standard()
    assert PON_BASE == tuple(tuple(int(v) for v in row) for row in base)
    code = LDPCCode.pon()
    ref = LDPCCode.quasi_cyclic(base, lifting=256, punctured=384)
    np.testing.assert_array_equal(code.checks, ref.checks)
    np.testing.assert_array_equal(code.variables, ref.variables)


def test_pon_golden_vector(xp: Any) -> None:
    """ITU-T G.9804.2 (09/2021) Appendix IV.1 50G downstream FEC codeword."""
    golden = _load_pon_golden_vector()
    payload_bits = np.unpackbits(
        np.frombuffer(golden[:1824], dtype=np.uint8), bitorder="big"
    ).astype(np.int8)
    codeword = encode(xp.asarray(payload_bits), code=LDPCCode.pon())
    got = np.packbits(to_device(codeword, "cpu").astype(np.uint8), bitorder="big")
    assert got.tobytes() == golden


def test_pon_structure() -> None:
    """ITU-T G.9804.2 Annex B.1: 12 x 69 circulants of 256, 384 punctured."""
    code = LDPCCode.pon()
    assert (code.num_variables, code.num_checks, code.punctured) == (17664, 3072, 384)
    assert (code.n, code.k) == (17280, 14592)
    assert code.rate == pytest.approx(0.8444, abs=1e-4)
    degree = np.bincount(code.variables, minlength=17664).reshape(69, 256)
    assert np.all(degree == degree[:, :1])
    np.testing.assert_array_equal(degree[:, 0], [6] * 17 + [3] * 50 + [12, 11])
    rows = np.bincount(code.checks, minlength=3072).reshape(12, 256)
    assert np.all(rows == rows[:, :1])
