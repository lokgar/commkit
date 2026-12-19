"""Tests for hard bit mapping and demapping."""

from typing import Any

import numpy as np
import pytest

from commkit import mapping
from commkit.backend import to_device
from commkit.mapping import Constellation


class TestBitMapping:
    """Tests for bit-to-symbol mapping across modulations and orders."""

    def test_8qam_mapping(self, xp: Any, xpt: Any) -> None:
        """Verify 8-QAM (rectangular) mapping and round-trip."""
        bits = xp.array([0, 0, 0, 1, 1, 1], dtype="int32")
        syms = mapping.map_bits(bits, constellation=Constellation.qam(8))
        assert len(syms) == 2

        bits_out = mapping.demap_symbols(syms, constellation=Constellation.qam(8))
        xpt.assert_array_equal(bits, bits_out)

    def test_cross_qam_32_mapping(self, xp: Any, xpt: Any) -> None:
        """Verify 32-QAM (Cross) mapping and round-trip."""
        bits = xp.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype="int32")
        syms = mapping.map_bits(bits, constellation=Constellation.qam(32))
        assert len(syms) == 2

        bits_out = mapping.demap_symbols(syms, constellation=Constellation.qam(32))
        xpt.assert_array_equal(bits, bits_out)

    def test_map_demap_unipolar(self, xp: Any, xpt: Any) -> None:
        """Verify bit mapping and demapping with unipolar ASK/PAM."""
        bits = xp.array([0, 1, 1, 0])
        syms = mapping.map_bits(bits, constellation=Constellation.pam(4, unipolar=True))
        xpt.assert_array_equal(syms >= 0, True)

        bits_rx = mapping.demap_symbols(
            syms, constellation=Constellation.pam(4, unipolar=True)
        )
        xpt.assert_array_equal(bits, bits_rx)

        llrs = mapping.compute_llr(
            syms, noise_var=0.1, constellation=Constellation.pam(4, unipolar=True)
        )
        bits_soft = (llrs < 0).astype("int32")
        xpt.assert_array_equal(bits_soft, bits)

    def test_map_bits_fixed_dtypes(self, xp: Any) -> None:
        """Verify map_bits returns complex64 for PSK/QAM and float32 for ASK/PAM."""
        bits = xp.array([0, 1, 0, 1])

        out_ask = mapping.map_bits(bits, constellation=Constellation.pam(4))
        assert out_ask.dtype == "float32"

        out_pam = mapping.map_bits(bits, constellation=Constellation.pam(4))
        assert out_pam.dtype == "float32"

        out_qam = mapping.map_bits(bits, constellation=Constellation.qam(4))
        assert out_qam.dtype == "complex64"

        out_psk = mapping.map_bits(bits, constellation=Constellation.psk(4))
        assert out_psk.dtype == "complex64"


class TestBitDemapping:
    """Tests for symbol-to-bit hard demapping."""

    def test_demap_dimensions_mimo(self, xp: Any, xpt: Any) -> None:
        """Test that demap_symbols preserves multidimensional structure."""
        order = 4
        constellation = Constellation.qam(order)

        bits_in = xp.zeros(16, dtype="int32")
        bits_in[::2] = 1

        symbols_flat = mapping.map_bits(bits_in, constellation=constellation)
        symbols_mimo = symbols_flat.reshape(2, 4)

        bits_out = mapping.demap_symbols(symbols_mimo, constellation=constellation)
        assert bits_out.shape == (2, 8)
        xpt.assert_array_equal(bits_out.flatten(), bits_in)

    def test_demap_symbols_empty_shape(self, xp: Any) -> None:
        """Verify demapping behavior for effectively scalar inputs."""
        s = xp.array(1.0)
        bits = mapping.demap_symbols(s, constellation=Constellation.psk(2))
        assert bits.size == 1
        assert int(bits.item()) == 1

    def test_demap_symbols_returns_int8(self, xp: Any) -> None:
        """Verify demap_symbols returns int8 bits matching source_bits dtype."""
        bits = xp.array([0, 1, 0, 1], dtype="int8")
        symbols = mapping.map_bits(bits, constellation=Constellation.qam(4))
        demapped = mapping.demap_symbols(symbols, constellation=Constellation.qam(4))
        assert demapped.dtype == "int8"


class TestMapDecision:
    """``demap_symbols`` with a noise level: the maximum a posteriori point."""

    SHAPED = Constellation.qam(64).shaped(entropy=5.0)

    @staticmethod
    def _posterior_argmax(c: Constellation, r: np.ndarray, nv: float) -> np.ndarray:
        """Index of ``max P(s) p(r | s)`` over all points, in float64 on the
        host: the definition, independent of the per-axis and biased
        searches (``2 nv`` in the Gaussian for real symbols)."""
        points = np.asarray(c.points, np.complex128)
        with np.errstate(divide="ignore"):
            log_prior = np.log(c.pmf) if c.pmf is not None else 0.0
        var = nv if np.iscomplexobj(r) else 2 * nv
        d = np.abs(r.astype(points.dtype)[:, None] - points[None]) ** 2
        return np.argmax(log_prior - d / var, axis=1)

    @staticmethod
    def _received(c: Constellation, esn0_db: float, n: int, real: bool = False):
        rng = np.random.default_rng(5)
        idx = rng.choice(c.order, size=n, p=c.pmf)
        s = np.asarray(c.points)[idx]
        nv = c.power() / 10 ** (esn0_db / 10)
        if real:
            nv /= 2
            return idx, nv, (s.real + rng.normal(0, nv**0.5, n)).astype(np.float32)
        z = rng.normal(size=n) + 1j * rng.normal(size=n)
        return idx, nv, (s + (nv / 2) ** 0.5 * z).astype(np.complex64)

    @pytest.mark.parametrize(
        "case",
        ["separable", "general", "real"],
    )
    def test_is_the_posterior_argmax(self, xp: Any, case: str) -> None:
        """Every decision is the point of largest posterior: shaped 64-QAM
        (the per-axis search), 16-QAM with a random prior that does not
        factor per axis (the search over all points) and shaped 8-PAM (real
        noise), at an Es/N0 where the prior moves many decisions."""
        if case == "separable":
            c, real = self.SHAPED, False
        elif case == "general":
            pmf = np.random.default_rng(3).dirichlet(np.full(16, 2.0))
            base = Constellation.qam(16)
            c, real = Constellation(base.points, base.bit_labels, pmf=pmf), False
            assert c._axes is None
        else:
            c, real = Constellation.pam(8).shaped(entropy=2.5), True
        _, nv, r = self._received(c, 10.0, 20000, real)
        bits = mapping.demap_symbols(xp.asarray(r), constellation=c, noise_var=nv)
        want = c.bit_labels[self._posterior_argmax(c, r, nv)].reshape(-1)
        np.testing.assert_array_equal(to_device(bits, "cpu"), want)

    def test_boundary_moves_as_the_prior_says(self, xp: Any) -> None:
        """Along the in-phase axis of shaped 16-QAM, the decision between
        the levels ``a < b`` flips at ``(a + b)/2 + σ² log(P(a)/P(b)) /
        (2(b - a))`` (the Notes of ``demap_symbols``, from the axis's
        marginal prior), not at the midpoint: within the scan's step."""
        c = Constellation.qam(16).shaped(entropy=3.5)
        axis = c._axes[0]
        nv, step = 0.3, 1e-4
        x = np.arange(-1.5, 1.5, step)
        q = axis.levels[1]  # any fixed level of the other axis
        r = (x + 1j * q).astype(np.complex128)
        bits = to_device(
            mapping.demap_symbols(xp.asarray(r), constellation=c, noise_var=nv), "cpu"
        ).reshape(len(x), -1)[:, axis.bits]
        flips = x[1:][np.any(bits[1:] != bits[:-1], axis=1)]
        a, b, p = axis.levels[:-1], axis.levels[1:], axis.pmf
        theory = (a + b) / 2 + nv * np.log(p[:-1] / p[1:]) / (2 * (b - a))
        midpoints = (a + b) / 2
        assert flips.size == theory.size
        np.testing.assert_allclose(flips, theory, atol=2 * step)
        assert np.all(np.abs(flips - midpoints)[[0, -1]] > 50 * step)

    def test_uniform_prior_is_the_nearest_point(self, xp: Any, xpt: Any) -> None:
        c = Constellation.qam(16)
        _, nv, r = self._received(c, 6.0, 4000)
        r = xp.asarray(r)
        xpt.assert_array_equal(
            mapping.demap_symbols(r, constellation=c, noise_var=nv),
            mapping.demap_symbols(r, constellation=c),
        )

    def test_impossible_points_are_never_decided(self, xp: Any) -> None:
        """A point of zero prior loses even to a symbol on top of it."""
        base = Constellation.qam(4)
        c = Constellation(base.points, base.bit_labels, pmf=[0.5, 0.5, 0.0, 0.0])
        bits = mapping.demap_symbols(
            xp.asarray(base.points.astype(np.complex64)),
            constellation=c,
            noise_var=1e-3,
        )
        labels = {tuple(b) for b in to_device(bits, "cpu").reshape(-1, 2)}
        assert labels <= {tuple(b) for b in base.bit_labels[:2]}

    def test_lowers_the_symbol_error_rate(self, xp: Any) -> None:
        """MAP minimises the SER of a shaped constellation: at 8 dB on
        PS-64-QAM (H = 5) it errs on 2000 fewer of 50000 symbols than the
        nearest point (measured 0.544 against 0.586), forty times the
        binomial standard error of the paired difference."""
        c = self.SHAPED
        idx, nv, r = self._received(c, 8.0, 50000)
        r = xp.asarray(r)
        labels = c.bit_labels[idx]

        def ser(bits: Any) -> float:
            b = to_device(bits, "cpu").reshape(-1, c.bits_per_symbol)
            return float(np.mean(np.any(b != labels, axis=1)))

        ml = ser(mapping.demap_symbols(r, constellation=c))
        map_ = ser(mapping.demap_symbols(r, constellation=c, esn0_db=8.0))
        assert ml - map_ > 0.02, (ml, map_)

    def test_validation(self, xp: Any) -> None:
        r = xp.asarray([0j], dtype=xp.complex64)
        c = self.SHAPED
        with pytest.raises(ValueError, match="one of noise_var and esn0_db"):
            mapping.demap_symbols(r, constellation=c, noise_var=0.1, esn0_db=10.0)
        with pytest.raises(ValueError, match="noise_var"):
            mapping.demap_symbols(r, constellation=c, noise_var=0.0)
        with pytest.raises(TypeError, match="noise_var"):
            mapping.demap_symbols(r, constellation=c, noise_var=True)
        with pytest.raises(ValueError, match="noise_var"):
            c.demap(r, noise_var=-1.0)

    def test_numpy_scalar_noise_var_keeps_float32_bias(self, xp, xpt, monkeypatch):
        import commkit.mapping.constellation as const_mod

        bias_dtypes: list[Any] = []
        orig = const_mod._nearest_index

        def capture(x, points, bias=None, chunk=4096):
            if bias is not None:
                bias_dtypes.append(bias.dtype)
            return orig(x, points, bias, chunk)

        monkeypatch.setattr(const_mod, "_nearest_index", capture)
        c = self.SHAPED
        r = xp.asarray(c.points[:16].astype(np.complex64))
        got = c.demap(r, noise_var=np.float64(0.1))
        expected = c.demap(r, noise_var=0.1)
        xpt.assert_array_equal(got, expected)
        assert bias_dtypes and all(d == np.float32 for d in bias_dtypes)


class TestBitMappingValidation:
    """Tests for argument validation and error branches in bit mapping."""

    def test_constellation_must_be_an_object(self, xp: Any) -> None:
        """Strings are rejected by name; constellation= is required for arrays."""
        with pytest.raises(TypeError, match="Constellation"):
            mapping.map_bits(xp.array([0, 0]), constellation="qpsk")
        with pytest.raises(TypeError, match="Constellation"):
            mapping.demap_symbols(xp.array([0j]), constellation="qpsk")
        with pytest.raises(TypeError, match="Constellation"):
            mapping.compute_llr(xp.array([0j]), noise_var=0.1, constellation="qpsk")
        with pytest.raises(ValueError, match="constellation="):
            mapping.demap_symbols(xp.array([0j]))
        with pytest.raises(ValueError, match="constellation="):
            mapping.compute_llr(xp.array([0j]), noise_var=0.1)

    def test_map_bits_divisibility(self, xp: Any) -> None:
        """Bit sequence length not divisible by bits per symbol raises ValueError."""
        bits = xp.array([1, 0, 1])
        with pytest.raises(ValueError, match="multiple of bits_per_symbol"):
            mapping.map_bits(bits, constellation=Constellation.qam(16))
