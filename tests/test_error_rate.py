"""Tests for the error-rate values (_error_rate.py): counts, readout, arithmetic."""

import pickle

import numpy as np
import pytest

from commkit._error_rate import ErrorRate, ErrorRates, _power_of_ten


class TestReadout:
    """Powers of ten to at most five significant digits, exact when short."""

    @pytest.mark.parametrize(
        ("rate", "text"),
        [
            (336 / 140_000, "2.4 × 10⁻³"),
            (1 / 3000, "3.3333 × 10⁻⁴"),
            (0.5, "5 × 10⁻¹"),
            (1.0, "1"),
            (1 / 300_000_000_000, "3.3333 × 10⁻¹²"),
            (2999 / 3000, "9.9967 × 10⁻¹"),
        ],
    )
    def test_power_of_ten(self, rate: float, text: str) -> None:
        assert _power_of_ten(rate) == text


class TestErrorRate:
    """A float in arithmetic that keeps its counts."""

    def test_value_counts_and_display(self) -> None:
        r = ErrorRate(1, 3000, "bits", "BER")
        assert r == 1 / 3000 and isinstance(r, float)
        assert (r.errors, r.total, r.unit, r.label) == (1, 3000, "bits", "BER")
        assert str(r) == repr(r) == "BER 3.3333 × 10⁻⁴ (1 of 3,000 bits)"
        assert f"{r}" == str(r) and f"{r:.2e}" == "3.33e-04"
        assert type(r * 2) is float and type(-r) is float
        assert str(ErrorRate(0, 64, "blocks", "FER")) == (
            "FER 0 (0 of 64 blocks; resolution 1.5625 × 10⁻²)"
        )

    def test_pickle_keeps_the_counts(self) -> None:
        r = pickle.loads(pickle.dumps(ErrorRate(5, 97_600, "bits", "BER")))
        assert repr(r) == "BER 5.123 × 10⁻⁵ (5 of 97,600 bits)"


class TestErrorRates:
    """An ndarray whose counts never go stale: derived arrays are plain."""

    def rates(self) -> ErrorRates:
        return ErrorRates(np.array([5, 0]), 97_600, "bits", "BER")

    def test_counts_and_display(self) -> None:
        r = self.rates()
        np.testing.assert_array_equal(r, [5 / 97_600, 0.0])
        assert r.dtype == np.float64 and r.shape == (2,)
        assert repr(r) == (
            "BER ch0  5.123 × 10⁻⁵ (5 of 97,600 bits)\n"
            "    ch1  0 (0 of 97,600 bits; resolution 1.0246 × 10⁻⁵)"
        )
        assert repr(r[0]) == "BER 5.123 × 10⁻⁵ (5 of 97,600 bits)"
        assert repr(r[np.int64(1)]).startswith("BER 0 (0 of 97,600")
        assert not r.errors.flags.writeable and not r.total.flags.writeable

    def test_derived_arrays_are_plain(self) -> None:
        """Arithmetic, reductions, slices and copies drop the counts rather
        than keep them for other values."""
        r = self.rates()
        for derived in (r * 2, r + r, r[:1], r[::-1], np.log10(r + 1), r.copy()):
            assert derived.errors is None if isinstance(derived, ErrorRates) else True
            assert "×" not in repr(derived)
        assert type(r.mean()) is np.float64 and type(r * 2) is np.ndarray

    def test_names_and_per_entry_totals(self) -> None:
        """A curve names its points and has a total per point."""
        r = ErrorRates([3, 0], [3200, 1600], "bits", "FER", ("0.00 dB", "30.00 dB"))
        assert str(r) == (
            "FER  0.00 dB  9.375 × 10⁻⁴ (3 of 3,200 bits)\n"
            "    30.00 dB  0 (0 of 1,600 bits; resolution 6.25 × 10⁻⁴)"
        )

    def test_pickle_keeps_the_counts(self) -> None:
        r = pickle.loads(pickle.dumps(self.rates()))
        assert repr(r) == repr(self.rates())
