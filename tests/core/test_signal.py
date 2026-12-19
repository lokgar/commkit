"""Tests for the base Signal class and its core signal processing methods."""

from unittest.mock import patch

import numpy as np
import pytest

from commkit import (
    filtering,
    generate,
    mapping,
    metrics,
    multirate,
    plotting,
    spectral,
)
from commkit.core import Reference, Signal, SingleCarrierFrame
from commkit.filtering import RRC, Gaussian, Rect
from commkit.mapping import Constellation
from tests.common.conversions import device_of, to_numpy


class TestSignalCreation:
    """Tests for TestSignalCreation."""

    def test_signal_initialization(self, xp):
        """Signal keeps samples on the device they were given on."""
        s = Signal(samples=[1, 2, 3, 4], sampling_rate=1.0, symbol_rate=1.0)
        assert isinstance(s.samples, np.ndarray)  # lists become host arrays

        s_dev = Signal(samples=xp.arange(4), sampling_rate=1.0, symbol_rate=1.0)
        assert isinstance(s_dev.samples, xp.ndarray)

        assert s.sampling_rate == 1.0
        assert s.symbol_rate == 1.0

    def test_to_returns_new_signal_with_all_arrays_moved(self, xp):
        """Signal.to() leaves the input untouched and moves reference arrays too."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=64,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=1,
        )
        moved = sig.to(device_of(xp))
        assert moved is not sig
        assert isinstance(sig.samples, np.ndarray)
        assert isinstance(sig.reference.symbols, np.ndarray)
        for arr in (moved.samples, moved.reference.symbols, moved.reference.bits):
            assert isinstance(arr, xp.ndarray)
        np.testing.assert_array_equal(to_numpy(moved.samples), sig.samples)

    def test_signal_validation_heuristics(self, xp):
        """Verify Signal validation for higher dimensions and Time-Last heuristic."""
        # 1. Dimension > 2
        with pytest.raises(ValueError, match="Only 1D"):
            Signal(samples=xp.zeros((2, 2, 10)), sampling_rate=1.0, symbol_rate=1.0)

        # 2. (N, C)-looking input raises instead of being transposed.
        with pytest.raises(ValueError, match="looks like"):
            Signal(samples=xp.zeros((100, 2)), sampling_rate=1.0, symbol_rate=1.0)
        assert Signal(
            samples=xp.zeros((2, 100)), sampling_rate=1.0, symbol_rate=1.0
        ).samples.shape == (2, 100)

    def test_construction_does_no_hidden_work(self, xp, xpt):
        """The reference is stored as given: no mapping, no normalization."""
        symbols = xp.asarray([2.0, -2.0, 2.0, 2.0])
        bits = xp.asarray([1, 0, 1, 1], dtype="int8")
        s = Signal(
            samples=xp.ones(8),
            sampling_rate=2.0,
            symbol_rate=1.0,
            constellation=Constellation.pam(2),
            reference=Reference(symbols=symbols, bits=bits),
        )
        assert s.reference.symbols is symbols
        assert s.reference.bits is bits
        xpt.assert_array_equal(s.reference.symbols, symbols)
        assert s.bits_per_symbol == 1
        assert (
            Signal(
                samples=xp.ones(4), sampling_rate=1.0, symbol_rate=1.0
            ).bits_per_symbol
            is None
        )

    def test_reference_validation(self, xp):
        with pytest.raises(ValueError, match="symbols"):
            Reference(symbols=xp.zeros((2, 2, 2)))
        with pytest.raises(ValueError, match="channel axis"):
            Reference(symbols=xp.zeros((2, 4)), bits=xp.zeros((3, 8)))
        with pytest.raises(ValueError, match="channel axis"):
            Reference(symbols=xp.zeros((2, 4)), bits=xp.zeros(8))
        assert Reference(symbols=[1.0, -1.0]).bits is None

    def test_reference_info_bits_default_to_bits(self, xp):
        """Nothing transformed the bits: info_bits is the same array."""
        bits = xp.zeros(8, dtype=xp.int8)
        ref = Reference(symbols=xp.zeros(4), bits=bits)
        assert ref.info_bits is ref.bits
        assert ref.code_block == (1, 1)
        assert Reference(symbols=xp.zeros(4)).info_bits is None

    def test_reference_coded_validation(self, xp):
        sym, bits = xp.zeros((2, 7)), xp.zeros((2, 14), dtype=xp.int8)
        info = xp.zeros((2, 8), dtype=xp.int8)
        ref = Reference(symbols=sym, bits=bits, info_bits=info, code_block=(7, 4))
        assert ref.code_block == (7, 4) and ref.info_bits is info
        with pytest.raises(ValueError, match="together"):
            Reference(symbols=sym, bits=bits, info_bits=info)
        with pytest.raises(ValueError, match="needs bits"):
            Reference(symbols=sym, info_bits=info, code_block=(7, 4))
        with pytest.raises(ValueError, match="needs 8"):
            Reference(symbols=sym, bits=bits, info_bits=info[:, :4], code_block=(7, 4))
        with pytest.raises(ValueError, match="code_block"):
            Reference(symbols=sym, bits=bits, info_bits=info, code_block=(7, 0))
        with pytest.raises(ValueError, match="channel axis"):
            Reference(symbols=sym, bits=bits, info_bits=info[0], code_block=(7, 4))

    def test_reference_code(self, xp):
        """A code gives code_block; it needs info_bits and must agree."""
        from commkit.coding import LinearBlockCode

        code = LinearBlockCode.hamming(3)
        sym, bits = xp.zeros((2, 7)), xp.zeros((2, 14), dtype=xp.int8)
        info = xp.zeros((2, 8), dtype=xp.int8)
        ref = Reference(symbols=sym, bits=bits, info_bits=info, code=code)
        assert ref.code is code and ref.code_block == (7, 4)
        assert ref.to("cpu").code is code and ref.head(4).code is code
        assert Reference(
            symbols=sym, bits=bits, info_bits=info, code_block=(7, 4), code=code
        ).code_block == (7, 4)
        with pytest.raises(ValueError, match="disagrees"):
            Reference(
                symbols=sym, bits=bits, info_bits=info, code_block=(14, 8), code=code
            )
        with pytest.raises(ValueError, match="needs info_bits"):
            Reference(symbols=sym, bits=bits, code=code)
        with pytest.raises(TypeError, match="code object"):
            Reference(symbols=sym, bits=bits, info_bits=info, code=(7, 4))

    def test_reference_to_keeps_sharing(self, xp):
        ref = Reference(symbols=np.zeros(4), bits=np.zeros(8, np.int8))
        moved = ref.to("gpu" if xp is not np else "cpu")
        assert moved.info_bits is moved.bits
        coded = Reference(
            symbols=np.zeros(7),
            bits=np.zeros(14, np.int8),
            info_bits=np.ones(8, np.int8),
            code_block=(7, 4),
        ).to("gpu" if xp is not np else "cpu")
        assert (
            device_of(coded.info_bits)
            == device_of(coded.bits)
            == device_of(xp.zeros(1))
        )
        assert coded.code_block == (7, 4)
        assert int(coded.info_bits.sum()) == 8
        assert Reference(symbols=np.zeros(4)).to("cpu").bits is None

    def test_reference_head_keeps_whole_blocks(self, xp, xpt):
        """head() trims the source bits to the blocks the kept bits carry whole."""
        bits = xp.arange(28) % 2
        info = xp.arange(16) % 3
        ref = Reference(
            symbols=xp.zeros(14), bits=bits, info_bits=info, code_block=(7, 4)
        )
        head = ref.head(9)  # 18 bits: two whole blocks of 7
        xpt.assert_array_equal(head.bits, bits[:18])
        xpt.assert_array_equal(head.info_bits, info[:8])
        assert head.code_block == (7, 4)
        plain = Reference(symbols=xp.zeros(4), bits=bits[:8]).head(3)
        assert plain.info_bits is plain.bits and plain.bits.shape == (6,)
        assert Reference(symbols=xp.zeros(4)).head(2).symbols.shape == (2,)
        assert ref.head(14) is ref

    def test_reference_tile_repeats_whole_periods(self, xp, xpt):
        """tile() concatenates symbols, bits and source bits per period along
        time, channels kept; a coded period of whole blocks keeps its code."""
        from commkit.coding import LinearBlockCode

        code = LinearBlockCode.hamming(3)
        sym = xp.arange(14, dtype=xp.complex64).reshape(2, 7)
        bits = (xp.arange(28) % 2).astype(xp.int8).reshape(2, 14)
        info = (xp.arange(16) % 3 == 0).astype(xp.int8).reshape(2, 8)
        ref = Reference(symbols=sym, bits=bits, info_bits=info, code=code)
        three = ref.tile(3)
        xpt.assert_array_equal(three.symbols, xp.concatenate([sym] * 3, axis=-1))
        xpt.assert_array_equal(three.bits, xp.concatenate([bits] * 3, axis=-1))
        xpt.assert_array_equal(three.info_bits, xp.concatenate([info] * 3, axis=-1))
        assert three.code is code and three.num_blocks == 3 * ref.num_blocks
        assert three.head(7).symbols.shape == (2, 7) and ref.tile(1) is ref
        plain = Reference(symbols=sym, bits=bits).tile(2)
        assert plain.info_bits is plain.bits and plain.bits.shape == (2, 28)
        assert Reference(symbols=sym).tile(2).bits is None

    def test_reference_tile_validation(self, xp):
        """A period ending in filler bits would put them between blocks."""
        filler = Reference(
            symbols=xp.zeros(15),
            bits=xp.zeros(30, dtype=xp.int8),
            info_bits=xp.zeros(16, dtype=xp.int8),
            code_block=(7, 4),
        )
        assert filler.tile(1) is filler
        with pytest.raises(ValueError, match="filler"):
            filler.tile(2)
        ref = Reference(symbols=xp.zeros(4))
        with pytest.raises(ValueError, match="num_periods"):
            ref.tile(0)
        with pytest.raises(TypeError, match="num_periods"):
            ref.tile(2.0)

    @pytest.mark.gpu_only
    def test_reference_rejects_mixed_devices(self, xp):
        with pytest.raises(ValueError, match="same device"):
            Reference(symbols=xp.zeros(4), bits=np.zeros(4))

    def test_generate_records_the_description(self, xp):
        """generate stores its constellation and pulse; there is no frame."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=8,
            symbol_rate=1e3,
            sps=2,
            pulse=RRC(0.35),
        )
        assert sig.constellation == Constellation.qam(16)
        assert sig.pulse == RRC(0.35)
        assert sig.frame is None
        rz = generate(
            Constellation.pam(2), num_symbols=8, symbol_rate=1e3, sps=4, pulse=Rect(0.5)
        )
        assert rz.pulse == Rect(0.5)


class TestSignalProperties:
    """Tests for TestSignalProperties."""

    def test_signal_properties(self, xp):
        """Verify core time-domain and rate properties of the Signal object."""
        # Create data directly on device using xp
        data = xp.zeros(100)
        fs = 100.0
        sym_rate = 10.0

        s = Signal(samples=data, sampling_rate=fs, symbol_rate=sym_rate)

        assert s.duration == 1.0
        assert s.sps == 10.0
        assert len(s.time_axis()) == 100

    def test_signal_properties_coverage(self, xp):
        """Access Signal properties to ensure coverage."""
        s = Signal(samples=xp.zeros(100), sampling_rate=10.0, symbol_rate=2.0)

        # sp property
        assert s.sp is not None

        # duration property
        assert s.duration == 10.0

        # backend
        assert s.device in ("cpu", "gpu")

    def test_signal_duration_mimo(self, xp):
        """Verify duration property for MIMO (2D) signal."""
        data = xp.zeros((2, 200))
        s = Signal(samples=data, sampling_rate=100.0, symbol_rate=10.0)
        assert s.duration == 2.0  # 200 / 100

    def test_signal_bits_per_symbol_set(self, xp):
        """Verify bits_per_symbol property when mod_order is set."""
        s = Signal(
            samples=xp.zeros(10),
            sampling_rate=1.0,
            symbol_rate=1.0,
            constellation=Constellation.qam(16),
        )
        assert s.bits_per_symbol == 4
        assert s.replace(constellation=Constellation.qam(64)).bits_per_symbol == 6

    def test_signal_summary(self, xp):
        """str() gives a plain-text summary; _repr_html_ the notebook table."""
        s = Signal(samples=xp.zeros(10), sampling_rate=100.0, symbol_rate=10.0)
        text = str(s)
        assert "Sampling rate" in text
        assert "Samples per symbol  10.00" in text
        html = s._repr_html_()
        assert html.startswith("<table>")
        assert "<b>Sampling rate</b>" in html

    def test_domain(self, xp):
        """DIG by default and without a carrier; RF and OPT carry one."""
        kw = dict(samples=xp.zeros(10), sampling_rate=100.0, symbol_rate=10.0)
        s = Signal(**kw)
        assert s.domain == "DIG"
        assert Signal(**kw, domain="opt").domain == "OPT"
        with pytest.raises(ValueError, match="domain='RF' or 'OPT'"):
            Signal(**kw, center_frequency=1e9)
        with pytest.raises(ValueError, match="domain='RF' or 'OPT'"):
            s.replace(center_frequency=1e9)
        rf = s.replace(domain="RF", center_frequency=2.4e9)
        assert (rf.domain, rf.center_frequency) == ("RF", 2.4e9)
        assert rf.clone().domain == "RF"
        with pytest.raises(ValueError, match="domain='RF' or 'OPT'"):
            rf.replace(domain="DIG")
        assert rf.replace(domain="DIG", center_frequency=0).domain == "DIG"

    def test_summary_shows_the_domain(self, xp):
        """The domain row; the carrier only for an RF or optical signal."""
        kw = dict(samples=xp.zeros(10), sampling_rate=100.0, symbol_rate=10.0)
        text = str(Signal(**kw))
        assert "DIG (digital baseband)" in text
        assert "Center frequency" not in text
        text = str(Signal(**kw, domain="OPT", center_frequency=193.1e12))
        assert "OPT (optical)" in text
        assert "193.10 THz  (1552.52 nm)" in text
        assert "2.40 GHz" in str(Signal(**kw, domain="RF", center_frequency=2.4e9))

    def test_summary_of_a_coded_reference(self):
        """The coding rows: block, blocks with filler, information rate."""
        from commkit import generate
        from commkit.coding import LinearBlockCode

        sig = generate(
            Constellation.qam(16), num_symbols=10, symbol_rate=1e9,
            code=LinearBlockCode.hamming(3), pad=True,
        )  # fmt: skip
        text = str(sig)
        assert "n=7  k=4  (rate 0.5714)" in text
        assert "LinearBlockCode" in text
        assert "5 per channel  + 5 filler bits" in text
        assert "Information rate    2.00 Gbps" in text  # 4 Gb/s x 20 / 40
        assert "Code block" not in str(
            generate(Constellation.qam(16), num_symbols=10, symbol_rate=1e9)
        )

    def test_format_si(self):
        """SI-prefix formatting used by the summary, for common magnitudes."""
        from commkit.core.signal import _format_si

        assert _format_si(None) == "None"
        assert _format_si(0) == "0.00 Hz"
        assert "1.00 MHz" in _format_si(1e6, "Hz")
        assert "500.00 mV" in _format_si(0.5, "V")
        assert "Hz" in _format_si(100)

    def test_signal_wrappers(self, xp):
        """
        Test the wrapper methods on Signal to ensure they call the underlying modules.
        We just check they run without error.
        """

        sig = Signal(
            samples=xp.zeros(100, dtype="complex64"),
            sampling_rate=100.0,
            symbol_rate=10.0,
        )

        # Properties
        assert sig.duration == 1.0
        assert sig.num_channels == 1

        # wrappers
        # Use small nperseg to match signal length
        f, p = spectral.welch_psd(sig, nperseg=32)
        assert len(f) > 0

        # Plotting wrappers (just call them, assume plotting logic tested elsewhere)
        # We pass show=False to avoid blocking
        plotting.plot_psd(sig, show=False, nperseg=32)
        plotting.plot_psd(
            sig,
            show=False,
            nperseg=32,
            window=("kaiser", 8.0),
            noverlap=16,
            nfft=64,
            scaling="spectrum",
        )
        plotting.plot_time_domain(sig, num_symbols=10, show=False)
        plotting.plot_eye_diagram(sig, show=False)
        plotting.plot_constellation(sig, show=False)


class TestSignalCloningAndProvenance:
    """Tests for TestSignalCloningAndProvenance."""

    def test_signal_clone(self, xp, xpt):
        """Verify Signal.clone() deep-copies arrays and preserves device context."""
        data = xp.array([1, 2, 3])
        s = Signal(
            samples=data,
            sampling_rate=1.0,
            symbol_rate=1.0,
            reference=Reference(symbols=xp.ones(3), bits=xp.array([0, 1, 0])),
        )
        s_copy = s.clone()

        assert s_copy is not s
        xpt.assert_allclose(s.samples, s_copy.samples)
        assert s_copy.samples is not s.samples
        assert s_copy.reference.bits is not s.reference.bits
        xpt.assert_array_equal(s_copy.reference.bits, s.reference.bits)
        assert s_copy.device == s.device

    def test_signal_replace_shares_unchanged_fields(self, xp):
        """replace() shares unchanged arrays and leaves the original untouched."""
        s = Signal(
            samples=xp.arange(8),
            sampling_rate=2.0,
            symbol_rate=1.0,
            reference=Reference(symbols=xp.arange(4) * 1.0),
        )

        new = s.replace(sampling_rate=4.0)

        assert new is not s
        assert new.samples is s.samples
        assert new.reference is s.reference
        assert s.sampling_rate == 2.0

    def test_signal_copy_replace_matches_method(self, xp):
        """copy.replace() dispatches to Signal.replace() with validation."""
        import copy

        s = Signal(
            samples=xp.arange(8),
            sampling_rate=2.0,
            symbol_rate=1.0,
            reference=Reference(symbols=xp.arange(4) * 1.0),
        )
        new = copy.replace(s, sampling_rate=4.0)
        assert new is not s and new.sampling_rate == 4.0 and new.samples is s.samples
        with pytest.raises(ValueError, match="domain"):
            copy.replace(s, domain="invalid")

    def test_signal_is_frozen(self, xp):
        import dataclasses

        s = Signal(samples=xp.arange(8), sampling_rate=2.0, symbol_rate=1.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.sampling_rate = 4.0  # type: ignore[misc]

    def test_signal_replace_rejects_unknown_fields(self, xp):
        s = Signal(samples=xp.arange(8), sampling_rate=2.0, symbol_rate=1.0)
        with pytest.raises(TypeError, match="sample_rate"):
            s.replace(sample_rate=4.0)

    @pytest.mark.parametrize(
        "field, value, exc",
        [
            ("symbol_rate", -1.0, ValueError),
            ("center_frequency", -1.0, ValueError),
            ("domain", "baseband", ValueError),
            ("domain", 1, ValueError),
            ("sampling_rate", "1e6", TypeError),
            ("constellation", "qam", TypeError),
            ("pulse", "rrc", TypeError),
            ("reference", np.ones(4), TypeError),
        ],
    )
    def test_signal_field_validation(self, xp, field, value, exc):
        s = Signal(samples=xp.arange(8), sampling_rate=2.0, symbol_rate=1.0)
        with pytest.raises(exc, match=field):
            s.replace(**{field: value})
        kwargs = dict(samples=xp.arange(8), sampling_rate=2.0, symbol_rate=1.0)
        with pytest.raises(exc, match=field):
            Signal(**{**kwargs, field: value})

    def test_signal_numeric_fields_are_coerced(self, xp):
        s = Signal(samples=xp.arange(8), sampling_rate=2, symbol_rate=np.float32(1))
        assert type(s.sampling_rate) is float
        assert type(s.symbol_rate) is float

    def test_signal_replace_samples_shares_provenance(self, xp, xpt):
        """Replacing the samples copies neither the old samples nor provenance."""
        frame = SingleCarrierFrame(payload_num_symbols=4)
        s = Signal(
            samples=xp.arange(8, dtype=xp.float32),
            sampling_rate=2.0,
            symbol_rate=1.0,
            reference=Reference(symbols=xp.asarray([1.0, -1.0]), bits=xp.arange(4)),
            frame=frame,
        )
        old_samples = s.samples
        replacement = xp.arange(4, dtype=xp.float32) + 10

        result = s.replace(samples=replacement, sampling_rate=1.0)

        assert result is not s
        assert result.samples is replacement
        assert result.reference is s.reference
        assert result.frame is frame
        assert s.samples is old_samples
        assert result.sampling_rate == 1.0
        xpt.assert_array_equal(result.samples, replacement)

    def test_signal_replace_samples_validates_replacement_and_metadata(self, xp):
        """Replacement samples and metadata pass through assignment validation."""
        s = Signal(samples=xp.arange(8), sampling_rate=2.0, symbol_rate=1.0)

        with pytest.raises(ValueError, match="sampling_rate must be > 0"):
            s.replace(samples=s.samples.copy(), sampling_rate=0.0)
        with pytest.raises(ValueError, match="Only 1D"):
            s.replace(samples=xp.zeros((2, 2, 2)))

    def test_symbol_operations_on_a_frame_signal_raise(self, xp):
        """A frame mixes segments: demapping it raises instead of skipping."""
        from commkit.core import SingleCarrierFrame

        sig = SingleCarrierFrame(payload_num_symbols=16).to_signal(
            sps=1, symbol_rate=1.0
        )
        with pytest.raises(ValueError, match="extract_payload"):
            mapping.demap_symbols(sig)


class TestSignalDSPOperations:
    """Tests for TestSignalDSPOperations."""

    def test_signal_methods(self, xp):
        """Verify common Signal methods like upsampling and FIR filtering."""
        # Test upsample
        data = xp.array([1.0 + 0j, -1.0 + 0j])
        s = Signal(samples=data, sampling_rate=1.0, symbol_rate=1.0)

        s = multirate.upsample(s, factor=2)
        assert s.sampling_rate == 2.0
        assert s.samples.shape[0] == 4

        # Test fir_filter
        taps = xp.array([1.0])
        s = filtering.fir_filter(s, taps)

    def test_signal_resample_sps(self, xp):
        """Verify Signal resampling using target samples per symbol (SPS)."""
        data = xp.ones(100)
        # create signal with sps=4 (fs=4, sym_rate=1)
        s = Signal(samples=data, sampling_rate=4.0, symbol_rate=1.0)
        assert s.sps == 4.0

        # resample to sps=8
        s = multirate.resample(s, sps_out=8.0)
        assert s.sps == 8.0
        assert s.sampling_rate == 8.0
        assert s.samples.size == 200

    def test_add_pilot_tone_returns_applied_frequency(self, xp, xpt):
        """add_pilot_tone on a Signal returns a new Signal and the applied frequency."""
        sig = generate(
            Constellation.psk(4),
            num_symbols=128,
            symbol_rate=1e6,
            sps=8,
            pulse=RRC(0.35),
            rng=0,
        ).to(device_of(xp))
        before = xp.asarray(sig.samples.copy())
        df = sig.sampling_rate / sig.samples.shape[-1]

        ret = spectral.add_pilot_tone(sig, frequency=2.0e6, power_ratio_db=-12.0)
        f_p = spectral.grid_frequency(
            2.0e6, sampling_rate=sig.sampling_rate, num_samples=sig.samples.shape[-1]
        )

        assert isinstance(ret, Signal)
        assert ret is not sig  # pure: a new Signal is returned
        # The applied frequency is on the FFT grid and near the request.
        assert abs(round(f_p / df) - f_p / df) < 1e-9
        assert abs(f_p - 2.0e6) <= df / 2 + 1.0
        # Samples actually changed.
        assert float(xp.max(xp.abs(ret.samples - before))) > 0.0

    def test_signal_shift_frequency(self, xp, xpt):
        """Verify frequency shifting logic and resulting spectral peak positioning."""
        fs = 100.0
        # Simple DC signal (freq 0)
        data = xp.ones(100, dtype="complex128")
        s = Signal(samples=data, sampling_rate=fs, symbol_rate=10.0)

        # Offset by 20 Hz
        s = spectral.shift_frequency(s, frequency=20.0)
        actual = spectral.grid_frequency(
            20.0, sampling_rate=s.sampling_rate, num_samples=s.samples.shape[-1]
        )
        assert isinstance(s, Signal)
        assert actual == 20.0

        t = xp.arange(100) / fs
        expected = xp.exp(1j * 2 * xp.pi * 20.0 * t)
        xpt.assert_allclose(s.samples, expected)

        s = spectral.shift_frequency(s, frequency=5.0)

        # Check approximate freq
        f, p = spectral.welch_psd(s, nperseg=64)
        peak = f[xp.argmax(p)]
        # 25 Hz expected
        assert abs(peak - 25.0) < (fs / 64)

    def test_signal_decimate_to_symbol_rate(self, xp):
        """Verify downsampling Signal to symbols."""
        data = xp.ones(40, dtype="complex128")
        s = Signal(samples=data, sampling_rate=4.0, symbol_rate=1.0)
        s = multirate.decimate_to_symbol_rate(s, offset=0)
        assert len(s.samples) == 10
        assert s.sampling_rate == 1.0

    def test_decimate_at_one_sps(self, xp):
        """At 1 sps there is nothing to drop: an array and a Signal come back
        unchanged, never rescaled."""
        x = xp.arange(1, 11).astype(xp.complex64)
        xpt_x = to_numpy(x)
        np.testing.assert_array_equal(
            to_numpy(multirate.decimate_to_symbol_rate(x, sps=1)), xpt_x
        )
        s = Signal(samples=x, sampling_rate=1.0, symbol_rate=1.0)
        np.testing.assert_array_equal(
            to_numpy(multirate.decimate_to_symbol_rate(s).samples), xpt_x
        )

    def test_signal_mimo_fir_coverage(self, xp):
        """Verify FIR filtering on multichannel signals."""
        data = xp.ones((2, 100), dtype="complex128")
        s = Signal(samples=data, sampling_rate=1.0, symbol_rate=1.0)
        # Filter with delay
        taps = xp.array([1.0, 0.5])
        s = filtering.fir_filter(s, taps)
        assert s.samples.shape == (2, 100)
        # y[1] should be 1.5
        assert abs(float(s.samples[0, 1].real) - 1.5) < 1e-10

    def test_signal_gaussian_coverage(self, xp):
        """Verify Gaussian Signal generation."""
        # Use PSK with Gaussian pulse shaping
        s = generate(
            Constellation.psk(2),
            num_symbols=100,
            symbol_rate=1e6,
            sps=8,
            pulse=Gaussian(0.5),
        )
        assert s.pulse == filtering.Gaussian(fwhm=0.5)


class TestSignalWaveformsAndModulation:
    """Tests for TestSignalWaveformsAndModulation."""

    def test_invalid_pulse_raises(self, xp):
        """A pulse that is not a Pulse object is rejected on replace."""
        data = xp.zeros(10)
        s = Signal(samples=data, sampling_rate=100.0, symbol_rate=10.0)

        with pytest.raises(TypeError, match="pulse must be a Pulse"):
            s.replace(pulse="invalid_shape")

    def test_rzpam_odd_sps(self, xp):
        """An RZ pulse that does not fit whole samples raises instead of rounding."""
        with pytest.raises(ValueError, match=r"duty_cycle \* sps"):
            generate(
                Constellation.pam(2),
                num_symbols=10,
                symbol_rate=1e3,
                sps=3,
                pulse=Rect(0.5),
            )

    def test_rzpam_multi_stream(self, xp):
        """Verify RZ-PAM multi-stream reshape produces correctly shaped multichannel output."""
        sig = generate(
            Constellation.pam(2),
            num_symbols=10,
            symbol_rate=1e3,
            sps=4,
            pulse=Rect(0.5),
            num_channels=2,
        )
        # Should have 2 channels
        assert sig.samples.ndim == 2
        assert sig.samples.shape[0] == 2
        assert sig.reference.bits is not None
        assert sig.reference.symbols is not None

    @pytest.mark.parametrize(
        "factory,kwargs",
        [
            (
                generate,
                dict(
                    constellation=Constellation.qam(16),
                    num_symbols=10,
                    sps=3.5,
                    symbol_rate=1e6,
                ),
            ),
        ],
    )
    def test_noninteger_sps_raises(self, backend_device, factory, kwargs):
        """Non-integer sps must raise at generation time, before any samples are produced."""
        with pytest.raises(ValueError, match="sps to be a positive integer"):
            factory(**kwargs)

    def test_integer_valued_float_sps_accepted(self, backend_device):
        """sps=4.0 (integer-valued float) must succeed and produce correct sample count."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=100,
            symbol_rate=1e6,
            sps=4.0,
            pulse=RRC(0.35),
        )
        assert sig.samples.shape[-1] == 100 * 4
        assert sig.sps == 4.0

    def test_pam_waveform(self, xp):
        """PAM generation returns a host Signal; .to() moves it explicitly."""
        sig = generate(
            Constellation.pam(2), num_symbols=10, symbol_rate=1e3, sps=4, pulse=Rect()
        )
        assert sig.samples.size > 0
        assert isinstance(sig.samples, np.ndarray)
        assert isinstance(sig.to(device_of(xp)).samples, xp.ndarray)
        assert sig.constellation is not None

    def test_qam_waveform(self, xp):
        """Verify QAM signal generation populates samples and modulation metadata."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=10,
            symbol_rate=1e3,
            sps=4,
            pulse=RRC(0.35),
        ).to(device_of(xp))
        assert sig.samples.size > 0
        assert isinstance(sig.samples, xp.ndarray)
        assert sig.constellation.order == 16

    def test_psk_waveform(self, xp, xpt):
        """Verify PSK signal generation, metadata, and unit-magnitude constellation."""
        sig = generate(
            Constellation.psk(8),
            num_symbols=50,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=0,
        ).to(device_of(xp))
        assert sig.samples.size > 0
        assert isinstance(sig.samples, xp.ndarray)
        assert sig.constellation.order == 8
        assert sig.constellation is not None
        # All PSK symbols should lie on the unit circle
        syms = sig.reference.symbols
        if syms is not None:
            magnitudes = xp.abs(syms)
            xpt.assert_allclose(magnitudes, xp.ones_like(magnitudes), atol=1e-5)

    def test_signal_generate(self, xp):
        """Verify generate().to(device_of(xp)) produces correct metadata for any modulation."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=100,
            symbol_rate=1e6,
            sps=4,
            pulse=RRC(0.35),
            rng=1,
        ).to(device_of(xp))
        assert sig.samples.size > 0
        assert isinstance(sig.samples, xp.ndarray)
        assert sig.symbol_rate == 1e6
        assert sig.constellation.order == 16
        assert sig.reference.bits is not None
        assert sig.reference.symbols is not None


class TestSignalResolutionAndMetrics:
    """Tests for TestSignalResolutionAndMetrics."""

    def test_signal_resolution_and_demap(self, xp, xpt):
        """Decimate to the symbol rate, then demap and measure: no caches."""
        symbol_rate = 1e6
        sps = 4
        num_symbols = 100
        sig = generate(
            Constellation.psk(2),
            num_symbols=num_symbols,
            symbol_rate=symbol_rate,
            sps=sps,
            pulse=RRC(0.35),
            rng=42,
        ).to(device_of(xp))

        # Symbol operations need one sample per symbol.
        with pytest.raises(ValueError, match="one sample per symbol"):
            mapping.demap_symbols(sig)

        sym = multirate.decimate_to_symbol_rate(sig, offset=0)
        assert sym is not sig
        assert sym.reference is sig.reference
        assert sym.samples.shape == (num_symbols,)
        assert isinstance(sym.samples, xp.ndarray)

        bits = mapping.demap_symbols(sym)
        assert isinstance(bits, xp.ndarray)
        assert bits.shape == (num_symbols,)

        assert metrics.evm(sym) >= 0
        assert metrics.snr(sym) > 0
        assert 0 <= metrics.ber(bits, sym.reference.bits) <= 1

    def test_decimate_to_symbol_rate_sps_errors(self, xp):
        """Fractional or sub-unity SPS cannot be decimated to the symbol rate."""
        # SPS < 1 (symbol_rate > sampling_rate)
        s = Signal(
            samples=xp.ones(10, dtype="complex64"), sampling_rate=1.0, symbol_rate=2.0
        )
        with pytest.raises(ValueError, match="sps to be a positive integer"):
            multirate.decimate_to_symbol_rate(s)

        # Non-integer SPS
        s2 = Signal(
            samples=xp.ones(10, dtype="complex64"), sampling_rate=3.0, symbol_rate=2.0
        )
        with pytest.raises(ValueError, match="sps to be a positive integer"):
            multirate.decimate_to_symbol_rate(s2)

    def test_demap_without_modulation(self, xp):
        """Verify demap_symbols raises error without a constellation."""
        s = Signal(
            samples=xp.ones(10, dtype="complex64"), sampling_rate=1.0, symbol_rate=1.0
        )
        with pytest.raises(ValueError, match="needs a constellation"):
            mapping.demap_symbols(s)

    def test_evm_no_reference(self, xp):
        """Verify evm raises when no reference is available."""
        s = Signal(
            samples=xp.ones(10, dtype="complex64"), sampling_rate=1.0, symbol_rate=1.0
        )
        with pytest.raises(ValueError, match="needs reference symbols"):
            metrics.evm(s)

    def test_snr_no_reference(self, xp):
        """Verify snr raises when no reference is available."""
        s = Signal(
            samples=xp.ones(10, dtype="complex64"), sampling_rate=1.0, symbol_rate=1.0
        )
        with pytest.raises(ValueError, match="needs reference symbols"):
            metrics.snr(s)

    def test_ber_no_reference(self, xp):
        """Verify ber raises when no reference bits are available."""
        s = Signal(
            samples=xp.ones(10, dtype="complex64"),
            sampling_rate=1.0,
            symbol_rate=1.0,
            constellation=Constellation.qam(4),
            reference=Reference(symbols=xp.ones(10, dtype="complex64")),
        )
        with pytest.raises(ValueError, match="needs reference bits"):
            metrics.ber(s)

    def test_evm_with_explicit_num_skip_symbols(self, xp):
        """evm(num_skip_symbols=N) leaves out the leading (training) symbols."""
        from commkit import equalization

        n_symbols = 600
        n_train = 100
        orig = generate(
            Constellation.psk(4),
            num_symbols=n_symbols,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=7,
        )
        result = equalization.lms(
            xp.asarray(orig.samples),
            training_symbols=orig.reference.symbols[:n_train],
            sps=2,
            num_taps=7,
            constellation=Constellation.psk(4),
        )
        n_train = result.num_train_symbols
        rx = Signal(
            samples=result.y_hat,
            sampling_rate=orig.symbol_rate,
            symbol_rate=orig.symbol_rate,
            constellation=Constellation.psk(4),
            reference=Reference(
                symbols=xp.asarray(
                    orig.reference.symbols[..., : result.y_hat.shape[-1]]
                )
            ),
        )
        rx = multirate.decimate_to_symbol_rate(rx)

        evm_pct = metrics.evm(rx, num_skip_symbols=n_train)
        assert np.isfinite(evm_pct)
        assert evm_pct > 0
        assert np.isfinite(metrics.evm(rx))

    def test_snr_with_explicit_num_skip_symbols(self, xp):
        """snr(num_skip_symbols=N) leaves out leading symbols before computing SNR."""
        from commkit import equalization

        n_symbols = 600
        orig = generate(
            Constellation.psk(4),
            num_symbols=n_symbols,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=8,
        )
        result = equalization.lms(
            xp.asarray(orig.samples),
            training_symbols=orig.reference.symbols[:100],
            sps=2,
            num_taps=7,
            constellation=Constellation.psk(4),
        )
        rx = Signal(
            samples=result.y_hat,
            sampling_rate=orig.symbol_rate,
            symbol_rate=orig.symbol_rate,
            constellation=Constellation.psk(4),
            reference=Reference(
                symbols=xp.asarray(
                    orig.reference.symbols[..., : result.y_hat.shape[-1]]
                )
            ),
        )
        rx = multirate.decimate_to_symbol_rate(rx)

        snr_val = metrics.snr(rx, num_skip_symbols=result.num_train_symbols)
        assert np.isfinite(snr_val)

        snr_notrim = metrics.snr(rx)
        assert np.isfinite(snr_notrim)

    def test_ber_with_explicit_num_skip_symbols(self, xp):
        """ber(num_skip_symbols=N) leaves out k bits per leading symbol."""
        from commkit import equalization

        n_symbols = 600
        orig = generate(
            Constellation.psk(4),
            num_symbols=n_symbols,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=11,
        )
        result = equalization.lms(
            xp.asarray(orig.samples),
            training_symbols=orig.reference.symbols[:100],
            sps=2,
            num_taps=7,
            constellation=Constellation.psk(4),
        )
        rx = Signal(
            samples=result.y_hat,
            sampling_rate=orig.symbol_rate,
            symbol_rate=orig.symbol_rate,
            constellation=Constellation.psk(4),
            reference=Reference(
                symbols=orig.reference.symbols[..., : result.y_hat.shape[-1]],
                bits=orig.reference.bits[..., : result.y_hat.shape[-1] * 2],
            ).to("cpu" if xp is np else "gpu"),
        )
        rx = multirate.decimate_to_symbol_rate(rx)

        ber_val = metrics.ber(rx, num_skip_symbols=result.num_train_symbols)
        assert np.isfinite(float(ber_val))
        assert 0.0 <= float(ber_val) <= 1.0

        ber_notrim = metrics.ber(rx)
        assert np.isfinite(float(ber_notrim))
        assert 0.0 <= float(ber_notrim) <= 1.0

    def test_rls_tail_trim_field(self, xp):
        """rls() tail_trim field equals num_taps // 2 and y_hat is shortened accordingly."""
        from commkit import equalization

        n_symbols = 400
        num_taps = 7
        orig = generate(
            Constellation.psk(4),
            num_symbols=n_symbols,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=3,
        )
        result = equalization.rls(
            xp.asarray(orig.samples),
            orig.reference.symbols,
            sps=2,
            num_taps=num_taps,
            constellation=Constellation.psk(4),
        )
        assert result.tail_trim == num_taps // 2
        assert result.y_hat.shape[-1] == n_symbols - result.tail_trim


class TestSignalDeviceAndPlotting:
    """Tests for TestSignalDeviceAndPlotting."""

    def test_signal_rejects_foreign_arrays(self):
        """Samples from another framework raise TypeError instead of being copied."""

        class _Foreign:
            def __init__(self):
                self._a = np.ones(10)

            def __dlpack__(self, **kwargs):
                return self._a.__dlpack__(**kwargs)

            def __dlpack_device__(self):
                return self._a.__dlpack_device__()

        with pytest.raises(TypeError, match="from_dlpack"):
            Signal(samples=_Foreign(), sampling_rate=1.0, symbol_rate=1.0)

    def test_plot_constellation_at_symbol_rate(self, xp):
        """plot_constellation on a 1-SPS Signal (built from lms y_hat) should succeed."""
        from commkit import equalization

        sig = generate(
            Constellation.psk(4),
            num_symbols=200,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=0,
        )
        result = equalization.lms(
            xp.asarray(sig.samples),
            training_symbols=sig.reference.symbols,
            sps=2,
            num_taps=7,
            constellation=Constellation.psk(4),
        )
        rx_1sps = Signal(
            samples=result.y_hat,
            sampling_rate=sig.symbol_rate,
            symbol_rate=sig.symbol_rate,
            constellation=Constellation.psk(4),
        )
        plot_result = plotting.plot_constellation(rx_1sps, show=False)
        assert plot_result is not None

    def test_plot_constellation_overlay_source_mimo(self, xp):
        """Signal.plot_constellation with MIMO signal and overlay_source=True."""
        sig = generate(
            Constellation.psk(4),
            num_symbols=200,
            symbol_rate=1e6,
            sps=1,
            pulse=RRC(0.35),
            num_channels=2,
            rng=0,
        )
        result = plotting.plot_constellation(sig, overlay_reference=True, show=False)
        assert result is not None

    def test_plot_constellation_show(self, xp):
        """Signal.plot_constellation(show=True) should call plt.show() and return None."""
        sig = generate(
            Constellation.psk(4),
            num_symbols=100,
            symbol_rate=1e6,
            sps=1,
            pulse=RRC(0.35),
            rng=0,
        )
        with patch("matplotlib.pyplot.show"):
            result = plotting.plot_constellation(sig, show=True)
        assert result is None

    def test_plot_constellation_overlay_source_siso(self, xp):
        """SISO signal with overlay_source=True uses the single-axes scatter path."""
        sig = generate(
            Constellation.psk(4),
            num_symbols=200,
            symbol_rate=1e6,
            sps=1,
            pulse=RRC(0.35),
            rng=0,
        )
        assert sig.num_channels == 1
        assert sig.reference.symbols is not None

        result = plotting.plot_constellation(sig, overlay_reference=True, show=False)
        assert result is not None


class TestSignalReviewFixes:
    """Container fixes of the 2026-12 review: clone, validation, display."""

    def test_clone_copies_data_and_shares_frozen_description(self) -> None:
        sig = generate(Constellation.qam(16), num_symbols=32, symbol_rate=1e9, rng=0)
        copy = sig.clone()
        assert copy == sig
        assert copy.samples is not sig.samples
        assert copy.reference.symbols is not sig.reference.symbols
        assert copy.reference.info_bits is copy.reference.bits
        assert copy.constellation is sig.constellation
        assert not copy.constellation.points.flags.writeable

    def test_copies_of_value_objects_stay_read_only(self) -> None:
        import copy
        import pickle

        from commkit.coding import LinearBlockCode

        c = Constellation.qam(16)
        code = LinearBlockCode.hamming(3)
        for dup in (copy.deepcopy(c), pickle.loads(pickle.dumps(c))):
            assert dup == c and not dup.points.flags.writeable
        for dup in (copy.deepcopy(code), pickle.loads(pickle.dumps(code))):
            assert dup == code and not dup.generator.flags.writeable

    def test_rate_one_code_keeps_its_code(self) -> None:
        """A rate-1 code whose source bits are the air bits stays attached."""
        from commkit.coding import LinearBlockCode

        bits = np.zeros(8, dtype=np.int8)
        code = LinearBlockCode(generator=np.eye(2, dtype=int))
        ref = Reference(symbols=np.zeros(4), bits=bits, info_bits=bits, code=code)
        assert ref.to("cpu").code == code
        assert ref.head(2).code == code

    def test_optional_symbol_rate(self) -> None:
        sig = Signal(samples=np.zeros(16, np.complex64), sampling_rate=1e9)
        assert sig.symbol_rate is None and sig.sps is None
        assert "Symbol rate" in str(sig)
        with pytest.raises(ValueError, match="no symbol_rate"):
            multirate.decimate_to_symbol_rate(sig)

    def test_device_and_num_samples(self) -> None:
        sig = Signal(samples=np.zeros((2, 10), np.complex64), sampling_rate=1.0)
        assert sig.device == "cpu" and sig.num_samples == 10

    def test_short_wide_capture_is_valid(self) -> None:
        """(64, 32): 64 channels of 32 samples, not a transposed record."""
        Signal(samples=np.zeros((64, 32)), sampling_rate=1.0)
        with pytest.raises(ValueError, match="looks like"):
            Signal(samples=np.zeros((1000, 2)), sampling_rate=1.0)

    def test_frame_and_reference_validated(self) -> None:
        with pytest.raises(TypeError, match="frame"):
            Signal(samples=np.zeros(4), sampling_rate=1.0, frame="oops")
        ref = Reference(symbols=np.zeros((2, 4)))
        with pytest.raises(ValueError, match="different channels"):
            Signal(
                samples=np.zeros(8), sampling_rate=2.0, symbol_rate=1.0, reference=ref
            )

    @pytest.mark.gpu_only
    def test_reference_device_matches_samples(self, xp) -> None:
        ref = Reference(symbols=np.zeros(4, np.complex64))
        with pytest.raises(ValueError, match="same device"):
            Signal(
                samples=xp.zeros(4, xp.complex64),
                sampling_rate=1.0,
                symbol_rate=1.0,
                reference=ref,
            )

    def test_empty_coded_reference_prints(self) -> None:
        from commkit.coding import LinearBlockCode

        ref = Reference(
            symbols=np.zeros(0, np.complex64),
            bits=np.zeros(0, np.int8),
            info_bits=np.zeros(0, np.int8),
            code=LinearBlockCode.hamming(3),
        )
        sig = Signal(
            samples=np.zeros(0, np.complex64),
            sampling_rate=1.0,
            symbol_rate=1.0,
            reference=ref,
        )
        assert "Code block" in str(sig)
