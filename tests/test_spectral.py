"""Tests for spectral analysis routines (Welch PSD, Frequency shifting, Spectrograms)."""

from typing import Any

import numpy as np
import pytest
import scipy.signal

from commkit import spectral
from tests.common.conversions import to_numpy


class TestPowerSpectralDensity:
    """Tests for Welch Power Spectral Density (PSD) estimation."""

    def test_welch_psd_real(self, xp: Any) -> None:
        """Verify Welch PSD estimation for real-valued signals, including one-sided/two-sided modes."""
        fs = 100.0
        t = xp.arange(1000) / fs
        freq = 20.0
        samples = xp.sin(2 * xp.pi * freq * t)

        # 1. Default (one-sided for real)
        f, p = spectral.welch_psd(samples, sampling_rate=fs, nperseg=256)

        assert isinstance(f, xp.ndarray)
        assert isinstance(p, xp.ndarray)
        assert xp.min(f) >= 0
        assert xp.max(f) <= fs / 2 + 1e-6

        # Check peak frequency
        peak_idx = xp.argmax(p)
        peak_freq = f[peak_idx]
        assert xp.abs(peak_freq - freq) < (fs / 256)

        # 2. Force two-sided
        f2, p2 = spectral.welch_psd(
            samples, sampling_rate=fs, nperseg=256, return_onesided=False
        )
        assert xp.min(f2) < 0
        peak_idx_pos = xp.argmax(p2 * (f2 > 0))
        peak_freq_pos = f2[peak_idx_pos]
        assert xp.abs(peak_freq_pos - freq) < (fs / 256)

    def test_welch_psd_complex(self, xp: Any) -> None:
        """Verify Welch PSD estimation for complex-valued signals."""
        fs = 100.0
        t = xp.arange(1000) / fs
        freq = 20.0
        samples = xp.exp(1j * 2 * xp.pi * freq * t)

        # 1. Default (two-sided for complex)
        f, p = spectral.welch_psd(samples, sampling_rate=fs, nperseg=256)
        assert isinstance(f, xp.ndarray)
        assert xp.min(f) < 0

        peak_idx = xp.argmax(p)
        peak_freq = f[peak_idx]
        assert xp.abs(peak_freq - freq) < (fs / 256)

        # 2. One-sided should raise for complex
        with pytest.raises(ValueError, match="Cannot compute one-sided PSD"):
            spectral.welch_psd(samples, sampling_rate=fs, return_onesided=True)

    def test_welch_psd_parameters(self, xp: Any) -> None:
        """Verify Welch PSD estimation with custom window, noverlap, nfft, and scaling."""
        fs = 100.0
        t = xp.arange(1000) / fs
        freq = 20.0
        samples = xp.sin(2 * xp.pi * freq * t)

        f, p = spectral.welch_psd(
            samples,
            sampling_rate=fs,
            nperseg=256,
            window=("kaiser", 8.0),
            noverlap=128,
            nfft=512,
            scaling="spectrum",
        )
        assert len(f) == 257
        assert isinstance(f, xp.ndarray)
        assert isinstance(p, xp.ndarray)

    @pytest.mark.parametrize(
        ("dtype", "kw"),
        [
            (np.complex64, {}),
            (np.float32, {}),
            (np.float32, {"return_onesided": False, "nfft": 300}),
            (np.complex64, {"average": "median", "detrend": "linear"}),
            (np.float64, {"detrend": "constant", "scaling": "spectrum", "nperseg": 255,
                          "noverlap": 10, "window": ("tukey", 0.3)}),
        ],
    )  # fmt: skip
    def test_welch_psd_matches_scipy(self, xp: Any, xpt: Any, dtype, kw) -> None:
        """The batched estimate follows scipy.signal.welch's definitions:
        segment grid, scaling, one-sided doubling, median bias, detrending
        (complex128 reference; measured 1e-6 of the peak in single precision,
        1e-15 in double)."""
        rng = np.random.default_rng(3)
        x = rng.standard_normal((2, 4097)) + 0.5
        if np.dtype(dtype).kind == "c":
            x = x + 1j * rng.standard_normal((2, 4097))
        x = x.astype(dtype)
        onesided = kw.get("return_onesided", np.dtype(dtype).kind == "f")
        args = dict(nperseg=256, detrend=False) | kw  # scipy detrends by default
        f_ref, p_ref = scipy.signal.welch(
            x.astype(np.result_type(x, np.float64)), fs=3.0, **(args | {"return_onesided": onesided})
        )  # fmt: skip
        if not onesided:
            f_ref, p_ref = np.fft.fftshift(f_ref), np.fft.fftshift(p_ref, axes=-1)
        f, p = spectral.welch_psd(xp.asarray(x), sampling_rate=3.0, **args)
        assert p.dtype == np.dtype(dtype).type(0).real.dtype
        xpt.assert_allclose(f, xp.asarray(f_ref), rtol=1e-12)
        tol = 1e-12 if dtype == np.float64 else 1e-5
        xpt.assert_allclose(p, xp.asarray(p_ref), rtol=0, atol=tol * p_ref.max())

    def test_welch_psd_on_a_record_shorter_than_nperseg(self, xp: Any, caplog) -> None:
        """One segment of the record's length, with a WARNING."""
        x = xp.ones(100, dtype=xp.float32)
        f, p = spectral.welch_psd(x, sampling_rate=1.0, nperseg=256)
        assert f.shape == (51,) and p.shape == (51,)
        assert "exceeds the record" in caplog.text

    @pytest.mark.parametrize(
        ("dtype", "out"), [(np.int16, np.float32), (np.int32, np.float64)]
    )
    def test_welch_psd_of_integer_adc_codes(self, xp: Any, dtype, out) -> None:
        """Integer codes give the PSD of their float values (as scipy) in
        the float precision holding them; it was cast back to the integer
        dtype, all zeros for a unit-scale level."""
        rng = np.random.default_rng(0)
        codes = rng.integers(-2000, 2000, 4096).astype(dtype)
        _, p = spectral.welch_psd(xp.asarray(codes), sampling_rate=1.0, nperseg=256)
        _, expected = scipy.signal.welch(
            codes.astype(np.float64), fs=1.0, nperseg=256, detrend=False
        )
        assert p.dtype == out
        np.testing.assert_allclose(to_numpy(p), expected, rtol=1e-4)


class TestFrequencyShift:
    """Tests for complex frequency shifting and phase modulation."""

    def test_shift_frequency(self, xp: Any) -> None:
        """Verify complex frequency shifting, bin quantization, and energy preservation."""
        fs = 100.0
        N = 100
        t = xp.arange(N) / fs
        s = xp.exp(1j * 2 * xp.pi * 20 * t)

        shifted = spectral.shift_frequency(s, frequency=10.0, sampling_rate=fs)
        actual = spectral.grid_frequency(
            10.0, sampling_rate=fs, num_samples=s.shape[-1]
        )
        assert actual == 10.0

        f_axis = xp.fft.fftfreq(N, 1 / fs)
        peak_idx = xp.argmax(xp.abs(xp.fft.fft(shifted)))
        peak_freq = f_axis[peak_idx]
        assert xp.isclose(peak_freq, 30.0)

        # Quantized shift
        shifted_q = spectral.shift_frequency(s, frequency=10.5, sampling_rate=fs)
        actual_q = spectral.grid_frequency(
            10.5, sampling_rate=fs, num_samples=s.shape[-1]
        )
        assert actual_q % 1.0 == 0.0
        assert abs(actual_q - 10.5) <= 0.5

        # Energy preservation (unitary)
        energy_in = xp.sum(xp.abs(s) ** 2)
        energy_out = xp.sum(xp.abs(shifted_q) ** 2)
        assert xp.isclose(energy_in, energy_out)

    def test_shift_frequency_preserves_complex64_dtype(self, xp: Any) -> None:
        """shift_frequency: complex64 signal -> complex64 output."""
        rng = np.random.default_rng(20)
        s = xp.asarray(
            (rng.standard_normal(512) + 1j * rng.standard_normal(512)).astype(
                np.complex64
            )
        )
        out = spectral.shift_frequency(s, frequency=100.0, sampling_rate=1000.0)
        assert out.dtype == xp.complex64

    def test_shift_frequency_preserves_float32_dtype(self, xp: Any) -> None:
        """shift_frequency: float32 signal -> complex64 output."""
        rng = np.random.default_rng(21)
        s = xp.asarray(rng.standard_normal(512).astype(np.float32))
        out = spectral.shift_frequency(s, frequency=100.0, sampling_rate=1000.0)
        assert out.dtype == xp.complex64


class TestPSDLevels:
    """Absolute levels of welch_psd and spectrogram, from Parseval and the
    window's equivalent noise bandwidth ``ENBW = f_s Σw² / (Σw)²``."""

    FS = 1e3

    def test_white_noise_density_and_parseval(self, xp: Any) -> None:
        """Complex white noise of power σ² has the flat two-sided density
        σ²/f_s, and the density integrates to σ² (within 2 % over 2^16
        samples, 511 averaged segments)."""
        sigma2, n = 4.0, 1 << 16
        rng = np.random.default_rng(1)
        x = np.sqrt(sigma2 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        f, p = spectral.welch_psd(xp.asarray(x), sampling_rate=self.FS, nperseg=256)
        f, p = np.asarray(to_numpy(f)), np.asarray(to_numpy(p))
        assert np.mean(p) == pytest.approx(sigma2 / self.FS, rel=0.02)
        assert np.sum(p) * (f[1] - f[0]) == pytest.approx(sigma2, rel=0.02)

    @pytest.mark.parametrize("window", ["hann", ("kaiser", 8.0), "boxcar"])
    def test_spectrum_scaling_reads_tone_power(self, xp: Any, window: Any) -> None:
        """``scaling="spectrum"`` gives a bin-centred real tone of amplitude
        A the power A²/2 at its one-sided peak, for any window; the density
        of the same record is that divided by the window's ENBW."""
        from scipy.signal import get_window

        nperseg, amp = 256, 3.0
        f0 = 32 * self.FS / nperseg  # on a bin
        t = np.arange(8192) / self.FS
        x = xp.asarray(amp * np.cos(2 * np.pi * f0 * t))
        kw = dict(sampling_rate=self.FS, nperseg=nperseg, window=window)
        f, spec = spectral.welch_psd(x, scaling="spectrum", **kw)
        _, dens = spectral.welch_psd(x, scaling="density", **kw)
        spec, dens = np.asarray(to_numpy(spec)), np.asarray(to_numpy(dens))
        k = int(np.argmax(spec))
        assert float(to_numpy(f)[k]) == pytest.approx(f0)
        # 1e-5 leaks in from the image at -f0 through the window sidelobes.
        assert spec[k] == pytest.approx(amp**2 / 2, rel=1e-4)
        w = get_window(window, nperseg)
        enbw = self.FS * np.sum(w**2) / np.sum(w) ** 2
        np.testing.assert_allclose(spec, dens * enbw, rtol=1e-6, atol=1e-12)

    def test_spectrogram_levels_and_times(self, xp: Any) -> None:
        """A complex tone of amplitude A on a bin reads A² in each column of
        a ``spectrum``-scaled spectrogram; a second channel of twice the
        field has four times the power; a tone switched on at t0 appears in
        the first column whose segment lies after t0."""
        nperseg, amp = 128, 1.5
        f0 = 16 * self.FS / nperseg
        n = 4096
        t = np.arange(n) / self.FS
        tone = amp * np.exp(2j * np.pi * f0 * t)
        t0 = 2.0
        late = np.where(t >= t0, tone, 0.0)
        x = xp.asarray(np.stack([tone, 2 * tone, late]))
        spec = spectral.spectrogram(
            x, sampling_rate=self.FS, nperseg=nperseg, noverlap=0, scaling="spectrum"
        )
        f = np.asarray(to_numpy(spec.frequencies))
        times = np.asarray(to_numpy(spec.times))
        v = np.asarray(to_numpy(spec.values))
        k = int(np.argmin(np.abs(f - f0)))
        np.testing.assert_allclose(v[0, k], amp**2, rtol=1e-6)
        np.testing.assert_allclose(v[1, k], 4 * amp**2, rtol=1e-6)
        seg_start = times - nperseg / 2 / self.FS
        on = v[2, k] > 0.5 * amp**2
        np.testing.assert_array_equal(on, seg_start >= t0 - 1e-9)


class TestSpectrogram:
    """Tests for short-time Fourier transform spectrogram estimation."""

    def test_spectrogram_real(self, xp: Any) -> None:
        """Verify spectrogram calculation for real-valued signals."""
        fs = 100.0
        t_vec = xp.arange(1000) / fs
        freq = 20.0
        samples = xp.sin(2 * xp.pi * freq * t_vec)

        spec = spectral.spectrogram(
            samples, sampling_rate=fs, nperseg=256, noverlap=128
        )
        f, t, Sxx = spec.frequencies, spec.times, spec.values

        assert isinstance(f, xp.ndarray)
        assert isinstance(t, xp.ndarray)
        assert isinstance(Sxx, xp.ndarray)
        assert len(f) == 129
        assert Sxx.shape == (129, len(t))
        assert xp.min(f) >= 0
        assert xp.max(f) <= fs / 2 + 1e-6

        for col in range(Sxx.shape[1]):
            peak_idx = xp.argmax(Sxx[:, col])
            peak_freq = f[peak_idx]
            assert xp.abs(peak_freq - freq) < (fs / 256)

    def test_spectrogram_complex_mimo(self, xp: Any) -> None:
        """Verify spectrogram calculation for complex-valued MIMO signals."""
        fs = 100.0
        t_vec = xp.arange(1000) / fs
        freq = 20.0
        samples = xp.exp(1j * 2 * xp.pi * freq * t_vec)
        samples_mimo = xp.stack([samples, samples * 2])

        spec = spectral.spectrogram(
            samples_mimo, sampling_rate=fs, nperseg=256, noverlap=128
        )
        f, t, Sxx = spec.frequencies, spec.times, spec.values

        assert isinstance(f, xp.ndarray)
        assert isinstance(t, xp.ndarray)
        assert isinstance(Sxx, xp.ndarray)
        assert len(f) == 256
        assert Sxx.shape == (2, 256, len(t))
        assert xp.min(f) < 0
        assert xp.max(f) > 0

        with pytest.raises(ValueError, match="Cannot compute one-sided spectrogram"):
            spectral.spectrogram(samples_mimo, sampling_rate=fs, return_onesided=True)


class TestAddPilotTone:
    """Tests for spectral.add_pilot_tone (CW pilot-tone injection)."""

    @staticmethod
    def _signal(xp: Any, N: int = 4096, seed: int = 0) -> Any:
        rng = xp.random.RandomState(seed)
        x = (rng.randn(N) + 1j * rng.randn(N)).astype(xp.complex128)
        return x / xp.sqrt(xp.mean(xp.abs(x) ** 2))

    @pytest.mark.parametrize("psr_db", [-20.0, -10.0, 0.0])
    def test_power_ratio(self, xp: Any, psr_db: float) -> None:
        """Added tone power matches the requested pilot-to-signal ratio."""
        fs = 100.0
        x = self._signal(xp)
        p_sig = float(xp.mean(xp.abs(x) ** 2))
        y = spectral.add_pilot_tone(
            x, sampling_rate=fs, frequency=30.0, power_ratio_db=psr_db
        )
        p_tone = float(xp.mean(xp.abs(y - x) ** 2))
        assert abs(10 * np.log10(p_tone / p_sig) - psr_db) < 0.05

    @pytest.mark.parametrize(
        ("frequency", "phase_init"),
        [(30.0, 0.0), (0.001, 0.0), (49.999, 0.0), (49.999, 1.0), (0.001, -2.0)],
        ids=["inside", "dc", "nyquist", "nyquist-phase", "dc-phase"],
    )
    def test_real_tone_power_at_the_band_edges(
        self, xp: Any, frequency: float, phase_init: float
    ) -> None:
        """A real tone snapped to DC or Nyquist is cos(phase_init) or
        (-1)^n cos(phase_init), not a cosine of power 1/2: the PSR still
        holds (it was +3 dB at phase_init=0, and lower at other phases)."""
        x = xp.asarray(np.random.default_rng(0).standard_normal(4096))
        y = spectral.add_pilot_tone(
            x,
            sampling_rate=100.0,
            frequency=frequency,
            power_ratio_db=-10.0,
            phase_init=phase_init,
        )
        p_tone = float(xp.mean((y - x) ** 2))
        p_sig = float(xp.mean(x**2))
        assert 10 * np.log10(p_tone / p_sig) == pytest.approx(-10.0, abs=1e-6)

    def test_real_tone_without_power_raises(self, xp: Any) -> None:
        x = xp.asarray(np.random.default_rng(0).standard_normal(4096))
        with pytest.raises(ValueError, match="no power"):
            spectral.add_pilot_tone(
                x, sampling_rate=100.0, frequency=49.999, phase_init=np.pi / 2
            )

    def test_peak_location(self, xp: Any) -> None:
        """The injected tone shows up as the dominant spectral peak at the snapped f_p."""
        fs = 100.0
        N = 4096
        f_p = 30.0
        x = self._signal(xp, N=N)
        y = spectral.add_pilot_tone(
            x, sampling_rate=fs, frequency=f_p, power_ratio_db=10.0
        )
        f_actual = spectral.grid_frequency(
            f_p, sampling_rate=fs, num_samples=x.shape[-1]
        )
        freqs = xp.fft.fftfreq(N, d=1.0 / fs)
        k = int(xp.argmax(xp.abs(xp.fft.fft(y))))
        assert abs(float(freqs[k]) - f_actual) < fs / N

    def test_snaps_to_grid(self, xp: Any) -> None:
        """Returned frequency lies exactly on the f_s/N grid, near the request."""
        fs = 100.0
        N = 4096
        df = fs / N
        x = self._signal(xp, N=N)
        f_req = 30.0 + 0.4 * df
        spectral.add_pilot_tone(x, sampling_rate=fs, frequency=f_req)
        f_actual = spectral.grid_frequency(
            f_req, sampling_rate=fs, num_samples=x.shape[-1]
        )
        assert abs(round(f_actual / df) - f_actual / df) < 1e-9
        assert abs(f_actual - f_req) <= df / 2 + 1e-9

    def test_dtype_and_shape_preserved(self, xp: Any) -> None:
        """complex64 stays complex64; SISO/MIMO shapes are preserved."""
        fs = 100.0
        x64 = self._signal(xp).astype(xp.complex64)
        y = spectral.add_pilot_tone(x64, sampling_rate=fs, frequency=30.0)
        assert y.dtype == xp.complex64
        assert y.shape == x64.shape

        mimo = xp.stack([self._signal(xp), 2 * self._signal(xp, seed=1)])
        ym = spectral.add_pilot_tone(mimo, sampling_rate=fs, frequency=30.0)
        assert ym.shape == mimo.shape

    def test_renormalize_preserves_power(self, xp: Any) -> None:
        """renormalize=True restores each channel's original mean power."""
        fs = 100.0
        mimo = xp.stack([self._signal(xp), 2 * self._signal(xp, seed=1)])
        p_in = xp.mean(xp.abs(mimo) ** 2, axis=-1)
        y = spectral.add_pilot_tone(
            mimo,
            sampling_rate=fs,
            frequency=30.0,
            power_ratio_db=-6.0,
            renormalize=True,
        )
        p_out = xp.mean(xp.abs(y) ** 2, axis=-1)
        assert bool(xp.allclose(p_in, p_out, rtol=1e-4))

    def test_invalid_frequency_raises(self, xp: Any) -> None:
        """Tone frequency outside (-fs/2, fs/2) raises ValueError."""
        fs = 100.0
        x = self._signal(xp)
        with pytest.raises(ValueError, match=r"must lie in \(-fs/2, fs/2\)"):
            spectral.add_pilot_tone(x, sampling_rate=fs, frequency=fs)

    def test_scalar_returns_float(self, xp: Any) -> None:
        """Scalar frequency returns a plain float (back-compat), even for MIMO."""
        fs = 100.0
        mimo = xp.stack([self._signal(xp), self._signal(xp, seed=1)])
        spectral.add_pilot_tone(mimo, sampling_rate=fs, frequency=30.0)
        f_actual = spectral.grid_frequency(
            30.0, sampling_rate=fs, num_samples=mimo.shape[-1]
        )
        assert isinstance(f_actual, float)

    def test_per_channel_frequencies(self, xp: Any) -> None:
        """A per-channel list places one distinct tone per channel at its bin."""
        fs = 100.0
        N = 4096
        f_req = [20.0, -35.0]
        mimo = xp.stack([self._signal(xp, N=N), self._signal(xp, N=N, seed=1)])
        y = spectral.add_pilot_tone(
            mimo, sampling_rate=fs, frequency=f_req, power_ratio_db=10.0
        )
        f_actual = spectral.grid_frequency(
            f_req, sampling_rate=fs, num_samples=mimo.shape[-1]
        )
        assert isinstance(f_actual, np.ndarray) and len(f_actual) == 2
        freqs = xp.fft.fftfreq(N, d=1.0 / fs)
        for c in range(2):
            k = int(xp.argmax(xp.abs(xp.fft.fft(y[c]))))
            assert abs(float(freqs[k]) - f_actual[c]) < fs / N
            assert abs(f_actual[c] - f_req[c]) <= fs / N / 2 + 1e-9
        assert f_actual[0] != f_actual[1]

    def test_per_channel_length_mismatch_raises(self, xp: Any) -> None:
        """A per-channel sequence whose length != C raises ValueError."""
        fs = 100.0
        mimo = xp.stack([self._signal(xp), self._signal(xp, seed=1)])
        with pytest.raises(ValueError, match=r"one frequency per channel"):
            spectral.add_pilot_tone(
                mimo, sampling_rate=fs, frequency=[20.0, -30.0, 10.0]
            )

    def test_per_channel_invalid_frequency_raises(self, xp: Any) -> None:
        """An out-of-range entry in a per-channel sequence raises ValueError."""
        fs = 100.0
        mimo = xp.stack([self._signal(xp), self._signal(xp, seed=1)])
        with pytest.raises(ValueError, match=r"must lie in \(-fs/2, fs/2\)"):
            spectral.add_pilot_tone(mimo, sampling_rate=fs, frequency=[20.0, fs])

    def test_per_channel_power_ratio(self, xp: Any) -> None:
        """A per-channel PSR sequence realises a distinct tone power per channel."""
        fs = 100.0
        psr = [-10.0, -20.0]
        mimo = xp.stack([self._signal(xp), self._signal(xp, seed=1)])
        y = spectral.add_pilot_tone(
            mimo, sampling_rate=fs, frequency=[20.0, -35.0], power_ratio_db=psr
        )
        for c in range(2):
            p_sig = float(xp.mean(xp.abs(mimo[c]) ** 2))
            p_tone = float(xp.mean(xp.abs(y[c] - mimo[c]) ** 2))
            assert abs(10 * np.log10(p_tone / p_sig) - psr[c]) < 0.05

    def test_per_channel_power_length_mismatch_raises(self, xp: Any) -> None:
        """A per-channel PSR sequence whose length != C raises ValueError."""
        fs = 100.0
        mimo = xp.stack([self._signal(xp), self._signal(xp, seed=1)])
        with pytest.raises(ValueError, match=r"one PSR per channel"):
            spectral.add_pilot_tone(
                mimo, sampling_rate=fs, frequency=[20.0, -30.0], power_ratio_db=[-10.0]
            )


class TestGridFrequency:
    """grid_frequency is the quantization shift_frequency/add_pilot_tone apply."""

    def test_values(self) -> None:
        assert (
            spectral.grid_frequency(1.03e6, sampling_rate=8e6, num_samples=1000)
            == 1.032e6
        )
        np.testing.assert_allclose(
            spectral.grid_frequency(
                [10.4, -10.6], sampling_rate=100.0, num_samples=100
            ),
            [10.0, -11.0],
        )
        with pytest.raises(ValueError, match="num_samples"):
            spectral.grid_frequency(1.0, sampling_rate=1.0, num_samples=0)

    def test_shift_lands_on_grid_frequency(self, xp: Any) -> None:
        fs, n, f = 1000.0, 1000, 123.4
        out = spectral.shift_frequency(
            xp.ones(n, dtype=xp.complex64), frequency=f, sampling_rate=fs
        )
        expected = spectral.grid_frequency(f, sampling_rate=fs, num_samples=n)
        peak = int(xp.argmax(xp.abs(xp.fft.fft(out))))
        assert peak * fs / n == pytest.approx(expected)

    def test_pilot_tone_lands_on_grid_frequency(self, xp: Any) -> None:
        fs, n, f = 1000.0, 1000, -201.6
        y = spectral.add_pilot_tone(
            xp.zeros(n, dtype=xp.complex64) + 1e-3, sampling_rate=fs, frequency=f
        )
        expected = spectral.grid_frequency(f, sampling_rate=fs, num_samples=n)
        spec = xp.abs(xp.fft.fft(y))
        spec[0] = 0
        peak = int(xp.argmax(spec))
        assert (peak - n if peak > n // 2 else peak) * fs / n == pytest.approx(expected)


def test_empty_samples_raise(xp: Any) -> None:
    """Both spectral estimators name the empty argument (SciPy's own message
    for the spectrogram did not)."""
    empty = xp.zeros(0, dtype=xp.complex64)
    with pytest.raises(ValueError, match="welch_psd.*non-empty"):
        spectral.welch_psd(empty, sampling_rate=1e6)
    with pytest.raises(ValueError, match="spectrogram.*non-empty"):
        spectral.spectrogram(empty, sampling_rate=1e6)
