"""Tests for estimate_linewidth and its methods.

The phase-trajectory methods are checked against a synthetic Wiener phase of
known linewidth with calibrated AWGN, the DSH methods against beats
synthesized from one (``Δφ(t) = φ(t) - φ(t-τ_d)`` on an AOM carrier). Inputs are built on the active backend via the ``xp``
fixture.
"""

import dataclasses
import logging

import numpy as np
import pytest

from commkit import analysis
from commkit.analysis import (
    BetaSeparation,
    DshFmFit,
    DshIncrement,
    DshLorentzian,
    IncrementSlope,
    IncrementSubtract,
)
from commkit.backend import to_device
from commkit.core import Signal
from commkit.impairments import apply_awgn, generate_phase_noise
from commkit.mapping import Constellation
from tests.common.signals import (
    make_dsh_beat,
    make_dual_pol_dsh_beat,
    make_wiener_phase,
)

R = 32e9  # symbol rate (Baud)
T = 1.0 / R
FS = 500e6  # DSH beat sampling rate (Hz)


def _wiener_phase(linewidth, n, seed=0):
    """Discrete Wiener phase walk at the symbol rate (NumPy, float64)."""
    return make_wiener_phase(
        num_symbols=n, linewidth=linewidth, sample_rate=R, seed=seed, dtype=np.float64
    )


class TestLinewidthEstimation:
    """Linewidth estimation via increment slope/subtract and beta separation."""

    def test_increment_slope_awgn_free(self, xp):
        """Lag-slope linewidth must reject AWGN (intercept) and recover Δν."""
        n = 1 << 18
        dnu = 2e6
        phi = _wiener_phase(dnu, n, seed=7)
        rng = np.random.default_rng(8)
        sigma2 = 10 ** (-25 / 10)  # heavy AWGN angle noise
        awgn = rng.normal(0, np.sqrt(sigma2 / 2), n)  # small-angle phase error
        res = analysis.estimate_linewidth(
            xp.asarray(phi + awgn), IncrementSlope(), sampling_rate=R
        )
        assert res.value == pytest.approx(dnu, rel=0.10)
        # The fitted intercept ≈ 2σ_φ² ≈ σ_n² for unit-power QPSK.
        assert res.angle_noise_var == pytest.approx(sigma2, rel=0.30)

    def test_increment_subtract_noise_free(self, xp):
        n = 1 << 18
        dnu = 1.5e6
        phi = _wiener_phase(dnu, n, seed=11)
        res = analysis.estimate_linewidth(
            xp.asarray(phi), IncrementSubtract(noise_var=0.0), sampling_rate=R
        )
        assert res.value == pytest.approx(dnu, rel=0.10)

    def test_beta_separation_floor(self, xp, caplog):
        """The white-FM floor within a fence, at a segment too coarse for the
        β-area: the floor is right and the unresolved area is flagged."""
        n = 1 << 19
        dnu = 1.5e6
        phi = _wiener_phase(dnu, n, seed=13)
        with caplog.at_level(logging.WARNING, logger="commkit"):
            out = analysis.estimate_linewidth(
                xp.asarray(phi),
                BetaSeparation(nperseg=1 << 13, f_min=5e6, f_max=2e8),
                sampling_rate=R,
            )
        assert out.linewidth_floor == pytest.approx(dnu, rel=0.10)
        # f_c = πΔν/(8 ln2) ≈ 0.85 MHz lies below the 5 MHz fence.
        assert "crossover" in caplog.text

    def test_beta_area_recovers_white_fm(self, xp):
        """β-area is exact for white FM when the line crossing f_c is resolved.

        The line is constructed so a flat plateau Δν/π integrated up to
        f_c = πΔν/(8ln2) returns Δν: √(8ln2 · (Δν/π)·f_c) = Δν. Sample slowly
        enough that f_c spans many Welch bins.
        """
        fs, dnu, n = 100e6, 2e5, 1 << 20  # f_c ≈ 113 kHz, bin ≈ 6.1 kHz
        phi = to_device(
            generate_phase_noise(
                num_samples=n, sampling_rate=fs, linewidth=dnu, rng=19
            ),
            "cpu",
        )
        out = analysis.estimate_linewidth(
            xp.asarray(phi),
            BetaSeparation(nperseg=1 << 14, f_max=5e6),
            sampling_rate=fs,
        )
        assert out.value == pytest.approx(dnu, rel=0.15)

    def test_beta_area_region_is_line_gated(self, xp):
        """'above' is the exact integrated region within the band fence:
        where the fitted model exceeds the β-line, or the PSD does at bins
        beyond the fit's spur screen.  The area is reproducible from the
        returned mask alone.
        """
        from scipy.stats import chi2

        fs, n = 100e6, 1 << 19
        phi = to_device(
            generate_phase_noise(
                num_samples=n,
                sampling_rate=fs,
                linewidth=1e5,
                flicker=4e9,
                flicker_f_min=1e3,
                rng=23,
            ),
            "cpu",
        )
        out = analysis.estimate_linewidth(
            xp.asarray(phi),
            BetaSeparation(nperseg=1 << 15, f_max=5e6),
            sampling_rate=fs,
        )
        f, s_f, beta, above = out.frequencies, out.fm_psd, out.beta_line, out.above
        fmin, fmax = out.band
        assert above.dtype == bool and above.shape == f.shape
        band = (f >= fmin) & (f <= fmax)
        model = np.where(band, np.nan_to_num(out.fm_psd_model), 0.0)
        k = out.num_segments
        dof = 2 * k / 1.056
        rejects = s_f > chi2.isf(0.01 / band.sum(), dof) / dof * model
        expected = band & np.where(rejects, s_f > beta, model > beta)
        np.testing.assert_array_equal(above, expected)
        # The reported area is exactly the trapezoid over the masked PSD.
        area = float(np.trapezoid(np.where(above, s_f, 0.0), f))
        assert out.area_hz2 == pytest.approx(area, rel=1e-9)
        assert above.any()

    def test_beta_area_of_white_fm_is_unbiased(self):
        """On Wiener phase noise with about 70 PSD bins below the crossover
        f_c (1 MHz at 1 GS/s, 2^20 samples, default segment), the mean of 16
        records is within 2 % of Δν: the standard deviation of one record
        is 0.025 (measured), so the mean's is 0.006 and 2 % is over three of
        them (measured mean 0.994).  A region taken on the noisy bins keeps
        upward fluctuations near f_c and read 1.032."""
        fs, dnu, n = 1e9, 1e6, 1 << 20
        values = [
            analysis.estimate_linewidth(
                generate_phase_noise(
                    num_samples=n, sampling_rate=fs, linewidth=dnu, rng=seed
                ),
                BetaSeparation(),
                sampling_rate=fs,
            ).value
            / dnu
            for seed in range(16)
        ]
        assert float(np.mean(values)) == pytest.approx(1.0, abs=0.02)

    def test_beta_area_warns_with_few_bins_below_the_crossover(self, caplog):
        """100 kHz at 1 GS/s on 2^20 samples leaves 7 bins below f_c at the
        default segment (spread 0.04 of Δν, measured): the warning names
        them and the segment that gives 10.  At 1 MHz (73 bins) it stays
        quiet."""
        fs, n = 1e9, 1 << 20
        for dnu, warns in ((1e5, True), (1e6, False)):
            phi = generate_phase_noise(
                num_samples=n, sampling_rate=fs, linewidth=dnu, rng=5
            )
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="commkit"):
                analysis.estimate_linewidth(phi, BetaSeparation(), sampling_rate=fs)
            assert ("only 7 PSD bins below" in caplog.text) is warns
            if warns:
                assert "nperseg to 262144" in caplog.text

    def test_beta_floor_models_the_awgn_tail(self, xp, caplog):
        """Unfenced, the floor fit models the AWGN f² tail instead of cutting
        it: it recovers Δν and the angle noise of σ²/2 = 5e-3 rad² per
        sample, over a band reaching Nyquist.  The old plateau median read
        the tail's foot and came out 11 % high at the default segment of a
        32 GBd, 1 MHz, 20 dB trajectory (measured: the fit 0.999 MHz)."""
        n, dnu = 1 << 19, 1.5e6
        phi = _wiener_phase(dnu, n, seed=13)
        rng = np.random.default_rng(8)
        phi = phi + rng.normal(0, np.sqrt(10 ** (-2.0) / 2), n)  # AWGN angle noise
        with caplog.at_level(logging.WARNING, logger="commkit"):
            out = analysis.estimate_linewidth(
                xp.asarray(phi), BetaSeparation(nperseg=1 << 17), sampling_rate=R
            )
        # 3 bins below f_c: the β-area is unresolved and flagged, the floor
        # is what this test reads.
        assert "only 3 PSD bins below" in caplog.text
        assert out.linewidth_floor == pytest.approx(dnu, rel=0.05)
        assert out.angle_noise_var == pytest.approx(10 ** (-2.0) / 2, rel=0.05)
        f_used = out.frequencies[out.used]
        assert float(f_used[-1]) > 0.9 * R / 2

    def test_beta_floor_excludes_a_drift_rise(self, xp, caplog):
        """A slow frequency wander (±20 MHz at 1 MHz) raises S_f by orders of
        magnitude below a few MHz; the unfenced fit starts above it, at the
        plateau's lower edge, and still reads the white-FM floor, while the
        β-area FWHM includes the wander and exceeds it (measured 22 Δν).  The
        wander's bins lie beyond the model's spur screen and count on their
        own value: a region read from the model alone gave 7.7 Δν."""
        n, dnu = 1 << 19, 1.5e6
        t = np.arange(n) / R
        wander = 2 * np.pi * np.cumsum(20e6 * np.sin(2 * np.pi * 1e6 * t)) / R
        phi = _wiener_phase(dnu, n, seed=13) + wander
        with caplog.at_level(logging.WARNING, logger="commkit"):
            out = analysis.estimate_linewidth(
                xp.asarray(phi), BetaSeparation(nperseg=1 << 17), sampling_rate=R
            )
        assert "only 3 PSD bins below" in caplog.text  # the white-FM part
        assert out.linewidth_floor == pytest.approx(dnu, rel=0.10)
        assert float(out.frequencies[out.used][0]) > 1.5e6
        assert out.value > 15 * dnu

    def test_increment_returns_plot_data(self, xp):
        """The returned fit data plots directly: Var(k) fit (slope), point (subtract)."""
        from commkit import plotting

        phi = xp.asarray(_wiener_phase(2e6, 1 << 14, seed=17))
        res = analysis.estimate_linewidth(phi, IncrementSlope(), sampling_rate=R)
        assert res.increment_var.shape == (1, res.lag_s.size)
        plotting.plot_linewidth_estimate(res)
        res = analysis.estimate_linewidth(
            phi, IncrementSubtract(noise_var=0.0), sampling_rate=R
        )
        plotting.plot_linewidth_estimate(res)

    def test_increment_subtract_known_noise(self, xp):
        """Subtracting the known AWGN term recovers Δν under heavy noise.

        Angle noise of variance σ²/2 adds 2·σ²/2 = σ² to the lag-1 increment
        variance, the term ``noise_var=σ²`` removes.
        """
        n, dnu = 1 << 18, 2e6
        sigma2 = 10 ** (-25 / 10)
        phi = _wiener_phase(dnu, n, seed=7)
        phi = phi + np.random.default_rng(8).normal(0, np.sqrt(sigma2 / 2), n)
        res = analysis.estimate_linewidth(
            xp.asarray(phi), IncrementSubtract(noise_var=sigma2), sampling_rate=R
        )
        assert res.value == pytest.approx(dnu, rel=0.10)
        assert res.angle_noise_var == pytest.approx(sigma2)

    def test_increment_subtract_per_channel_noise(self, xp):
        """One noise variance per channel; a count mismatch raises."""
        n, sigma2 = 1 << 17, np.array([10**-2.5, 10**-2.0])
        rng = np.random.default_rng(3)
        phi = np.stack(
            [
                _wiener_phase(2e6, n, seed=s) + rng.normal(0, np.sqrt(v / 2), n)
                for s, v in zip((1, 2), sigma2, strict=True)
            ]
        )
        res = analysis.estimate_linewidth(
            xp.asarray(phi), IncrementSubtract(noise_var=sigma2), sampling_rate=R
        )
        assert res.value == pytest.approx([2e6, 2e6], rel=0.15)
        with pytest.raises(ValueError, match="3 values for 2 channels"):
            analysis.estimate_linewidth(
                xp.asarray(phi),
                IncrementSubtract(noise_var=[1e-3, 1e-3, 1e-3]),
                sampling_rate=R,
            )

    def test_increment_subtract_reference_weights_by_amplitude(self, xp):
        """With ``reference``, the subtracted term is ``σ²·E[1/|d|²]``.

        A 16-QAM symbol ``d`` under complex noise of variance σ² carries angle
        noise of variance ``σ²/(2|d|²)``, so the lag-1 increment gains
        ``σ²/2·(1/|d_k|² + 1/|d_{k+1}|²)``; its mean is the expected term,
        computed here from the unit-power symbols.  The flat correction
        (no ``reference``) subtracts only σ², which leaves the inner rings'
        excess (``E[1/|d|²] ≈ 1.89`` for 16-QAM) in the linewidth: about
        ``0.89σ² / (2πΔνT) ≈ 2.3`` times the true value on top of it.

        At 30 dB the increment variance (``2πΔνT ≈ 3.9e-4`` plus ``1.9e-3``
        of angle noise) is estimated from 2^18 increments to a relative
        standard deviation of about ``sqrt(2/n)·2.3e-3 / 3.9e-4 ≈ 1.6 %``
        of the linewidth (doubled for the lag-1 correlation of the angle
        noise), so 10 % is three standard deviations or more (measured:
        -2.7 % here, a spread of 2.4 % over 20 seeds; the flat correction
        gives 3.2 times the linewidth).
        """
        n, dnu, sigma2 = 1 << 18, 2e6, 10 ** (-30 / 10)
        rng = np.random.default_rng(11)
        points = Constellation.qam(16).points
        d = points[rng.integers(0, 16, n)]
        d = d / np.sqrt(np.mean(np.abs(d) ** 2))
        inv = 1.0 / np.abs(d) ** 2
        phi = _wiener_phase(dnu, n, seed=12) + rng.normal(0, np.sqrt(sigma2 * inv / 2))
        expected = sigma2 * float(np.mean(0.5 * (inv[1:] + inv[:-1])))

        res = analysis.estimate_linewidth(
            xp.asarray(phi),
            IncrementSubtract(noise_var=sigma2, reference=d),
            sampling_rate=R,
        )
        assert res.angle_noise_var == pytest.approx(expected, rel=1e-4)
        assert res.value == pytest.approx(dnu, rel=0.10)
        flat = analysis.estimate_linewidth(
            xp.asarray(phi), IncrementSubtract(noise_var=sigma2), sampling_rate=R
        )
        assert flat.value > 1.5 * dnu


class TestDshLinewidth:
    """DSH linewidth via the FM-PSD, increment and Lorentzian methods."""

    def test_fm_psd(self, xp):
        n, m = 1 << 20, 500
        z, _ = make_dsh_beat(2e6, n, m, 80e6, snr_db=25, seed=4)
        res = analysis.estimate_linewidth(
            xp.asarray(z), DshFmFit(delay=m / FS, nperseg=1 << 14), sampling_rate=FS
        )
        assert res.value == pytest.approx(2e6, rel=0.05)
        # Segments much longer than the delay resolve the fringes: notch bins
        # are masked and NaN in the displayed PSD.
        k1 = int(np.argmin(np.abs(res.frequencies - FS / m)))
        assert not res.valid[k1]
        assert np.isnan(res.fm_psd[k1])
        # The fit spans many lobes, and the 'used' mask reproduces the
        # reported band extent.
        assert res.band[1] > FS / m
        f_used = res.frequencies[res.used]
        assert res.band == (float(f_used[0]), float(f_used[-1]))

    def test_fm_psd_real_beat_reports_only_its_support(self, xp):
        """A real beat at 80 MHz sampled at 500 MS/s carries FM sidebands out
        to 80 MHz only (the distance to DC); the PSD and the model are NaN
        beyond, where the analytic signal has no support and the bins read
        several times low (measured below 100 MHz: 0.4 of the plateau)."""
        n, m = 1 << 20, 500
        z, _ = make_dsh_beat(2e6, n, m, 80e6, snr_db=25, seed=4)
        res = analysis.estimate_linewidth(
            xp.asarray(np.real(z)), DshFmFit(delay=m / FS), sampling_rate=FS
        )
        beyond = res.frequencies > 80e6 * 1.001
        assert not res.valid[beyond].any()
        assert np.isnan(res.fm_psd[beyond]).all()
        assert np.isnan(res.fm_psd_model[beyond]).all()
        assert res.valid[(res.frequencies > 0) & (res.frequencies < 70e6)].all()

    def test_fm_psd_flicker_is_modeled(self, xp):
        """A flicker corner inside the band neither biases the white-FM level
        nor goes unreported: the fit carries an h_-1/f term."""
        dnu, n, m = 2e5, 1 << 21, 2450  # τ_d = 4.9 µs, corner ≈ 63 kHz
        phi = to_device(
            generate_phase_noise(
                num_samples=n + m,
                sampling_rate=FS,
                linewidth=dnu,
                flicker=4e9,
                flicker_f_min=1e3,
                rng=45,
            ),
            "cpu",
        )
        z, _ = analysis.dsh_beat(phi, sampling_rate=FS, delay=m / FS, f_shift=80e6)
        z = xp.asarray(apply_awgn(z, sps=1, esn0_db=25, rng=145))
        res = analysis.estimate_linewidth(
            z, DshFmFit(delay=m / FS, f_shift=80e6), sampling_rate=FS
        )
        assert res.value == pytest.approx(dnu, rel=0.03)
        assert 1e9 < res.flicker < 8e9

    def test_fm_psd_unbiased_with_few_segments(self, xp):
        """Two Welch segments: the Whittle fit keeps its mean, where a median
        floor reads the skewed χ²₄ low."""
        dnu, n, m = 2e5, 1 << 20, 30000
        values = []
        for seed in range(4):
            z, _ = make_dsh_beat(dnu, n, m, 80e6, snr_db=25, seed=20 + seed)
            res = analysis.estimate_linewidth(
                xp.asarray(z),
                DshFmFit(delay=m / FS, f_shift=80e6, nperseg=1 << 19),
                sampling_rate=FS,
            )
            assert res.num_segments <= 3
            values.append(res.value)
        assert np.mean(values) == pytest.approx(dnu, rel=0.02)

    def test_fm_psd_default_segments_ignore_delay_error(self, xp):
        """Segments within the delay see the flat response 2: a 1 % delay
        error leaves the estimate unchanged."""
        n, m = 1 << 20, 6000
        z, _ = make_dsh_beat(2e5, n, m, 80e6, snr_db=25, seed=30)
        z = xp.asarray(z)
        exact = analysis.estimate_linewidth(
            z, DshFmFit(delay=m / FS, f_shift=80e6), sampling_rate=FS
        )
        off = analysis.estimate_linewidth(
            z, DshFmFit(delay=1.01 * m / FS, f_shift=80e6), sampling_rate=FS
        )
        assert off.value == exact.value
        assert exact.value == pytest.approx(2e5, rel=0.02)
        assert np.all(exact.valid)

    def test_fm_psd_reports_detection_noise(self, xp):
        """The noise term is the angle-noise variance per sample: N0/2 for a
        unit beat at Es/N0."""
        n, m, snr_db = 1 << 20, 6000, 20
        z, _ = make_dsh_beat(2e5, n, m, 80e6, snr_db=snr_db, seed=31)
        res = analysis.estimate_linewidth(
            xp.asarray(z), DshFmFit(delay=m / FS, f_shift=80e6), sampling_rate=FS
        )
        assert res.angle_noise_var == pytest.approx(0.5 * 10 ** (-snr_db / 10), rel=0.1)
        assert res.value == pytest.approx(2e5, rel=0.03)

    def test_fm_psd_screens_spurs(self, xp):
        """A strong FM tone (an RF spur on the beat) is screened out of the
        fit instead of raising the floor."""
        n, m = 1 << 20, 6000
        z, _ = make_dsh_beat(2e5, n, m, 80e6, snr_db=25, seed=32)
        t = np.arange(z.shape[-1]) / FS
        f_spur = 37e6
        z = z * np.exp(1j * 0.05 * np.sin(2 * np.pi * f_spur * t))
        res = analysis.estimate_linewidth(
            xp.asarray(z), DshFmFit(delay=m / FS, f_shift=80e6), sampling_rate=FS
        )
        k = int(np.argmin(np.abs(res.frequencies - f_spur)))
        assert not res.used[k]
        assert res.value == pytest.approx(2e5, rel=0.03)

    def test_fm_psd_real_capture_band_capped(self, xp):
        """Real (single-PD) captures: the fit band stops at min(f_aom, nyq - f_aom).

        Beyond the receiver's FM detection bandwidth the Hilbert-derived beat has
        no sideband support and the PSD reads fake-low.  Includes a realistic
        delay-calibration error.
        """
        dnu, m, f_aom = 2e5, 2450, 80e6  # τ_d = 4.9 µs true
        phi = to_device(
            generate_phase_noise(
                num_samples=(1 << 20) + m, sampling_rate=FS, linewidth=dnu, rng=42
            ),
            "cpu",
        )
        z, _ = analysis.dsh_beat(phi, sampling_rate=FS, delay=m / FS, f_shift=f_aom)
        beat = apply_awgn(z, sps=1, esn0_db=25, rng=1).real
        tau_cal = 4.8978e-6  # -0.05 % delay-calibration error
        res = analysis.estimate_linewidth(
            xp.asarray(beat), DshFmFit(delay=tau_cal, f_shift=f_aom), sampling_rate=FS
        )
        assert res.band[1] <= min(f_aom, FS / 2 - f_aom)
        assert res.value == pytest.approx(dnu, rel=0.03)

    def test_fm_psd_manual_fence_is_literal(self, xp):
        """Explicit f_min/f_max bypass auto detection: the band is the fence."""
        n, m = 1 << 20, 500
        z, _ = make_dsh_beat(2e6, n, m, 80e6, snr_db=25, seed=4)
        res = analysis.estimate_linewidth(
            xp.asarray(z),
            DshFmFit(delay=m / FS, f_shift=80e6, nperseg=1 << 14, f_max=FS / m),
            sampling_rate=FS,
        )
        f_used = res.frequencies[res.used]
        assert float(f_used[-1]) <= FS / m
        assert res.value == pytest.approx(2e6, rel=0.2)

    def test_fm_psd_coherent_regime(self, xp):
        """Short delay (τ_d ≪ τ_c): the discriminator regime, Lorentzian invalid."""
        n, m = 1 << 20, 500
        z, _ = make_dsh_beat(50e3, n, m, 80e6, snr_db=None, seed=5)
        res = analysis.estimate_linewidth(
            xp.asarray(z), DshFmFit(delay=m / FS, nperseg=1 << 14), sampling_rate=FS
        )
        assert np.pi * 50e3 * (m / FS) < 1.0  # deeply coherent
        assert res.value == pytest.approx(50e3, rel=0.05)

    def test_increment_awgn_immune(self, xp):
        n, m = 1 << 20, 500
        z, _ = make_dsh_beat(2e6, n, m, 80e6, snr_db=20, seed=6)
        res = analysis.estimate_linewidth(
            xp.asarray(z), DshIncrement(delay=m / FS), sampling_rate=FS
        )
        assert res.value == pytest.approx(2e6, rel=0.15)
        assert res.delta_phi_var == pytest.approx(2.0 * np.pi * 2e6 * m / FS, rel=0.2)

    @pytest.mark.allow_warnings
    def test_lorentzian_incoherent(self, xp):
        n, m = 1 << 20, 2000  # τ_d = 4 µs, τ_d/τ_c ≈ 63
        dnu = 5e6
        z, _ = make_dsh_beat(dnu, n, m, 80e6, snr_db=30, seed=7)
        res = analysis.estimate_linewidth(
            xp.asarray(z), DshLorentzian(delay=m / FS), sampling_rate=FS
        )
        assert res.value == pytest.approx(dnu, rel=0.20)
        assert res.linewidth_3db == pytest.approx(dnu, rel=0.20)
        # Pure white FM -> Lorentzian wings: W₂₀/W₃ ≈ √99.
        assert res.lineshape_ratio == pytest.approx(np.sqrt(99.0), rel=0.25)
        assert res.coherence_factor > 6.0
        assert res.peak_frequency == pytest.approx(80e6, abs=5e5)

    def test_mimo_channels(self, xp):
        n, m = 1 << 19, 500
        z0, _ = make_dsh_beat(1e6, n, m, 80e6, snr_db=None, seed=8)
        z1, _ = make_dsh_beat(3e6, n, m, 80e6, snr_db=None, seed=9)
        z = np.stack([z0, z1])
        res = analysis.estimate_linewidth(
            xp.asarray(z), DshIncrement(delay=m / FS, f_shift=80e6), sampling_rate=FS
        )
        assert res.value.shape == (2,)
        assert res.value[0] == pytest.approx(1e6, rel=0.2)
        assert res.value[1] == pytest.approx(3e6, rel=0.2)

    def test_delay_below_one_sample_raises(self, xp):
        z, _ = make_dsh_beat(1e6, 1 << 12, 100, 80e6, seed=10)
        with pytest.raises(ValueError, match="unresolvable"):
            analysis.estimate_linewidth(
                xp.asarray(z), DshFmFit(delay=0.1 / FS), sampling_rate=FS
            )

    @pytest.mark.allow_warnings
    def test_results_plot_directly(self, xp):
        """Every method returns the data its diagnostic plot needs."""
        from commkit import plotting

        n, m = 1 << 16, 200
        z, _ = make_dsh_beat(2e6, n, m, 80e6, snr_db=25, seed=12)
        z = xp.asarray(z)
        fm = analysis.estimate_linewidth(z, DshFmFit(delay=m / FS), sampling_rate=FS)
        plotting.plot_linewidth_estimate(fm)
        inc = analysis.estimate_linewidth(
            z, DshIncrement(delay=m / FS), sampling_rate=FS
        )
        plotting.plot_linewidth_estimate(inc)
        lor = analysis.estimate_linewidth(
            z, DshLorentzian(delay=m / FS), sampling_rate=FS
        )
        plotting.plot_linewidth_estimate(lor)

    def test_signal_input(self, xp):
        n, m = 1 << 18, 500
        z, _ = make_dsh_beat(2e6, n, m, 80e6, snr_db=25, seed=4)
        sig = Signal(samples=xp.asarray(z), sampling_rate=FS, symbol_rate=FS)
        method = DshFmFit(delay=m / FS, nperseg=1 << 13)
        res_sig = analysis.estimate_linewidth(sig, method)
        res_arr = analysis.estimate_linewidth(xp.asarray(z), method, sampling_rate=FS)
        assert res_sig.value == pytest.approx(res_arr.value)

    def test_conflicting_sampling_rate_raises(self, xp):
        """sampling_rate is a property: a value that disagrees with the Signal raises."""
        z, _ = make_dsh_beat(2e6, 1 << 12, 50, 80e6, snr_db=None, seed=1)
        sig = Signal(samples=xp.asarray(z), sampling_rate=FS, symbol_rate=FS)
        with pytest.raises(ValueError, match="conflicts"):
            analysis.estimate_linewidth(
                sig, DshFmFit(delay=50 / FS), sampling_rate=FS / 2
            )


class TestPolarizationDiversity:
    """combine_polarizations=True: no fading, one estimate per beat."""

    @pytest.mark.parametrize("snr_db", [25, 12])
    def test_fm_psd_survives_fading(self, xp, snr_db):
        z, _ = make_dual_pol_dsh_beat(snr_db=snr_db, num_samples=1 << 20, seed=3)
        z = xp.asarray(z)
        method = DshFmFit(delay=2450 / FS, f_shift=80e6)
        combined = analysis.estimate_linewidth(
            z,
            DshFmFit(delay=2450 / FS, f_shift=80e6, combine_polarizations=True),
            sampling_rate=FS,
        )
        one_pol = analysis.estimate_linewidth(z[0], method, sampling_rate=FS)
        assert isinstance(combined.value, float)
        assert combined.value == pytest.approx(2e5, rel=0.03)
        assert one_pol.value > 5 * 2e5  # the fades are pure noise

    def test_real_photodiodes(self, xp):
        """One photodiode per polarization: Hilbert per channel, then combine."""
        z, _ = make_dual_pol_dsh_beat(snr_db=25, num_samples=1 << 20, seed=4)
        res = analysis.estimate_linewidth(
            xp.asarray(z.real),
            DshFmFit(delay=2450 / FS, f_shift=80e6, combine_polarizations=True),
            sampling_rate=FS,
        )
        assert res.value == pytest.approx(2e5, rel=0.03)

    def test_increment_and_lorentzian_accept_it(self, xp):
        z, _ = make_dual_pol_dsh_beat(
            linewidth=2e6, snr_db=25, num_samples=1 << 20, delay_samples=2000, seed=5
        )
        z = xp.asarray(z)
        inc = analysis.estimate_linewidth(
            z,
            DshIncrement(delay=2000 / FS, f_shift=80e6, combine_polarizations=True),
            sampling_rate=FS,
        )
        lor = analysis.estimate_linewidth(
            z,
            DshLorentzian(delay=2000 / FS, combine_polarizations=True),
            sampling_rate=FS,
        )
        assert inc.value == pytest.approx(2e6, rel=0.1)
        assert lor.value == pytest.approx(2e6, rel=0.2)


class TestLinewidthEdgeCases:
    """Empty spectral bins and records too short for the requested lags."""

    def test_lorentzian_width_across_empty_bins(self):
        """A crossing into an empty (zero) bin lands on its above-threshold
        neighbor, the limit of the log interpolation; log 0 gave
        inf / inf = NaN."""
        from commkit.analysis.linewidth.dsh import _lorentzian_widths

        f = np.arange(11.0)
        p = np.array([0, 0, 0, 1, 50, 100, 50, 1, 0, 0, 0], dtype=float)
        # -30 dB: crossings between the empty bins 2, 8 and the bins 3, 7.
        assert _lorentzian_widths(f, p, 1000.0) == 4.0
        # -6 dB: the occupied neighbors still interpolate in log-power.
        frac = np.log(25.0) / np.log(50.0)
        expected = (7.0 - frac) - (3.0 + frac)
        assert _lorentzian_widths(f, p, 4.0) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize(
        ("method", "n"),
        [
            (IncrementSlope(lags=(1, 2, 8)), 8),  # no increment at lag 8
            (IncrementSlope(edge_trim=4), 10),  # 2 samples after trimming
            (IncrementSubtract(edge_trim=5), 11),  # 1 sample after trimming
        ],
        ids=["lag-beyond-record", "slope-over-trimmed", "subtract-over-trimmed"],
    )
    def test_short_phase_records_raise(self, xp, method, n):
        """Records too short for the lags or the trim raise instead of
        returning the variance of no increments (NaN)."""
        phi = xp.asarray(_wiener_phase(1e6, n, seed=1))
        with pytest.raises(ValueError, match="samples"):
            analysis.estimate_linewidth(phi, method, sampling_rate=R)

    def test_short_dsh_record_raises(self, xp):
        """DshIncrement on a differential phase shorter than its largest lag."""
        z, _ = make_dsh_beat(1e6, 64, 50, 80e6, seed=2)
        method = DshIncrement(delay=200 / FS, f_shift=80e6, lags=(10, 100))
        with pytest.raises(ValueError, match="samples"):
            analysis.estimate_linewidth(xp.asarray(z), method, sampling_rate=FS)


class TestEstimateLinewidthContract:
    """Dispatch, input kinds and method validation."""

    def test_result_is_frozen_and_names_its_method(self, xp):
        method = IncrementSlope(lags=(1, 2, 3))
        phi = xp.asarray(_wiener_phase(1e6, 1 << 12, seed=1))
        res = analysis.estimate_linewidth(phi, method, sampling_rate=R)
        assert isinstance(res, analysis.LinewidthEstimate)
        assert res.method is method
        assert isinstance(res, analysis.IncrementSlopeEstimate)
        assert not hasattr(res, "frequencies")  # other methods' fields
        with pytest.raises(AttributeError):
            res.value = 0.0  # type: ignore[misc]

    @pytest.mark.allow_warnings
    @pytest.mark.parametrize(
        "method",
        [
            IncrementSlope(),
            IncrementSubtract(),
            BetaSeparation(nperseg=1024),
            DshIncrement(delay=500 / FS, f_shift=80e6),
            DshFmFit(delay=500 / FS, f_shift=80e6),
            DshLorentzian(delay=500 / FS),
        ],
        ids=lambda m: type(m).__name__,
    )
    def test_one_channel_reports_an_array(self, xp, method):
        """(N,) input reports floats; (1, N) input reports (1,) arrays, as
        every (C, N) input does (they used to collapse to floats)."""
        if isinstance(method, (DshIncrement, DshFmFit, DshLorentzian)):
            x, _ = make_dsh_beat(2e6, 1 << 16, 500, 80e6, snr_db=None, seed=1)
            fs = FS
        else:
            x, fs = _wiener_phase(1e6, 1 << 14, seed=1), R
        flat = analysis.estimate_linewidth(xp.asarray(x), method, sampling_rate=fs)
        row = analysis.estimate_linewidth(
            xp.asarray(x[None, :]), method, sampling_rate=fs
        )
        assert isinstance(flat.value, float)
        assert isinstance(row.value, np.ndarray) and row.value.shape == (1,)
        assert row.value[0] == pytest.approx(flat.value, rel=1e-6)

    @pytest.mark.allow_warnings
    @pytest.mark.parametrize(
        ("method", "result"),
        [
            (IncrementSlope(), "IncrementSlopeEstimate"),
            (IncrementSubtract(), "IncrementEstimate"),
            (BetaSeparation(nperseg=1024), "BetaSeparationEstimate"),
            (DshIncrement(delay=500 / FS, f_shift=80e6), "DshIncrementEstimate"),
            (DshFmFit(delay=500 / FS, f_shift=80e6), "DshFmFitEstimate"),
            (DshLorentzian(delay=500 / FS), "DshLorentzianEstimate"),
        ],
        ids=lambda m: type(m).__name__ if not isinstance(m, str) else m,
    )
    def test_each_method_returns_its_subclass(self, xp, method, result):
        """The result holds exactly its method's fields: its own class, no
        field of the other families."""
        if isinstance(method, (DshIncrement, DshFmFit, DshLorentzian)):
            x, _ = make_dsh_beat(2e6, 1 << 16, 500, 80e6, snr_db=None, seed=1)
            fs = FS
        else:
            x, fs = _wiener_phase(1e6, 1 << 14, seed=1), R
        res = analysis.estimate_linewidth(xp.asarray(x), method, sampling_rate=fs)
        assert type(res) is getattr(analysis, result)
        fields = {f.name for f in dataclasses.fields(res)}
        for other in ("fm_psd", "increment_var", "psd", "beta_line", "slope", "lags"):
            assert (other in fields) == hasattr(res, other)
        assert all(getattr(res, f) is not None for f in fields)

    def test_unknown_method_raises(self, xp):
        with pytest.raises(TypeError, match="IncrementSlope"):
            analysis.estimate_linewidth(xp.zeros(64), "slope", sampling_rate=R)

    def test_phase_methods_reject_complex_input(self, xp):
        """A beat record passed to a phase method raises instead of guessing."""
        z = xp.ones(1024, dtype=xp.complex128)
        for method in (IncrementSlope(), IncrementSubtract(), BetaSeparation()):
            with pytest.raises(ValueError, match="real phase trajectory"):
                analysis.estimate_linewidth(z, method, sampling_rate=R)

    @pytest.mark.parametrize(
        "method",
        [DshIncrement(delay=500 / FS, f_shift=80e6), DshLorentzian(delay=500 / FS)],
    )
    def test_phase_trajectory_to_dsh_method_warns(self, xp, caplog, method):
        """A real phase trajectory cannot be told from a beat by type; its
        power near DC flags it, with and without a known carrier."""
        phi = to_device(
            generate_phase_noise(
                num_samples=1 << 16, sampling_rate=FS, linewidth=2e6, rng=3
            ),
            "cpu",
        )
        with caplog.at_level("WARNING", logger="commkit"):
            analysis.estimate_linewidth(xp.asarray(phi), method, sampling_rate=FS)
        assert "looks like a phase trajectory" in caplog.text

    @pytest.mark.parametrize("f_shift", [None, 80e6])
    @pytest.mark.parametrize(
        ("cutoff", "order", "white"),
        [(5e5, 4, 0.0), (2.5e6, 8, 0.0), (2.5e7, 2, 0.0), (5e6, 4, 0.1)],
        ids=["slow", "sharp", "wide", "white-dominated"],
    )
    def test_drift_removed_residual_warns(
        self, xp, caplog, f_shift, cutoff, order, white
    ):
        """A drift-removed phase residual is high-passed, so it has little
        power near DC; it has no beat line either: above its peak it falls
        only as 1/f^2, and white measurement noise is flat."""
        phi = to_device(
            generate_phase_noise(
                num_samples=1 << 16, sampling_rate=FS, linewidth=1e5, rng=3
            ),
            "cpu",
        )
        phi = phi + white * np.random.default_rng(5).standard_normal(phi.size)
        _, residual = analysis.separate_drift_phase_noise(
            phi, sampling_rate=FS, cutoff=cutoff, order=order
        )
        with caplog.at_level("WARNING", logger="commkit"):
            analysis.estimate_linewidth(
                xp.asarray(residual),
                DshIncrement(delay=500 / FS, f_shift=f_shift),
                sampling_rate=FS,
            )
        assert "looks like a phase trajectory" in caplog.text

    def test_unmeasurable_beat_warns(self, xp, caplog):
        """A line too weak and wide for its carrier (20 MHz FWHM at -5 dB
        SNR) gives no usable estimate (about 9x off here) and is flagged."""
        z, _ = make_dsh_beat(10e6, 1 << 16, 500, 200e6, snr_db=-5.0, seed=1)
        with caplog.at_level("WARNING", logger="commkit"):
            analysis.estimate_linewidth(
                xp.asarray(z.real),
                DshIncrement(delay=500 / FS, f_shift=200e6),
                sampling_rate=FS,
            )
        assert "no DSH beat line" in caplog.text

    @pytest.mark.parametrize(
        ("linewidth", "f_shift", "snr_db", "offset", "real"),
        [
            (2e6, 80e6, 0.0, 0.0, True),  # low SNR
            (2e6, None, 25.0, 3.0, True),  # strong DC offset, carrier unknown
            (2e6, None, 10.0, 0.0, True),
            (2e6, 80e6, 25.0, 0.0, False),  # IQ capture
            (1e4, 10e6, -5.0, 0.0, True),  # narrow line, low carrier
            (1e6, 200e6, -5.0, 0.0, True),  # near Nyquist
        ],
    )
    def test_beats_do_not_warn(
        self, xp, caplog, linewidth, f_shift, snr_db, offset, real
    ):
        carrier = 80e6 if f_shift is None else f_shift
        z, _ = make_dsh_beat(linewidth, 1 << 16, 500, carrier, snr_db=snr_db, seed=2)
        z = (z.real if real else z) + offset
        with caplog.at_level("WARNING", logger="commkit"):
            analysis.estimate_linewidth(
                xp.asarray(z),
                DshIncrement(delay=500 / FS, f_shift=f_shift),
                sampling_rate=FS,
            )
        assert "phase trajectory" not in caplog.text

    def test_array_needs_sampling_rate(self, xp):
        with pytest.raises(ValueError, match="sampling_rate"):
            analysis.estimate_linewidth(xp.zeros(64), IncrementSlope())

    @pytest.mark.parametrize(
        ("build", "match"),
        [
            (lambda: IncrementSlope(lags=(1, 1, 0)), "two distinct lags"),
            (lambda: IncrementSlope(edge_trim=-1), "edge_trim"),
            (lambda: IncrementSubtract(noise_var=-1.0), "noise_var"),
            (lambda: BetaSeparation(f_min=2e6, f_max=1e6), "f_min"),
            (lambda: BetaSeparation(nperseg=1), "nperseg"),
            (lambda: DshFmFit(delay=0.0), "delay must be > 0"),
            (
                lambda: DshIncrement(delay=1e-6, lags=(0, 5)),
                "lags must be an integer >= 1",
            ),
            (lambda: DshIncrement(delay=1e-6, lags=(5, 5)), "two distinct"),
            (lambda: DshLorentzian(delay=-1e-6), "delay must be > 0"),
            (lambda: DshLorentzian(delay=1e-6, level_db=0.0), "level_db"),
        ],
    )
    def test_invalid_methods_raise_on_construction(self, build, match):
        with pytest.raises(ValueError, match=match):
            build()

    def test_subtract_arrays_are_read_only(self):
        method = IncrementSubtract(noise_var=[1e-3, 2e-3], reference=np.ones(8))
        assert not method.noise_var.flags.writeable
        assert not method.reference.flags.writeable
