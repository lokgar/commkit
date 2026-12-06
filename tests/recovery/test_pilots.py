"""Pilot-aided and pilot-tone carrier phase / frequency recovery."""

import numpy as np
import pytest

from commkit import generate, recovery, spectral
from commkit.backend import to_device
from commkit.core import Signal
from commkit.filtering import RRC
from commkit.impairments import apply_awgn
from commkit.mapping import Constellation
from tests.common import scoring
from tests.common.conversions import device_of, to_numpy
from tests.common.metrics import calc_rms_phase_error
from tests.common.signals import apply_phase_ramp

FS = 1e6  # 1 MHz sampling rate, common to all tests
SNR_DB = 30  # generous SNR so numerical algorithms converge reliably

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _apply_phase_ramp(xp, samples, phase_per_sample):
    return apply_phase_ramp(samples, phase_per_sample, xp=xp)


def _rms_phase_error(xp, phase_est, phase_true):
    return calc_rms_phase_error(phase_est, phase_true, xp=xp)


# -----------------------------------------------------------------------------
# Test Classes
# -----------------------------------------------------------------------------


class TestCprPilots:
    def _pilot_setup(
        self, xp, n_symbols=512, pilot_period=16, phase_per_sym=0.001, seed=0
    ):
        """Return (noisy+rotated samples, pilot_indices, pilot_values, true_phase)."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=n_symbols,
            symbol_rate=FS,
            sps=1,
            pulse=RRC(0.35),
            rng=seed,
        ).to(device_of(xp))
        # Save ideal symbols before adding noise
        ideal_symbols = xp.asarray(sig.samples.copy())
        sig = sig.replace(
            samples=apply_awgn(sig.samples, esn0_db=SNR_DB, sps=1, rng=seed)
        )
        # Apply a slow linear phase ramp on top of noise
        sig = sig.replace(samples=apply_phase_ramp(sig.samples, phase_per_sym, xp=xp))

        pilot_indices = np.arange(0, n_symbols, pilot_period)
        # Known pilot values = noiseless, unrotated symbols at pilot positions
        pilot_values = ideal_symbols[pilot_indices]
        true_phase = phase_per_sym * xp.arange(n_symbols, dtype=xp.float64)

        return sig.samples, pilot_indices, pilot_values, true_phase

    @pytest.mark.parametrize("pilot_period", [8, 16, 32])
    def test_phase_residual(self, xp, pilot_period):
        """Pilot CPR: RMS residual < 0.05 rad for a linear phase ramp."""
        samples, pilot_indices, pilot_values, true_phase = self._pilot_setup(
            xp, n_symbols=512, pilot_period=pilot_period, phase_per_sym=0.001
        )
        phase_est = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotInterpolation(indices=pilot_indices, values=pilot_values),
        ).value
        err = calc_rms_phase_error(phase_est, true_phase, xp=xp)
        assert err < 0.05

    def test_large_phase_unwrap(self, xp):
        """Pilot CPR: unwrapping handles cumulative phase > 2π correctly."""
        n_symbols = 512
        # Phase ramp of 4π total (spans two full cycles)
        phase_per_sym = 4 * np.pi / n_symbols
        samples, pilot_indices, pilot_values, true_phase = self._pilot_setup(
            xp, n_symbols=n_symbols, pilot_period=8, phase_per_sym=phase_per_sym
        )
        phase_est = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotInterpolation(indices=pilot_indices, values=pilot_values),
        ).value
        err = _rms_phase_error(xp, phase_est, true_phase)
        assert err < 0.1  # relaxed tolerance for large phase

    @pytest.mark.parametrize("interpolation", ["linear", "cubic"])
    def test_interpolation_tracks_the_ramp(self, xp, interpolation):
        """Between pilots (every 16 symbols) the estimate follows the true
        phase ramp to within 1.5x the per-pilot phase noise
        ``sqrt(mean(N0 / (2|p|²)))`` = 0.034 rad (interpolating noisy pilots
        gives about that, a cubic spline up to 1.3x); the uncorrected ramp
        is off by 0.3 rad RMS."""
        samples, idx, values, truth = self._pilot_setup(xp)
        phase = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotInterpolation(
                indices=idx, values=values, interpolation=interpolation
            ),
        ).value
        p = to_numpy(values)
        sigma_p = np.sqrt(np.mean(10 ** (-SNR_DB / 10) / (2 * np.abs(p) ** 2)))
        assert scoring.phase_rms(phase, truth) < 1.5 * sigma_p

    def test_invalid_interpolation_raises(self, xp):
        """Unknown interpolation method raises ValueError."""
        samples, pilot_indices, pilot_values, _ = self._pilot_setup(xp)
        with pytest.raises(ValueError, match="Unknown interpolation method"):
            recovery.estimate_carrier_phase(
                samples,
                recovery.PilotInterpolation(
                    indices=pilot_indices,
                    values=pilot_values,
                    interpolation="spline_42",
                ),
            )


class TestCprPilotTone:
    """Pilot-tone CPR on an oversampled RRC waveform with a guard-band tone."""

    SPS = 8
    BETA = 0.1  # RRC roll-off -> data edge at (1+β)/2 · Rs
    F_TONE = 2.0e6  # guard band: > (1.1/2)·Rs (=0.55 MHz) + B, and < fs/2 (=4 MHz)
    BW = 0.3e6  # extraction half-width B
    EDGE = 600  # trim FFT-window edge ringing before comparing

    def _setup(
        self,
        xp,
        n_symbols=2000,
        df=0.0,
        linewidth=0.0,
        psr_db=-12.0,
        num_channels=1,
        seed=7,
    ):
        """Return (samples, fs, true_common_phase) for a tone-bearing waveform.

        The common phase = frequency-offset ramp + Wiener phase noise is applied
        *after* the tone, so the tone carries exactly the phase to be recovered.
        """
        fs = self.SPS * FS  # symbol rate = FS
        sig = generate(
            Constellation.qam(16),
            num_symbols=n_symbols,
            symbol_rate=FS,
            sps=self.SPS,
            pulse=RRC(self.BETA),
            num_channels=num_channels,
            rng=seed,
        )
        samples = xp.asarray(sig.samples)
        samples = spectral.add_pilot_tone(
            samples, sampling_rate=fs, frequency=self.F_TONE, power_ratio_db=psr_db
        )

        N = samples.shape[-1]
        n = xp.arange(N, dtype=xp.float64)
        if linewidth > 0.0:
            rng = xp.random.RandomState(seed)
            incr = rng.normal(0.0, float(np.sqrt(2 * np.pi * linewidth / fs)), N)
            pn = xp.cumsum(incr)
        else:
            pn = xp.zeros(N, dtype=xp.float64)
        common = 2 * np.pi * df * n / fs + pn  # (N,) float64
        samples = samples * xp.exp(1j * common).astype(samples.dtype)
        return samples, fs, common

    def _interior_rms(self, xp, phase_est, common):
        g = slice(self.EDGE, -self.EDGE)
        return _rms_phase_error(xp, phase_est[..., g], common[..., g])

    @pytest.mark.parametrize("df", [0.0, 0.05e6, 0.1e6])
    def test_phase_residual_foe(self, xp, df):
        """Recovers a frequency-offset ramp (< B) to < 0.1 rad RMS."""
        samples, fs, common = self._setup(xp, df=df)
        est = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(frequency=self.F_TONE, bandwidth=self.BW),
            sampling_rate=fs,
        )
        assert isinstance(est, recovery.PilotToneEstimate)
        assert self._interior_rms(xp, est.value, common) < 0.1

    def test_phase_residual_foe_and_phase_noise(self, xp):
        """Recovers joint frequency offset + Wiener phase noise."""
        samples, fs, common = self._setup(xp, df=0.05e6, linewidth=5e3)
        theta = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(frequency=self.F_TONE, bandwidth=self.BW),
            sampling_rate=fs,
        ).value
        assert self._interior_rms(xp, theta, common) < 0.15

    @pytest.mark.parametrize(
        "window", ["tukey", ("tukey", 0.3), "boxcar", ("gaussian", 250), "hann"]
    )
    def test_window_options(self, xp, window):
        """Any scipy.get_window spec tracks the common phase to < 0.12 rad RMS."""
        samples, fs, common = self._setup(xp, df=0.05e6)
        theta = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(frequency=self.F_TONE, bandwidth=self.BW, window=window),
            sampling_rate=fs,
        ).value
        assert self._interior_rms(xp, theta, common) < 0.12

    def test_joint_rows_identical(self, xp):
        """joint_channels broadcasts a single trajectory to all rows."""
        samples, fs, _ = self._setup(xp, num_channels=2, df=0.05e6)
        theta = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(
                frequency=self.F_TONE, bandwidth=self.BW, joint_channels=True
            ),
            sampling_rate=fs,
        ).value
        assert bool(xp.allclose(theta[0], theta[1]))

    def test_remove_frequency_offset_false_leaves_pure_pn(self, xp):
        """With FOE removal off, the estimate matches the detrended common phase."""
        samples, fs, common = self._setup(xp, df=0.08e6, linewidth=5e3)
        theta = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(
                frequency=self.F_TONE, bandwidth=self.BW, remove_frequency_offset=False
            ),
            sampling_rate=fs,
        ).value
        N = samples.shape[-1]
        n = np.arange(N, dtype=np.float64)
        common_np = to_numpy(common)
        common_detrended = common_np - np.polyval(np.polyfit(n, common_np, 1), n)
        theta_np = to_numpy(theta)
        g = slice(self.EDGE, -self.EDGE)
        err = theta_np[g] - common_detrended[g]
        err -= err.mean()
        assert float(np.sqrt(np.mean(err**2))) < 0.15

    def test_refine_relocates_large_offset(self, xp):
        """An offset > B is tracked when the search band covers the shifted tone."""
        # df = 0.6 MHz exceeds B = 0.3 MHz: a window centred at nominal would miss
        # the tone, but refine + a wide search band relocates it.
        samples, fs, common = self._setup(xp, df=0.6e6)
        theta = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(
                frequency=self.F_TONE, bandwidth=self.BW, search_band=1.0e6
            ),
            sampling_rate=fs,
        ).value
        assert self._interior_rms(xp, theta, common) < 0.1

    def test_refine_off_fails_when_tone_leaves_window(self, xp):
        """Without refinement, an offset > B drags the tone out of the window."""
        samples, fs, common = self._setup(xp, df=0.6e6)
        theta = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(frequency=self.F_TONE, bandwidth=self.BW, refine=False),
            sampling_rate=fs,
        ).value
        # The tone is outside the nominal window -> estimate is garbage, not tracking.
        assert self._interior_rms(xp, theta, common) > 1.0

    def test_invalid_window_raises(self, xp):
        samples, fs, _ = self._setup(xp, n_symbols=256)
        with pytest.raises(ValueError, match="Invalid window"):
            recovery.estimate_carrier_phase(
                samples,
                recovery.PilotTone(
                    frequency=self.F_TONE, bandwidth=self.BW, window="brick"
                ),
                sampling_rate=fs,
            )

    def test_invalid_bandwidth_raises(self, xp):
        samples, fs, _ = self._setup(xp, n_symbols=256)
        with pytest.raises(ValueError, match="bandwidth must be > 0"):
            recovery.estimate_carrier_phase(
                samples,
                recovery.PilotTone(frequency=self.F_TONE, bandwidth=0.0),
                sampling_rate=fs,
            )

    def test_tone_frequency_out_of_range_raises(self, xp):
        samples, fs, _ = self._setup(xp, n_symbols=256)
        with pytest.raises(ValueError, match=r"must lie in \(-fs/2, fs/2\)"):
            recovery.estimate_carrier_phase(
                samples,
                recovery.PilotTone(frequency=fs, bandwidth=self.BW),
                sampling_rate=fs,
            )


class TestCprPilotTones:
    """Multi-pilot common-phase CPR: SNR-weighted MRC + slow inter-tone tracking."""

    SPS = 8
    BETA = 0.1
    F0 = 1.5e6  # tone 0 - guard band, below fs/2 = 4 MHz
    F1 = 2.0e6  # tone 1 - distinct frequency, 0.5 MHz away
    BW = 0.3e6  # per-tone extraction half-width
    DIFF_BW = 5e3  # slow-δ low-pass cut-off - narrow, so δ averages out the noise
    EDGE = 600

    def _setup(
        self,
        xp,
        df=0.0,
        linewidth=0.0,
        snr_db=SNR_DB,
        n_symbols=2000,
        psr_db=(-12.0, -12.0),
        delta=0.4,
        seed=7,
    ):
        """Two isolated tones (one per channel) sharing a common carrier phase.

        Models the post-demux case: channel 0 carries tone ``F0``, channel 1
        carries tone ``F1``; both ride the *same* common phase (FOE ramp + Wiener
        phase noise).  ``delta`` is a static inter-tone offset applied to tone 1
        (the differential the slow-δ tracker must absorb).  Returns
        ``(samples, fs, common)``.
        """
        fs = self.SPS * FS
        sig = generate(
            Constellation.qam(16),
            num_symbols=n_symbols,
            symbol_rate=FS,
            sps=self.SPS,
            pulse=RRC(self.BETA),
            num_channels=2,
            rng=seed,
        )
        samples = apply_awgn(
            xp.asarray(sig.samples), esn0_db=snr_db, sps=self.SPS, rng=seed
        )
        # One tone per channel (channel c gets frequency[c]); tone 1 gets a static
        # phase offset δ so the inter-tone differential is non-trivial.
        samples = spectral.add_pilot_tone(
            samples,
            sampling_rate=fs,
            frequency=[self.F0, self.F1],
            power_ratio_db=list(psr_db),
            phase_init=0.0,
        )
        n = xp.arange(samples.shape[-1], dtype=xp.float64)
        samples[1] = samples[1] * xp.exp(1j * float(delta)).astype(samples.dtype)

        if linewidth > 0.0:
            rng = xp.random.RandomState(seed)
            incr = rng.normal(
                0.0, float(np.sqrt(2 * np.pi * linewidth / fs)), samples.shape[-1]
            )
            pn = xp.cumsum(incr)
        else:
            pn = xp.zeros(samples.shape[-1], dtype=xp.float64)
        common = 2 * np.pi * df * n / fs + pn
        samples = samples * xp.exp(1j * common).astype(samples.dtype)
        return samples, fs, common

    def _interior_rms(self, xp, phase_est, common):
        g = slice(self.EDGE, -self.EDGE)
        return _rms_phase_error(xp, phase_est[..., g], common[..., g])

    @pytest.mark.parametrize("df", [0.0, 0.05e6])
    def test_recovers_common_phase(self, xp, df):
        """Two-pilot MRC tracks the shared FOE + phase noise to < 0.15 rad RMS."""
        samples, fs, common = self._setup(xp, df=df, linewidth=5e3)
        phi = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTones(
                frequencies=[self.F0, self.F1],
                bandwidth=self.BW,
                differential_bandwidth=self.DIFF_BW,
                per_tone_channel=[0, 1],
            ),
            sampling_rate=fs,
        ).value
        assert self._interior_rms(xp, phi[0], common) < 0.15

    def test_mrc_beats_single_tone(self, xp):
        """Combining two equal-SNR pilots lowers the residual vs a single tone.

        Run in a noise-limited regime (low tone SNR) where the √2 of the combine
        is visible; a *narrow* δ low-pass is essential - a wide one tracks noise
        into δ and the combine can lose to single-tone.
        """
        samples, fs, common = self._setup(
            xp,
            df=0.0,
            linewidth=0.0,
            snr_db=6,
            psr_db=(-10.0, -10.0),
        )
        single = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(
                frequency=self.F0, bandwidth=self.BW, joint_channels=False
            ),
            sampling_rate=fs,
        ).value
        est = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTones(
                frequencies=[self.F0, self.F1],
                bandwidth=self.BW,
                differential_bandwidth=self.DIFF_BW,
                per_tone_channel=[0, 1],
            ),
            sampling_rate=fs,
        )
        assert isinstance(est, recovery.PilotTonesEstimate)
        assert est.used_tones == (0, 1)  # both tones genuinely combined
        # single-tone reads tone 0 on channel 0; compare like-for-like on row 0.
        rms_single = self._interior_rms(xp, single[0], common)
        rms_both = self._interior_rms(xp, est.value[0], common)
        assert rms_both < rms_single

    def test_output_shape_and_common_broadcast(self, xp):
        """(C, N) input -> (C, N) output; the common track is identical on all rows."""
        samples, fs, _ = self._setup(xp, df=0.05e6)
        phi = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTones(
                frequencies=[self.F0, self.F1],
                bandwidth=self.BW,
                differential_bandwidth=self.DIFF_BW,
                per_tone_channel=[0, 1],
            ),
            sampling_rate=fs,
        ).value
        assert phi.shape == samples.shape
        assert bool(xp.allclose(phi[0], phi[1]))

    def test_gating_drops_faded_tone(self, xp):
        """A weak pilot (low tone-to-noise) is gated out -> single-tone fallback.

        Fade tone 1 by lowering its PSR (not by scaling the whole channel, which
        is SNR-invariant): a 48 dB weaker tone falls below the SNR gate.
        """
        samples, fs, _ = self._setup(xp, psr_db=(-12.0, -60.0))
        est = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTones(
                frequencies=[self.F0, self.F1],
                bandwidth=self.BW,
                differential_bandwidth=self.DIFF_BW,
                per_tone_channel=[0, 1],
                snr_gate_db=3.0,
            ),
            sampling_rate=fs,
        )
        assert est.used_tones == (est.reference_tone,)
        assert est.reference_tone == 0  # the strong tone

    def test_single_tone_K1_tracks(self, xp):
        """K=1 reduces to a single-tone tracker and still recovers the phase."""
        samples, fs, common = self._setup(xp, df=0.05e6)
        phi = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTones(
                frequencies=[self.F0],
                bandwidth=self.BW,
                differential_bandwidth=self.DIFF_BW,
                per_tone_channel=[0],
            ),
            sampling_rate=fs,
        ).value
        assert self._interior_rms(xp, phi[0], common) < 0.15

    def test_joint_pre_demux_combine(self, xp):
        """per_tone_channel=None coherently sums each tone across channels."""
        samples, fs, common = self._setup(xp, df=0.05e6)
        phi = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTones(
                frequencies=[self.F0, self.F1],
                bandwidth=self.BW,
                differential_bandwidth=self.DIFF_BW,
                per_tone_channel=None,
            ),
            sampling_rate=fs,
        ).value
        assert self._interior_rms(xp, phi[0], common) < 0.15

    def test_diagnostics(self, xp):
        """The estimate carries the per-tone data the MRC plot draws."""
        samples, fs, _ = self._setup(xp)
        est = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTones(
                frequencies=[self.F0, self.F1],
                bandwidth=self.BW,
                differential_bandwidth=self.DIFF_BW,
                per_tone_channel=[0, 1],
            ),
            sampling_rate=fs,
        )
        n = samples.shape[-1]
        assert est.tone_snr_db.shape == (2,)
        assert est.tone_frequencies.shape == (2, 2)  # (C, K)
        assert est.differential_phase.shape == (2, n)
        assert type(est.differential_phase).__module__.startswith(xp.__name__)
        # The reference tone's differential is identically zero.
        assert float(xp.max(xp.abs(est.differential_phase[est.reference_tone]))) == 0

    def test_per_tone_channel_length_mismatch_raises(self, xp):
        samples, fs, _ = self._setup(xp, n_symbols=256)
        with pytest.raises(ValueError, match="per_tone_channel must have one entry"):
            recovery.estimate_carrier_phase(
                samples,
                recovery.PilotTones(
                    frequencies=[self.F0, self.F1],
                    bandwidth=self.BW,
                    per_tone_channel=[0],
                ),
                sampling_rate=fs,
            )

    def test_invalid_bandwidth_raises(self, xp):
        samples, fs, _ = self._setup(xp, n_symbols=256)
        with pytest.raises(ValueError, match="bandwidth must be > 0"):
            recovery.estimate_carrier_phase(
                samples,
                recovery.PilotTones(frequencies=[self.F0, self.F1], bandwidth=0.0),
                sampling_rate=fs,
            )

    def test_empty_tone_list_raises(self, xp):
        samples, fs, _ = self._setup(xp, n_symbols=256)
        with pytest.raises(ValueError, match="at least one frequency"):
            recovery.estimate_carrier_phase(
                samples,
                recovery.PilotTones(frequencies=[], bandwidth=self.BW),
                sampling_rate=fs,
            )


class TestPilotsCPREnhancements:
    """Pilots CPR joint_channels and cycle_slip_correction parameters."""

    def _pilot_setup(
        self, xp, n_symbols=512, pilot_period=8, phase_per_sym=0.001, seed=42
    ):
        """Return (samples, pilot_indices, pilot_values) for a 16-QAM signal."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=n_symbols,
            symbol_rate=FS,
            sps=1,
            pulse=RRC(0.35),
            rng=seed,
        ).to(device_of(xp))
        ideal = xp.asarray(sig.samples.copy())
        sig = sig.replace(
            samples=apply_awgn(sig.samples, esn0_db=SNR_DB, sps=1, rng=seed)
        )
        sig = sig.replace(samples=_apply_phase_ramp(xp, sig.samples, phase_per_sym))
        pilot_indices = np.arange(0, n_symbols, pilot_period)
        pilot_values = ideal[pilot_indices]
        return sig.samples, pilot_indices, pilot_values

    def test_joint_rows_identical(self, xp, xpt):
        """joint_channels=True: both phi_full rows are bitwise identical."""
        samples_a, pilot_indices, pilot_values = self._pilot_setup(xp, seed=1)
        samples_b, _, _ = self._pilot_setup(xp, seed=2)
        mimo = xp.stack([samples_a, samples_b], axis=0)  # (2, N)
        phi = recovery.estimate_carrier_phase(
            mimo,
            recovery.PilotInterpolation(
                indices=pilot_indices, values=pilot_values, joint_channels=True
            ),
        ).value
        assert phi.shape == (2, mimo.shape[-1])
        xpt.assert_array_equal(phi[0], phi[1])

    def test_joint_siso_noop(self, xp, xpt):
        """joint_channels=True on SISO returns identical result to False."""
        samples, pilot_indices, pilot_values = self._pilot_setup(xp, seed=3)
        phi_a = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotInterpolation(
                indices=pilot_indices, values=pilot_values, joint_channels=False
            ),
        ).value
        phi_b = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotInterpolation(
                indices=pilot_indices, values=pilot_values, joint_channels=True
            ),
        ).value
        xpt.assert_allclose(phi_a, phi_b, atol=1e-10)

    def test_cycle_slip_standalone_symmetry_1(self, xp, xpt):
        """correct_cycle_slips with symmetry=1 corrects an injected 2π slip."""
        B = 200
        phi_u = np.linspace(0.0, 3.0, B)
        phi_slipped = phi_u.copy()
        phi_slipped[100:] += 2.0 * np.pi
        phi_out = recovery.correct_cycle_slips(phi_slipped, symmetry=1, history=50)
        xpt.assert_allclose(phi_out, phi_u, atol=0.1)

    def test_joint_cycle_slip_mimo_rows_identical(self, xp, xpt):
        """joint_channels=True + cycle_slip_correction=True: rows remain identical."""
        samples_a, pilot_indices, pilot_values = self._pilot_setup(xp, seed=4)
        samples_b, _, _ = self._pilot_setup(xp, seed=5)
        mimo = xp.stack([samples_a, samples_b], axis=0)
        phi = recovery.estimate_carrier_phase(
            mimo,
            recovery.PilotInterpolation(
                indices=pilot_indices,
                values=pilot_values,
                joint_channels=True,
                cycle_slip=recovery.CycleSlip(),
            ),
        ).value
        assert phi.shape == (2, mimo.shape[-1])
        xpt.assert_array_equal(phi[0], phi[1])


class TestSignalInputPilotFunctions:
    """Signal-awareness for pilot-symbol and pilot-tone CPR."""

    def test_pilot_symbols_signal_input(self, xp, xpt):
        """Signal input: symbols come from .samples, output stays a raw array."""
        samples, pilot_indices, pilot_values, _ = TestCprPilots()._pilot_setup(xp)
        sig = Signal(samples=samples, sampling_rate=FS, symbol_rate=FS)

        phi_sig = recovery.estimate_carrier_phase(
            sig, recovery.PilotInterpolation(indices=pilot_indices, values=pilot_values)
        ).value
        phi_arr = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotInterpolation(indices=pilot_indices, values=pilot_values),
        ).value

        assert not isinstance(phi_sig, Signal)
        xpt.assert_allclose(phi_sig, phi_arr)

    def test_pilot_tone_signal_input_uses_sampling_rate(self, xp, xpt):
        """Signal input: sampling_rate is taken from the signal."""
        cpr = TestCprPilotTone()
        samples, fs, _ = cpr._setup(xp, df=0.05e6)
        sig = Signal(samples=samples, sampling_rate=fs, symbol_rate=FS)

        theta_sig = recovery.estimate_carrier_phase(
            sig, recovery.PilotTone(frequency=cpr.F_TONE, bandwidth=cpr.BW)
        ).value
        theta_arr = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTone(frequency=cpr.F_TONE, bandwidth=cpr.BW),
            sampling_rate=fs,
        ).value

        assert not isinstance(theta_sig, Signal)
        xpt.assert_allclose(theta_sig, theta_arr)

    def test_pilot_tones_signal_input_uses_sampling_rate(self, xp, xpt):
        """Signal input: sampling_rate is taken from the signal."""
        cpr = TestCprPilotTones()
        samples, fs, _ = cpr._setup(xp, df=0.05e6, linewidth=5e3)
        sig = Signal(samples=samples, sampling_rate=fs, symbol_rate=FS)

        phi_sig = recovery.estimate_carrier_phase(
            sig, recovery.PilotTones(frequencies=[cpr.F0, cpr.F1], bandwidth=cpr.BW)
        ).value
        phi_arr = recovery.estimate_carrier_phase(
            samples,
            recovery.PilotTones(frequencies=[cpr.F0, cpr.F1], bandwidth=cpr.BW),
            sampling_rate=fs,
        ).value

        assert not isinstance(phi_sig, Signal)
        xpt.assert_allclose(phi_sig, phi_arr)


def test_pilot_aided_from_frame(xp):
    """PilotInterpolation.from_frame reads the frame's pilot positions and symbols and
    removes a phase offset of the frame's symbols."""
    from commkit.core import Preamble, SingleCarrierFrame

    frame = SingleCarrierFrame(
        payload_num_symbols=900,
        pilot_pattern="comb",
        pilot_period=10,
        preamble=Preamble(num_symbols=13),
        payload_rng=1,
    )
    sig = frame.to_signal(symbol_rate=1e6).to(device_of(xp))
    rotated = sig.replace(samples=sig.samples * xp.exp(1j * 0.7).astype(xp.complex64))
    method = recovery.PilotInterpolation.from_frame(frame)
    assert method.indices.size == frame.pilot_symbols.size
    assert method.indices[0] >= 13  # after the preamble
    est = recovery.estimate_carrier_phase(rotated, method)
    np.testing.assert_allclose(to_device(est.value, "cpu"), 0.7, atol=1e-4)
    body = recovery.PilotInterpolation.from_frame(frame, include_preamble=False)
    np.testing.assert_array_equal(body.indices + 13, method.indices)
    with pytest.raises(ValueError, match="no pilots"):
        recovery.PilotInterpolation.from_frame(
            SingleCarrierFrame(payload_num_symbols=10)
        )


class TestPilotTonesReviewFixes:
    """Noise floor of the tone SNR, and the pre-demux channel combination."""

    N = 1 << 16
    FS = 1.0
    F0 = 6554 / (1 << 16)  # on a bin: no leakage into the guard band
    BW = 50 / (1 << 16)  # 50 bins either side

    def _tone(self, xp, amplitude_ch1=1.0, noise_std=0.0, drift_std=2e-3, seed=0):
        rng = np.random.default_rng(seed)
        n = np.arange(self.N)
        drift = np.cumsum(rng.normal(0, drift_std, self.N))  # common phase noise
        tone = np.exp(1j * (2 * np.pi * self.F0 * n + drift))
        x = np.stack([tone, amplitude_ch1 * tone])
        x = x + noise_std * (
            rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
        ) / np.sqrt(2)
        return xp.asarray(x.astype(np.complex64)), drift

    @pytest.mark.parametrize("window", ["boxcar", "tukey"])
    def test_tone_snr_uses_the_mean_noise_floor(self, xp, window):
        """With unit tone power and noise variance s2 per sample, the SNR is
        1 / (s2 · ΣW² / N).  The median of exponential |X|² is ln 2 of the
        mean: without that, a boxcar window read the SNR 1.59 dB high.  (For
        the default Tukey window, the missing ΣW² / n_win = 0.68 happened to
        cancel it to -0.08 dB.)"""
        from scipy.signal import get_window

        s2 = 1.0
        x, _ = self._tone(xp, noise_std=np.sqrt(s2), drift_std=0.0)
        est = recovery.estimate_carrier_phase(
            x,
            recovery.PilotTones(
                frequencies=[self.F0],
                bandwidth=self.BW,
                per_tone_channel=[0],
                window=window,
            ),
            sampling_rate=self.FS,
        )
        half = int(self.BW // (self.FS / self.N))
        w = get_window(window, 2 * half + 1, fftbins=False)
        expect_db = 10 * np.log10(1.0 / (s2 * np.sum(w**2) / self.N))
        # 202 guard bins: the median's spread is ~0.35 dB rms.
        assert abs(float(est.tone_snr_db[0]) - expect_db) < 0.5

    def test_joint_combine_aligns_opposite_channels(self, xp):
        """per_tone_channel=None sums the channels after rotating each onto
        the strongest: a tone arriving in antiphase on the second channel
        cancelled in the plain sum."""
        x, drift = self._tone(xp, amplitude_ch1=-0.9, noise_std=0.01)
        phi = recovery.estimate_carrier_phase(
            x,
            recovery.PilotTones(
                frequencies=[self.F0], bandwidth=self.BW, per_tone_channel=None
            ),
            sampling_rate=self.FS,
        ).value
        err = to_numpy(phi[0]) - drift
        err = np.angle(np.exp(1j * (err - np.mean(err))))
        inner = slice(self.N // 8, -self.N // 8)
        assert np.sqrt(np.mean(err[inner] ** 2)) < 0.1

    def test_bandwidth_wider_than_the_record_raises(self, xp):
        x, _ = self._tone(xp)
        with pytest.raises(ValueError, match="too many"):
            recovery.estimate_carrier_phase(
                x[:, :300],
                recovery.PilotTone(frequency=self.F0, bandwidth=0.2),
                sampling_rate=self.FS,
            )
