"""Phase corrections, cycle-slip correction, and phase-ambiguity resolution."""

from typing import Any

import numpy as np
import pytest

from commkit import generate, recovery
from commkit.backend import to_device
from commkit.filtering import RRC
from commkit.impairments import apply_awgn, generate_phase_noise
from commkit.mapping import Constellation
from commkit.metrics import snr
from tests.common import scoring
from tests.common.conversions import device_of, to_numpy
from tests.common.signals import (
    make_ambiguous_qam16,
    make_test_mimo_samples,
    make_test_qam_signal,
    make_test_symbols,
)

FS = 1e6  # 1 MHz sampling rate, common to all tests
SNR_DB = 30  # generous SNR so numerical algorithms converge reliably


class TestCorrectionFunctions:
    def test_correct_carrier_phase_dtype_preserved(self, xp):
        """correct_carrier_phase: complex64 input -> complex64 output."""
        sig = make_test_qam_signal(
            order=4, num_symbols=512, sps=1, symbol_rate=FS, xp=xp
        )
        phase = xp.zeros(512, dtype=xp.float64)
        corrected = recovery.correct_carrier_phase(sig.samples, phase)
        assert corrected.dtype == xp.complex64

    def test_correct_carrier_phase_zero_phase_identity(self, xp):
        """Applying zero phase correction leaves samples unchanged."""
        sig = make_test_qam_signal(
            order=4, num_symbols=512, sps=1, symbol_rate=FS, xp=xp
        )
        phase = xp.zeros(512, dtype=xp.float64)
        corrected = recovery.correct_carrier_phase(sig.samples, phase)
        assert float(xp.max(xp.abs(corrected - sig.samples))) < 1e-5


class TestCycleSlipCorrection:
    """correct_cycle_slips() detects and corrects injected slips."""

    def test_standalone_no_slip(self, xp, xpt):
        """Smooth linear ramp with no slips is returned unchanged."""
        B = 200
        phi_u = np.linspace(0.0, 2.0, B)
        phi_out = recovery.correct_cycle_slips(phi_u.copy(), symmetry=4, history=50)
        xpt.assert_allclose(phi_out, phi_u, atol=1e-10)

    def test_standalone_single_slip(self, xp, xpt):
        """A single injected pi/2 slip is corrected back to the original ramp."""
        B = 300
        phi_u = np.linspace(0.0, 1.0, B)
        phi_slipped = phi_u.copy()
        phi_slipped[150:] += np.pi / 2
        phi_out = recovery.correct_cycle_slips(phi_slipped, symmetry=4, history=100)
        xpt.assert_allclose(phi_out, phi_u, atol=0.05)

    def test_standalone_multiple_slips(self, xp, xpt):
        """Multiple +/-pi/2 slips are all corrected."""
        B = 500
        phi_u = np.linspace(0.0, 1.5, B)
        phi_slipped = phi_u.copy()
        phi_slipped[100:] += np.pi / 2
        phi_slipped[300:] -= np.pi / 2
        phi_out = recovery.correct_cycle_slips(phi_slipped, symmetry=4, history=80)
        xpt.assert_allclose(phi_out, phi_u, atol=0.05)

    def test_returns_new_array_on_input_device(self, xp, xpt):
        """The input is left as it was; the result stays on its device."""
        phi_slipped = np.linspace(0.0, 1.0, 300)
        phi_slipped[150:] += np.pi / 2
        x = xp.asarray(phi_slipped)
        phi_out = recovery.correct_cycle_slips(x, symmetry=4, history=100)
        xpt.assert_array_equal(x, xp.asarray(phi_slipped))
        assert type(phi_out) is type(x)
        assert float(xp.max(xp.abs(phi_out - x))) == pytest.approx(np.pi / 2)

    def test_rows_are_repaired_on_their_own(self, xp, xpt, monkeypatch):
        """``(C, B)`` input: each row equals its own 1-D repair (slips in
        different places, one row clean), in one host round trip; 3-D input
        raises."""
        from commkit.recovery import corrections

        rows = np.tile(np.linspace(0.0, 1.0, 300), (3, 1))
        rows[0, 100:] += np.pi / 2
        rows[2, 200:] -= np.pi / 2
        expected = [
            recovery.correct_cycle_slips(r, symmetry=4, history=50) for r in rows
        ]
        calls = []
        real = corrections.to_device
        monkeypatch.setattr(
            corrections, "to_device", lambda a, d: calls.append(d) or real(a, d)
        )
        out = recovery.correct_cycle_slips(xp.asarray(rows), symmetry=4, history=50)
        assert out.shape == (3, 300) and calls == ["cpu"]
        xpt.assert_allclose(out, xp.asarray(np.stack(expected)), atol=1e-12)
        xpt.assert_allclose(out, xp.asarray(np.tile(rows[1], (3, 1))), atol=0.05)
        with pytest.raises(ValueError, match="phase must be"):
            recovery.correct_cycle_slips(xp.zeros((2, 2, 8)))

    def test_bps_correction_bounded_output(self, xp):
        """BPS cycle_slip_correction=True returns phase within reasonable bounds."""
        sig = make_test_qam_signal(
            order=16, num_symbols=2048, sps=1, snr_db=SNR_DB, xp=xp
        )
        phi = recovery.estimate_carrier_phase(
            sig.samples,
            recovery.BPS(cycle_slip=recovery.CycleSlip()),
            constellation=Constellation.qam(16),
        ).value
        assert phi.shape == sig.samples.shape
        phi_np = to_numpy(phi)
        assert np.max(np.abs(phi_np)) < 10 * np.pi


class TestCycleSlipHistoryRule:
    """The documented rule ``2π·Δν·Δt·history < threshold²/2``."""

    @staticmethod
    def _corrected_records(q: float, history: int, records: int = 20) -> int:
        """Records of a slip-free Wiener walk in which the repair fires."""
        rng = np.random.default_rng(0)
        hit = 0
        for _ in range(records):
            phi = np.cumsum(rng.normal(0.0, np.sqrt(q), 2048))
            out = recovery.correct_cycle_slips(
                phi, symmetry=4, history=history, threshold=np.pi / 4
            )
            hit += bool(np.any(np.abs(out - phi) > 1e-9))
        return hit

    @pytest.mark.parametrize(
        ("spacing", "values"), [(32, 20), (8, 80), (1, 640), (256, 10)]
    )
    def test_default_history_spans_640_symbols(self, spacing, values):
        """The default covers the same time for every trajectory spacing."""
        assert recovery.CycleSlip()._history_values(spacing) == values
        assert recovery.CycleSlip(history=7)._history_values(spacing) == 7

    def test_wiener_walk_within_rule_is_left_alone(self):
        """A history at a quarter of the bound never fires on a clean walk."""
        q = 2 * np.pi * 1e6 / 32e9 * 32  # 1 MHz at 32 GBd, 32-symbol blocks
        history = int((np.pi / 4) ** 2 / 2 / q / 4)
        assert self._corrected_records(q, history) == 0

    def test_wiener_walk_beyond_rule_is_damaged(self):
        """At twice the bound the fit's lag declares slips that are not there."""
        q = 2 * np.pi * 1e6 / 32e9 * 32
        history = int(2 * (np.pi / 4) ** 2 / 2 / q)
        assert self._corrected_records(q, history) >= 10

    def test_default_adds_no_slips_to_bps_at_1mhz(self, backend_device):
        """16-QAM, 1 MHz at 32 GBd, Es/N0 16 dB: the default repair is harmless.

        Under the previous default (``history=100``, a 3200-symbol window)
        the repair turned a slip-free BPS estimate into one with lasting
        π/2 slips.
        """
        n = 2**16
        tx = generate(
            Constellation.qam(16),
            num_symbols=n,
            symbol_rate=32e9,
            rng=1,
            device=backend_device,
        )
        phi = generate_phase_noise(
            num_samples=n,
            sampling_rate=32e9,
            linewidth=1e6,
            rng=4,
            device=backend_device,
        )
        rx = apply_awgn(
            tx.replace(samples=(tx.samples * np.exp(1j * phi)).astype(np.complex64)),
            esn0_db=16,
            rng=5,
        )
        est = recovery.estimate_carrier_phase(
            rx, recovery.BPS(cycle_slip=recovery.CycleSlip())
        )
        # Slips against the true phase: changes of the nearest π/2 multiple.
        k = np.round((to_numpy(est.value) - to_numpy(phi).ravel()) / (np.pi / 2))
        assert np.count_nonzero(np.diff(k)) == 0
        y = recovery.resolve_phase_ambiguity(recovery.correct_carrier_phase(rx, est))
        assert snr(y) > 15.0

    def test_bps_repair_removes_slips(self, backend_device):
        """Standalone BPS slips on a smooth Wiener phase at low SNR (16-QAM,
        2πΔνT = 2π·1e-4, Es/N0 12 dB, 16-symbol blocks); the default repair
        removes most of them.  Counted against the transmitted symbols as
        changes of the corrected output's π/2 rotation between 64-symbol
        blocks (measured 13 without the repair on 2 x 2·10⁴ symbols, 3 with
        it); without the repair the count must be at least 10, so the test
        fails if the repair does nothing."""
        c = Constellation.qam(16)
        counts = {True: 0, False: 0}
        for seed in range(2):
            rng = np.random.default_rng(seed)
            n = 20000
            syms = c.points.astype(np.complex64)[rng.integers(0, 16, n)]
            phase = np.cumsum(rng.standard_normal(n) * np.sqrt(2 * np.pi * 1e-4))
            noise = np.sqrt(10**-1.2 / 2) * (
                rng.standard_normal(n) + 1j * rng.standard_normal(n)
            )
            x = (syms * np.exp(1j * phase) + noise).astype(np.complex64)
            x = to_device(x, backend_device)
            for repair in counts:
                bps = recovery.BPS(
                    test_phases=32,
                    block_size=16,
                    cycle_slip=recovery.CycleSlip() if repair else None,
                )
                z = to_numpy(recovery.correct_carrier_phase(x, bps, constellation=c))
                k = scoring.block_rotations(z[256:], syms[256:], symmetry=4, block=64)
                counts[repair] += int(np.count_nonzero(np.diff(k)))
        assert counts[False] >= 10, counts
        assert counts[True] <= counts[False] / 3, counts


class TestResolvePhaseAmbiguity:
    """resolve_phase_ambiguity selects the rotation with lowest SER."""

    N = 2048

    def test_best_rotation_is_zero(self, xp):
        """Already-aligned symbols: k=0 chosen and SER is minimal."""
        from commkit.math import normalize
        from commkit.metrics import ser

        sig = make_test_qam_signal(
            order=16, num_symbols=self.N, sps=1, snr_db=30, seed=5, xp=xp
        )
        sym = normalize(sig.samples, mode="average_power")
        ref = normalize(xp.asarray(sig.reference.symbols), mode="average_power")
        resolved = recovery.resolve_phase_ambiguity(
            sym, ref, constellation=Constellation.qam(16)
        )
        s0 = float(ser(resolved, ref, constellation=Constellation.qam(16)))
        for k in range(1, 4):
            sk = float(
                ser(
                    resolved * xp.exp(1j * k * np.pi / 2).astype(sym.dtype),
                    ref,
                    constellation=Constellation.qam(16),
                )
            )
            assert s0 <= sk + 1e-6

    def test_corrects_pi_half_rotation(self, xp):
        """Symbols rotated by pi/2 are corrected; post-resolution SER is low."""
        from commkit.math import normalize
        from commkit.metrics import ser

        sig = make_test_qam_signal(
            order=16, num_symbols=self.N, sps=1, snr_db=30, seed=5, xp=xp
        )
        sym = normalize(sig.samples, mode="average_power")
        ref = normalize(xp.asarray(sig.reference.symbols), mode="average_power")
        rotated = sym * xp.exp(1j * np.pi / 2).astype(sym.dtype)
        resolved = recovery.resolve_phase_ambiguity(
            rotated, ref, constellation=Constellation.qam(16)
        )
        assert float(ser(resolved, ref, constellation=Constellation.qam(16))) < 0.05

    def test_mimo_independent_per_channel(self, xp):
        """MIMO: channels with different rotations are each independently corrected."""
        from commkit.math import normalize
        from commkit.metrics import ser

        mimo, ref_mimo = make_test_mimo_samples(
            num_channels=2,
            order=16,
            num_symbols=self.N,
            sps=1,
            snr_db=30,
            seed=1,
            xp=xp,
        )
        sym_a = normalize(mimo[0], mode="average_power")
        sym_b = normalize(mimo[1], mode="average_power")
        ref_a = normalize(ref_mimo[0], mode="average_power")
        ref_b = normalize(ref_mimo[1], mode="average_power")
        mimo_rot = xp.stack(
            [
                sym_a * xp.exp(1j * np.pi / 2).astype(sym_a.dtype),
                sym_b * xp.exp(1j * np.pi).astype(sym_b.dtype),
            ],
            axis=0,
        )
        ref_mimo_norm = xp.stack([ref_a, ref_b], axis=0)
        resolved = recovery.resolve_phase_ambiguity(
            mimo_rot, ref_mimo_norm, constellation=Constellation.qam(16)
        )
        assert resolved.shape == (2, self.N)
        s = ser(resolved, ref_mimo_norm, constellation=Constellation.qam(16))
        s_np = to_numpy(s)
        assert float(s_np[0]) < 0.05
        assert float(s_np[1]) < 0.05

    def test_signal_input(self, xp):
        """A 1-SPS Signal's samples are rotated against reference.symbols."""
        from commkit.metrics import ser

        sig = generate(
            Constellation.qam(16),
            num_symbols=self.N,
            symbol_rate=1e6,
            sps=1,
            pulse=RRC(0.35),
            rng=9,
        ).to(device_of(xp))
        rx = apply_awgn(sig.samples, esn0_db=30, sps=1, rng=9)
        sig = sig.replace(samples=rx * xp.exp(1j * np.pi / 2).astype(rx.dtype))
        out = recovery.resolve_phase_ambiguity(sig)
        assert out is not sig
        assert out.reference is sig.reference
        assert ser(out) < 0.1

    def test_signal_without_reference_raises(self, xp):
        """A Signal without a reference needs reference=."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=256,
            symbol_rate=1e6,
            sps=1,
            pulse=RRC(0.35),
            rng=0,
        )
        sig = sig.replace(reference=None)
        with pytest.raises(ValueError, match="reference"):
            recovery.resolve_phase_ambiguity(sig)

    def test_oversampled_signal_raises(self, xp):
        """Symbol operations need one sample per symbol."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=256,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=0,
        )
        with pytest.raises(ValueError, match="one sample per symbol"):
            recovery.resolve_phase_ambiguity(sig)

    def test_resolve_phase_ambiguity_skip(self, xp: Any, xpt: Any) -> None:
        """num_skip_symbols bypasses the corrupt head and picks the correct rotation."""
        n_sym, corrupt_head = 2000, 500
        symbols_np, ref_np = make_ambiguous_qam16(
            n_sym=n_sym, corrupt_head=corrupt_head
        )
        symbols, ref = xp.asarray(symbols_np), xp.asarray(ref_np)

        out_no_skip = recovery.resolve_phase_ambiguity(
            symbols, ref, constellation=Constellation.qam(16), num_skip_symbols=0
        )
        out_skip = recovery.resolve_phase_ambiguity(
            symbols,
            ref,
            constellation=Constellation.qam(16),
            num_skip_symbols=corrupt_head,
        )

        from commkit.metrics import ser as _ser_fn

        def _ser(y, r):
            return float(np.mean(_ser_fn(y, r, constellation=Constellation.qam(16))))

        ser_skip_tail = _ser(out_skip[corrupt_head:], ref[corrupt_head:])
        ser_no_skip_tail = _ser(out_no_skip[corrupt_head:], ref[corrupt_head:])
        assert ser_skip_tail <= ser_no_skip_tail, (
            f"Skip should improve tail SER: {ser_skip_tail:.4f} vs {ser_no_skip_tail:.4f}"
        )

    def test_resolve_phase_ambiguity_skip_zero_is_baseline(
        self, xp: Any, xpt: Any
    ) -> None:
        """num_skip_symbols=0 must produce identical output to the default call."""
        symbols_np, ref_np = make_ambiguous_qam16(n_sym=1000, corrupt_head=0)
        symbols, ref = xp.asarray(symbols_np), xp.asarray(ref_np)

        out_default = recovery.resolve_phase_ambiguity(
            symbols, ref, constellation=Constellation.qam(16)
        )
        out_skip0 = recovery.resolve_phase_ambiguity(
            symbols, ref, constellation=Constellation.qam(16), num_skip_symbols=0
        )

        assert bool(xp.all(out_default == out_skip0))

    def test_resolve_phase_ambiguity_on_a_real_record(self, xp: Any) -> None:
        """A sign-flipped BPSK record is turned back by 180° in its real dtype,
        without the ComplexWarning of casting a complex phasor; a rotation a
        real record cannot take (odd symmetry) raises."""
        import warnings

        ref = np.where(np.random.default_rng(0).random(200) < 0.5, -1.0, 1.0)
        ref = ref.astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = recovery.resolve_phase_ambiguity(
                xp.asarray(-ref), xp.asarray(ref), constellation=Constellation.pam(2)
            )
        assert out.dtype == np.float32
        np.testing.assert_array_equal(to_numpy(out), ref)
        with pytest.raises(ValueError, match="real record"):
            recovery.resolve_phase_ambiguity(
                xp.asarray(-ref),
                xp.asarray(ref),
                constellation=Constellation.pam(2),
                symmetry=3,
            )

    def test_resolve_phase_ambiguity_skip_ge_n_raises(self, xp: Any) -> None:
        """num_skip_symbols >= N must raise ValueError."""
        symbols_np, ref_np = make_ambiguous_qam16(n_sym=100, corrupt_head=0)
        symbols, ref = xp.asarray(symbols_np), xp.asarray(ref_np)

        with pytest.raises(ValueError, match="num_skip_symbols"):
            recovery.resolve_phase_ambiguity(
                symbols, ref, constellation=Constellation.qam(16), num_skip_symbols=100
            )

        with pytest.raises(ValueError, match="num_skip_symbols"):
            recovery.resolve_phase_ambiguity(
                symbols, ref, constellation=Constellation.qam(16), num_skip_symbols=200
            )


def _clean_qam16(xp, n, seed=0):
    """Noiseless unit-power 16-QAM symbols."""
    return make_test_symbols(scheme="qam", order=16, num_symbols=n, seed=seed, xp=xp)


class TestSlipQuantum:
    """Cycle slips are repaired in steps of 2π/M, M the rotational symmetry."""

    @pytest.mark.parametrize(
        "method",
        [
            recovery.BPS(cycle_slip=recovery.CycleSlip()),
            recovery.ViterbiViterbi(cycle_slip=recovery.CycleSlip()),
            recovery.Tikhonov(1e-4, 20, cycle_slip=recovery.CycleSlip()),
            recovery.PLL(proportional_gain=1e-2, cycle_slip=recovery.CycleSlip()),
        ],
        ids=["bps", "vv", "tikhonov", "pll"],
    )
    def test_methods_pass_the_constellation_symmetry(self, xp, method, monkeypatch):
        from commkit.recovery import corrections

        seen = []
        repair = corrections.correct_cycle_slips

        def spy(phase, **kwargs):
            seen.append(kwargs["symmetry"])
            return repair(phase, **kwargs)

        monkeypatch.setattr(corrections, "correct_cycle_slips", spy)
        c = Constellation.psk(8)
        rng = np.random.default_rng(0)
        x = xp.asarray(c.points[rng.integers(0, 8, 512)].astype(np.complex64))
        recovery.estimate_carrier_phase(x, method, constellation=c, sampling_rate=1.0)
        assert seen == [8]


class TestDataAided:
    """ConstantPhase corrects an arbitrary constant per-channel rotation."""

    N = 2048

    def test_arbitrary_rotation_corrected_siso(self, xp, xpt):
        """Arbitrary non-grid rotation is removed; residual angle is near zero."""
        ref = _clean_qam16(xp, self.N, seed=0)
        theta_true = 0.7  # ~40°, not a π/2 multiple
        rotated = ref * xp.array(np.exp(1j * theta_true), dtype=ref.dtype)
        out = recovery.correct_carrier_phase(
            rotated, recovery.ConstantPhase(symbols=ref)
        )
        residual = float(xp.abs(xp.angle(xp.mean(out * xp.conj(ref)))))
        assert residual < 0.02

    def test_short_ref_applies_to_full_sequence(self, xp):
        """Estimation from first N_pre symbols; correction spans the full N sequence."""
        N, N_pre = self.N, 256
        ref_full = _clean_qam16(xp, N, seed=1)
        rotated = ref_full * xp.array(np.exp(1j * 1.2), dtype=ref_full.dtype)
        out = recovery.correct_carrier_phase(
            rotated, recovery.ConstantPhase(symbols=ref_full[:N_pre])
        )
        assert out.shape == rotated.shape
        residual = float(xp.abs(xp.angle(xp.mean(out * xp.conj(ref_full)))))
        assert residual < 0.02

    def test_mimo_independent_channels(self, xp):
        """Each MIMO channel gets its own rotation corrected independently."""
        ref_a = _clean_qam16(xp, self.N, seed=2)
        ref_b = _clean_qam16(xp, self.N, seed=3)
        ref = xp.stack([ref_a, ref_b])
        rotated = xp.stack(
            [
                ref_a * xp.array(np.exp(1j * 0.4), dtype=ref_a.dtype),
                ref_b * xp.array(np.exp(1j * -1.1), dtype=ref_b.dtype),
            ]
        )
        out = recovery.correct_carrier_phase(
            rotated, recovery.ConstantPhase(symbols=ref)
        )
        assert out.shape == (2, self.N)
        for ch in range(2):
            residual = float(xp.abs(xp.angle(xp.mean(out[ch] * xp.conj(ref[ch])))))
            assert residual < 0.02

    def test_num_skip_symbols_excludes_transient(self, xp):
        """Corrupted head is excluded; tail correction uses the clean portion only."""
        N, skip = self.N, 200
        ref = _clean_qam16(xp, N, seed=4)
        rotated = ref * xp.array(np.exp(1j * 0.9), dtype=ref.dtype)
        corrupted = xp.array(rotated)
        corrupted[:skip] = ref[:skip] * xp.array(np.exp(1j * 2.5), dtype=ref.dtype)
        out = recovery.correct_carrier_phase(
            corrupted, recovery.ConstantPhase(symbols=ref, num_skip_symbols=skip)
        )
        residual = float(xp.abs(xp.angle(xp.mean(out[skip:] * xp.conj(ref[skip:])))))
        assert residual < 0.02

    def test_num_skip_ge_nref_raises(self, xp):
        """num_skip_symbols >= N_ref must raise ValueError."""
        ref = _clean_qam16(xp, 100, seed=0)
        symbols = _clean_qam16(xp, 500, seed=1)
        with pytest.raises(ValueError, match="num_skip_symbols"):
            recovery.correct_carrier_phase(
                symbols, recovery.ConstantPhase(symbols=ref, num_skip_symbols=100)
            )
        with pytest.raises(ValueError, match="num_skip_symbols"):
            recovery.correct_carrier_phase(
                symbols, recovery.ConstantPhase(symbols=ref, num_skip_symbols=200)
            )

    def test_dtype_preserved(self, xp):
        """complex64 input -> complex64 output."""
        ref = _clean_qam16(xp, 256, seed=0)
        out = recovery.correct_carrier_phase(
            ref * xp.array(np.exp(1j * 0.5), dtype=ref.dtype),
            recovery.ConstantPhase(symbols=ref),
        )
        assert out.dtype == ref.dtype

    def test_signal_input_uses_reference(self, xp, xpt):
        """Signal input: the samples are rotated against ``sig.reference``."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=self.N,
            symbol_rate=1e6,
            sps=1,
            pulse=RRC(0.35),
            rng=9,
        ).to(device_of(xp))
        ref = sig.reference.symbols
        sig = sig.replace(samples=ref * xp.array(np.exp(1j * 0.7), dtype=ref.dtype))
        sig = apply_awgn(sig, esn0_db=30, rng=9)

        out_sig = recovery.correct_carrier_phase(sig, recovery.ConstantPhase())

        assert out_sig is not sig
        assert out_sig.reference is sig.reference
        residual = float(xp.abs(xp.angle(xp.mean(out_sig.samples * xp.conj(ref)))))
        assert residual < 0.02

    def test_signal_input_needs_one_sample_per_symbol(self, xp):
        """An oversampled Signal raises instead of misaligning the reference."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=256,
            symbol_rate=1e6,
            sps=2,
            pulse=RRC(0.35),
            rng=0,
        )
        with pytest.raises(ValueError, match="sps=2"):
            recovery.correct_carrier_phase(sig, recovery.ConstantPhase())

    def test_signal_input_raises_without_reference(self, xp):
        """Raises ValueError when neither ConstantPhase nor the Signal has symbols."""
        sig = generate(
            Constellation.qam(16),
            num_symbols=256,
            symbol_rate=1e6,
            sps=1,
            pulse=RRC(0.35),
            rng=0,
        )
        sig = sig.replace(reference=None)
        with pytest.raises(ValueError, match="known symbols"):
            recovery.correct_carrier_phase(sig, recovery.ConstantPhase())


class TestResolveChannelPermutation:
    """Stream-assignment resolution under both scoring metrics."""

    @staticmethod
    def _dual_pol(xp, n=4096, seed=7):
        """Two independent QPSK streams and the equalizer's swapped output."""
        s, _ = make_test_mimo_samples(
            num_channels=2, order=4, num_symbols=n, sps=1, snr_db=None, seed=seed, xp=xp
        )
        return s, s[::-1].copy()

    @pytest.mark.parametrize("metric", ["coherence", "phase_increment"])
    def test_resolves_swap(self, xp, xpt, metric):
        """A swapped output is reordered back to reference order."""
        ref, swapped = self._dual_pol(xp)
        out = recovery.resolve_channel_permutation(swapped, ref, metric=metric)
        xpt.assert_allclose(out, ref)

    def test_signal_input(self, xp, xpt):
        """A Signal's samples are reordered to its reference."""
        from commkit.core import Reference, Signal

        ref, swapped = self._dual_pol(xp)
        sig = Signal(
            samples=swapped,
            sampling_rate=1e6,
            symbol_rate=1e6,
            reference=Reference(symbols=ref),
        )
        out = recovery.resolve_channel_permutation(sig)
        assert isinstance(out, Signal)
        assert out.reference is sig.reference
        xpt.assert_allclose(out.samples, ref)

    @pytest.mark.parametrize("metric", ["coherence", "phase_increment"])
    def test_identity_is_a_no_op(self, xp, xpt, metric):
        """Already-aligned streams are returned in the same order."""
        ref, _ = self._dual_pol(xp)
        out = recovery.resolve_channel_permutation(ref, ref, metric=metric)
        xpt.assert_allclose(out, ref)

    def test_phase_increment_survives_a_frequency_offset(self, xp, xpt):
        """The metric that exists for carrier-phase-intact records.

        With the carrier left on, ``|Σ y·conj(s)|`` averages a rotating phasor
        toward zero for *every* pairing, so the coherence scores collapse below
        even the weak-match threshold and the assignment is arbitrary.  The
        phase-increment metric differences the phase error first and is
        unaffected.
        """
        from commkit.recovery.corrections import _pairing_scores

        ref, swapped = self._dual_pol(xp)
        n = ref.shape[-1]
        # 0.01 cycles/symbol: many full rotations across the record.
        ramp = xp.exp(2j * np.pi * 0.01 * xp.arange(n, dtype=xp.float64))
        spun = (swapped * ramp[None, :]).astype(ref.dtype)

        coh = _pairing_scores(spun, ref, xp, "coherence")
        assert float(np.max(coh)) < 0.3, "coherence should collapse under a FOE"

        out = recovery.resolve_channel_permutation(spun, ref, metric="phase_increment")
        # Correct pairing leaves only the common ramp on each channel.
        xpt.assert_allclose(out * xp.conj(ramp)[None, :], ref, atol=1e-6)

    def test_phase_increment_handles_branch_cut_at_pi(self, xp, xpt):
        """Channels hovering near ±pi wrap cleanly without 2π jump variance blow-up."""
        ref, swapped = self._dual_pol(xp, n=512)
        spun = xp.stack([swapped[0] * (-1.0), swapped[1] * 1j], axis=0).astype(
            ref.dtype
        )
        rng = np.random.default_rng(12)
        pn = xp.asarray(
            np.exp(1j * 0.05 * rng.standard_normal((2, 512))), dtype=ref.dtype
        )
        noisy = spun * pn
        out = recovery.resolve_channel_permutation(noisy, ref, metric="phase_increment")
        recovered = xp.stack([out[0] * (-1j), out[1] * (-1.0)], axis=0)
        expected = xp.stack([ref[0] * pn[1], ref[1] * pn[0]], axis=0)
        xpt.assert_allclose(recovered, expected, atol=1e-5)

    def test_rejects_unknown_metric(self, xp):
        ref, swapped = self._dual_pol(xp, n=64)
        with pytest.raises(ValueError, match="metric"):
            recovery.resolve_channel_permutation(swapped, ref, metric="nonsense")


class TestLogPhaseSummary:
    """Shared "phase mean/std in degrees" INFO summary (recovery._common)."""

    def test_logs_formatted_mean_and_std(self, xp, caplog):
        """Emits the prefix/mean/std/suffix in the expected combined format."""
        import logging

        from commkit.recovery.corrections import _log_phase_summary

        phi = xp.full(4, np.pi / 2)  # constant -> mean=90 deg, std=0 deg
        with caplog.at_level(logging.INFO, logger="commkit"):
            _log_phase_summary(phi, "CPR (test, %s)", ("alg",), "[C=%s]", (1,))
        assert len(caplog.records) == 1
        msg = caplog.records[0].message
        assert "CPR (test, alg)" in msg
        assert "[C=1]" in msg
        assert "mean=90.00" in msg
        assert "std=0.00" in msg

    def test_no_op_when_info_disabled(self, xp, caplog):
        """No log line and no host transfer when INFO is off."""
        import logging
        from unittest.mock import patch

        from commkit.recovery import corrections

        phi = xp.asarray([0.0, 1.0, 2.0])
        with (
            caplog.at_level(logging.WARNING, logger="commkit"),
            patch.object(corrections, "to_device") as transfer,
        ):
            corrections._log_phase_summary(phi, "CPR (test)", (), "[]", ())
        assert len(caplog.records) == 0
        transfer.assert_not_called()


class TestVvBlockPhase:
    """Shared Viterbi-Viterbi block-phase estimator (recovery._common)."""

    def test_matches_qpsk_no_noise(self, xp, xpt):
        """Noiseless QPSK at a fixed phase offset must recover that offset exactly."""
        from commkit.recovery._common import _vv_block_phase

        offset = 0.3  # radians
        symbols = xp.asarray(
            [np.exp(1j * (k * np.pi / 2 + offset)) for k in range(64)],
            dtype=xp.complex64,
        )[None, :]  # (1, 64)

        phi_u = _vv_block_phase(
            symbols,
            xp,
            M=4,
            project=False,
            bias=0.0,
            block_size=16,
            joint_channels=False,
        )
        assert phi_u.shape == (1, 4)
        xpt.assert_allclose(phi_u, offset, atol=1e-4)

    def test_joint_channels_broadcasts_identical_rows(self, xp, xpt):
        """joint_channels=True must return broadcast-identical rows across C."""
        from commkit.recovery._common import _vv_block_phase

        offset = -0.2
        base = xp.asarray(
            [np.exp(1j * (k * np.pi / 2 + offset)) for k in range(32)],
            dtype=xp.complex64,
        )
        symbols = xp.stack([base, base])  # (2, 32) - identical channels

        phi_u = _vv_block_phase(
            symbols,
            xp,
            M=4,
            project=False,
            bias=0.0,
            block_size=16,
            joint_channels=True,
        )
        assert phi_u.shape == (2, 2)
        xpt.assert_array_equal(phi_u[0], phi_u[1])


class TestInterpBlockPhases:
    """Block phases to every symbol (recovery._common)."""

    @pytest.mark.parametrize("N,block_size", [(64, 16), (70, 16), (31, 8), (16, 16)])
    def test_matches_numpy_interp(self, xp, xpt, N, block_size):
        """Linear between the block centers, held at the end values outside."""
        from commkit.recovery._common import _interp_block_phases

        rng = np.random.default_rng(0)
        n_blocks = N // block_size
        phi = rng.standard_normal((2, n_blocks))
        centers = np.arange(n_blocks) * block_size + (block_size - 1) / 2
        expected = np.stack([np.interp(np.arange(N), centers, row) for row in phi])
        out = _interp_block_phases(xp.asarray(phi), N, block_size, xp)
        assert out.dtype == xp.float64
        xpt.assert_allclose(out, xp.asarray(expected), rtol=0, atol=1e-14)


class TestCycleSlipLongRecords:
    """The running sums of the slip predictor do not drift over long records."""

    def test_long_ramp_has_no_false_slips(self, xp):
        """An exact ramp (1e5 rad offset, 0.01 rad per block) over 4e6 blocks
        has no slip.  The rolling sum updates alone accumulated rounding until
        the prediction left the 0.1 rad threshold: 2 633 392 false repairs at
        this length (none at 1e6); refreshed once per window, none."""
        y = 1e5 + 0.01 * np.arange(4_000_000)
        out = recovery.correct_cycle_slips(
            xp.asarray(y), symmetry=16, history=20, threshold=0.1
        )
        np.testing.assert_array_equal(to_numpy(out), y)


class TestSmoothPhaseEdges:
    """The Wiener smoother filters a mirrored track, not a periodic one."""

    def test_edges_are_as_good_as_the_interior(self, xp):
        """Random walk q = 1e-3 rad² in r = 1e-2 rad² noise, 20 records of
        4096: the rms error over the first and last 20 samples is 1.08x the
        interior's; filtered circularly it was 2.7x (the ends blended)."""
        q, r, n = 1e-3, 1e-2, 4096
        rng = np.random.default_rng(1)
        walks = np.cumsum(rng.normal(0, np.sqrt(q), (20, n)), axis=-1)
        y = walks + rng.normal(0, np.sqrt(r), (20, n))
        err = (
            to_numpy(
                recovery.smooth_phase(
                    xp.asarray(y), process_variance=q, measurement_variance=r
                )
            )
            - walks
        )
        edge = np.sqrt(np.mean(np.concatenate([err[:, :20], err[:, -20:]]) ** 2))
        interior = np.sqrt(np.mean(err[:, 200:-200] ** 2))
        assert edge < 1.3 * interior


class TestCorrectionValidation:
    """Parameter validation on smooth_phase and resolve_phase_ambiguity."""

    def test_smooth_phase_validation(self, xp):
        phi = xp.zeros(16, dtype=xp.float64)
        with pytest.raises(ValueError, match="not both"):
            recovery.smooth_phase(
                phi,
                process_variance=1e-4,
                measurement_variance=1e-2,
                linewidth=1e5,
                sampling_rate=1e9,
            )
        with pytest.raises(ValueError, match="variance"):
            recovery.smooth_phase(phi, process_variance=0.0, measurement_variance=1e-2)
        with pytest.raises(ValueError, match="variance"):
            recovery.smooth_phase(phi, process_variance=1e-4, measurement_variance=-1.0)
        with pytest.raises(ValueError, match="linewidth"):
            recovery.smooth_phase(
                phi, linewidth=-1.0, sampling_rate=1e9, measurement_variance=1e-2
            )
        with pytest.raises(ValueError, match="sampling_rate"):
            recovery.smooth_phase(
                phi, linewidth=1e5, sampling_rate=0.0, measurement_variance=1e-2
            )
        with pytest.raises(ValueError, match="non-empty"):
            recovery.smooth_phase(
                xp.zeros(0, dtype=xp.float64),
                process_variance=1e-4,
                measurement_variance=1e-2,
            )

    def test_resolve_phase_ambiguity_validation(self, xp):
        sym = xp.ones(16, dtype=xp.complex64)
        with pytest.raises(ValueError, match="symmetry"):
            recovery.resolve_phase_ambiguity(sym, sym, symmetry=0)
        with pytest.raises(TypeError, match="symmetry"):
            recovery.resolve_phase_ambiguity(sym, sym, symmetry=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="num_skip_symbols"):
            recovery.resolve_phase_ambiguity(sym, sym, symmetry=4, num_skip_symbols=-1)
        with pytest.raises(TypeError, match="num_skip_symbols"):
            recovery.resolve_phase_ambiguity(
                sym,
                sym,
                symmetry=4,
                num_skip_symbols=1.5,  # type: ignore[arg-type]
            )
