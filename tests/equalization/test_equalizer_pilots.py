"""Tests for pilot-aided and pilot-only adaptive equalization across all 7 equalizers."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from commkit import equalization as E
from commkit.core import Preamble, SingleCarrierFrame
from commkit.mapping import Constellation
from commkit.recovery import BPS, PLL, CycleSlip
from tests.common import scoring
from tests.common.conversions import to_numpy
from tests.common.signals import make_channel_signal, make_wiener_phase

C16 = Constellation.qam(16)


def _isi_signal(
    constellation,
    num_symbols: int,
    *,
    esn0_db: float = 22.0,
    phase_rad: float = 0.0,
    theta: float | None = None,
    num_channels: int = 1,
    sps: int = 2,
    seed: int = 0,
    xp=np,
):
    """RRC record through a 4-tap complex ISI channel (optional rotation/MIMO)."""
    rx = make_channel_signal(
        constellation,
        num_symbols,
        isi_taps=[0.2, 1.0, 0.25j, -0.1],
        frac_delay=0.25 if sps > 1 else 0.0,
        theta=theta,
        esn0_db=esn0_db,
        num_channels=num_channels,
        sps=sps,
        seed=seed,
    )
    if phase_rad != 0.0:
        rx = rx.replace(
            samples=(rx.samples * np.exp(1j * phase_rad)).astype(np.complex64)
        )
    return rx.to("gpu" if xp is not np else "cpu")


def _comb_pilots(
    ref: np.ndarray, period: int, *, pilots_only: bool = False, gain_db: float = 0.0
):
    mask = np.zeros(ref.shape[-1], dtype=bool)
    mask[::period] = True
    return E.EqualizerPilots(
        ref[..., mask], mask, gain_db=gain_db, pilots_only=pilots_only
    )


def _cold_like(st: E.EqualizerState) -> E.EqualizerState:
    c = st.num_channels
    w = np.zeros((c, c, st.num_taps), dtype=np.complex64)
    for i in range(c):
        w[i, i, st.lead] = 1.0
    return dataclasses.replace(
        st,
        weights=w,
        pending=np.zeros((c, st.lead), dtype=np.complex64),
        overlap=0,
        inverse_correlation=None,
        carrier=None,
    )


def _stitch(a, b, overlap: int) -> np.ndarray:
    a_np, b_np = to_numpy(a), to_numpy(b)
    return np.concatenate([a_np[..., : a_np.shape[-1] - overlap], b_np], axis=-1)


class TestEqualizerPilotsObject:
    """Validation, equality and frame factory of EqualizerPilots."""

    def test_pilots_only_validation_and_equality(self):
        mask = np.array([True, False, True, False])
        vals = np.array([1 + 0j, -1 + 0j], dtype=np.complex64)
        p_hybrid = E.EqualizerPilots(vals, mask)
        p_only = E.EqualizerPilots(vals, mask, pilots_only=True)
        assert p_hybrid.pilots_only is False
        assert p_only.pilots_only is True
        assert p_hybrid != p_only
        assert p_only == E.EqualizerPilots(vals, mask, pilots_only=True)
        assert hash(p_only) == hash(E.EqualizerPilots(vals, mask, pilots_only=True))

        with pytest.raises(TypeError, match="pilots_only must be a bool"):
            E.EqualizerPilots(vals, mask, pilots_only=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="gain_db"):
            E.EqualizerPilots(vals, mask, gain_db=float("nan"))

    def test_from_frame_forwards_pilots_only(self):
        frame = SingleCarrierFrame(
            payload_num_symbols=126,
            pilot_pattern="comb",
            pilot_period=8,
            preamble=Preamble(sequence_type="barker", num_symbols=13),
        )
        p = E.EqualizerPilots.from_frame(frame, pilots_only=True)
        assert p.pilots_only is True
        assert p.mask.size == frame.num_symbols


class TestPilotAidedNonBlind:
    """Hybrid and pilots_only pilot-aided equalization on lms, rls and block_lms."""

    @pytest.mark.allow_warnings
    @pytest.mark.parametrize(
        "pilots_only", [False, True], ids=["hybrid", "pilots-only"]
    )
    def test_lms_and_block_lms_resolve_phase_and_isi(self, xp, pilots_only):
        """With 10% periodic pilots and no leading training, both lms and
        block_lms equalize the 4-tap ISI channel and a 1 rad phase rotation
        (SER < 1e-3 over the last quarter; blind DD without pilots fails with
        SER > 0.5)."""
        n_sym = 20_000
        rx = _isi_signal(C16, n_sym, esn0_db=22.0, phase_rad=1.0, seed=3, xp=xp)
        ref = to_numpy(rx.reference.symbols)
        pilots = _comb_pilots(ref, 10, pilots_only=pilots_only)

        # LMS (higher step when adapting on 10% of symbols)
        step = 5e-3 if pilots_only else 2e-3
        r_lms = E.lms(rx, num_taps=21, step_size=step, pilots=pilots)
        assert scoring.ser(to_numpy(r_lms.y_hat)[15_000:], ref[15_000:], C16) < 1e-3

        # block_lms
        b_step = 4e-3 if pilots_only else 1e-3
        r_blk = E.block_lms(
            rx, num_taps=21, step_size=b_step, block_size=128, pilots=pilots
        )
        assert scoring.ser(to_numpy(r_blk.y_hat)[15_000:], ref[15_000:], C16) < 1e-3

        # Failing baseline: blind DD without pilots fails under 1 rad rotation.
        r_blind = E.lms(rx, num_taps=21, step_size=2e-3)
        assert scoring.ser(to_numpy(r_blind.y_hat)[15_000:], ref[15_000:], C16) > 0.5

    @pytest.mark.parametrize(
        "pilots_only", [False, True], ids=["hybrid", "pilots-only"]
    )
    def test_rls_pilot_aided_siso_and_mimo(self, xp, pilots_only):
        """Symbol-spaced RLS (1 sps) with 10% periodic pilots equalizes a 2x2
        MIMO ISI + polarization-mixing (30 deg) + phase-rotated channel without
        leading training (SER < 2e-3 on the held-out half; raw un-equalized
        input fails with SER > 0.4)."""
        n_sym = 8192
        rx = _isi_signal(
            C16,
            n_sym,
            esn0_db=24.0,
            phase_rad=0.6,
            theta=np.deg2rad(30.0),
            num_channels=2,
            sps=1,
            seed=5,
            xp=xp,
        )
        ref = to_numpy(rx.reference.symbols)
        pilots = _comb_pilots(ref, 10, pilots_only=pilots_only)
        r = E.rls(
            rx,
            num_taps=11,
            forgetting_factor=0.995,
            regularization=0.1,
            pilots=pilots,
        )
        y = to_numpy(r.y_hat)
        n_out = y.shape[-1]
        assert np.all(
            scoring.ser(y[:, n_out // 2 :], ref[:, n_out // 2 : n_out], C16) < 2e-3
        )
        # Failing baseline: un-equalized input is badly rotated and cross-coupled.
        raw = to_numpy(rx.samples)
        assert np.all(
            scoring.ser(raw[:, n_out // 2 : n_out], ref[:, n_out // 2 : n_out], C16)
            > 0.4
        )

    def test_training_plus_pilots_combined(self, xp):
        """Leading training symbols plus periodic payload pilots work together
        in lms, rls and block_lms (including a block straddling n_train)."""
        n_sym = 8192
        rx = _isi_signal(C16, n_sym, esn0_db=24.0, phase_rad=0.7, sps=1, seed=9, xp=xp)
        ref = to_numpy(rx.reference.symbols)
        n_train = 150  # intentionally not a multiple of block_size=64
        mask = np.zeros(n_sym, dtype=bool)
        mask[n_train::16] = True
        pilots = E.EqualizerPilots(ref[mask], mask, pilots_only=True)
        train = xp.asarray(ref[:n_train])

        for name, r in (
            ("lms", E.lms(rx, train, num_taps=11, step_size=8e-3, pilots=pilots)),
            (
                "rls",
                E.rls(rx, train, num_taps=11, forgetting_factor=0.995, pilots=pilots),
            ),
            (
                "block_lms",
                E.block_lms(rx, train, num_taps=11, block_size=64, pilots=pilots),
            ),
        ):
            y = to_numpy(r.y_hat)
            n_out = y.shape[-1]
            assert scoring.ser(y[n_out // 2 :], ref[n_out // 2 : n_out], C16) < 1e-3, (
                name
            )


class TestPilotsOnlyInvariants:
    """Exact invariants of pilots_only=True across all 7 adaptive equalizers."""

    @pytest.mark.parametrize("name", ["lms", "rls", "cma", "rde"])
    def test_sequential_freezes_weights_and_zeroes_error_on_data(self, xp, name):
        """With pilots_only=True and store_weights=True, weights_history is
        identical before/after every data symbol and error is identically 0."""
        n_sym = 400
        rx = _isi_signal(C16, n_sym, esn0_db=25.0, sps=1, seed=11, xp=xp)
        ref = to_numpy(rx.reference.symbols)
        mask = np.zeros(n_sym, dtype=bool)
        mask[::8] = True
        pilots = E.EqualizerPilots(ref[mask], mask, pilots_only=True)

        kw: dict = dict(num_taps=7, store_weights=True, pilots=pilots)
        if name != "rls":
            kw["step_size"] = 1e-3
        r = getattr(E, name)(rx, **kw)
        err = to_numpy(r.error)
        wh = to_numpy(r.weights_history)
        n_out = err.shape[-1]
        data_idx = np.flatnonzero(~mask[:n_out])
        np.testing.assert_array_equal(err[data_idx], 0.0)
        for idx in data_idx:
            if idx > 0:
                np.testing.assert_array_equal(wh[idx], wh[idx - 1])

    def test_blind_pilots_only_matches_lms_exactly(self, xp, xpt):
        """With pilots_only=True and the same step_size, cma and rde match lms
        (and block_cma / block_rde match block_lms) bit for bit."""
        n_sym = 1024
        rx = _isi_signal(C16, n_sym, esn0_db=22.0, sps=2, seed=12, xp=xp)
        ref = to_numpy(rx.reference.symbols)
        pilots = _comb_pilots(ref, 10, pilots_only=True)

        # Sequential: cma and rde compute e = y - p with W -= mu*conj(e)*X,
        # lms computes e = p - y with W += mu*conj(e)*X -> outputs & weights match.
        r_lms = E.lms(rx, num_taps=11, step_size=2e-3, pilots=pilots)
        for fn in (E.cma, E.rde):
            r = fn(rx, num_taps=11, step_size=2e-3, pilots=pilots)
            xpt.assert_allclose(r.y_hat, r_lms.y_hat, rtol=1e-6, atol=1e-6)
            xpt.assert_allclose(r.weights, r_lms.weights, rtol=1e-6, atol=1e-6)
            xpt.assert_allclose(r.error, -r_lms.error, rtol=1e-6, atol=1e-6)

        # Block: block_cma and block_rde use the exact same e = p - y as block_lms.
        r_blms = E.block_lms(
            rx, num_taps=11, step_size=1e-3, block_size=64, pilots=pilots
        )
        for fn in (E.block_cma, E.block_rde):
            r = fn(rx, num_taps=11, step_size=1e-3, block_size=64, pilots=pilots)
            xpt.assert_array_equal(to_numpy(r.y_hat), to_numpy(r_blms.y_hat))
            xpt.assert_array_equal(to_numpy(r.weights), to_numpy(r_blms.weights))
            xpt.assert_array_equal(to_numpy(r.error), to_numpy(r_blms.error))

    def test_pilots_only_allows_none_constellation(self, xp, xpt):
        """lms, rls and block_lms need no constellation when pilots_only=True
        (including lms/rls with inline PLL), and produce the exact same result."""
        n_sym = 512
        rx = _isi_signal(C16, n_sym, esn0_db=22.0, sps=1, seed=14, xp=xp)
        x_arr = rx.samples
        ref = to_numpy(rx.reference.symbols)
        pilots = _comb_pilots(ref, 8, pilots_only=True)

        for name, extra in [
            ("lms", dict(step_size=2e-3)),
            ("lms", dict(step_size=2e-3, cpr=PLL(normalized_bandwidth=0.01))),
            ("rls", dict(forgetting_factor=0.99)),
            ("rls", dict(forgetting_factor=0.99, cpr=PLL(normalized_bandwidth=0.01))),
            ("block_lms", dict(step_size=1e-3, block_size=64)),
        ]:
            fn = getattr(E, name)
            r_none = fn(
                x_arr, num_taps=7, sps=1, constellation=None, pilots=pilots, **extra
            )
            r_c16 = fn(
                x_arr, num_taps=7, sps=1, constellation=C16, pilots=pilots, **extra
            )
            xpt.assert_array_equal(to_numpy(r_none.y_hat), to_numpy(r_c16.y_hat))
            xpt.assert_array_equal(to_numpy(r_none.weights), to_numpy(r_c16.weights))

        # With inline BPS, constellation is still required even for pilots_only.
        with pytest.raises(ValueError, match="constellation"):
            E.block_lms(
                x_arr,
                num_taps=7,
                sps=1,
                block_size=64,
                constellation=None,
                cpr=BPS(),
                pilots=pilots,
            )

    def test_cma_pilots_only_on_shaped_qam_no_kurtosis_warning(self, xp):
        """With pilots_only=True on near-Gaussian shaped 64-QAM, cma and
        block_cma bypass the Godard criterion and emit no kurtosis WARNING."""
        shaped = Constellation.qam(64).shaped(entropy=4.5)
        n_sym = 12_000
        rx = _isi_signal(
            shaped, n_sym, esn0_db=22.0, phase_rad=0.6, sps=2, seed=17, xp=xp
        )
        ref = to_numpy(rx.reference.symbols)
        pilots = _comb_pilots(ref, 8, pilots_only=True)

        # No allow_warnings marker: any WARNING fails the test automatically.
        r_seq = E.cma(rx, num_taps=15, step_size=5e-3, pilots=pilots)
        r_blk = E.block_cma(
            rx, num_taps=15, step_size=2e-3, block_size=128, pilots=pilots
        )
        # Shaped 64-QAM EVM drops well below un-equalized baseline.
        assert scoring.evm_rms(to_numpy(r_seq.y_hat)[8000:], ref[8000:]) < 0.12
        assert scoring.evm_rms(to_numpy(r_blk.y_hat)[8000:], ref[8000:]) < 0.12
        assert scoring.evm_rms(to_numpy(rx.samples)[::2][8000:], ref[8000:]) > 0.5


class TestPilotAidedInlineCPR:
    """Inline PLL and BPS with pilot-aided lms, rls and block_lms."""

    @pytest.mark.allow_warnings
    @pytest.mark.parametrize(
        "pilots_only", [False, True], ids=["hybrid", "pilots-only"]
    )
    def test_pll_tracks_phase_noise_with_pilots(self, xp, pilots_only):
        """Pilot-aided LMS + inline PLL tracks Wiener phase noise plus a small
        residual frequency offset on an ISI channel without leading training
        (and coasts cleanly with its frequency integrator between pilots when
        pilots_only=True); without CPR, phase rotation defeats LMS."""
        n_sym = 8192
        rx = _isi_signal(C16, n_sym, esn0_db=22.0, sps=1, seed=21, xp=xp)
        phase = make_wiener_phase(n_sym, linewidth=1e-5, sample_rate=1.0, seed=22)
        phase = phase + 2 * np.pi * 5e-4 * np.arange(n_sym)
        rot = xp.asarray(np.exp(1j * phase).astype(np.complex64))
        rx = rx.replace(samples=rx.samples * rot)
        ref = to_numpy(rx.reference.symbols)
        pilots = _comb_pilots(ref, 8, pilots_only=pilots_only)

        pll = PLL(normalized_bandwidth=0.05 if pilots_only else 0.02)
        r = E.lms(rx, num_taps=11, step_size=5e-3, cpr=pll, pilots=pilots)
        assert scoring.ser(to_numpy(r.y_hat)[4096:], ref[4096:], C16) < 5e-3
        # Baseline: without CPR, the frequency offset defeats LMS alone.
        r_nocpr = E.lms(rx, num_taps=11, step_size=5e-3, pilots=pilots)
        assert scoring.ser(to_numpy(r_nocpr.y_hat)[4096:], ref[4096:], C16) > 0.1

    @pytest.mark.parametrize(
        "pilots_only", [False, True], ids=["hybrid", "pilots-only"]
    )
    def test_block_lms_bps_with_pilots(self, xp, pilots_only):
        """block_lms with inline BPS and periodic pilots tracks Wiener phase
        noise (delta_nu * T = 1e-5) on an ISI channel in both hybrid and
        pilots_only modes."""
        n_sym = 8192
        rx = _isi_signal(C16, n_sym, esn0_db=22.0, sps=1, seed=23, xp=xp)
        phase = make_wiener_phase(n_sym, linewidth=1e-5, sample_rate=1.0, seed=24)
        rot = xp.asarray(np.exp(1j * phase).astype(np.complex64))
        rx = rx.replace(samples=rx.samples * rot)
        ref = to_numpy(rx.reference.symbols)
        pilots = _comb_pilots(ref, 8, pilots_only=pilots_only)

        bps = BPS(test_phases=32, block_size=32, cycle_slip=CycleSlip())
        r = E.block_lms(
            rx,
            ref[:256],
            num_taps=11,
            step_size=3e-3,
            block_size=128,
            cpr=bps,
            pilots=pilots,
        )
        assert scoring.ser(to_numpy(r.y_hat)[4096:], ref[4096:], C16) < 5e-3


class TestPilotContinuation:
    """Bit-exact chunked continuation with pilots across non-blind and blind equalizers."""

    @pytest.mark.parametrize("name", ["lms", "rls", "block_lms", "cma", "block_cma"])
    @pytest.mark.parametrize(
        "pilots_only", [False, True], ids=["hybrid", "pilots-only"]
    )
    def test_chunked_continuation_with_pilots(self, xp, name, pilots_only):
        sps = 1 if name == "rls" else 2
        n_sym1, n_sym2 = 600, 700
        rx = _isi_signal(C16, n_sym1 + n_sym2, esn0_db=22.0, sps=sps, seed=31, xp=xp)
        ref = to_numpy(rx.reference.symbols)
        mask = np.zeros(n_sym1 + n_sym2, dtype=bool)
        mask[::10] = True

        def make_p(span):
            return E.EqualizerPilots(
                ref[span][mask[span]], mask[span], gain_db=3.0, pilots_only=pilots_only
            )

        kw: dict = dict(sps=sps, num_taps=7, constellation=C16)
        if name.startswith("block_"):
            kw["block_size"] = 64
        x = rx.samples
        n1 = n_sym1 * sps
        fn = getattr(E, name)

        r1 = fn(x[:n1], **kw, pilots=make_p(slice(None, n_sym1)))
        k = n_sym1 - r1.state.overlap - r1.tail_trim
        r2 = fn(x[n1:], **kw, pilots=make_p(slice(k, None)), state=r1.state)
        full = fn(x, **kw, pilots=make_p(slice(None)), state=_cold_like(r1.state))

        stitched = _stitch(r1.y_hat, r2.y_hat, r1.state.overlap)
        np.testing.assert_array_equal(stitched, to_numpy(full.y_hat))
        np.testing.assert_array_equal(to_numpy(r2.weights), to_numpy(full.weights))


class TestBlockPilotsCUDAGraph:
    """GPU CUDA graph capture for pilot-aided block_lms, block_cma and block_rde."""

    @pytest.mark.gpu_only
    @pytest.mark.parametrize("equalizer", ["block_lms", "block_cma", "block_rde"])
    @pytest.mark.parametrize(
        "pilots_only", [False, True], ids=["hybrid", "pilots-only"]
    )
    @pytest.mark.parametrize("n_sym", [4096, 4150])
    def test_pilot_block_cuda_graph_matches_eager(
        self, equalizer, pilots_only, n_sym, xp, xpt, monkeypatch
    ):
        """Captured CUDA graphs with staged pilots equal the eager loop bit for
        bit on exact and partial-tail records, and capture actually fires."""
        from commkit._cuda.graphs import GraphRunner

        captured: list[object] = []
        orig_run = GraphRunner.run

        def spy_run(self, key, fn):
            before = len(self._graphs)
            orig_run(self, key, fn)
            if len(self._graphs) > before:
                captured.append(key)

        monkeypatch.setattr(GraphRunner, "run", spy_run)

        rx = _isi_signal(
            C16, n_sym, esn0_db=22.0, sps=2, num_channels=2, seed=40, xp=xp
        )
        ref = to_numpy(rx.reference.symbols)
        pilots = _comb_pilots(ref, 12, pilots_only=pilots_only, gain_db=2.0)

        kw: dict = dict(
            num_taps=15,
            block_size=128,
            step_size=1e-3,
            pilots=pilots,
        )
        fn = getattr(E, equalizer)
        r_graph = fn(rx, **kw, cuda_graph=True)
        assert captured, f"{equalizer} did not capture a CUDA graph with pilots"
        r_eager = fn(rx, **kw, cuda_graph=False)

        xpt.assert_array_equal(to_numpy(r_graph.y_hat), to_numpy(r_eager.y_hat))
        xpt.assert_array_equal(to_numpy(r_graph.error), to_numpy(r_eager.error))
        xpt.assert_array_equal(to_numpy(r_graph.weights), to_numpy(r_eager.weights))

    @pytest.mark.gpu_only
    @pytest.mark.parametrize(
        "pilots_only", [False, True], ids=["hybrid", "pilots-only"]
    )
    def test_block_lms_pilots_training_bps_cuda_graph_matches_eager(
        self, pilots_only, xp, xpt
    ):
        """block_lms with leading training + pilots + inline BPS + CycleSlip
        matches eager bit for bit under CUDA graph capture."""
        n_sym = 4150
        rx = _isi_signal(C16, n_sym, esn0_db=22.0, sps=1, seed=42, xp=xp)
        phase = make_wiener_phase(n_sym, linewidth=2e-4, sample_rate=1.0, seed=43)
        rx = rx.replace(
            samples=rx.samples * xp.asarray(np.exp(1j * phase).astype(np.complex64))
        )
        ref = to_numpy(rx.reference.symbols)
        n_train = 300  # straddles block_size=128
        mask = np.zeros(n_sym, dtype=bool)
        mask[n_train::10] = True
        pilots = E.EqualizerPilots(ref[mask], mask, pilots_only=pilots_only)
        bps = BPS(test_phases=32, block_size=16, cycle_slip=CycleSlip())

        kw = dict(
            num_taps=11,
            step_size=1e-3,
            block_size=128,
            cpr=bps,
            pilots=pilots,
        )
        r_graph = E.block_lms(rx, ref[:n_train], **kw, cuda_graph=True)
        r_eager = E.block_lms(rx, ref[:n_train], **kw, cuda_graph=False)

        xpt.assert_array_equal(to_numpy(r_graph.y_hat), to_numpy(r_eager.y_hat))
        xpt.assert_array_equal(
            to_numpy(r_graph.phase_trajectory), to_numpy(r_eager.phase_trajectory)
        )
        xpt.assert_array_equal(to_numpy(r_graph.weights), to_numpy(r_eager.weights))
