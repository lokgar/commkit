"""state= continuation: chunked runs equal one uninterrupted run exactly."""

import dataclasses

import numpy as np
import pytest

from commkit import equalization as E
from commkit.equalization import EqualizerState
from commkit.mapping import Constellation
from commkit.recovery import BPS, PLL, CycleSlip
from tests.common.conversions import to_numpy

C16 = Constellation.qam(16)


def _signal(num_ch: int, n_sym: int, sps: int, seed: int = 3):
    """16-QAM through a short ISI channel (and cross-talk for MIMO), with a
    slow phase ramp and noise.  Returns ``(C, n_sym*sps)`` and ``(C, n_sym)``."""
    rng = np.random.default_rng(seed)
    s = C16.points[rng.integers(0, 16, (num_ch, n_sym))]
    x = np.repeat(s, sps, axis=-1)
    x = np.stack([np.convolve(r, [0.1, 1, 0.2j], mode="same") for r in x])
    if num_ch == 2:
        x = np.stack([x[0] + 0.2 * x[1], x[1] - 0.15 * x[0]])
    x = x * np.exp(1j * (0.3 + 0.001 * np.arange(x.shape[-1])))
    x = x + 0.02 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return x.astype(np.complex64), s.astype(np.complex64)


def _cold_like(state: EqualizerState) -> EqualizerState:
    """A state that starts cold (identity taps, zero left padding, cold CPR
    and P, no past decisions) but with ``state``'s normalization, so an uninterrupted run
    normalizes exactly like the first chunk did."""
    w = np.zeros_like(state.weights)
    for c in range(state.num_channels):
        w[c, c, state.num_taps // 2] = 1
    return dataclasses.replace(
        state,
        weights=w,
        pending=np.zeros((state.num_channels, state.lead), np.complex64),
        overlap=0,
        carrier=None,
        inverse_correlation=None,
        decision_history=None
        if state.decision_history is None
        else np.zeros_like(state.decision_history),
    )


def _stitch(first, second, overlap):
    first = to_numpy(first)
    return np.concatenate(
        [first[..., : first.shape[-1] - overlap], to_numpy(second)], -1
    )


TRAINED = {"lms", "rls", "block_lms"}

CASES = [
    ("lms", {}),
    ("lms", {"cpr": PLL(cycle_slip=CycleSlip())}),
    ("lms", {"cpr": BPS(test_phases=16, block_size=8, joint_channels=True)}),
    ("lms", {"num_feedback_taps": 2}),
    ("rls", {}),
    ("rls", {"num_feedback_taps": 3}),
    ("rls", {"cpr": BPS(test_phases=16, block_size=8, cycle_slip=CycleSlip())}),
    ("cma", {}),
    ("rde", {}),
    ("block_lms", {"block_size": 64}),
    (
        "block_lms",
        {
            "block_size": 64,
            "cpr": BPS(test_phases=16, block_size=8, cycle_slip=CycleSlip()),
        },
    ),
    ("block_cma", {"block_size": 64}),
    ("block_rde", {"block_size": 64}),
]


@pytest.mark.allow_warnings
@pytest.mark.parametrize(
    ("name", "extra"), CASES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CASES)]
)
@pytest.mark.parametrize("num_ch", [1, 2])
@pytest.mark.parametrize("sps", [1, 2])
def test_chunked_equals_uninterrupted(name, extra, num_ch, sps, xp):
    """Outputs, errors, phase and final weights of two chunks stitched with
    ``state.overlap`` equal one run over the whole record, bit for bit."""
    n1, n2 = 1001 * sps + (sps - 1), 1500 * sps  # chunk 1 ends mid-symbol
    x_np, s_np = _signal(num_ch, (n1 + n2) // sps + 1, sps)
    x_np = x_np[:, : n1 + n2]
    if num_ch == 1:
        x_np, s_np = x_np[0], s_np[0]
    x = xp.asarray(x_np)
    fn = getattr(E, name)
    kw = dict(sps=sps, num_taps=7, constellation=C16, **extra)
    data = (xp.asarray(s_np[..., :300]),) if name in TRAINED else ()

    r1 = fn(x[..., :n1], *data, **kw)
    r2 = fn(x[..., n1:], *((None,) if data else ()), **kw, state=r1.state)
    full = fn(x, *data, **kw, state=_cold_like(r1.state))
    ov = r1.state.overlap

    np.testing.assert_array_equal(_stitch(r1.y_hat, r2.y_hat, ov), to_numpy(full.y_hat))
    np.testing.assert_array_equal(_stitch(r1.error, r2.error, ov), to_numpy(full.error))
    np.testing.assert_array_equal(to_numpy(r2.weights), to_numpy(full.weights))
    if full.phase_trajectory is not None:
        np.testing.assert_array_equal(
            _stitch(r1.phase_trajectory, r2.phase_trajectory, ov),
            to_numpy(full.phase_trajectory),
        )


@pytest.mark.parametrize("name", ["cma", "block_cma"])
def test_chunked_pilots_with_deboost(name, xp):
    """Pilot references and de-boosting continue at the resumed symbol."""
    sps, n_sym1, n_sym2 = 2, 1000, 1500
    x_np, s_np = _signal(1, n_sym1 + n_sym2, sps)
    mask = np.zeros(n_sym1 + n_sym2, dtype=bool)
    mask[::10] = True
    gain = 10 ** (3.0 / 20)
    x_np = x_np[0] * np.repeat(np.where(mask, gain, 1.0), sps).astype(np.float32)
    s0 = s_np[0]

    def pilots(span):
        return E.EqualizerPilots(s0[span][mask[span]], mask[span], gain_db=3.0)

    fn = getattr(E, name)
    kw = dict(sps=sps, num_taps=7, constellation=C16)
    if name == "block_cma":
        kw["block_size"] = 64
    x = xp.asarray(x_np)
    n1 = n_sym1 * sps

    r1 = fn(x[:n1], **kw, pilots=pilots(slice(None, n_sym1)))
    k = n_sym1 - r1.state.overlap  # first symbol of the continued call
    r2 = fn(x[n1:], **kw, pilots=pilots(slice(k, None)), state=r1.state)
    full = fn(x, **kw, pilots=pilots(slice(None)), state=_cold_like(r1.state))

    np.testing.assert_array_equal(
        _stitch(r1.y_hat, r2.y_hat, r1.state.overlap), to_numpy(full.y_hat)
    )


@pytest.mark.parametrize(
    ("first", "second", "extra"),
    [("cma", "rde", {}), ("block_cma", "block_rde", {"block_size": 64})],
)
def test_cma_state_hands_over_to_rde(first, second, extra, xp):
    """RDE continues a CMA state exactly as it continues its own: the weights,
    pending input and normalization carry over, and the new state is RDE's."""
    sps, n1 = 2, 1001 * 2
    x_np, _ = _signal(2, 2500, sps)
    x = xp.asarray(x_np)
    kw = dict(sps=sps, num_taps=7, constellation=C16, **extra)

    st = getattr(E, first)(x[:, :n1], **kw).state
    handed = getattr(E, second)(x[:, n1:], **kw, state=st)
    relabeled = dataclasses.replace(st, equalizer=second)
    own = getattr(E, second)(x[:, n1:], **kw, state=relabeled)

    np.testing.assert_array_equal(to_numpy(handed.y_hat), to_numpy(own.y_hat))
    np.testing.assert_array_equal(to_numpy(handed.weights), to_numpy(own.weights))
    assert handed.state.equalizer == second
    with pytest.raises(ValueError, match=f"equalizer='{second}'"):
        getattr(E, first)(x[:, n1:], **kw, state=handed.state)


def test_state_resumes_at_the_last_complete_window():
    """LMS: the state is taken where the zero-padded tail starts; RLS, whose
    outputs already stop there at sps=1, has nothing to recompute."""
    x, s = _signal(1, 1000, 1)
    lms = E.lms(x[0], s[0, :100], sps=1, num_taps=7, constellation=C16)
    rls = E.rls(x[0], s[0, :100], sps=1, num_taps=7, constellation=C16)
    assert lms.state.overlap == 7 // 2
    assert rls.state.overlap == 0
    assert lms.state.pending.shape == (1, 7 // 2 + 7 // 2)  # lead + overlap windows


class TestValidation:
    def _state(self):
        x, s = _signal(1, 500, 2)
        return x[0], E.lms(x[0], s[0, :50], sps=2, num_taps=7, constellation=C16).state

    def test_other_equalizer_raises(self):
        x, st = self._state()
        with pytest.raises(ValueError, match="equalizer='lms'"):
            E.cma(x, sps=2, num_taps=7, state=st)

    @pytest.mark.parametrize(
        "change", [{"num_taps": 9}, {"sps": 1}, {"cpr": PLL()}], ids=str
    )
    def test_other_configuration_raises(self, change):
        x, st = self._state()
        kw = dict(sps=2, num_taps=7, constellation=C16) | change
        with pytest.raises(ValueError, match="the state was made with"):
            E.lms(x, **kw, state=st)

    def test_initial_taps_with_state_raises(self):
        x, st = self._state()
        with pytest.raises(ValueError, match="initial_taps or state"):
            E.lms(
                x,
                sps=2,
                num_taps=7,
                constellation=C16,
                state=st,
                initial_taps=st.weights,
            )

    def test_center_tap_with_state_raises(self):
        x, st = self._state()
        with pytest.raises(ValueError, match="center_tap"):
            E.lms(x, sps=2, num_taps=7, constellation=C16, state=st, center_tap=2)

    def test_not_a_state_raises(self):
        x, _ = self._state()
        with pytest.raises(TypeError, match="EqualizerState"):
            E.lms(x, sps=2, num_taps=7, constellation=C16, state={"weights": 1})


class TestResultSignal:
    """result.signal: the 1-SPS output with the reference cut to it."""

    def _sig(self, n_sym=1200):
        from commkit import generate
        from commkit.filtering import RRC

        return generate(
            C16, num_symbols=n_sym, symbol_rate=1e6, sps=2, pulse=RRC(0.2), rng=4
        )

    def test_rls_reference_is_cut_to_the_output(self):
        sig = self._sig()
        res = E.rls(sig, sig.reference.symbols[:200], num_taps=7)
        n = res.y_hat.shape[-1]
        assert n == sig.reference.symbols.shape[-1] - 7 // 2
        assert res.signal.sampling_rate == sig.symbol_rate
        assert res.signal.reference.symbols.shape[-1] == n
        np.testing.assert_array_equal(
            res.signal.reference.symbols, sig.reference.symbols[:n]
        )

    def test_continued_signal_starts_at_its_own_symbols(self):
        sig = self._sig()
        n1 = 600 * 2
        first = sig.replace(samples=sig.samples[:n1], reference=sig.reference.head(600))
        tail = sig.reference.symbols[600:]
        from commkit.core import Reference

        second = sig.replace(samples=sig.samples[n1:], reference=Reference(tail))
        r1 = E.lms(first, sig.reference.symbols[:200], num_taps=7)
        r2 = E.lms(second, None, num_taps=7, state=r1.state)
        ov = r1.state.overlap
        np.testing.assert_array_equal(r2.signal.samples, r2.y_hat[ov:])
        np.testing.assert_array_equal(r2.signal.reference.symbols, tail)
        assert r1.signal.samples.shape[-1] == 600

    def test_rls_continued_signal_aligns_with_reference(self):
        """RLS trims its tail without overlap; chunk 2 still starts with carried
        pending symbols, so r2.signal must strip them to align with second.reference."""
        from commkit import metrics
        from commkit.core import Reference

        sig = self._sig()
        c1, c2 = 400, 350
        n1, n2 = c1 * 2, c2 * 2
        tail1 = sig.reference.symbols[c1 : c1 + c2]
        tail2 = sig.reference.symbols[c1 + c2 :]
        s1 = sig.replace(samples=sig.samples[:n1], reference=sig.reference.head(c1))
        s2 = sig.replace(samples=sig.samples[n1 : n1 + n2], reference=Reference(tail1))
        s3 = sig.replace(samples=sig.samples[n1 + n2 :], reference=Reference(tail2))

        r1 = E.rls(s1, sig.reference.symbols[:200], num_taps=11)
        r2 = E.rls(s2, None, num_taps=11, state=r1.state)
        r3 = E.rls(s3, None, num_taps=11, state=r2.state)
        assert metrics.ser(r2.signal, num_skip_symbols=20) == 0.0
        assert metrics.ser(r3.signal, num_skip_symbols=20) == 0.0


@pytest.mark.parametrize("eq_name", ["lms", "rls"])
@pytest.mark.parametrize("joint", [False, True])
def test_bps_anchor_persists_across_resume(eq_name, joint):
    """Training that spans a chunk boundary (and the internal resume split)
    matches an uninterrupted run bit for bit with inline BPS."""
    sps = 2
    n_sym = 200
    n1 = 100
    x, s = _signal(2, n_sym, sps)
    kw = dict(
        sps=sps,
        num_taps=7,
        constellation=C16,
        cpr=BPS(test_phases=32, block_size=16, joint_channels=joint),
    )
    fn = getattr(E, eq_name)
    r1 = fn(x[:, : n1 * sps], s[:, :n1], **kw)
    ov = r1.state.overlap
    k = r1.y_hat.shape[-1] - ov
    r2 = fn(x[:, n1 * sps :], s[:, k:], **kw, state=r1.state)
    full = fn(x, s, **kw, state=_cold_like(r1.state))

    np.testing.assert_array_equal(_stitch(r1.y_hat, r2.y_hat, ov), to_numpy(full.y_hat))
    np.testing.assert_array_equal(
        _stitch(r1.phase_trajectory, r2.phase_trajectory, ov),
        to_numpy(full.phase_trajectory),
    )
    np.testing.assert_array_equal(to_numpy(r2.weights), to_numpy(full.weights))


@pytest.mark.parametrize("joint", [False, True])
def test_block_bps_anchor_persists_across_resume(joint, xp):
    """block_lms: training that spans the chunk boundary keeps the anchor's
    trailing window (EqualizerState lost it, so the continued call anchored
    on a fresh window) and matches an uninterrupted run bit for bit."""
    sps, n_sym, n1 = 2, 640, 300
    x_np, s = _signal(2, n_sym, sps)
    x = xp.asarray(x_np)
    kw = dict(
        sps=sps,
        num_taps=7,
        constellation=C16,
        block_size=64,
        cpr=BPS(test_phases=32, block_size=16, joint_channels=joint),
    )
    train = xp.asarray(s[:, :400])
    r1 = E.block_lms(x[:, : n1 * sps], train[:, :n1], **kw)
    assert r1.state.carrier.da_hist is not None
    ov = r1.state.overlap
    k = r1.y_hat.shape[-1] - ov
    r2 = E.block_lms(x[:, n1 * sps :], train[:, k:], **kw, state=r1.state)
    full = E.block_lms(x, train, **kw, state=_cold_like(r1.state))
    np.testing.assert_array_equal(
        _stitch(r1.phase_trajectory, r2.phase_trajectory, ov),
        to_numpy(full.phase_trajectory),
    )
    np.testing.assert_array_equal(_stitch(r1.y_hat, r2.y_hat, ov), to_numpy(full.y_hat))
