"""Maximum-likelihood sequence estimation (mlse) and its whitening filter."""

import itertools

import numpy as np
import pytest
from scipy.signal import lfilter
from scipy.special import erfc

from commkit import equalization, generate
from commkit.filtering import fir_filter
from commkit.mapping import Constellation
from commkit.metrics import ser
from tests.common.conversions import to_numpy

PAM4 = Constellation.pam(4)
LEVELS = np.sort(PAM4.points.real)


def _q(x):
    return 0.5 * erfc(x / np.sqrt(2))


def _isi(h, num_symbols, sigma, seed, *, noise=None):
    """PAM-4 through the causal channel ``h`` plus white (or given) noise."""
    rng = np.random.default_rng(seed)
    sym = LEVELS[rng.integers(0, 4, num_symbols)]
    n = sigma * rng.standard_normal(num_symbols) if noise is None else noise
    return (np.convolve(sym, h)[:num_symbols] + n).astype(np.float32), sym


def _symbol_errors(decided, sym):
    return np.mean(~np.isclose(to_numpy(decided), sym, atol=1e-3))


class TestMaximumLikelihood:
    """The Viterbi decisions are the exhaustive maximum-likelihood sequence."""

    @pytest.mark.parametrize(
        ("constellation", "h", "n"),
        [
            (Constellation.pam(4), np.array([0.5, 1.0, -0.4]), 6),
            (Constellation.qam(4), np.array([1.0, 0.5 - 0.3j]), 7),
        ],
        ids=["pam4-memory2", "qpsk-memory1"],
    )
    def test_matches_exhaustive_search(self, xp, constellation, h, n):
        """Short noisy records, every sequence of ``n + L`` symbols tried
        (the ``L`` before the record free, as the detector assumes): the
        detector's sequence is the one of least squared distance, on all 20
        records (noise standard deviation 0.5, so that many records differ
        from the transmitted symbols)."""
        rng = np.random.default_rng(0)
        pts = constellation.points
        memory = len(h) - 1
        every = pts[
            np.array(list(itertools.product(range(pts.size), repeat=n + memory)))
        ]
        model = sum(
            h[k] * every[:, memory - k : memory - k + n] for k in range(memory + 1)
        )
        for _ in range(20):
            s = pts[rng.integers(0, pts.size, n + memory)]
            r = np.convolve(s, h)[memory : memory + n]
            r = r + 0.5 * rng.standard_normal(n)
            if constellation.is_complex:
                r = r + 0.5j * rng.standard_normal(n)
                r = r.astype(np.complex64)
            else:
                r = r.real.astype(np.float32)
            best = every[np.argmin(np.sum(np.abs(r - model) ** 2, axis=1)), memory:]
            got = to_numpy(
                equalization.mlse(
                    xp.asarray(r), channel_taps=h, constellation=constellation
                )
            )
            np.testing.assert_allclose(got, best, atol=1e-6)

    def test_memoryless_channel_is_the_nearest_point(self, xp, xpt):
        r = xp.asarray(np.array([-1.0, 0.1, 0.6, 2.0], dtype=np.float32))
        got = equalization.mlse(r, channel_taps=[1.0], constellation=PAM4)
        xpt.assert_allclose(got, xp.asarray(LEVELS[[0, 2, 2, 3]], dtype=xp.float32))

    def test_memoryless_zero_tap_no_warning(self, xp, xpt):
        import warnings

        r = xp.asarray(np.array([1.0, -1.0], dtype=np.float32))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = equalization.mlse(r, channel_taps=[0.0], constellation=PAM4)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        xpt.assert_allclose(got, xp.asarray([LEVELS[0], LEVELS[0]], dtype=xp.float32))

    def test_memoryless_keeps_complex64_precision(self, xp, monkeypatch):
        c = Constellation.qam(16)
        seen = []
        orig = Constellation._nearest

        def capture(self, syms):
            seen.append(syms.dtype)
            return orig(self, syms)

        monkeypatch.setattr(Constellation, "_nearest", capture)
        r = xp.ones(16, dtype=xp.complex64)
        got = equalization.mlse(r, channel_taps=[0.5 + 0.25j], constellation=c)
        assert got.dtype == xp.complex64
        assert seen == [np.complex64]


class TestSequenceErrorRate:
    """Symbol error rates against the union bound, the other detectors and
    coloured noise (Monte Carlo; the JIT-disabled kernel-coverage job leaves
    them out, the exhaustive test above covers the kernel)."""

    H = np.array([1.0, 0.8, 0.3]) / np.linalg.norm([1.0, 0.8, 0.3])

    def _union_bound(self, h, sigma, max_length=6):
        """``Σ_ε w(ε) π(ε) Q(d(ε) / 2σ)`` over the error events ``ε`` (level
        differences in steps of the PAM spacing, no run of ``L`` zeros
        inside), with ``w`` the symbols in error and ``π = Π (4 - |ε_k|)/4``
        the fraction of sequences that admit the event."""
        step, memory, total = LEVELS[1] - LEVELS[0], len(h) - 1, 0.0
        for length in range(1, max_length + 1):
            e = np.array(list(itertools.product(range(-3, 4), repeat=length)))
            e = e[(e[:, 0] != 0) & (e[:, -1] != 0)]
            zero = e == 0
            split = np.zeros(len(e), dtype=bool)
            for i in range(length - memory + 1):
                split |= np.all(zero[:, i : i + memory], axis=1)
            e = e[~split]
            d2 = np.sum(np.array([np.convolve(row, h) for row in e]) ** 2, axis=1)
            weight = np.sum(e != 0, axis=1) * np.prod((4 - np.abs(e)) / 4, axis=1)
            total += np.sum(weight * _q(np.sqrt(d2) * step / (2 * sigma)))
        return total

    def test_union_bound(self, xp):
        """``[1, 0.8, 0.3]`` (unit energy) at an SNR of 18 dB: the union bound
        over events up to 6 symbols, 3.35e-3 (3.40e-3 up to 7: converged), is
        an upper bound that tightens at high SNR; measured 0.75 of it over
        200 000 symbols (500 symbol errors, a few hundred error events:
        about 5 %; 0.85 on another seed).  Bounds 0.6 and 1.1."""
        sigma = 10 ** (-18 / 20)
        x, sym = _isi(self.H, 200_000, sigma, seed=5)
        got = equalization.mlse(xp.asarray(x), channel_taps=self.H, constellation=PAM4)
        ratio = _symbol_errors(got, sym) / self._union_bound(self.H, sigma)
        assert 0.6 < ratio < 1.1, ratio

    @pytest.mark.allow_warnings  # the decision-feedback equalizer's power check
    def test_spectral_null(self, xp):
        """Proakis channel B, whose null near half the symbol rate costs a
        linear equalizer 18 dB and a decision-feedback one several: at 20 dB
        MLSE errs on 3.6e-3 of the symbols (union bound 2.5e-3 up to 8
        symbols, still growing with the length, as long alternating events
        keep nearly the minimum distance), the trained RLS DFE of 15 + 2
        taps on 7.7e-2 (60 000 symbols).  No detector beats the matched-filter
        bound, ``1.5 Q(sqrt(SNR/5))`` = 5.8e-6 here.  Bound: MLSE at least
        5 times better than the DFE."""
        h = np.array([0.407, 0.815, 0.407]) / np.linalg.norm([0.407, 0.815, 0.407])
        x, sym = _isi(h, 60_000, 0.1, seed=6)
        mlse_ser = _symbol_errors(
            equalization.mlse(xp.asarray(x), channel_taps=h, constellation=PAM4), sym
        )
        train = xp.asarray(sym[:20_000].astype(np.complex64))
        dfe = equalization.rls(
            xp.asarray(x), train, num_taps=15, sps=1, center_tap=7,
            constellation=PAM4, num_feedback_taps=2, forgetting_factor=0.9995,
        )  # fmt: skip
        y = to_numpy(dfe.y_hat).real[20_000:]
        decided = LEVELS[np.argmin(np.abs(y[:, None] - LEVELS[None, :]), axis=1)]
        dfe_ser = np.mean(decided != sym[20_000 : 20_000 + y.size])
        assert 1.5 * _q(np.sqrt(100 / 5)) < mlse_ser < dfe_ser / 5, (mlse_ser, dfe_ser)

    def test_signal_counts_with_ser(self, xp):
        """A Signal keeps its reference, so ``ser`` counts the decisions;
        at 30 dB through ``[1, 0.5]`` nothing is wrong."""
        sig = generate(
            Constellation.qam(16), num_symbols=4000, symbol_rate=1e9,
            device="gpu" if xp is not np else "cpu",
        )  # fmt: skip
        h = np.array([1.0, 0.5])
        rx = sig.replace(samples=xp.asarray(np.convolve(to_numpy(sig.samples), h)[:4000]
                                            .astype(np.complex64)))  # fmt: skip
        decided = equalization.mlse(rx, channel_taps=h)
        assert decided.reference is sig.reference
        assert decided.samples.dtype == xp.complex64
        assert float(ser(decided)) == 0.0

    def test_whitening_before_mlse(self, xp):
        """AR(1) noise, ``a = 0.8``, at 16 dB through ``[1, 0.8, 0.3]``: the
        detector's white-noise metric misjudges it (SER 2.8e-2), while after
        the prediction-error filter the noise is the innovation, ``1 - a²``
        = 0.36 of its power, and the channel ``h * p`` (SER 1.1e-4, 11
        errors).  Bound: a 20-fold improvement (measured 260-fold)."""
        h = self.H
        rng = np.random.default_rng(2)
        n = lfilter([1.0], [1.0, -0.8], rng.standard_normal(100_000))
        n *= 10 ** (-16 / 20) / np.std(n)
        x, sym = _isi(h, 100_000, 0.0, seed=3, noise=n)
        naive = _symbol_errors(
            equalization.mlse(xp.asarray(x), channel_taps=h, constellation=PAM4), sym
        )
        p = equalization.prediction_error_filter(
            xp.asarray(n.astype(np.float32)), num_taps=2
        )
        white = fir_filter(xp.asarray(x), p, causal=True)
        whitened = _symbol_errors(
            equalization.mlse(
                white, channel_taps=np.convolve(h, to_numpy(p)), constellation=PAM4
            ),
            sym,
        )
        assert whitened < naive / 20, (naive, whitened)


class TestWhitening:
    """prediction_error_filter and coloured noise."""

    @pytest.mark.parametrize("a", [0.8, 0.6 * np.exp(0.5j)], ids=["real", "complex"])
    def test_recovers_an_autoregressive_process(self, xp, a):
        """AR(1) noise ``x_n = a x_(n-1) + w_n``: the two-tap filter is
        ``[1, -a]``; the estimate's standard error is ``sqrt((1 - |a|²)/N)``,
        2e-3 for 10^5 samples; bound 0.01.  A third tap stays near 0."""
        rng = np.random.default_rng(1)
        w = rng.standard_normal(100_000)
        if np.iscomplexobj(a):
            w = w + 1j * rng.standard_normal(100_000)
        x = lfilter([1.0], [1.0, -a], w)
        x = x.astype(np.complex64 if np.iscomplexobj(a) else np.float32)
        p = to_numpy(equalization.prediction_error_filter(xp.asarray(x), num_taps=3))
        assert p.dtype == x.dtype
        np.testing.assert_allclose(p, [1.0, -a, 0.0], atol=0.01)
        two = equalization.prediction_error_filter(
            xp.asarray(np.stack([x, x])), num_taps=2
        )
        assert two.shape == (2, 2)


class TestValidation:
    def test_errors(self, xp):
        x = xp.ones(16, dtype=xp.float32)
        with pytest.raises(ValueError, match="channel_taps"):
            equalization.mlse(x, channel_taps=[], constellation=PAM4)
        with pytest.raises(ValueError, match="finite"):
            equalization.mlse(x, channel_taps=[1.0, np.nan], constellation=PAM4)
        with pytest.raises(ValueError, match="states"):
            equalization.mlse(x, channel_taps=np.ones(10), constellation=PAM4)
        with pytest.raises(ValueError, match="constellation"):
            equalization.mlse(x, channel_taps=[1.0])
        sig = generate(
            PAM4, num_symbols=16, symbol_rate=1e9, sps=2,
            device="gpu" if xp is not np else "cpu",
        )  # fmt: skip
        with pytest.raises(ValueError, match="one sample per symbol"):
            equalization.mlse(sig, channel_taps=[1.0])
        with pytest.raises(ValueError, match="num_taps"):
            equalization.prediction_error_filter(x, num_taps=0)
        with pytest.raises(ValueError, match="all zeros"):
            equalization.prediction_error_filter(0 * x, num_taps=2)
