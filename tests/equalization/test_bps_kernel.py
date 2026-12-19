"""Tests for the fused bps_min_d2 CUDA kernel and its call-site integration.

Kernel-level tests compare against a float64 NumPy reference; end-to-end
tests compare the public BPS / block_lms outputs on the GPU against the same
call on the CPU.
"""

import numpy as np
import pytest

from commkit import _cuda, recovery
from commkit.equalization import block_lms
from commkit.mapping import Constellation
from commkit.recovery import BPS, CycleSlip
from tests.common.conversions import to_numpy
from tests.common.kernel_utils import reference_bps_d2

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _phase_noise_symbols(order, C=2, N=20_000, seed=7):
    rng = np.random.RandomState(seed)
    const = Constellation.qam(order).points
    syms = const[rng.randint(0, order, (C, N))].astype(np.complex64)
    phase = np.cumsum(rng.randn(C, N) * 0.01, axis=1)
    x = syms * np.exp(1j * phase).astype(np.complex64)
    x += (rng.randn(C, N) + 1j * rng.randn(C, N)).astype(np.complex64) * 0.05
    return x


def _equalizer_input(order, C=2, n_sym=6000, n_train=1500, seed=3):
    rng = np.random.RandomState(seed)
    const = Constellation.qam(order).points
    syms = const[rng.randint(0, order, (C, n_sym))].astype(np.complex64)
    x = np.stack(
        [np.convolve(syms[c], [0.05, 1.0, -0.08], mode="same") for c in range(C)]
    )
    x = np.repeat(x, 2, axis=1)  # 2 sps
    phase = np.cumsum(rng.randn(C, x.shape[1]) * 0.002, axis=1)
    x = (x * np.exp(1j * phase)).astype(np.complex64)
    x += (rng.randn(*x.shape) + 1j * rng.randn(*x.shape)).astype(np.complex64) * 0.02
    return x, syms[:, :n_train]


# -----------------------------------------------------------------------------
# Test Classes
# -----------------------------------------------------------------------------


@pytest.mark.gpu_only
class TestBPSAnchorKernel:
    """The data-aided training anchor kernel against its NumPy reference."""

    @pytest.mark.parametrize("joint", [False, True])
    @pytest.mark.parametrize("window", [1, 32])
    def test_anchor_matches_numpy(self, backend_device, xp, joint, window):
        from commkit.equalization.adaptive._block._cpr import _block_bps

        rng = np.random.RandomState(5)
        C, n_blocks, B = 2, 3, 96
        d = Constellation.qam(16).points[rng.randint(0, 16, (C, n_blocks * B))]
        phase = np.cumsum(rng.randn(C, d.shape[1]) * 0.05, axis=1) + 2.5
        y = d * np.exp(1j * phase) + 0.1 * (
            rng.randn(*d.shape) + 1j * rng.randn(*d.shape)
        )
        y, d = y.astype(np.complex64), d.astype(np.complex64)

        def scan(module, kernel):
            bps = _block_bps(
                module,
                C,
                test_phases=64,
                window=window,
                joint=joint,
                cycle_slip=False,
                history=100,
                threshold=np.pi / 4,
                symmetry=4,
                carrier=None,
            )
            bps.anchor_kernel = kernel
            out = [
                to_numpy(
                    bps._anchor(
                        module.asarray(y[:, k * B : (k + 1) * B]),
                        module.asarray(d[:, k * B : (k + 1) * B]),
                        module,
                    )
                )
                for k in range(n_blocks)
            ]
            return np.concatenate(out, axis=1), to_numpy(bps.offset4)

        phi_k, off_k = scan(xp, _cuda.get_kernel("bps_anchor"))
        phi_r, off_r = scan(np, None)
        # float32 window sums on the device, complex128 in the reference.
        np.testing.assert_allclose(phi_k, phi_r, rtol=0, atol=1e-5)
        np.testing.assert_allclose(off_k, off_r, rtol=0, atol=4e-5)
        if not joint:  # joint mode shares one phase between independent walks
            # The anchor follows the phase from 2.5 rad without a π/2 or 2π
            # offset (window 1 is one noisy symbol, 32 lags the walk).
            assert np.median(np.abs(phi_r[:, 40:] - phase[:, 40:])) < np.pi / 8

    def test_long_block_does_not_drift(self, backend_device, xp):
        """The window slides in float64, so a 2^18-column block stays at the
        float32 angle error: measured 1.6e-7 rad at any length, where the
        float32 slide drifted to 1.8e-6 (3.8e-6 at 2^20 columns)."""
        rng = np.random.RandomState(1)
        n, K = 1 << 18, 64
        d = Constellation.qam(16).points[rng.randint(0, 16, (1, n))]
        y = d * np.exp(1j) + 0.3 * (rng.randn(1, n) + 1j * rng.randn(1, n))
        y, d = y.astype(np.complex64), d.astype(np.complex64)
        prod = y.astype(np.complex128) * np.conj(d.astype(np.complex128))
        cs = np.concatenate([np.zeros((1, K)), np.cumsum(prod, axis=1)], axis=1)
        ref = np.angle(cs[:, K:] - cs[:, :-K])  # within (-π, π]: no unwrap
        phi, _ = _cuda.get_kernel("bps_anchor")(
            xp.asarray(y),
            xp.asarray(d),
            xp.zeros((1, K - 1), dtype=xp.complex64),
            xp.zeros(1),
            xp.zeros(1),
            symmetry=1,
            joint=False,
        )
        assert np.abs(to_numpy(phi) - ref).max() < 5e-7

    def test_rejects_symmetry_below_one(self, backend_device, xp):
        y = xp.ones((1, 4), dtype=xp.complex64)
        with pytest.raises(ValueError, match="symmetry"):
            _cuda.get_kernel("bps_anchor")(
                y, y, xp.zeros((1, 3), dtype=xp.complex64), xp.zeros(1),
                xp.zeros(1), symmetry=0, joint=False,
            )  # fmt: skip


@pytest.mark.gpu_only
class TestBPSKernelCorrectness:
    """Kernel-level correctness against float64 reference."""

    def test_table_min_d2_matches_reference(self, backend_device, xp, xpt):
        rng = np.random.RandomState(11)
        C, N, P = 2, 4096, 64
        x = (rng.randn(C, N) + 1j * rng.randn(C, N)).astype(np.complex64)
        angles = np.linspace(0.0, np.pi / 2.0, P, endpoint=False)
        phasor = np.exp(-1j * angles).astype(np.complex64)
        const = Constellation.qam(128).points.astype(np.complex64)

        ref = reference_bps_d2(x, phasor, const).min(axis=-1)

        kern = _cuda.get_kernel("bps_min_d2", mode="table")
        assert kern is not None
        out = kern(xp.asarray(x), xp.asarray(phasor), constellation=xp.asarray(const))

        assert out.shape == (P, C, N) and out.dtype == xp.float32
        xpt.assert_allclose(to_numpy(out), ref, rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("mode", ["table", "grid"])
    def test_nan_symbol_gives_nan_metric(self, backend_device, xp, mode):
        """As the CPU kernels, a NaN symbol is not hidden behind a finite
        sentinel (the table search started from FLT_MAX before)."""
        x = np.array([[1 + 1j, np.nan, 0.3 - 0.2j]], dtype=np.complex64)
        phasor = np.ones(2, dtype=np.complex64)
        c = Constellation.qam(16)
        if mode == "table":
            kern = _cuda.get_kernel("bps_min_d2", mode="table")
            pts = xp.asarray(c.points.astype(np.complex64))
            out = kern(xp.asarray(x), xp.asarray(phasor), constellation=pts)
        else:
            levels = np.unique(c.points.real)
            kern = _cuda.get_kernel("bps_min_d2", mode="grid")
            out = kern(
                xp.asarray(x),
                xp.asarray(phasor),
                lev_min=float(levels[0]),
                d_grid=float(levels[1] - levels[0]),
                side=levels.size,
            )
        out = to_numpy(out)
        assert np.isnan(out[:, 0, 1]).all()
        assert np.isfinite(out[:, 0, [0, 2]]).all()

    @pytest.mark.parametrize("mode", ["table", "grid"])
    def test_channels_beyond_the_grid_limit(self, backend_device, xp, xpt, mode):
        """More channels than a grid's z extent (65535) run in the kernel's
        channel loop; every channel matches the reference."""
        rng = np.random.RandomState(13)
        C, N, P = 70_001, 3, 2
        x = (rng.randn(C, N) + 1j * rng.randn(C, N)).astype(np.complex64)
        phasor = np.exp(-1j * np.array([0.0, 0.3])).astype(np.complex64)
        c = Constellation.qam(16)
        ref = reference_bps_d2(x, phasor, c.points.astype(np.complex64)).min(axis=-1)
        if mode == "table":
            kern = _cuda.get_kernel("bps_min_d2", mode="table")
            out = kern(
                xp.asarray(x),
                xp.asarray(phasor),
                constellation=xp.asarray(c.points.astype(np.complex64)),
            )
        else:
            lev_min, step, side, _ = c._square_grid
            kern = _cuda.get_kernel("bps_min_d2", mode="grid")
            out = kern(
                xp.asarray(x),
                xp.asarray(phasor),
                lev_min=lev_min,
                d_grid=step,
                side=side,
            )
        assert out.shape == (P, C, N)
        xpt.assert_allclose(to_numpy(out), ref, rtol=1e-5, atol=1e-6)

    def test_empty_input(self, backend_device, xp):
        """No symbols or no channels: an empty result, no launch (a zero-size
        grid is a launch error)."""
        phasor = xp.ones(4, dtype=xp.complex64)
        const = xp.asarray(Constellation.qam(32).points.astype(np.complex64))
        kern = _cuda.get_kernel("bps_min_d2", mode="table", return_argmin=True)
        for shape in ((2, 0), (0, 5)):
            d2, idx = kern(
                xp.zeros(shape, dtype=xp.complex64), phasor, constellation=const
            )
            assert d2.shape == idx.shape == (4, *shape)

    def test_table_argmin_matches_reference(self, backend_device, xp, xpt):
        rng = np.random.RandomState(12)
        C, N, P = 2, 4096, 16
        x = (rng.randn(C, N) + 1j * rng.randn(C, N)).astype(np.complex64)
        phasor = np.exp(-1j * np.linspace(0.0, np.pi / 2.0, P, endpoint=False)).astype(
            np.complex64
        )
        const = Constellation.qam(128).points.astype(np.complex64)

        d2 = reference_bps_d2(x, phasor, const)
        ref_idx = d2.argmin(axis=-1)
        ref_min = d2.min(axis=-1)

        kern = _cuda.get_kernel("bps_min_d2", mode="table", return_argmin=True)
        assert kern is not None
        out, idx = kern(
            xp.asarray(x), xp.asarray(phasor), constellation=xp.asarray(const)
        )
        idx_np = to_numpy(idx)

        assert float(np.mean(idx_np == ref_idx)) >= 0.999
        d_at_idx = np.take_along_axis(d2, idx_np[..., None], axis=-1)[..., 0]
        xpt.assert_allclose(d_at_idx, ref_min, rtol=1e-5, atol=1e-7)
        xpt.assert_allclose(to_numpy(out), ref_min, rtol=1e-5, atol=1e-7)

    def test_grid_min_d2_matches_reference(self, backend_device, xp, xpt):
        rng = np.random.RandomState(13)
        C, N, P = 2, 4096, 64
        x = (rng.randn(C, N) + 1j * rng.randn(C, N)).astype(np.complex64)
        phasor = np.exp(-1j * np.linspace(0.0, np.pi / 2.0, P, endpoint=False)).astype(
            np.complex64
        )

        const = Constellation.qam(64).points
        levels = np.sort(np.unique(const.real))
        lev_min = float(levels[0])
        d_grid = float(levels[1] - levels[0])
        side = len(levels)

        xr = x[None, :, :].astype(np.complex128) * phasor[:, None, None].astype(
            np.complex128
        )
        ri = np.clip(np.round((xr.real - lev_min) / d_grid), 0, side - 1)
        ii = np.clip(np.round((xr.imag - lev_min) / d_grid), 0, side - 1)
        ref = (xr.real - (lev_min + ri * d_grid)) ** 2 + (
            xr.imag - (lev_min + ii * d_grid)
        ) ** 2

        kern = _cuda.get_kernel("bps_min_d2", mode="grid")
        assert kern is not None
        out = kern(
            xp.asarray(x),
            xp.asarray(phasor),
            lev_min=lev_min,
            d_grid=d_grid,
            side=side,
        )
        xpt.assert_allclose(to_numpy(out), ref, rtol=1e-5, atol=1e-7)

    def test_biased_argmin_is_the_map_decision(self, backend_device, xp, xpt):
        """With ``bias = σ² log P(m)`` the kernel minimises ``|x - c|² - bias``
        (float64 reference): the MAP point, a zero prior (``-inf``) never
        chosen even for a symbol on top of its point.  The bias moves the
        decisions (a failing baseline: over 1 % of them differ from the
        nearest point at this noise level)."""
        rng = np.random.default_rng(5)
        const = Constellation.qam(64).points.astype(np.complex64)
        pmf = np.exp(-1.5 * np.abs(const) ** 2)
        pmf[7] = 0.0
        pmf /= pmf.sum()
        s2 = 0.1
        with np.errstate(divide="ignore"):
            bias = (s2 * np.log(pmf)).astype(np.float32)
        n = 8192
        x = (const[rng.integers(0, 64, n)]
             + 0.3 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)))  # fmt: skip
        x[:16] = const[7]  # exactly on the point without probability
        x = x.astype(np.complex64).reshape(1, -1)
        phasor = np.ones(1, dtype=np.complex64)

        metric = reference_bps_d2(x, phasor, const) - bias.astype(np.float64)
        ref_idx = metric.argmin(axis=-1)
        kern = _cuda.get_kernel(
            "bps_min_d2", mode="table", return_argmin=True, biased=True
        )
        out, idx = kern(xp.asarray(x), xp.asarray(phasor),
                        constellation=xp.asarray(const), bias=xp.asarray(bias))  # fmt: skip
        idx_np = to_numpy(idx)

        assert not np.any(idx_np == 7)
        assert float(np.mean(idx_np == ref_idx)) >= 0.999
        at_idx = np.take_along_axis(metric, idx_np[..., None], axis=-1)[..., 0]
        xpt.assert_allclose(at_idx, metric.min(axis=-1), rtol=1e-5, atol=1e-6)
        xpt.assert_allclose(to_numpy(out), metric.min(axis=-1), rtol=1e-5, atol=1e-6)
        nearest = reference_bps_d2(x, phasor, const).argmin(axis=-1)
        assert float(np.mean(nearest != ref_idx)) > 0.01

    def test_grid_mode_rejects_argmin(self):
        with pytest.raises(KeyError):
            _cuda.get_kernel("not_bps_min_d2")
        with pytest.raises(ValueError, match="return_argmin"):
            _cuda.get_kernel("bps_min_d2", mode="grid", return_argmin=True)
        with pytest.raises(ValueError, match="biased"):
            _cuda.get_kernel("bps_min_d2", mode="grid", biased=True)

    def test_biased_kernel_checks_its_bias(self, backend_device, xp):
        kern = _cuda.get_kernel("bps_min_d2", mode="table", biased=True)
        x = xp.zeros((1, 8), dtype=xp.complex64)
        const = xp.ones(4, dtype=xp.complex64)
        phasor = xp.ones(1, dtype=xp.complex64)
        with pytest.raises(ValueError, match="bias"):
            kern(x, phasor, constellation=const, bias=xp.zeros(3, dtype=xp.float32))
        with pytest.raises(TypeError, match="bias"):
            kern(x, phasor, constellation=const, bias=xp.zeros(4, dtype=xp.float64))


@pytest.mark.gpu_only
class TestBPSKernelEndToEnd:
    """End-to-end equivalence: the GPU kernels against the CPU."""

    @pytest.mark.parametrize("order", [128, 16])
    def test_recovery_bps_kernel_matches_cpu(self, backend_device, xp, xpt, order):
        x = _phase_noise_symbols(order)

        def run(x):
            return recovery.estimate_carrier_phase(
                x,
                recovery.BPS(test_phases=64, block_size=32),
                constellation=Constellation.qam(order),
            ).value

        phi_kern = run(xp.asarray(x))
        phi_cpu = run(x)
        xpt.assert_allclose(to_numpy(phi_kern), to_numpy(phi_cpu), rtol=1e-6, atol=1e-9)

    @pytest.mark.parametrize(
        "order,cpr_kwargs",
        [
            (
                128,
                dict(
                    cpr=BPS(),
                ),
            ),
            (
                16,
                dict(
                    cpr=BPS(),
                ),
            ),
            (128, dict()),
            (
                128,
                dict(
                    cpr=BPS(cycle_slip=CycleSlip()),
                ),
            ),
        ],
    )
    def test_block_lms_kernel_matches_cpu(
        self, backend_device, xp, xpt, order, cpr_kwargs
    ):
        x, train = _equalizer_input(order)

        def run(xp):
            return block_lms(
                xp.asarray(x),
                xp.asarray(train),
                num_taps=11,
                sps=2,
                constellation=Constellation.qam(order),
                block_size=128,
                **cpr_kwargs,
            )

        r_kern = run(xp)
        r_cpu = run(np)

        # The kernel's per-call metrics are exact (TestBPSKernelCorrectness);
        # over thousands of recursive steps a float32 near-tie in the window
        # argmin may resolve one candidate apart, after which the taps differ
        # by rounding.  The receiver output must not change: same decisions,
        # and the phase apart only at isolated one-candidate ties.
        points = Constellation.qam(order).points
        y_k, y_c = to_numpy(r_kern.y_hat), to_numpy(r_cpu.y_hat)
        dec_k = np.argmin(np.abs(y_k[..., None] - points), axis=-1)
        dec_c = np.argmin(np.abs(y_c[..., None] - points), axis=-1)
        np.testing.assert_array_equal(dec_k, dec_c)
        np.testing.assert_allclose(y_k, y_c, atol=0.05)
        if r_kern.phase_trajectory is not None:
            step = 2 * np.pi / 4 / 64  # one BPS candidate (square QAM, 64)
            diff = np.abs(
                to_numpy(r_kern.phase_trajectory) - to_numpy(r_cpu.phase_trajectory)
            )
            assert diff.max() <= step * 1.01
            assert np.count_nonzero(diff > 1e-6) <= diff.size // 1000


class TestBPSKernelDispatch:
    """Input outside the kernel's limits takes the CPU's implementation."""

    @pytest.mark.gpu_only
    def test_recovery_complex128_does_not_consult_kernel(
        self, backend_device, xp, monkeypatch
    ):

        def _fail(*a, **k):
            raise AssertionError(
                "get_kernel must not be consulted for complex128 input"
            )

        monkeypatch.setattr(_cuda, "get_kernel", _fail)
        x = xp.asarray(_phase_noise_symbols(16).astype(np.complex128))
        phi = recovery.estimate_carrier_phase(
            x,
            recovery.BPS(test_phases=32, block_size=32),
            constellation=Constellation.qam(16),
        ).value
        assert bool(xp.all(xp.isfinite(phi)))

    @pytest.mark.cpu_only
    def test_recovery_bps_runs_on_cpu_without_kernel(self, xp):
        x = xp.asarray(_phase_noise_symbols(128, N=4000))
        phi = recovery.estimate_carrier_phase(
            x,
            recovery.BPS(test_phases=32, block_size=32),
            constellation=Constellation.qam(128),
        ).value
        assert phi.shape == x.shape
        assert bool(np.all(np.isfinite(phi)))
        assert bool(np.all(np.isfinite(phi)))
