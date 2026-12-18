"""Plain-Python reference implementations ("oracles") for sequential algorithms.

Each oracle is written directly from the textbook update equations, in
float64/complex128 throughout, with explicit per-symbol loops and no shared code
with the library.  Library kernels (Numba today, possibly CUDA later) are tested
against these on small inputs.  They exist to catch errors in the optimized
kernels *and* in the surrounding preparation (normalization, padding, initial
taps, training alignment), so the oracles re-derive that preparation from its
documented definition rather than calling library helpers.

Conventions shared with the library's documented contract:

- Input normalization: each channel is divided by its RMS, ``rms(x_ch)``, so
  the samples have unit mean power.  Training symbols are used as given, on the
  scale of the unit-power constellation.
- Regressor for output symbol ``n``: samples ``[n*sps, n*sps + T)`` of the input
  padded with ``min(T // 2, pad_total)`` leading zeros, where
  ``pad_total = n_sym*sps - n_samples + T - 1``.
- Butterfly filter: ``y_i = sum_j sum_t conj(W[i, j, t]) * X[j, t]``; initial
  taps are the centre-tap identity ``W[i, i, T // 2] = 1``.
"""

import numpy as np


def prepare_input(
    samples: np.ndarray, sps: int, num_taps: int
) -> tuple[np.ndarray, int, np.ndarray]:
    """Normalize and pad ``samples`` as the equalizers document.

    Returns ``(x_padded (C, N_pad) complex128, n_sym, norm (C,))``.
    """
    x = np.atleast_2d(np.asarray(samples)).astype(np.complex128)
    _, n_samples = x.shape
    n_sym = n_samples // sps
    norm = np.sqrt(np.mean(np.abs(x) ** 2, axis=-1))
    x = x / norm[:, None]
    pad_total = max(0, n_sym * sps - n_samples + num_taps - 1)
    pad_left = min(num_taps // 2, pad_total)
    x = np.pad(x, ((0, 0), (pad_left, pad_total - pad_left)))
    return x, n_sym, norm


def prepare_training(training: np.ndarray, num_ch: int) -> np.ndarray:
    """Known symbols as given (on the constellation's scale); a shared 1-D
    sequence is tiled to C."""
    t = np.atleast_2d(np.asarray(training)).astype(np.complex128)
    if t.shape[0] == 1 and num_ch > 1:
        t = np.repeat(t, num_ch, axis=0)
    return t


def identity_taps(num_ch: int, num_taps: int) -> np.ndarray:
    """Centre-tap identity butterfly ``(C, C, T)``."""
    w = np.zeros((num_ch, num_ch, num_taps), dtype=np.complex128)
    for i in range(num_ch):
        w[i, i, num_taps // 2] = 1.0
    return w


def _window(x_padded: np.ndarray, n: int, sps: int, num_taps: int) -> np.ndarray:
    return x_padded[:, n * sps : n * sps + num_taps]


def _filter(w: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Butterfly output ``y_i = sum_{j,t} conj(W[i,j,t]) X[j,t]``."""
    return np.array([np.sum(np.conj(w[i]) * window) for i in range(w.shape[0])])


def _nearest(y: complex, constellation: np.ndarray) -> complex:
    return constellation[np.argmin(np.abs(y - constellation))]


def lms_reference(
    samples: np.ndarray,
    training: np.ndarray | None,
    constellation: np.ndarray,
    *,
    num_taps: int,
    sps: int,
    step_size: float,
    num_feedback_taps: int = 0,
) -> dict[str, np.ndarray]:
    """Data-aided then decision-directed butterfly LMS, with an optional
    decision-feedback filter.

    ``e = d - y`` and ``W[i] <- W[i] + mu * conj(e_i) * X``.  With ``F``
    feedback taps, ``y_i`` also adds ``sum_j sum_f conj(B[i,j,f]) d_j[n-1-f]``
    (decisions before the record are 0) and ``B[i] <- B[i] + mu * conj(e_i)
    * D`` over the same past decisions ``D`` ``(C, F)``.
    Returns ``y``, ``e`` of shape ``(C, n_sym)``, final ``w`` ``(C, C, T)``
    and ``b`` ``(C, C, F)``.
    """
    x, n_sym, _ = prepare_input(samples, sps, num_taps)
    num_ch = x.shape[0]
    d_train = None if training is None else prepare_training(training, num_ch)
    n_train = 0 if d_train is None else min(d_train.shape[-1], n_sym)
    w = identity_taps(num_ch, num_taps)
    b = np.zeros((num_ch, num_ch, num_feedback_taps), dtype=np.complex128)
    past = np.zeros((num_ch, num_feedback_taps), dtype=np.complex128)
    y_out = np.zeros((num_ch, n_sym), dtype=np.complex128)
    e_out = np.zeros_like(y_out)
    for n in range(n_sym):
        win = _window(x, n, sps, num_taps)
        y = _filter(w, win) + _filter(b, past)
        decided = np.empty(num_ch, dtype=np.complex128)
        for i in range(num_ch):
            d = d_train[i, n] if n < n_train else _nearest(y[i], constellation)
            e = d - y[i]
            w[i] = w[i] + step_size * np.conj(e) * win
            b[i] = b[i] + step_size * np.conj(e) * past
            y_out[i, n], e_out[i, n], decided[i] = y[i], e, d
        past = np.concatenate([decided[:, None], past[:, :-1]], axis=1)[
            :, :num_feedback_taps
        ]
    return {"y": y_out, "e": e_out, "w": w, "b": b}


def rls_reference(
    samples: np.ndarray,
    training: np.ndarray | None,
    constellation: np.ndarray,
    *,
    num_taps: int,
    sps: int,
    forgetting_factor: float,
    regularization: float,
    leakage: float = 0.0,
    num_feedback_taps: int = 0,
) -> dict[str, np.ndarray]:
    """Exponentially weighted (leaky) RLS on the stacked butterfly regressor.

    With ``F`` feedback taps the regressor is the windows of all channels
    followed by the last ``F`` decisions of all channels (an ordering other
    than the kernel's, which RLS is invariant to).

    ``k = P x / (lam + x^H P x)``, ``W_i <- (1 - gamma) W_i + k conj(e_i)``,
    ``P <- (P - k x^H P) / lam`` with ``P(0) = I / regularization``.  Updates stop
    ``T // 2`` symbols before the end and the output is truncated there (the
    trailing zero-pad zone), matching the documented ``tail_trim``.
    """
    x, n_sym, _ = prepare_input(samples, sps, num_taps)
    num_ch = x.shape[0]
    d_train = None if training is None else prepare_training(training, num_ch)
    n_train = 0 if d_train is None else min(d_train.shape[-1], n_sym)
    n_halt = max(0, n_sym - num_taps // 2)
    num_fb = num_feedback_taps
    dim_ff = num_ch * num_taps
    dim = dim_ff + num_ch * num_fb
    w = np.zeros((num_ch, dim), dtype=np.complex128)
    w[:, :dim_ff] = identity_taps(num_ch, num_taps).reshape(num_ch, dim_ff)
    p = np.eye(dim, dtype=np.complex128) / regularization
    lam = forgetting_factor
    past = np.zeros((num_ch, num_fb), dtype=np.complex128)
    y_out = np.zeros((num_ch, n_sym), dtype=np.complex128)
    e_out = np.zeros_like(y_out)
    for n in range(n_sym):
        xr = np.concatenate(
            [_window(x, n, sps, num_taps).reshape(dim_ff), past.ravel()]
        )
        y = np.conj(w) @ xr
        e = np.empty(num_ch, dtype=np.complex128)
        decided = np.empty(num_ch, dtype=np.complex128)
        for i in range(num_ch):
            d = d_train[i, n] if n < n_train else _nearest(y[i], constellation)
            e[i], decided[i] = d - y[i], d
        px = p @ xr
        k = px / (lam + np.real(np.conj(xr) @ px))
        if n < n_halt:
            w = (1.0 - leakage) * w + np.outer(np.conj(e), k)
            p = (p - np.outer(k, np.conj(xr) @ p)) / lam
        y_out[:, n], e_out[:, n] = y, e
        past = np.concatenate([decided[:, None], past[:, :-1]], axis=1)[:, :num_fb]
    return {
        "y": y_out[:, :n_halt],
        "e": e_out[:, :n_halt],
        "w": w[:, :dim_ff].reshape(num_ch, num_ch, num_taps),
        "b": w[:, dim_ff:].reshape(num_ch, num_ch, num_fb),
    }


class _InlineCpr:
    """Carrier phase recovery inside the equalizer loop, per symbol.

    ``estimate(y_raw, d)`` returns the phase applied to symbol ``n`` (state
    before its update), ``d`` being its training symbols (``None`` once
    decisions take over); ``update(y, d)`` runs the PLL after the decision.

    - PLL: ``phi`` is the integrator; ``e = Im(y conj(d))`` (averaged over
      channels when joint); ``phi += mu e + nu``, ``nu += beta e``.
    - BPS: the min-distance metric of each candidate ``theta_k = k pi/(2B)``
      (float32)
      is summed over a causal window of the last ``K`` symbols (and over
      channels when joint); the argmin is unwrapped causally in the 4x
      domain.  On training symbols the phase is instead the angle of
      ``sum(y_raw conj(d))`` over the last ``K`` training symbols (summed
      over channels when joint), unwrapped from the previous phase over
      2 pi, and the S-fold unwrap state is set to it.
    - Cycle slips: the phase is predicted from the last ``min(n, H)``
      corrected values (the previous one while fewer than 10, else a
      least-squares line one step ahead) and a deviation beyond the
      threshold is removed in quanta of ``2 pi / symmetry``.
    """

    def __init__(
        self,
        kind,
        num_ch,
        constellation,
        *,
        mu=0.0,
        beta=0.0,
        test_phases=64,
        window=32,
        joint=False,
        symmetry=4,
        history=None,
        threshold=np.pi / 4,
    ):
        self.kind, self.num_ch, self.const = kind, num_ch, constellation
        self.mu, self.beta, self.joint = mu, beta, joint and num_ch > 1
        # The candidates are a float32 grid: an argmin jump of exactly B/2
        # candidates is a symmetry-x difference of exactly +-pi, which the
        # unwrap resolves by rounding - float64 angles would round the other way.
        self.theta = np.linspace(
            0.0, 2 * np.pi / symmetry, test_phases, endpoint=False, dtype=np.float32
        ).astype(np.float64)
        self.symmetry = symmetry
        self.window = window
        self.metrics = [[] for _ in range(num_ch)]  # per channel: (B,) per symbol
        self.products = [[] for _ in range(num_ch)]  # per channel: y_raw conj(d)
        self.prev4 = np.zeros(num_ch)
        self.phi = np.zeros(num_ch)
        self.nu = np.zeros(num_ch)
        self.history, self.threshold = history, threshold
        self.quantum = 2 * np.pi / symmetry
        self.hist = [[] for _ in range(num_ch)]

    def estimate(self, y_raw, d=None):
        if self.kind == "pll":
            phi = self.phi.copy()
        else:
            for i in range(self.num_ch):
                rot = y_raw[i] * np.exp(-1j * self.theta)
                d2 = np.min(np.abs(rot[:, None] - self.const[None, :]) ** 2, axis=1)
                self.metrics[i].append(d2)
            sums = np.array([np.sum(m[-self.window :], axis=0) for m in self.metrics])
            if self.joint:
                sums = np.repeat(np.sum(sums, axis=0, keepdims=True), self.num_ch, 0)
            if d is None:
                for i in range(self.num_ch):
                    raw4 = self.symmetry * self.theta[int(np.argmin(sums[i]))]
                    diff = raw4 - self.prev4[i]
                    self.prev4[i] += diff - 2 * np.pi * np.round(diff / (2 * np.pi))
            else:
                for i in range(self.num_ch):
                    self.products[i].append(y_raw[i] * np.conj(d[i]))
                da = np.array([np.sum(p[-self.window :]) for p in self.products])
                if self.joint:
                    da = np.full(self.num_ch, np.sum(da))
                for i in range(self.num_ch):
                    prev = self.prev4[i] / self.symmetry
                    ang = np.angle(da[i])
                    ang += 2 * np.pi * np.round((prev - ang) / (2 * np.pi))
                    self.prev4[i] = ang * self.symmetry
            phi = self.prev4 / self.symmetry
        if self.history is not None:
            phi = np.array([self._slip(i, phi[i]) for i in range(self.num_ch)])
        return phi

    def _slip(self, i, phi):
        hist = self.hist[i][-self.history :]
        if hist:
            if len(hist) < min(10, self.history):
                pred = hist[-1]
            else:
                slope, icpt = np.polyfit(np.arange(len(hist)), hist, 1)
                pred = slope * len(hist) + icpt
            diff = phi - pred
            k = round(diff / self.quantum)
            if abs(diff) > self.threshold and k != 0:
                phi -= k * self.quantum
        self.hist[i].append(phi)
        return phi

    def update(self, y, d):
        if self.kind != "pll":
            return
        e = np.imag(y * np.conj(d))
        if self.joint:
            e = np.full(self.num_ch, np.mean(e))
        self.phi = self.phi + self.mu * e + self.nu
        self.nu = self.nu + self.beta * e


def lms_cpr_reference(
    samples, training, constellation, *, num_taps, sps, step_size, cpr
) -> dict[str, np.ndarray]:
    """LMS with inline CPR: ``y = y_raw e^{-j phi}``, the error ``d - y`` is
    rotated back by ``e^{+j phi}`` for the tap update (``cpr``: an
    ``_InlineCpr``).  Returns ``y``, ``e``, ``phi`` ``(C, n_sym)`` and ``w``."""
    x, n_sym, _ = prepare_input(samples, sps, num_taps)
    num_ch = x.shape[0]
    d_train = None if training is None else prepare_training(training, num_ch)
    n_train = 0 if d_train is None else min(d_train.shape[-1], n_sym)
    w = identity_taps(num_ch, num_taps)
    out = {k: np.zeros((num_ch, n_sym), np.complex128) for k in ("y", "e")}
    phis = np.zeros((num_ch, n_sym))
    for n in range(n_sym):
        win = _window(x, n, sps, num_taps)
        y_raw = _filter(w, win)
        phi = cpr.estimate(y_raw, d_train[:, n] if n < n_train else None)
        y = y_raw * np.exp(-1j * phi)
        d = np.array(
            [
                d_train[i, n] if n < n_train else _nearest(y[i], constellation)
                for i in range(num_ch)
            ]
        )
        e = d - y
        cpr.update(y, d)
        e_taps = e * np.exp(1j * phi)
        for i in range(num_ch):
            w[i] = w[i] + step_size * np.conj(e_taps[i]) * win
        out["y"][:, n], out["e"][:, n], phis[:, n] = y, e, phi
    return {"y": out["y"], "e": out["e"], "phi": phis, "w": w}


def rls_cpr_reference(
    samples,
    training,
    constellation,
    *,
    num_taps,
    sps,
    forgetting_factor,
    regularization,
    cpr,
) -> dict[str, np.ndarray]:
    """RLS with inline CPR, as :func:`lms_cpr_reference` with the RLS update
    of :func:`rls_reference` (updates and output stop ``T // 2`` early)."""
    x, n_sym, _ = prepare_input(samples, sps, num_taps)
    num_ch = x.shape[0]
    d_train = None if training is None else prepare_training(training, num_ch)
    n_train = 0 if d_train is None else min(d_train.shape[-1], n_sym)
    n_halt = max(0, n_sym - num_taps // 2)
    dim = num_ch * num_taps
    w = identity_taps(num_ch, num_taps).reshape(num_ch, dim)
    p = np.eye(dim, dtype=np.complex128) / regularization
    lam = forgetting_factor
    out = {k: np.zeros((num_ch, n_sym), np.complex128) for k in ("y", "e")}
    phis = np.zeros((num_ch, n_sym))
    for n in range(n_sym):
        xr = _window(x, n, sps, num_taps).reshape(dim)
        y_raw = np.conj(w) @ xr
        phi = cpr.estimate(y_raw, d_train[:, n] if n < n_train else None)
        y = y_raw * np.exp(-1j * phi)
        d = np.array(
            [
                d_train[i, n] if n < n_train else _nearest(y[i], constellation)
                for i in range(num_ch)
            ]
        )
        e = d - y
        cpr.update(y, d)
        e_taps = e * np.exp(1j * phi)
        px = p @ xr
        k = px / (lam + np.real(np.conj(xr) @ px))
        if n < n_halt:
            w = w + np.outer(np.conj(e_taps), k)
            p = (p - np.outer(k, np.conj(xr) @ p)) / lam
        out["y"][:, n], out["e"][:, n], phis[:, n] = y, e, phi
    return {
        "y": out["y"][:, :n_halt],
        "e": out["e"][:, :n_halt],
        "phi": phis[:, :n_halt],
        "w": w.reshape(num_ch, num_ch, num_taps),
    }


def cma_reference(
    samples: np.ndarray,
    *,
    num_taps: int,
    sps: int,
    step_size: float,
    r2: float,
) -> dict[str, np.ndarray]:
    """Godard p=2 CMA: ``e = y (|y|^2 - R2)``, ``W[i] <- W[i] - mu conj(e_i) X``."""
    return _blind_reference(
        samples, num_taps=num_taps, sps=sps, step_size=step_size, radii=None, r2=r2
    )


def rde_reference(
    samples: np.ndarray,
    *,
    num_taps: int,
    sps: int,
    step_size: float,
    radii: np.ndarray,
) -> dict[str, np.ndarray]:
    """Radius-directed equalizer: CMA with the target radius nearest to ``|y|``."""
    return _blind_reference(
        samples, num_taps=num_taps, sps=sps, step_size=step_size, radii=radii, r2=None
    )


def _blind_reference(samples, *, num_taps, sps, step_size, radii, r2):
    x, n_sym, _ = prepare_input(samples, sps, num_taps)
    num_ch = x.shape[0]
    w = identity_taps(num_ch, num_taps)
    y_out = np.zeros((num_ch, n_sym), dtype=np.complex128)
    e_out = np.zeros_like(y_out)
    for n in range(n_sym):
        win = _window(x, n, sps, num_taps)
        y = _filter(w, win)
        for i in range(num_ch):
            if radii is None:
                target2 = r2
            else:
                target2 = radii[np.argmin(np.abs(np.abs(y[i]) - radii))] ** 2
            e = y[i] * (np.abs(y[i]) ** 2 - target2)
            w[i] = w[i] - step_size * np.conj(e) * win
            y_out[i, n], e_out[i, n] = y[i], e
    return {"y": y_out, "e": e_out, "w": w}


# -----------------------------------------------------------------------------
# Carrier-phase recovery
# -----------------------------------------------------------------------------
#
# Shared contract: symbols are 1-SPS; BPS and the PLL scale each channel onto
# the constellation by the blind moment (M2M4) gain before estimation
# (Viterbi-Viterbi does not); the result is a per-symbol phase trajectory in
# radians, shape (C, N).


def _on_constellation(symbols: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Divide each channel by its moment gain against uniform ``points``.

    For ``r = g s + n`` with circular Gaussian ``n``:
    ``E|r|^2 = S + N`` and ``E|r|^4 = k S^2 + 4 S N + 2 N^2`` with
    ``S = g^2 E|s|^2`` and ``k = E|s|^4 / E^2|s|^2``, so
    ``S = sqrt((2 E^2|r|^2 - E|r|^4) / (2 - k))``.
    """
    s = np.atleast_2d(np.asarray(symbols)).astype(np.complex128)
    p2 = np.abs(np.asarray(points)) ** 2
    es, k = p2.mean(), (p2**2).mean() / p2.mean() ** 2
    m2 = np.mean(np.abs(s) ** 2, axis=-1, keepdims=True)
    m4 = np.mean(np.abs(s) ** 4, axis=-1, keepdims=True)
    sig = np.sqrt(np.maximum(2 * m2**2 - m4, 0.0) / (2 - k))
    sig = np.where(sig > 0, np.minimum(sig, m2), m2)
    return s / np.sqrt(sig / es)


def _block_interp(phi_blocks: np.ndarray, n: int, block_size: int) -> np.ndarray:
    """Linear interpolation between block centres (the mean index of each
    block's symbols), held flat at the edges."""
    centers = np.arange(phi_blocks.shape[-1]) * block_size + (block_size - 1) / 2
    return np.interp(np.arange(n, dtype=np.float64), centers, phi_blocks)


def cycle_slip_reference(
    phi: np.ndarray, *, symmetry: int, history_length: int, threshold: float
) -> np.ndarray:
    """Sequential cycle-slip removal by linear extrapolation.

    For block ``b`` the expected phase is extrapolated from the last
    ``min(b, history_length)`` *corrected* blocks: the previous value while
    fewer than ``min(10, history_length)`` are available, otherwise a
    least-squares line evaluated one step past the newest block.  A deviation
    larger than ``threshold`` is removed in whole quanta of ``2*pi/symmetry``.
    """
    quantum = 2 * np.pi / symmetry
    out = np.array(phi, dtype=np.float64)
    for b in range(1, out.size):
        hist = out[max(0, b - history_length) : b]
        if hist.size < min(10, history_length):
            pred = hist[-1]
        else:
            slope, intercept = np.polyfit(np.arange(hist.size), hist, 1)
            pred = slope * hist.size + intercept
        diff = out[b] - pred
        k = round(diff / quantum)
        if abs(diff) > threshold and k != 0:
            out[b] -= k * quantum
    return out


def viterbi_viterbi_reference(
    symbols: np.ndarray,
    *,
    modulation: str,
    order: int,
    block_size: int,
    joint_channels: bool = False,
) -> np.ndarray:
    """M-th power block phase estimator (normalized Viterbi-Viterbi).

    QAM symbols are projected onto the unit circle and raised to the 4th
    power, M-PSK to the M-th.  PSK channels are first scaled to unit average
    power over the whole blocks, so that in joint mode every channel weighs
    the same.  Per block, ``angle(sum s^M) / M`` is unwrapped M-fold; QAM is
    bias-corrected by ``-pi/M``.  Independent MIMO channels are moved to
    channel 0's M-fold branch.
    """
    s = np.atleast_2d(np.asarray(symbols)).astype(np.complex128)
    num_ch, n = s.shape
    m = order if modulation == "psk" else 4
    n_blocks = n // block_size
    blocks = s[:, : n_blocks * block_size].reshape(num_ch, n_blocks, block_size)
    if modulation == "qam":
        blocks = blocks / np.abs(blocks)
    else:
        power = np.mean(np.abs(blocks) ** 2, axis=(1, 2), keepdims=True)
        blocks = blocks / np.sqrt(power)
    sums = np.sum(blocks**m, axis=-1)
    if joint_channels and num_ch > 1:
        sums = np.repeat(np.sum(sums, axis=0, keepdims=True), num_ch, axis=0)
    phi = np.unwrap(np.angle(sums), axis=-1) / m
    if modulation == "qam":
        phi = phi - np.pi / m
    if not joint_channels:
        for c in range(1, num_ch):
            k = np.round(np.mean(phi[c] - phi[0]) * m / (2 * np.pi))
            phi[c] -= k * 2 * np.pi / m
    return np.stack([_block_interp(p, n, block_size) for p in phi])


def bps_reference(
    symbols: np.ndarray,
    constellation: np.ndarray,
    *,
    num_test_phases: int,
    block_size: int,
    joint_channels: bool = False,
) -> np.ndarray:
    """Blind phase search over ``[0, pi/2)``.

    Candidate ``b`` is ``b * pi / (2B)``.  Per block the candidate minimizing
    ``sum_n min_m |s_n exp(-j phi_b) - c_m|^2`` wins (summed over channels in
    joint mode); the winners are taken on the branch ``[-pi/4, pi/4)``, then
    4-fold unwrapped and interpolated.
    """
    s = _on_constellation(symbols, constellation)
    num_ch, n = s.shape
    candidates = np.arange(num_test_phases) * (np.pi / 2 / num_test_phases)
    n_blocks = n // block_size
    metric = np.zeros((num_ch, n_blocks, num_test_phases))
    for c in range(num_ch):
        for blk in range(n_blocks):
            seg = s[c, blk * block_size : (blk + 1) * block_size]
            for k, phi_k in enumerate(candidates):
                rot = seg * np.exp(-1j * phi_k)
                d2 = np.abs(rot[:, None] - constellation[None, :]) ** 2
                metric[c, blk, k] = np.sum(np.min(d2, axis=-1))
    if joint_channels and num_ch > 1:
        metric = np.repeat(np.sum(metric, axis=0, keepdims=True), num_ch, axis=0)
    phi_b = candidates[np.argmin(metric, axis=-1)]
    phi_b = np.where(phi_b >= np.pi / 4, phi_b - np.pi / 2, phi_b)
    phi = np.unwrap(4 * phi_b, axis=-1) / 4
    return np.stack([_block_interp(p, n, block_size) for p in phi])


def pll_reference(
    symbols: np.ndarray,
    constellation: np.ndarray,
    *,
    mu: float,
    beta: float,
    phase_init: float = 0.0,
) -> np.ndarray:
    """Decision-directed 2nd-order PLL, one loop per channel.

    ``y = s exp(-j phi)``, ``d = nearest(y)``, ``e = Im(y conj(d))``; the
    phase used for symbol ``n`` is recorded before
    ``phi += mu e + nu``, ``nu += beta e``.
    """
    s = _on_constellation(symbols, constellation)
    out = np.zeros(s.shape)
    for c in range(s.shape[0]):
        phi, nu = phase_init, 0.0
        for n in range(s.shape[1]):
            y = s[c, n] * np.exp(-1j * phi)
            e = np.imag(y * np.conj(_nearest(y, constellation)))
            out[c, n] = phi
            phi = phi + mu * e + nu
            nu = nu + beta * e
    return out


def ldpc_layered_reference(
    llrs: np.ndarray,
    rows: list[list[int]],
    *,
    sum_product: bool,
    scale: float = 1.0,
    offset: float = 0.0,
    iterations: int = 1,
) -> np.ndarray:
    """Layered belief propagation over the checks ``rows`` in the given order.

    ``rows[i]`` lists the bits of check ``i``.  Each check, in turn, sends
    every bit the extrinsic message of the textbook rules over the other
    bits' messages ``Q = APP - R_old``:

    - min-sum: ``R = prod sign(Q) * max(scale * min |Q| - offset, 0)``;
    - sum-product: ``R = 2 atanh(prod tanh(Q / 2))``.

    Returns the a-posteriori LLRs after ``iterations`` passes, float64,
    ``(N,)`` for one codeword's ``(N,)`` channel LLRs.
    """
    app = np.asarray(llrs, dtype=np.float64).copy()
    msgs = [np.zeros(len(r)) for r in rows]
    for _ in range(iterations):
        for i, bits in enumerate(rows):
            q = app[bits] - msgs[i]
            new = np.empty(len(bits))
            for e in range(len(bits)):
                others = np.delete(q, e)
                if sum_product:
                    t = np.prod(np.tanh(others / 2))
                    new[e] = 2 * np.arctanh(np.clip(t, -1 + 1e-15, 1 - 1e-15))
                else:
                    mag = max(scale * np.min(np.abs(others)) - offset, 0.0)
                    new[e] = np.prod(np.sign(others)) * mag
            app[bits] = q + new
            msgs[i] = new
    return app


def polar_sc_reference(llrs: np.ndarray, frozen: np.ndarray) -> np.ndarray:
    """Successive-cancellation decisions ``u`` of a polar code, recursively.

    ``x = u G_N`` with ``G_N = [[G, 0], [G, G]]``: the first half of ``u``
    sees ``f(L_left, L_right) = sign * min |.|`` (min-sum), the second half
    ``g = L_right + (1 - 2 v) L_left`` with ``v`` the re-encoded first half.
    Returns ``(u, x)`` for one codeword, float64 recursion.
    """
    llrs = np.asarray(llrs, dtype=np.float64)
    n = llrs.size
    if n == 1:
        bit = 0 if frozen[0] else int(llrs[0] < 0)
        return np.array([bit]), np.array([bit])
    left, right = llrs[: n // 2], llrs[n // 2 :]
    f = np.sign(left) * np.sign(right) * np.minimum(np.abs(left), np.abs(right))
    u_left, v = polar_sc_reference(f, frozen[: n // 2])
    g = right + (1 - 2 * v) * left
    u_right, w = polar_sc_reference(g, frozen[n // 2 :])
    return np.concatenate([u_left, u_right]), np.concatenate([v ^ w, w])


def algebraic_reference(
    word: np.ndarray,
    *,
    m: int,
    primitive: int,
    t: int,
    first_root: int,
    binary: bool,
) -> tuple[np.ndarray, bool]:
    """Bounded-distance decoding of one cyclic BCH or Reed-Solomon word.

    ``word`` holds the received bits (``m`` per symbol, MSB first, for
    Reed-Solomon), the first symbol the highest-degree coefficient.  The
    textbook steps, on GF(2^m) tables built here: syndromes ``S_j =
    r(alpha^(b + j))``, ``j < 2t``; Massey's LFSR synthesis of the locator
    ``Lambda`` and its length ``L``; a brute-force search of the positions
    whose ``X_p^-1`` is a root; Forney's ``e_p = X_p^(1-b) Omega(X_p^-1) /
    Lambda'(X_p^-1)`` with ``Omega = S Lambda mod x^2t``.  Success needs
    ``L <= t``, ``L`` roots among the positions and nonzero error values;
    otherwise the word is returned as received.  Returns ``(bits, ok)``.
    """
    q1 = (1 << m) - 1
    exp = [0] * q1
    v = 1
    for i in range(q1):
        exp[i] = v
        v <<= 1
        if v >> m:
            v ^= primitive
    log = {e: i for i, e in enumerate(exp)}

    def mul(a: int, b: int) -> int:
        return 0 if a == 0 or b == 0 else exp[(log[a] + log[b]) % q1]

    def power(e: int) -> int:
        return exp[e % q1]

    def evaluate(poly: list[int], x: int) -> int:
        acc = 0
        for j, c in enumerate(poly):
            acc ^= mul(c, power(j * log[x]))
        return acc

    bits = np.asarray(word, dtype=np.int64)
    width = 1 if binary else m
    symbols = [
        int("".join(str(b) for b in bits[i : i + width]), 2)
        for i in range(0, bits.size, width)
    ]
    n = len(symbols)
    degrees = [n - 1 - p for p in range(n)]
    s = [0] * (2 * t)
    for j in range(2 * t):
        for r, d in zip(symbols, degrees, strict=True):
            s[j] ^= mul(r, power((first_root + j) * d))

    # Massey: C the connection polynomial, B the last one before a length
    # change, bb its discrepancy, gap the shift since then.
    c, b, length, gap, bb = [1], [1], 0, 1, 1
    for k in range(2 * t):
        d = s[k]
        for i in range(1, len(c)):
            if k - i >= 0:
                d ^= mul(c[i], s[k - i])
        if d == 0:
            gap += 1
            continue
        coef = mul(d, power(-log[bb]))
        new = c + [0] * max(0, len(b) + gap - len(c))
        for i, bi in enumerate(b):
            new[i + gap] ^= mul(coef, bi)
        if 2 * length <= k:
            b, bb, length, gap = c, d, k + 1 - length, 1
        else:
            gap += 1
        c = new
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    if length > t:
        return bits.astype(np.int8), False
    roots = [p for p in range(n) if evaluate(c, power(-degrees[p])) == 0]
    if len(roots) != length:
        return bits.astype(np.int8), False
    out = list(symbols)
    if binary:
        for p in roots:
            out[p] ^= 1
    else:
        omega = [0] * (2 * t)
        for i, ci in enumerate(c):
            for j, sj in enumerate(s):
                if i + j < 2 * t:
                    omega[i + j] ^= mul(ci, sj)
        derivative = [c[j] if j % 2 else 0 for j in range(1, len(c))]
        for p in roots:
            x_inv = power(-degrees[p])
            num, den = evaluate(omega, x_inv), evaluate(derivative, x_inv)
            if num == 0 or den == 0:
                return bits.astype(np.int8), False
            value = mul(
                power((1 - first_root) * degrees[p]), mul(num, power(-log[den]))
            )
            out[p] ^= value
    fixed = np.array(
        [(sym >> (width - 1 - i)) & 1 for sym in out for i in range(width)], np.int8
    )
    return fixed, True


def _bh_sinc_interp(x: np.ndarray, p: float, half: int) -> complex:
    """Blackman-Harris windowed-sinc interpolation of ``x`` at ``p``,
    ``2 · half`` taps, from the definition."""
    i = int(np.floor(p))
    mu = p - i
    acc = 0j
    for t in range(-half + 1, half + 1):
        u = t - mu
        ph = np.pi * (u / half + 1.0)
        w = (
            0.35875
            - 0.48829 * np.cos(ph)
            + 0.14128 * np.cos(2 * ph)
            - 0.01168 * np.cos(3 * ph)
        )
        acc += x[i + t] * np.sinc(u) * w
    return acc


def _gardner_error(x: np.ndarray, p_prev, p_mid, p, power: bool) -> float:
    a = _bh_sinc_interp(x, p_prev, 8)
    m = _bh_sinc_interp(x, p_mid, 8)
    b = _bh_sinc_interp(x, p, 8)
    if power:
        return -(abs(m) ** 2) * (abs(a) ** 2 - abs(b) ** 2)
    return float(np.real(m * np.conj(a - b)))


def gardner_reference(
    samples: np.ndarray,
    *,
    sps: int,
    power: bool,
    normalized_bandwidth: float,
    num_cal: int,
    max_offset: float = 1e-3,
) -> np.ndarray:
    """Gardner clock recovery, one loop per channel; strobe positions in
    samples of the input, ``(C, K)``.

    Each channel is divided by its RMS.  Calibration: symbols
    ``1 .. num_cal`` in blocks of ``L = min(num_cal, max(32, 0.1/max_offset))``
    symbols (the last partial block dropped); per block, the mean detector
    output at strobe offsets ``j/8`` symbol gives the first-harmonic phasor
    ``z_b = A e^{2πiτ_b}`` of ``-A sin(2π(τ - τ_b))``.  The drift ``δ`` (cycles
    per block, ``16 B + 1`` points across ``[-0.5, 0.5]``, or 0 for one
    block) maximizes ``|Σ z_b e^{-2πiδb}|``; then
    ``A = |mean_b z_b e^{-2πiδb}| / sinc(δ)``, ``τ0`` its angle over 2π less
    ``δ (L + 1) / 2L``, wrapped to ``[-0.5, 0.5)``.  ``K_d = 2πA``,
    ``μ = 4BT/K_d``, ``β = 4(BT)²/K_d``, first strobe at ``τ0 · sps``, ``ν``
    starting at ``δ / L`` held within ``±max_offset``.  Loop: the detector
    at strobe ``p`` uses the previous
    symbol and the midpoint one and half a period ``sps(1 + ν)`` before it;
    ``e_k`` sets the spacing ``sps(1 + ν + μ e)`` after strobe ``k + 1``,
    ``ν += β e`` at the same time and held within ``±max_offset``, spacing
    held within ``[sps/1.1, 1.1 sps]``;
    strobes until the last sample.  Zeros outside the record.
    """
    x = np.atleast_2d(np.asarray(samples, dtype=np.complex128))
    C, n = x.shape
    pad = 64
    xs = np.zeros((C, n + 2 * pad), dtype=np.complex128)
    xs[:, pad : pad + n] = x / np.sqrt(np.mean(np.abs(x) ** 2, axis=-1))[:, None]
    rows = []
    for c in range(C):
        offs = np.arange(8) / 8
        L = min(num_cal, max(32, int(0.1 / max_offset)))
        B = num_cal // L
        z = []
        for b in range(B):
            curve = [
                np.mean(
                    [
                        _gardner_error(
                            xs[c],
                            pad + (k + o) * sps - sps,
                            pad + (k + o) * sps - sps / 2,
                            pad + (k + o) * sps,
                            power,
                        )
                        for k in range(1 + b * L, 1 + (b + 1) * L)
                    ]
                )
                for o in offs
            ]
            a = 2 * np.mean(curve * np.cos(2 * np.pi * offs))
            bb = 2 * np.mean(curve * np.sin(2 * np.pi * offs))
            z.append(1j * (a + 1j * bb))
        grid = np.linspace(-0.5, 0.5, 16 * B + 1) if B > 1 else [0.0]
        best = max(
            grid,
            key=lambda d: abs(
                sum(zb * np.exp(-2j * np.pi * d * b) for b, zb in enumerate(z))
            ),
        )
        ref = np.mean([zb * np.exp(-2j * np.pi * best * b) for b, zb in enumerate(z)])
        kd = 2 * np.pi * abs(ref) / np.sinc(best)
        tau0 = np.angle(ref) / (2 * np.pi) - best * (L + 1) / (2 * L)
        tau0 = (tau0 + 0.5) % 1.0 - 0.5
        mu = 4 * normalized_bandwidth / kd
        beta = 4 * normalized_bandwidth**2 / kd
        nu = min(max(best / L, -max_offset), max_offset)
        p, e_last, pos = pad + tau0 * sps, 0.0, []
        while p <= pad + n - 1:
            period = sps * (1 + nu)
            e = _gardner_error(xs[c], p - period, p - period / 2, p, power)
            pos.append(p - pad)
            step = min(max(sps * (1 + nu + mu * e_last), sps / 1.1), sps * 1.1)
            nu = min(max(nu + beta * e_last, -max_offset), max_offset)
            e_last = e
            p += step
        rows.append(pos)
    k = min(len(r) for r in rows)
    return np.array([r[:k] for r in rows])


def windowed_sinc_reference(
    samples: np.ndarray, positions: np.ndarray, half: int
) -> np.ndarray:
    """Band-limited interpolation of ``samples`` ``(C, N)`` at ``positions``
    ``(M,)`` (samples), ``(C, M)`` complex128: taps ``h(u) = sinc(u) w(u)`` at
    the distances ``u = k - p`` to the ``2 · half`` samples ``k`` from
    ``floor(p) - half + 1`` to ``floor(p) + half``, with the 4-term
    Blackman-Harris window ``w(u) = 0.35875 + 0.48829 cos(πu/half) +
    0.14128 cos(2πu/half) + 0.01168 cos(3πu/half)``; samples outside the
    record are zero, and a position on a sample returns it.
    """
    x = np.atleast_2d(np.asarray(samples, dtype=np.complex128))
    C, n = x.shape
    out = np.zeros((C, len(positions)), dtype=np.complex128)
    for m, p in enumerate(positions):
        i = int(np.floor(p))
        for k in range(i - half + 1, i + half + 1):
            if not 0 <= k < n:
                continue
            u = k - p
            w = (
                0.35875
                + 0.48829 * np.cos(np.pi * u / half)
                + 0.14128 * np.cos(2 * np.pi * u / half)
                + 0.01168 * np.cos(3 * np.pi * u / half)
            )
            out[:, m] += np.sinc(u) * w * x[:, k]
    return out
