"""Numba kernels of the trellis codes (private).

Viterbi and BCJR decoding on a trellis (:func:`viterbi`, :func:`bcjr`,
:func:`bcjr_blocks`) for :mod:`commkit.coding.convolutional`, and turbo
encoding and decoding (:func:`turbo_encode`, :func:`turbo_decode`) for
:mod:`commkit.coding.turbo`, parallel over blocks.  Imported lazily via
PEP 810 in ``convolutional.py`` and ``turbo.py``, so ``import commkit``
does not load Numba; at module level so that Numba's disk cache holds them
(see ``_numba_loops.py``).
"""

import numba
import numpy as np

# -----------------------------------------------------------------------------
# Trellis decoding: Viterbi and BCJR
# -----------------------------------------------------------------------------

_NEG = -1.0e300
# Bound of the BCJR's a-posteriori LLRs: a value no branch can take (an
# output whose generator taps are all zero, the input of a forced step)
# leaves one half at _NEG, whose difference would overflow float32 to inf.
_APP_MAX = 1.0e30


@numba.njit(cache=True, nogil=True)
def branch(llr_t, outputs, s, u):
    """Correlation of a trellis branch's outputs with the step's channel LLRs."""
    acc = 0.0
    for j in range(outputs.shape[2]):
        v = llr_t[j]
        acc += -v if outputs[s, u, j] else v
    return acc


@numba.njit(cache=True, nogil=True)
def combine(a, b, exact):
    """``log(e^a + e^b)`` (exact) or ``max(a, b)``."""
    if a < b:
        a, b = b, a
    if b <= _NEG or not exact:
        return a
    return a + np.log1p(np.exp(b - a))


@numba.njit(cache=True, nogil=True)
def viterbi_one(llr, nxt, outputs, start, end, decisions, record, metric, nm):
    """Viterbi pass from ``start`` to ``end``: the path metric at ``end``.

    With ``record``, ``decisions[t, q]`` holds ``2 s + u`` of the survivor
    into state ``q`` at step ``t + 1`` (written where ``q`` is reachable).
    """
    steps = llr.shape[0]
    states = nxt.shape[0]
    for s in range(states):
        metric[s] = 0.0 if s == start else _NEG
    for t in range(steps):
        for s in range(states):
            nm[s] = _NEG
        for s in range(states):
            if metric[s] <= _NEG:
                continue
            for u in range(2):
                q = nxt[s, u]
                v = metric[s] + branch(llr[t], outputs, s, u)
                if v > nm[q]:
                    nm[q] = v
                    if record:
                        decisions[t, q] = s * 2 + u
        for s in range(states):
            metric[s] = nm[s]
    return metric[end]


# Tail-biting decoding scores all start states in one pass up to this many
# states (two float64 (states, states) matrices per block: 16 MB at 1024).
_JOINT_STATES = 1024


@numba.njit(cache=True, nogil=True)
def tail_biting_start(llr, nxt, outputs, cur, new):
    """The best start state of a tail-biting block (``-1`` if none ends where it starts).

    The Viterbi passes of every start in one: ``cur[q, st]`` is the metric
    of state ``q`` from start ``st``, each branch metric computed once per
    step.  The same sums in the same order as one pass per start.
    """
    steps = llr.shape[0]
    states = nxt.shape[0]
    for q in range(states):
        for st in range(states):
            cur[q, st] = 0.0 if q == st else _NEG
    for t in range(steps):
        new[:, :] = _NEG
        for s in range(states):
            for u in range(2):
                q = nxt[s, u]
                b = branch(llr[t], outputs, s, u)
                for st in range(states):
                    c = cur[s, st]
                    if c > _NEG:
                        v = c + b
                        if v > new[q, st]:
                            new[q, st] = v
        cur, new = new, cur
    best = -1
    best_val = _NEG
    for st in range(states):
        if cur[st, st] > best_val:
            best_val = cur[st, st]
            best = st
    return best


@numba.njit(cache=True, nogil=True, parallel=True)
def viterbi(llrs, nxt, outputs, tail_biting, info_steps, out_bits):
    """Viterbi decoding of the rows of ``llrs`` over a trellis's tables.

    Maximizes ``sum (1 - 2 c) L`` over paths from state 0 back to state 0,
    or once per start state when ``tail_biting`` (start and end equal).

    Tail-biting decoding scores every start state (ending in the same
    state) without decisions, then records them for the best start only.
    """
    rows, steps = llrs.shape[0], llrs.shape[1]
    states = nxt.shape[0]
    joint = tail_biting and states <= _JOINT_STATES
    size = states if joint else 0
    for row in numba.prange(rows):
        # 2 s + u < 2^16 for the 2^15 states of K = 16.
        decisions = np.zeros((steps, states), dtype=np.uint16)
        metric = np.empty(states)
        nm = np.empty(states)
        best = -1
        if tail_biting:
            if joint:
                best = tail_biting_start(
                    llrs[row],
                    nxt,
                    outputs,
                    np.empty((size, size)),
                    np.empty((size, size)),
                )
            else:
                best_val = _NEG
                for start in range(states):
                    val = viterbi_one(
                        llrs[row],
                        nxt,
                        outputs,
                        start,
                        start,
                        decisions,
                        False,
                        metric,
                        nm,
                    )
                    if val > best_val:
                        best_val = val
                        best = start
            if best >= 0:
                viterbi_one(
                    llrs[row], nxt, outputs, best, best, decisions, True, metric, nm
                )
        elif (
            viterbi_one(llrs[row], nxt, outputs, 0, 0, decisions, True, metric, nm)
            > _NEG
        ):
            best = 0
        if best < 0:
            decisions[:, :] = 0  # no path reaches an end state
        s = max(best, 0)
        for t in range(steps - 1, -1, -1):
            code = np.int64(decisions[t, s])
            if t < info_steps:
                out_bits[row, t] = code & 1
            s = code >> 1


@numba.njit(cache=True, nogil=True)
def normalize_metrics(m):
    """Subtract the largest reachable state metric of one step, in place.

    Differences of the metrics are all the BCJR uses, so this changes no LLR
    but keeps the metrics near zero over long blocks; unreachable states
    stay at ``_NEG``.
    """
    top = _NEG
    for s in range(m.shape[0]):
        top = max(top, m[s])
    if top <= _NEG:
        return
    for s in range(m.shape[0]):
        if m[s] > _NEG:
            m[s] -= top


@numba.njit(cache=True, nogil=True)
def bcjr(
    llr,
    apriori,
    nxt,
    outputs,
    tail,
    forced,
    start,
    end,
    exact,
    app_u,
    app_c,
    alpha,
    beta,
    gamma,
):
    """BCJR over one block: a-posteriori LLRs of the inputs and the outputs.

    ``app_c`` without rows skips the outputs' LLRs.  ``alpha`` and ``beta``
    ``(steps + 1, states)`` and ``gamma`` ``(steps, states, 2)`` are
    workspaces, overwritten.
    """
    steps = llr.shape[0]
    coded = app_c.shape[0] > 0
    alpha[:, :] = _NEG
    beta[:, :] = _NEG
    gamma[:, :, :] = _NEG
    alpha[0, start] = 0.0
    beta[steps, end] = 0.0
    states = nxt.shape[0]
    for t in range(steps):
        for s in range(states):
            for u in range(2):
                if forced[t] and u != tail[s]:
                    continue
                g = 0.5 * branch(llr[t], outputs, s, u)
                g += -0.5 * apriori[t] if u else 0.5 * apriori[t]
                gamma[t, s, u] = g

    for t in range(steps):
        for s in range(states):
            if alpha[t, s] <= _NEG:
                continue
            for u in range(2):
                if gamma[t, s, u] <= _NEG:
                    continue
                q = nxt[s, u]
                alpha[t + 1, q] = combine(
                    alpha[t + 1, q], alpha[t, s] + gamma[t, s, u], exact
                )
        normalize_metrics(alpha[t + 1])
    for t in range(steps - 1, -1, -1):
        for s in range(states):
            acc = _NEG
            for u in range(2):
                if gamma[t, s, u] <= _NEG or beta[t + 1, nxt[s, u]] <= _NEG:
                    continue
                acc = combine(acc, gamma[t, s, u] + beta[t + 1, nxt[s, u]], exact)
            beta[t, s] = acc
        normalize_metrics(beta[t])
    for t in range(steps):
        zu = _NEG
        ou = _NEG
        for s in range(states):
            for u in range(2):
                if (
                    gamma[t, s, u] <= _NEG
                    or alpha[t, s] <= _NEG
                    or beta[t + 1, nxt[s, u]] <= _NEG
                ):
                    continue
                v = alpha[t, s] + gamma[t, s, u] + beta[t + 1, nxt[s, u]]
                if u:
                    ou = combine(ou, v, exact)
                else:
                    zu = combine(zu, v, exact)
        app_u[t] = min(max(zu - ou, -_APP_MAX), _APP_MAX)
    if coded:
        bcjr_outputs(nxt, outputs, exact, app_c, alpha, beta, gamma)


@numba.njit(cache=True, nogil=True)
def bcjr_outputs(nxt, outputs, exact, app_c, alpha, beta, gamma):
    """A-posteriori LLRs of the outputs into ``app_c`` ``(steps, r)``, from
    the workspaces a :func:`bcjr` call left."""
    steps = app_c.shape[0]
    r = outputs.shape[2]
    states = nxt.shape[0]
    c0 = np.empty(r)
    c1 = np.empty(r)
    for t in range(steps):
        c0[:] = _NEG
        c1[:] = _NEG
        for s in range(states):
            for u in range(2):
                if (
                    gamma[t, s, u] <= _NEG
                    or alpha[t, s] <= _NEG
                    or beta[t + 1, nxt[s, u]] <= _NEG
                ):
                    continue
                v = alpha[t, s] + gamma[t, s, u] + beta[t + 1, nxt[s, u]]
                for j in range(r):
                    if outputs[s, u, j]:
                        c1[j] = combine(c1[j], v, exact)
                    else:
                        c0[j] = combine(c0[j], v, exact)
        for j in range(r):
            app_c[t, j] = min(max(c0[j] - c1[j], -_APP_MAX), _APP_MAX)


@numba.njit(cache=True, nogil=True, parallel=True)
def bcjr_blocks(llrs, nxt, outputs, tail, forced, start, end, exact, app_u, app_c):
    """BCJR over the rows of ``llrs``, without a-priori information.

    The step :func:`bcjr` is shared with the turbo decoder: per step a
    channel LLR for each output and an a-priori LLR for the input,
    ``forced[t]`` steps (termination tails) taking the tail input only.  It
    returns the a-posteriori LLRs of the inputs and of the outputs.
    """
    steps = llrs.shape[1]
    states = nxt.shape[0]
    apriori = np.zeros(steps)
    for row in numba.prange(llrs.shape[0]):
        alpha = np.empty((steps + 1, states))
        beta = np.empty((steps + 1, states))
        gamma = np.empty((steps, states, 2))
        bcjr(llrs[row], apriori, nxt, outputs, tail, forced, start, end, exact,
             app_u[row], app_c[row], alpha, beta, gamma)  # fmt: skip


# -----------------------------------------------------------------------------
# Turbo codes
# -----------------------------------------------------------------------------


@numba.njit(cache=True, nogil=True)
def rsc(bits, nxt, outputs, tail, parity, tail_bits):
    """Parity of ``bits`` and the 3 tail (systematic, parity) pairs."""
    s = 0
    for t in range(bits.shape[0]):
        u = bits[t]
        parity[t] = outputs[s, u, 1]
        s = nxt[s, u]
    for t in range(3):
        u = tail[s]
        tail_bits[t, 0] = u
        tail_bits[t, 1] = outputs[s, u, 1]
        s = nxt[s, u]


@numba.njit(cache=True, nogil=True, parallel=True)
def turbo_encode(bits, pi, nxt, outputs, tail, out):
    """LTE turbo encoding of the rows of ``bits`` (two RSC encoders)."""
    k = bits.shape[1]
    for row in numba.prange(bits.shape[0]):
        p1 = np.empty(k, dtype=np.int8)
        p2 = np.empty(k, dtype=np.int8)
        t1 = np.empty((3, 2), dtype=np.int8)
        t2 = np.empty((3, 2), dtype=np.int8)
        permuted = np.empty(k, dtype=np.int8)
        for i in range(k):
            permuted[i] = bits[row, pi[i]]
        rsc(bits[row], nxt, outputs, tail, p1, t1)
        rsc(permuted, nxt, outputs, tail, p2, t2)
        d0 = out[row, : k + 4]
        d1 = out[row, k + 4 : 2 * k + 8]
        d2 = out[row, 2 * k + 8 :]
        d0[:k] = bits[row]
        d1[:k] = p1
        d2[:k] = p2
        # TS 36.212 clause 5.1.3.2.2.
        d0[k], d1[k], d2[k] = t1[0, 0], t1[0, 1], t1[1, 0]
        d0[k + 1], d1[k + 1], d2[k + 1] = t1[1, 1], t1[2, 0], t1[2, 1]
        d0[k + 2], d1[k + 2], d2[k + 2] = t2[0, 0], t2[0, 1], t2[1, 0]
        d0[k + 3], d1[k + 3], d2[k + 3] = t2[1, 1], t2[2, 0], t2[2, 1]


@numba.njit(cache=True, nogil=True, parallel=True)
def turbo_decode(
    llrs,
    pi,
    nxt,
    outputs,
    tail,
    max_iterations,
    early_stop,
    exact,
    scale,
    out,
    out_llrs,
    iterations,
):
    """Iterative turbo decoding of the rows of ``llrs``.

    With ``early_stop``, a row stops after the first iteration from the
    second on whose two decoders take the same hard decision on every
    information bit (the first iteration's decoders share little more than
    the systematic LLRs), else after ``max_iterations``; ``iterations``
    receives the count.  ``out_llrs`` receives the a-posteriori LLRs of the
    transmitted bits: the systematic bits from the second decoder of the
    last iteration, each parity stream and its tail from the decoder that
    produced it, decoder 1 rerun with decoder 2's last extrinsic LLRs.
    """
    k = pi.shape[0]
    steps = k + 3
    forced = np.zeros(steps, dtype=np.bool_)
    forced[k:] = True
    for row in numba.prange(llrs.shape[0]):
        d0 = llrs[row, : k + 4]
        d1 = llrs[row, k + 4 : 2 * k + 8]
        d2 = llrs[row, 2 * k + 8 :]
        ch1 = np.empty((steps, 2))
        ch2 = np.empty((steps, 2))
        for t in range(k):
            ch1[t, 0] = d0[t]
            ch1[t, 1] = d1[t]
            ch2[t, 0] = d0[pi[t]]
            ch2[t, 1] = d2[t]
        ch1[k, 0], ch1[k, 1], ch1[k + 1, 0] = d0[k], d1[k], d2[k]
        ch1[k + 1, 1], ch1[k + 2, 0], ch1[k + 2, 1] = (
            d0[k + 1],
            d1[k + 1],
            d2[k + 1],
        )
        ch2[k, 0], ch2[k, 1], ch2[k + 1, 0] = d0[k + 2], d1[k + 2], d2[k + 2]
        ch2[k + 1, 1], ch2[k + 2, 0], ch2[k + 2, 1] = (
            d0[k + 3],
            d1[k + 3],
            d2[k + 3],
        )
        la1 = np.zeros(steps)
        la2 = np.zeros(steps)
        app1 = np.empty(steps)
        app2 = np.empty(steps)
        no_app_c = np.empty((0, 2))  # the iterations use the inputs' LLRs only
        app_c1 = np.empty((steps, 2))  # the outputs' LLRs, at the end
        app_c2 = np.empty((steps, 2))
        alpha = np.empty((steps + 1, nxt.shape[0]))
        beta = np.empty((steps + 1, nxt.shape[0]))
        gamma = np.empty((steps, nxt.shape[0], 2))
        used = max_iterations
        for it in range(max_iterations):
            last = it == max_iterations - 1
            bcjr(ch1, la1, nxt, outputs, tail, forced, 0, 0, exact, app1, no_app_c,
                 alpha, beta, gamma)  # fmt: skip
            for t in range(k):
                # Extrinsic of decoder 1, kept in la1 (natural order).
                la1[t] = scale * (app1[t] - la1[t] - ch1[t, 0])
            for t in range(k):
                la2[t] = la1[pi[t]]
            bcjr(ch2, la2, nxt, outputs, tail, forced, 0, 0, exact, app2, no_app_c,
                 alpha, beta, gamma)  # fmt: skip
            # Stop once both decoders decide every information bit alike.
            agree = early_stop and it > 0
            if agree:
                for t in range(k):
                    if (app2[t] < 0) != (app1[pi[t]] < 0):
                        agree = False
                        break
            for t in range(k):
                la1[pi[t]] = scale * (app2[t] - la2[t] - ch2[t, 0])
            if agree or last:
                used = it + 1
                # Decoder 2's outputs from its workspaces, then decoder 1's
                # by a rerun with decoder 2's last extrinsic LLRs.
                bcjr_outputs(nxt, outputs, exact, app_c2, alpha, beta, gamma)
                bcjr(ch1, la1, nxt, outputs, tail, forced, 0, 0, exact,
                     app1, app_c1, alpha, beta, gamma)  # fmt: skip
                break
        iterations[row] = used
        for t in range(k):
            out[row, pi[t]] = 1 if app2[t] < 0 else 0
        o0 = out_llrs[row, : k + 4]
        o1 = out_llrs[row, k + 4 : 2 * k + 8]
        o2 = out_llrs[row, 2 * k + 8 :]
        for t in range(k):
            o0[pi[t]] = app2[t]
            o1[t] = app_c1[t, 1]
            o2[t] = app_c2[t, 1]
        # The tails in the order the channel LLRs were read above.
        for j, c in ((0, app_c1), (2, app_c2)):
            o0[k + j], o1[k + j], o2[k + j] = c[k, 0], c[k, 1], c[k + 1, 0]
            o0[k + j + 1], o1[k + j + 1], o2[k + j + 1] = (
                c[k + 1, 1],
                c[k + 2, 0],
                c[k + 2, 1],
            )
