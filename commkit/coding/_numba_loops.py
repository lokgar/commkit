"""Numba kernels of the coding module (private).

The per-codeword decoders and matchers that run on the CPU, parallel over
blocks: layered LDPC belief propagation (:func:`ldpc_layered`), the
maximum-likelihood soft output (:func:`ml_search`), polar list decoding
(:func:`polar_scl`), algebraic decoding from the syndromes
(:func:`algebraic_correct`) and the CCDM (:func:`ccdm_match`,
:func:`ccdm_dematch`); the trellis decoders are in ``_numba_trellis.py``.
Imported on first use through ``coding.base._numba()``, so ``import
commkit`` does not load Numba.

The kernels sit at module level so that Numba's disk cache holds them: a
kernel built inside a function and calling another kernel built there
captures that dispatcher in its closure, which Numba's cache key cannot
reproduce, so it compiled again in every process.
"""

import numba
import numpy as np

from .shaping import _RANGE_BITS

# A step shared by a kernel, inlined into it before it is compiled.
_inline = numba.njit(cache=True, nogil=True, inline="always")


# -----------------------------------------------------------------------------
# Layered LDPC decoding
# -----------------------------------------------------------------------------

_PHI_MIN, _PHI_MAX = np.float32(1e-7), np.float32(30.0)
_LLR_MAX = np.float32(1000.0)
_TWO = np.float32(2.0)
_ZERO = np.float32(0.0)


@_inline
def phi(x):
    """``-log tanh(x / 2)``, ``x`` clipped to ``[1e-7, 30]``.

    As ``log1p(2 / expm1(x))``: ``tanh(x / 2)`` rounds to 1 in float32 from
    ``x = 17.6`` on, where this form keeps the tail ``2 e^-x``.
    """
    x = min(max(x, _PHI_MIN), _PHI_MAX)
    return np.log1p(_TWO / np.expm1(x))


@_inline
def min_sum_row(a, r, cols, e0, e1, scale, offset):
    """Update one check row by min-sum (scaled, offset); ``a`` and ``r`` in place."""
    min1 = np.float32(np.inf)
    min2 = np.float32(np.inf)
    idx = -1
    neg = False
    for e in range(e0, e1):
        q = a[cols[e]] - r[e]
        neg ^= q < _ZERO
        mag = abs(q)
        if mag < min1:
            min2 = min1
            min1 = mag
            idx = e
        elif mag < min2:
            min2 = mag
    m1 = min(max(scale * min1 - offset, _ZERO), _LLR_MAX)
    m2 = min(max(scale * min2 - offset, _ZERO), _LLR_MAX)
    for e in range(e0, e1):
        c = cols[e]
        q = a[c] - r[e]
        mag = m2 if e == idx else m1
        rn = -mag if neg ^ (q < _ZERO) else mag
        v = q + rn
        a[c] = min(max(v, -_LLR_MAX), _LLR_MAX)
        r[e] = rn


@_inline
def sum_product_row(a, r, cols, e0, e1):
    """Update one check row by sum-product (``phi`` form); ``a`` and ``r`` in place.

    The first pass keeps ``Q`` in ``a`` and ``phi(|Q|)`` in ``r`` for the
    second (no other row of the layer touches them).
    """
    # The sum in float64: total - phi(|q|) of a weak edge among strong ones
    # would cancel in float32.
    total = 0.0
    neg = False
    for e in range(e0, e1):
        c = cols[e]
        q = a[c] - r[e]
        neg ^= q < _ZERO
        p = phi(abs(q))
        total += np.float64(p)
        a[c] = q
        r[e] = p
    for e in range(e0, e1):
        c = cols[e]
        q = a[c]
        mag = phi(np.float32(total - np.float64(r[e])))
        rn = -mag if neg ^ (q < _ZERO) else mag
        a[c] = q + rn
        r[e] = rn


@_inline
def satisfied(a, row_ptr, cols):
    """Whether ``a`` is all-finite and its hard decisions satisfy every check."""
    for j in range(a.shape[0]):
        if not np.isfinite(a[j]):
            return False
    for row in range(row_ptr.shape[0] - 1):
        parity = False
        for e in range(row_ptr[row], row_ptr[row + 1]):
            parity ^= a[cols[e]] < _ZERO
        if parity:
            return False
    return True


@numba.njit(cache=True, nogil=True, parallel=True)
def ldpc_layered(
    app, row_ptr, cols, sum_product, scale, offset, max_iterations,
    early_stop, iters, valid,
):  # fmt: skip
    """Layered LDPC decoding of the rows of ``app`` in place.

    Rows run in the schedule's order, each in the two passes of the CUDA
    kernel (``ldpc.cu``), compiled without fast-math so min-sum matches the
    kernel bit for bit.  ``app`` holds the channel LLRs on entry and the
    a-posteriori LLRs on exit.
    """
    m = row_ptr.shape[0] - 1
    for b in numba.prange(app.shape[0]):
        a = app[b]
        r = np.zeros(cols.shape[0], dtype=np.float32)
        it = 0
        ok = early_stop and satisfied(a, row_ptr, cols)
        while not ok and it < max_iterations:
            for row in range(m):
                if sum_product:
                    sum_product_row(a, r, cols, row_ptr[row], row_ptr[row + 1])
                else:
                    min_sum_row(
                        a,
                        r,
                        cols,
                        row_ptr[row],
                        row_ptr[row + 1],
                        scale,
                        offset,
                    )
            it += 1
            if early_stop:
                ok = satisfied(a, row_ptr, cols)
        if not early_stop:
            ok = satisfied(a, row_ptr, cols)
        iters[b] = it
        valid[b] = ok


# -----------------------------------------------------------------------------
# Maximum-likelihood soft output
# -----------------------------------------------------------------------------


# Fast-math without the no-NaN and no-Inf assumptions: -inf marks an empty
# maximum.  Branch-free selects under it measured 2.3x faster than
# branching on the bit under full fast-math.
_SELECT_FASTMATH = {"nsz", "arcp", "contract", "afn", "reassoc"}


@numba.njit(cache=True, fastmath=_SELECT_FASTMATH, nogil=True, parallel=True)
def ml_search(x, signs, ones, w0, soft, best_metric, best, m0, m1):
    """Correlate the rows of ``x`` with codewords ``w0 + w`` (signs ``(W, n)``
    and bits ``ones``), updating each row's best metric and index and, with
    ``soft``, per bit the best metric with it 0 (``m0``) and 1 (``m1``)."""
    num_words, n = signs.shape
    neg = np.float32(-np.inf)
    for r in numba.prange(x.shape[0]):
        xr = x[r]
        a0 = m0[r].copy()
        a1 = m1[r].copy()
        bv = best_metric[r]
        bi = best[r]
        for w in range(num_words):
            v = np.float32(0.0)
            for j in range(n):
                v += signs[w, j] * xr[j]
            if v > bv:
                bv = v
                bi = w0 + w
            if not soft:
                continue
            for j in range(n):
                one = ones[w, j]
                a1[j] = max(a1[j], v if one else neg)
                a0[j] = max(a0[j], neg if one else v)
        best_metric[r] = bv
        best[r] = bi
        m0[r] = a0
        m1[r] = a1


# -----------------------------------------------------------------------------
# Polar list decoding
# -----------------------------------------------------------------------------


@_inline
def descend(llr, alpha, beta, i, levels):
    """SC LLRs from the root down to leaf ``i`` (``f`` for left, ``g`` for right children).

    Level ``s`` of ``alpha`` (length ``n``) is ``alpha[2^s : 2^(s+1)]``; the
    root level is the channel's ``llr``, shared by every path.
    """
    top = levels if i == 0 else 1
    if i:
        while not (i >> (top - 1)) & 1:
            top += 1
    for s in range(top, 0, -1):
        half = 1 << (s - 1)
        upper = llr if s == levels else alpha
        src = 0 if s == levels else 1 << s
        dst = half
        if (i >> (s - 1)) & 1:
            for j in range(half):
                a = upper[src + j]
                b = upper[src + half + j]
                alpha[dst + j] = b - a if beta[half + j] else b + a
        else:
            for j in range(half):
                a = upper[src + j]
                b = upper[src + half + j]
                m = min(abs(a), abs(b))
                alpha[dst + j] = -m if (a < 0) != (b < 0) else m


@_inline
def ascend(beta, scratch, i, bit, levels):
    """Propagate leaf ``i``'s decision ``bit`` up through the completed subtrees.

    Level ``s`` of ``beta`` (length ``n``) is ``beta[2^s : 2^(s+1)]``; the
    root's partial sums (after the last leaf) are never read.
    """
    scratch[0] = bit
    size = 1
    s = 0
    while s < levels and (i >> s) & 1:
        # Right child of size 2^s complete: parent = [left ^ right, right].
        for j in range(size):
            scratch[size + j] = scratch[j]
            scratch[j] ^= beta[size + j]
        size *= 2
        s += 1
    if size < beta.shape[0]:
        for j in range(size):
            beta[size + j] = scratch[j]


@numba.njit(cache=True, nogil=True, parallel=True)
def polar_scl(llrs, frozen, list_size, crc_g, crc_c, info, k_info, out_u, valid):
    """SC list decoding of the rows of ``llrs``, CRC-aided when ``crc_g`` is not empty.

    ``list_size = 1`` is SC.  Per path: ``alpha`` (LLRs) and ``beta``
    (partial sums of left children) in level order, offset ``2^s`` for level
    ``s``; ``u`` the decisions and ``pm`` the path metric.  Bit ``i``
    recomputes the LLRs from level ``ctz(i) + 1`` (``n`` for ``i = 0``)
    down: ``g`` with the left child's partial sums where bit ``s - 1`` of
    ``i`` is 1, ``f`` (min-sum) where it is 0.
    """
    rows, n = llrs.shape
    levels = 0
    while (1 << levels) < n:
        levels += 1
    r = crc_c.shape[0]
    for row in numba.prange(rows):
        cap = list_size
        llr = llrs[row]
        alpha = np.zeros((cap, n), dtype=np.float32)
        beta = np.zeros((cap, n), dtype=np.int8)
        u = np.zeros((cap, n), dtype=np.int8)
        pm = np.zeros(cap, dtype=np.float64)
        scratch = np.zeros(n, dtype=np.int8)
        # The candidates of a decision: path p keeps its hard decision
        # (candidate p) or takes the other bit (candidate p + alive).
        cand = np.empty(2 * cap, dtype=np.float64)
        hard = np.empty(cap, dtype=np.int8)
        order = np.empty(2 * cap, dtype=np.int64)
        chosen = np.empty(2 * cap, dtype=np.bool_)
        source = np.empty(cap, dtype=np.int64)  # the candidate in each slot
        moved = np.empty(cap, dtype=np.int64)
        buf_alpha = np.empty((cap, n), dtype=np.float32)
        buf_beta = np.empty((cap, n), dtype=np.int8)
        buf_u = np.empty((cap, n), dtype=np.int8)
        alive = 1
        for i in range(n):
            for p in range(alive):
                descend(llr, alpha[p], beta[p], i, levels)
            if frozen[i]:
                for p in range(alive):
                    l0 = alpha[p, 1]
                    if l0 < 0:
                        pm[p] += -l0
                    u[p, i] = 0
                    ascend(beta[p], scratch, i, 0, levels)
                continue
            total = 2 * alive
            for p in range(alive):
                l0 = alpha[p, 1]
                hard[p] = 1 if l0 < 0 else 0
                cand[p] = pm[p]
                cand[p + alive] = pm[p] + abs(l0)
            # Stable sort by metric (insertion: at most 2 cap candidates).
            for a in range(total):
                v = cand[a]
                b = a
                while b > 0 and cand[order[b - 1]] > v:
                    order[b] = order[b - 1]
                    b -= 1
                order[b] = a
            keep = min(cap, total)
            chosen[:total] = False
            for a in range(keep):
                chosen[order[a]] = True
            # Survivors below keep stay in their slot; the others fill the
            # free slots in order.
            for d in range(keep):
                source[d] = d
            d = 0
            for a in range(keep, total):
                if not chosen[a]:
                    continue
                while chosen[d]:
                    d += 1
                source[d] = a
                chosen[d] = True
            # Only a path that changes slot is copied (on a fork, or into a
            # free slot), through the buffer, so that no path is overwritten
            # before every slot it feeds has read it.
            num = 0
            for d in range(keep):
                par = source[d] % alive
                if par != d:
                    buf_alpha[num] = alpha[par]
                    buf_beta[num] = beta[par]
                    buf_u[num, :i] = u[par, :i]
                    moved[num] = d
                    num += 1
            for a in range(num):
                d = moved[a]
                alpha[d] = buf_alpha[a]
                beta[d] = buf_beta[a]
                u[d, :i] = buf_u[a, :i]
            for d in range(keep):
                a = source[d]
                pm[d] = cand[a]
                u[d, i] = hard[a] if a < alive else 1 - hard[a - alive]
            alive = keep
            for p in range(alive):
                ascend(beta[p], scratch, i, u[p, i], levels)
        # Final choice: best metric, among CRC passes when there is a CRC.
        best = -1
        ok = False
        for p in range(alive):
            passes = True
            if r:
                for b in range(r):
                    acc = crc_c[b]
                    for t in range(k_info):
                        acc ^= u[p, info[t]] & crc_g[t, b]
                    if acc != u[p, info[k_info + b]]:
                        passes = False
                        break
            if passes and (best < 0 or pm[p] < pm[best]):
                best = p
                ok = True
        if best < 0:
            best = 0
            for p in range(1, alive):
                if pm[p] < pm[best]:
                    best = p
        for j in range(n):
            out_u[row, j] = u[best, j]
        valid[row] = ok


# -----------------------------------------------------------------------------
# Algebraic decoding: Berlekamp-Massey, Chien search, Forney
# -----------------------------------------------------------------------------


@_inline
def gf_mul(a, b, exp, log):
    """Product of two field elements."""
    if a == 0 or b == 0:
        return 0
    return exp[log[a] + log[b]]


@_inline
def gf_eval(coef, count, x_log, exp, log, q1):
    """``sum_j coef[j] alpha^(j x_log)`` over ``j < count``."""
    acc = 0
    for j in range(count):
        if coef[j] != 0:
            acc ^= exp[(log[coef[j]] + j * x_log) % q1]
    return acc


@numba.njit(cache=True, nogil=True, parallel=True)
def algebraic_correct(
    s, exp, log, locator_logs, t, first_root, m, binary, words, valid
):
    """Correct the hard words of BCH or Reed-Solomon codes from their syndromes.

    Per word: Berlekamp-Massey, a Chien search over the positions that stops
    at the locator's degree, and for Reed-Solomon Forney's formula at the
    roots; the word is corrected in place, or left as received where
    decoding fails.  The CPU reference of ``algebraic.cu``.
    """
    q1 = exp.shape[0] // 2 - 1  # exp is doubled: 2q entries
    width = 2 * t + 1
    for row in numba.prange(s.shape[0]):
        syn = s[row]
        locator = np.zeros(width, dtype=np.int64)
        previous = np.zeros(width, dtype=np.int64)
        updated = np.empty(width, dtype=np.int64)
        locator[0] = 1
        previous[0] = 1
        length, shift, last = 0, 1, 1
        for r in range(2 * t):
            d = 0
            for i in range(r + 1):
                d ^= gf_mul(locator[i], syn[r - i], exp, log)
            grow = d != 0 and 2 * length <= r
            if d != 0:
                coef = exp[log[d] - log[last] + q1]
                for c in range(width):
                    shifted = previous[c - shift] if c >= shift else 0
                    updated[c] = locator[c] ^ gf_mul(coef, shifted, exp, log)
                if grow:
                    previous[:] = locator
                locator[:] = updated
            if grow:
                last = d
                length = r + 1 - length
                shift = 1
            else:
                shift += 1
        degree = 0
        for c in range(width):
            if locator[c] != 0:
                degree = c
        valid[row] = False
        if degree != length or length > t:
            continue
        if degree == 0:
            valid[row] = True
            continue
        # Chien search: a locator of degree L has at most L roots.
        positions = np.empty(degree, dtype=np.int64)
        found = 0
        for p in range(locator_logs.shape[0]):
            if gf_eval(locator, degree + 1, q1 - locator_logs[p], exp, log, q1) == 0:
                positions[found] = p
                found += 1
                if found == degree:
                    break
        if found != degree:
            continue
        if binary:
            for e in range(degree):
                words[row, positions[e]] ^= 1
            valid[row] = True
            continue
        # Forney: e_p = X_p^(1-b) Omega(X_p^-1) / Lambda'(X_p^-1), both of
        # degree < t, Omega = S Lambda mod x^2t and Lambda' the odd terms.
        omega = np.zeros(t, dtype=np.int64)
        derivative = np.zeros(t, dtype=np.int64)
        for k in range(t):
            for i in range(k + 1):
                omega[k] ^= gf_mul(locator[i], syn[k - i], exp, log)
            if k % 2 == 0:
                derivative[k] = locator[k + 1]
        values = np.empty(degree, dtype=np.int64)
        ok = True
        for e in range(degree):
            x = locator_logs[positions[e]]
            num = gf_eval(omega, t, q1 - x, exp, log, q1)
            den = gf_eval(derivative, t, q1 - x, exp, log, q1)
            if num == 0 or den == 0:
                ok = False
                break
            values[e] = exp[(log[num] - log[den] + q1 + (1 - first_root) * x % q1) % q1]
        if not ok:
            continue
        for e in range(degree):
            base = positions[e] * m
            for b in range(m):
                words[row, base + b] ^= (values[e] >> (m - 1 - b)) & 1
        valid[row] = True


# -----------------------------------------------------------------------------
# Constant-composition distribution matching
# -----------------------------------------------------------------------------

_TOP = np.int64(1) << _RANGE_BITS
_HALF_RANGE = np.int64(1) << (_RANGE_BITS - 1)


@numba.njit(cache=True, nogil=True, inline="always")
def ccdm_shares(counts, rng, remaining, shares):
    """Split ``rng`` among the points by their counts, in ``shares``.

    ``rng * counts[i] // remaining`` each, the rounding remainder going to
    the largest count (the first on ties), one division per point.
    """
    big = 0
    rest = rng
    for i in range(counts.shape[0]):
        share = rng * counts[i] // remaining
        shares[i] = share
        rest -= share
        if counts[i] > counts[big]:
            big = i
    shares[big] += rest


@numba.njit(cache=True, nogil=True, parallel=True)
def ccdm_match(bits, composition, out):
    """Match the rows of ``bits`` to point indices of the composition.

    A range coder.  The interval of the current prefix is
    ``[low, low + range 2^-S)``; ``range`` is kept in ``[2^31, 2^32)`` by
    doubling it (``S += 1``).  Splitting gives point ``i`` the share
    ``floor(range c_i / n_rem)``, plus the remainder for the most frequent
    point (lowest index among equals).  The matcher tracks
    ``D = floor((v - low) 2^S)`` for its input point ``v``.
    """
    k = bits.shape[1]
    n = out.shape[1]
    for b in numba.prange(bits.shape[0]):
        counts = composition.copy()
        shares = np.empty(counts.shape[0], dtype=np.int64)
        rng = _TOP
        d = np.int64(0)
        pos = 0
        for _ in range(_RANGE_BITS):
            d = (d << 1) | (bits[b, pos] if pos < k else 0)
            pos += 1
        remaining = np.int64(n)
        for t in range(n):
            ccdm_shares(counts, rng, remaining, shares)
            cum = np.int64(0)
            s = 0
            share = np.int64(0)
            for i in range(counts.shape[0]):
                share = shares[i]
                if d < cum + share:
                    s = i
                    break
                cum += share
            out[b, t] = s
            d -= cum
            rng = share
            counts[s] -= 1
            remaining -= 1
            while rng < _HALF_RANGE:
                rng <<= 1
                d = (d << 1) | (bits[b, pos] if pos < k else 0)
                pos += 1


_LIMB = np.uint64(0xFFFFFFFF)


@numba.njit(cache=True, nogil=True, inline="always")
def low_bit(low, j):
    """Bit ``2^-j`` (``j >= 1``) of ``low``, 32 bits per limb, MSB first."""
    return (low[(j - 1) >> 5] >> np.uint64(31 - ((j - 1) & 31))) & np.uint64(1)


@numba.njit(cache=True, nogil=True, parallel=True)
def ccdm_dematch(symbols, composition, buffer_bits, bits, valid):
    """Dematch the rows of ``symbols`` back to bits, flagging invalid rows.

    The range coder of :func:`ccdm_match`, accumulating ``low`` exactly in a
    bit array and rounding it up to ``k`` bits.
    """
    k = bits.shape[1]
    n = symbols.shape[1]
    for b in numba.prange(symbols.shape[0]):
        counts = composition.copy()
        shares = np.empty(counts.shape[0], dtype=np.int64)
        # The interval's start, bits 2^-1 .. 2^-buffer_bits, 32 per limb.
        low = np.zeros(buffer_bits // 32 + 2, dtype=np.uint64)
        rng = _TOP
        shift = _RANGE_BITS
        remaining = np.int64(n)
        ok = True
        for t in range(n):
            s = symbols[b, t]
            if s < 0 or s >= counts.shape[0] or counts[s] == 0:
                ok = False
                break
            ccdm_shares(counts, rng, remaining, shares)
            cum = np.int64(0)
            for i in range(s):
                cum += shares[i]
            share = shares[s]
            # low += cum 2^-shift, carries into the higher limbs (none
            # beyond 2^-1).
            i = (shift - 1) >> 5
            v = np.uint64(cum) << np.uint64(31 - ((shift - 1) & 31))
            low[i] += v & _LIMB
            carry = (low[i] >> np.uint64(32)) + (v >> np.uint64(32))
            low[i] &= _LIMB
            while carry and i > 0:
                i -= 1
                low[i] += carry
                carry = low[i] >> np.uint64(32)
                low[i] &= _LIMB
            rng = share
            counts[s] -= 1
            remaining -= 1
            while rng < _HALF_RANGE:
                rng <<= 1
                shift += 1
            if shift > buffer_bits:
                ok = False
                break
        # v = ceil(low 2^k): the first k bits, plus one if more follow.
        beyond = 0
        first = k >> 5  # the limb of bit k + 1
        if low[first] & (_LIMB >> np.uint64(k & 31)):
            beyond = 1
        for i in range(first + 1, low.shape[0]):
            if low[i]:
                beyond = 1
                break
        for j in range(1, k + 1):
            bits[b, j - 1] = low_bit(low, j)
        up = beyond
        j = k
        while up and j > 0:  # the carry runs through trailing ones
            up = bits[b, j - 1]
            bits[b, j - 1] ^= 1
            j -= 1
        # A sequence of the composition is the image of a payload only if v
        # 2^-k lies in the final interval [low, low + rng 2^-shift): the
        # composition has more sequences than the 2^k payloads.  The carry
        # out of the k bits means v = 2^k, no payload.
        if ok and up:
            ok = False
        if ok and beyond:
            # d = (v 2^-k - low) 2^shift = 2^(shift - k) - F, with F the bits
            # of low after the k-th.  d < rng <= 2^32 needs every bit of F
            # above its lowest 32 to be 1, and then d = 2^w - (those 32 bits).
            lo = max(k + 1, shift - _RANGE_BITS + 1)
            for j in range(k + 1, lo):
                if not low_bit(low, j):
                    ok = False
                    break
            if ok:
                f = np.int64(0)
                for j in range(lo, shift + 1):
                    f = (f << 1) | np.int64(low_bit(low, j))
                ok = (np.int64(1) << (shift - lo + 1)) - f < rng
        valid[b] = ok
