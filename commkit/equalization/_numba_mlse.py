"""Numba kernel of maximum-likelihood sequence estimation (private).

The Viterbi recursion behind :func:`commkit.equalization.mlse` over the
states of an ISI channel's memory.  Imported lazily via PEP 810 in
``sequence.py``, so ``import commkit`` does not load Numba; at module level
so that Numba's disk cache holds it.
"""

import numba
import numpy as np


@numba.njit(cache=True, nogil=True)
def viterbi_isi(r, expected, num_points, survivors, decided):
    """Most likely symbol indices of one channel, written to ``decided``.

    ``r`` ``(N,)`` complex: the received symbols.  ``expected`` ``(S, M)``
    complex128: the noiseless output of the branch into state ``t`` from
    the predecessor whose dropped (oldest) symbol is ``q``, with
    ``S = M^L`` states that hold the last ``L`` symbol indices, the newest
    least significant: the predecessor of ``t`` dropping ``q`` is
    ``t // M + q M^(L-1)``.  ``survivors`` ``(N, S)`` uint8 receives the
    chosen ``q`` of every state at every step; ``decided`` ``(N,)`` int64
    the traced-back indices.  Every start state counts as equally likely
    (the symbols before the record are unknown), and the path metrics, sums
    of squared distances in float64, are renormalized to a zero minimum
    at every step.
    """
    n_sym = r.shape[0]
    num_states = expected.shape[0]
    top = num_states // num_points  # M^(L-1), the weight of the oldest digit
    metric = np.zeros(num_states, dtype=np.float64)
    nxt = np.empty(num_states, dtype=np.float64)
    for n in range(n_sym):
        rn = r[n]
        lowest = np.inf
        for t in range(num_states):
            base = t // num_points
            best = np.inf
            best_q = 0
            for q in range(num_points):
                d = rn - expected[t, q]
                m = metric[base + q * top] + d.real * d.real + d.imag * d.imag
                if m < best:
                    best = m
                    best_q = q
            nxt[t] = best
            survivors[n, t] = best_q
            if best < lowest:
                lowest = best
        for t in range(num_states):
            metric[t] = nxt[t] - lowest
    t = 0
    for s in range(num_states):
        if metric[s] < metric[t]:
            t = s
    for n in range(n_sym - 1, -1, -1):
        decided[n] = t % num_points
        t = t // num_points + survivors[n, t] * top
