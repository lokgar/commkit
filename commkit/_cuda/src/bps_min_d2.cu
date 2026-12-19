// Fused minimum-squared-distance kernel for Blind Phase Search (BPS) and
// decision-directed slicing.
//
// Computes, in a single pass over the input symbols:
//
//     min_d2[p, c, n] = min_m | x[c, n] * phasor[p] - const[m] |^2
//
// replacing the materialized (.., P/B, M) candidate-distance tensors of the
// array-module implementations. The input symbols are read once and only the
// (P, C, N) float32 minima (plus optional int32 argmin indices) are written,
// removing the elementwise-chain DRAM traffic that dominates the xp path.
//
// Template modes
//   MODE = MODE_TABLE : general constellation search over const[0..M-1],
//                       cooperatively staged in shared memory.
//   MODE = MODE_GRID  : square-QAM O(1) nearest point by per-component
//                       rounding onto the uniform level grid
//                       lev_min + k * d_grid, k in [0, side-1].
//   RETURN_ARGMIN     : additionally writes the table index m of the nearest
//                       point (TABLE only; the wrapper rejects it in GRID).
//   BIASED            : TABLE only; the metric is |x * phasor[p] - const[m]|^2
//                       - bias[m], the MAP decision metric with bias =
//                       sigma^2 log P(m).  A -inf bias (a zero prior) gives
//                       +inf and never wins; min_d2 holds the biased metric.
//
// Layout contract (enforced by the Python wrapper):
//   x        (C, N) complex64, C-contiguous, time on the last axis
//   phasor   (P,)   complex64, P <= 128
//   constel  (M,)   complex64, M <= 1024 (TABLE mode only)
//   bias     (M,)   float32 (BIASED only)
//   min_d2   (P, C, N) float32
//   argmin   (P, C, N) int32   (RETURN_ARGMIN only)
//
// Launch contract: block = (BLOCK_N, 1, 1); grid = (ceil(N/BLOCK_N), P,
// min(C, 65535)): the channels beyond the grid's z limit are walked in a
// grid-stride loop; dynamic shared memory = M * sizeof(complex<float>) in
// TABLE mode, plus M * sizeof(float) when BIASED, 0 in GRID; N >= 1.
// Arithmetic is FP32 throughout, matching the float32 metric of the CPU
// kernels (recovery/_numba_loops.py): the search starts from point 0, so a
// NaN symbol gives a NaN metric instead of a finite sentinel, and the grid
// rounds half to even (rintf, as np.round).

#include <cupy/complex.cuh>

#define MODE_TABLE 0
#define MODE_GRID 1

template <int MODE, bool RETURN_ARGMIN, bool BIASED>
__global__ void bps_min_d2(const complex<float>* __restrict__ x,
                           const complex<float>* __restrict__ phasor,
                           const complex<float>* __restrict__ constel,
                           const float* __restrict__ bias,
                           const float lev_min,
                           const float d_grid,
                           const int side,
                           const int M,
                           const int C,
                           const long long N,
                           float* __restrict__ min_d2,
                           int* __restrict__ argmin_out) {
    extern __shared__ complex<float> s_const[];
    // The bias follows the M points in the same dynamic allocation.
    float* s_bias = reinterpret_cast<float*>(s_const + M);

    const int p = blockIdx.y;

    if (MODE == MODE_TABLE) {
        for (int m = threadIdx.x; m < M; m += blockDim.x) {
            s_const[m] = constel[m];
            if (BIASED) {
                s_bias[m] = bias[m];
            }
        }
        __syncthreads();
    }

    const long long n =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }

    for (int c = blockIdx.z; c < C; c += gridDim.z) {
        // Coalesced in n; the per-block phasor load is an L1-cached broadcast.
        const complex<float> xr = x[static_cast<long long>(c) * N + n] * phasor[p];
        const float re = xr.real();
        const float im = xr.imag();

        float best;
        int best_m = 0;

        if (MODE == MODE_TABLE) {
            const float dr0 = re - s_const[0].real();
            const float di0 = im - s_const[0].imag();
            best = fmaf(dr0, dr0, di0 * di0);
            if (BIASED) {
                best -= s_bias[0];
            }
            // Warp-uniform m => shared-memory broadcast, no bank conflicts.
            for (int m = 1; m < M; ++m) {
                const float dr = re - s_const[m].real();
                const float di = im - s_const[m].imag();
                float d2 = fmaf(dr, dr, di * di);
                if (BIASED) {
                    d2 -= s_bias[m];
                }
                if (d2 < best) {
                    best = d2;
                    best_m = m;
                }
            }
        } else {  // MODE_GRID
            const float hi = static_cast<float>(side - 1);
            const float ri = fminf(fmaxf(rintf((re - lev_min) / d_grid), 0.0f), hi);
            const float ii = fminf(fmaxf(rintf((im - lev_min) / d_grid), 0.0f), hi);
            const float dr = re - fmaf(ri, d_grid, lev_min);
            const float di = im - fmaf(ii, d_grid, lev_min);
            best = fmaf(dr, dr, di * di);
        }

        const long long out_idx = (static_cast<long long>(p) * C + c) * N + n;
        min_d2[out_idx] = best;
        if (RETURN_ARGMIN) {
            argmin_out[out_idx] = best_m;
        }
    }
}
