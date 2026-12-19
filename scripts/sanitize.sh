#!/usr/bin/env bash
# Run the GPU tests of commkit's kernels under NVIDIA compute-sanitizer.
#
#   memcheck   out-of-bounds and misaligned accesses
#   racecheck  shared-memory races
#   synccheck  barrier misuse
#   initcheck  reads of uninitialized device memory
#
# Usage: scripts/sanitize.sh [tool ...]     (default: all four)
#
# Environment:
#   SANITIZER        path of compute-sanitizer (default below)
#   SANITIZE_FILES   space-separated test files, instead of the full list
#   SANITIZE_TIMEOUT seconds before a target is killed as TIMEOUT (default 1800)
#   SANITIZE_LOGS    directory for one full log per tool and target
#                    (default $TMPDIR/commkit-sanitize, else /tmp/commkit-sanitize)
#
# Every target ends with "ERROR SUMMARY: 0 errors" (racecheck: "0 hazards");
# the exit status is 1 if a tool reported an error, a test failed or a target
# timed out.
#
# The sanitizer is not a dependency. Install its wheel, matching the CUDA major
# version of cupy-cuda13x, into a scratch directory (or set SANITIZER):
#
#   uv pip install --target /tmp/sanitizer "nvidia-cuda-sanitizer-api==13.*"
#
# The 13.2 and 13.3 wheels lack the launcher helpers (TreeLauncherSubreaper,
# TreeLauncherTargetLdPreloadHelper) and stop every target, even /bin/echo, with
# "Target application terminated before first instrumented API call". 13.4 has
# them and runs on a 13.3 driver; for an older driver take NVIDIA's complete
# redistributable archive:
# developer.download.nvidia.com/compute/cuda/redist/cuda_sanitizer_api/
#
# WSL2 needs the Windows GPU debugger interface; without it every run stops at
# "Error: Device not supported" (older: "Failed to initialize WDDM debugger
# interface"). Enable it once from an elevated Windows prompt, then `wsl --shutdown`:
#
#   reg add "HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger" /v EnableInterface /t REG_DWORD /d 1 /f
#
# Windows kills a kernel running longer than TdrDelay seconds
# (HKLM\System\CurrentControlSet\Control\GraphicsDrivers; 8 on the reference
# machine, which the pass stays under); raise it if a sanitized launch times out.
#
# The tests run 10-100x slower; the whole pass takes about 40 minutes on the
# reference machine (memcheck 16, racecheck 15, synccheck 4, initcheck 5; no
# target over 75 s), so a target near SANITIZE_TIMEOUT is hung, not slow.
#
# Reports seen on a Quadro T1000 laptop (4 GB, 13.2 driver, 13.4 wheel) that
# are not commkit bugs; the reference machine's pass (13.5 wheel) was clean:
#
#   initcheck  "Uninitialized access ... by cudaMemcpy source" in the block
#              equalizers' tests: on a captured graph's first launch, a memcpy
#              node is checked against memory as it was before the launch, so a
#              buffer an earlier kernel node of the same graph fills reads as
#              uninitialized.  Plain CuPy reproduces it (capture `t = x - x*0.5;
#              dst[...] = t` into a fresh pool block, launch: 64 errors for 2 KiB,
#              correct result).  Any other initcheck report is real.
#   memcheck   "cudaVersion argument (...) exceeds the driver version" and
#              cuGetProcAddress_v2 probes (44 per target): the driver is older
#              than the CUDA runtime the CuPy wheel loads.
#   memcheck   tests/equalization/test_blind.py as one process: the Block-CMA
#              butterfly test's graph capture fails (CUFFT_EXEC_FAILED under the
#              sanitizer); alone it passes, as does the file without the sanitizer.
#
# Do not add --leak-check full: CuPy's pool holds device memory until exit, so
# it finds nothing in commkit, and every CuPy process then exits with SIGSEGV
# after the summary.
set -euo pipefail

S=${SANITIZER:-/tmp/sanitizer/nvidia/cu13/bin/compute-sanitizer}
# Run from the repository root whatever the caller's directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=$PWD/.venv/bin/python
TOOLS=("$@")
[[ ${#TOOLS[@]} -eq 0 ]] && TOOLS=(memcheck racecheck synccheck initcheck)

# racecheck and synccheck concern shared memory and barriers, which only the
# .cu kernels and the commkit_* ElementwiseKernels use, so they are filtered to
# those. Unfiltered, racecheck tracks every CuPy and cuFFT launch of the
# 100k-symbol graph tests and grows by about 0.1 GB of host memory per second.
# memcheck and initcheck run unfiltered: a CuPy kernel reading a buffer commkit
# never filled is a commkit bug.
OWN=(--kernel-name kns=commkit_ --kernel-name kns=bps_ --kernel-name kns=cs_block
     --kernel-name kns=llr --kernel-name kns=iir_ --kernel-name kns=selftest
     --kernel-name kns=ldpc --kernel-name kns=algebraic --kernel-name kns=interpolate)

FILES=(
  tests/test_cuda_infra.py
  tests/equalization/test_cs_kernel.py tests/equalization/test_bps_kernel.py tests/equalization/test_blind.py
  tests/equalization/test_block.py
  tests/mapping/test_llr.py tests/mapping/test_gray.py tests/mapping/test_bits.py
  tests/recovery/test_bps.py
  tests/test_filtering.py tests/test_fiber.py tests/impairments/test_fiber_channel_nonlinear.py
  tests/equalization/test_fiber_compensation.py tests/test_math.py
  tests/coding/test_ldpc_kernel.py tests/coding/test_algebraic.py
  tests/coding/test_linear_codes.py tests/coding/test_gf2.py
  tests/test_interpolation.py tests/impairments/test_frontend.py tests/timing/test_clock_recovery.py
)
# After a fix, rerun one tool on one file:
#   SANITIZE_FILES=tests/test_math.py scripts/sanitize.sh initcheck
[[ -n ${SANITIZE_FILES:-} ]] && read -r -a FILES <<< "$SANITIZE_FILES"

# One process per file, and one per test for the files in SPLIT: under the
# sanitizer each CUDA-graph test gets slower the more tests ran before it in
# the process (a block-equalizer test took 10 minutes after 26 others, 61 s
# alone), so a single process over the files never finishes.
SPLIT=(tests/equalization/test_block.py)

# A target still running after SANITIZE_TIMEOUT seconds is killed with its
# process group and reported as TIMEOUT. The full output of every target is in
# SANITIZE_LOGS; the terminal shows one result line per target.
TIMEOUT=${SANITIZE_TIMEOUT:-1800}
LOGS=${SANITIZE_LOGS:-${TMPDIR:-/tmp}/commkit-sanitize}
mkdir -p "$LOGS"
echo "logs in $LOGS"

targets=()
for file in "${FILES[@]}"; do
  if [[ " ${SPLIT[*]} " == *" $file "* ]]; then
    mapfile -t -O "${#targets[@]}" targets < <("$PY" -m pytest --device=gpu -q --collect-only -p no:cacheprovider "$file" | grep '::')
  else
    targets+=("$file")
  fi
done

status=0
for tool in "${TOOLS[@]}"; do
  filter=()
  [[ $tool == racecheck || $tool == synccheck ]] && filter=("${OWN[@]}")
  for target in "${targets[@]}"; do
    log=$LOGS/$tool-$(tr -c 'A-Za-z0-9.-' '_' <<< "$target" | sed 's/_*$//').log
    printf '== %-10s %s ... ' "$tool" "$target"
    start=$SECONDS
    rc=0
    timeout --kill-after=60 "$TIMEOUT" "$S" --error-exitcode 1 --tool "$tool" "${filter[@]}" \
      "$PY" -m pytest --device=gpu -p no:cacheprovider -q --durations=10 "$target" > "$log" 2>&1 || rc=$?
    took=$((SECONDS - start))s
    if (( rc == 124 || rc == 137 )); then
      echo "TIMEOUT after $took"
      status=1
      continue
    fi
    (( rc != 0 )) && status=1
    # memcheck, synccheck and initcheck print "ERROR SUMMARY", racecheck
    # "RACECHECK SUMMARY"; a crashed target may print neither.
    summary=$(grep -E "SUMMARY: " "$log" | tail -1 || true)
    tests=$(grep -E " in [0-9.]+s( \(|$)" "$log" | tail -1 || true)
    echo "${took} rc=$rc | ${summary#========= } | ${tests//=/}"
  done
done
exit "$status"
