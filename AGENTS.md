# AGENTS.md

Guide for humans and coding agents changing **CommKit**.

These rules describe the code as it is. New code follows them; a change that breaks a rule updates this file in the same commit.

---

## 1. What CommKit is

A Python 3.15+ library for digital-communications research (simulation, receiver DSP, channel coding, metrics, plotting and experimental captures) on NumPy (CPU) and CuPy (GPU). Not differentiable: JAX blocks belong in *commax*, which depends on commkit, never the reverse.

- **Plain functions + inline value objects:** data is a `Signal` or array; modulations, pulses and embedded sub-algorithms are small frozen dataclasses written inline (`lms(rx, num_taps=21, step_size=1e-3, cpr=BPS(test_phases=64))`).
- **Pure Python:** no config files, registries, global switches or multi-step setup.
- **Equal terms for user code:** user blocks accept arrays or Signals via public `commkit.core.SignalInput`.
- **Deliberately omitted:** pipeline/receiver classes, DSP methods on `Signal`, string shorthands for constellations, per-algorithm config objects.
- **Scope:** the textbook reference model and its inverse (e.g. CD and compensation, split-step fiber and standard DBP), not a catalogue of research variants.

---

## 2. Commands

Always use `uv` (Python 3.15+).

```bash
uv sync --all-extras                     # env incl. GPU packages
uv run nbstripout --install              # once per clone: strip notebook outputs
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info.version"
uv run pytest                            # CPU + GPU (--device=all default)
uv run pytest --device=cpu               # CI target
uv run pytest --run-slow                 # include slow statistical tests
uv run pytest --cov=commkit              # coverage
uv run pytest --device=cpu -p tests.plugins.precision_trace --ignore=tests/test_examples.py
uv run pytest --device=gpu -p tests.plugins.transfer_trace --ignore=tests/test_examples.py
scripts/sanitize.sh                      # CUDA kernels under compute-sanitizer
```

Numba kernel coverage runs under `NUMBA_DISABLE_JIT=1` (see `kernel-coverage` in `.github/workflows/ci.yml`).

**Commit gate** (format *before* type-checking and testing so the verified code is committed):

```bash
uv run ruff check . --fix
uv run ruff format .
uv run mypy commkit/
uv run pytest
```

Pure non-behavioural text edits (Markdown, comments, non-executed docstrings) only need `ruff check` and `ruff format`.

**Benchmarks** are explicit-only; smoke-run whenever a public signature changes:

```bash
uv run pytest benchmarks/ --benchmark-disable --device=all
uv run pytest benchmarks/ --benchmark-only --device=all \
    --benchmark-compare=0009 --benchmark-storage=file://benchmarks/baselines
uv run python benchmarks/record_baseline.py NAME
```

---

## 3. Architecture

Dependencies point downward only:

| Layer | Modules | May import |
| --- | --- | --- |
| Infrastructure | `backend`, `logger`, `_cuda`, `_constants` | NumPy, CuPy |
| Private & math | `_array`, `_value`, `_error_rate`, `_bits`, `_peaks`, `_fft`, `_random`, `_circular`, `_overlap_save`, `_interpolation`, `_numba_*`, `_sequences`, `_dispersion`, `_fiber`, `math` | infrastructure, peers |
| Coding | `coding` (array-only codes, `encode`/`decode`, EXIT & error-rate curves) | above + `Constellation`/`_lattice` (never `core` directly) |
| Core & I/O | `core` (`Signal`, `Reference`, `SignalInput`, frames, generation), `io` | above + value objects (`Constellation`, pulses) |
| DSP | `mapping`, `filtering`, `multirate`, `spectral`, `smoothing`, `impairments`, `timing`, `frequency`, `recovery`, `equalization`, `metrics`, `analysis` | above + lower DSP |
| Presentation | `plotting` | everything; **nothing imports `plotting`** |

- **Placement by role:** `impairments` = forward models only (`apply_*`, `generate_phase_noise`, `Fiber`). Receiver modules own `estimate_*`/`correct_*`/`resolve_*`, method objects and estimates: `timing` (frame sync, clock), `frequency` (CFO), `recovery` (phase, slips, ambiguities), `equalization` (channel/front-end inverses: linear, gain, polarization, CD, DBP, IQ, adaptive). `filtering` = generic filters/pulses; `smoothing` = display/estimation smoothers; `spectral` = spectra, `shift_frequency`, `add_pilot_tone`; `analysis` = laser/phase characterization; `metrics` = reporting. Dual-use tools stay in their domain (`timing.apply_delay`, `equalization.apply_taps`).
- **Shared physics:** forward models and inverses share one private module (`_dispersion`, `_fiber`).
- **Plot styling from `matplotlib.rcParams`:** works under `apply_default_theme(dark=True/False)` or custom styles. Use `C0`..., `_reference_line()`, `_foreground()`/`_background()`, `image.cmap` (`cmap=None`, empty cells masked), `_line_width()`, `_marker_area()`. No hardcoded colors (except `"gray"`), font sizes or fixed sizes outside `plotting/theme.py` (`tests/plotting/test_plot_theme.py`).
- **Plot SI axes:** base units in brackets (`Frequency [Hz]`, `Time [s]`) + `_set_eng_formatter`; pass unscaled SI data (log axes keep per-tick prefixes).
- **Storable codes:** `io` saves codes by class name and fields (`allow_pickle=False`), so fields must be primitives, tuples, host arrays, constellations or codes.
- **Module layout:** split a flat module into a package only past ~1000 lines *and* >= 2 concerns (no `utils/`, no one-function files). Every public name is re-exported by its package `__init__.py`.

---

## 4. API & coding rules

### Signal

- Fields: `samples` (`(N,)` or `(C, N)`, time last, NumPy or CuPy); properties (`sampling_rate`, `symbol_rate`, `center_frequency`, `domain` in `"DIG"|"RF"|"OPT"`, optical `center_wavelength_nm`); description (`constellation`, `pulse`); ground truth (`reference`: `symbols`, air `bits`, source `info_bits`, `code`; and `frame`).
- Never stores pipeline results; `__init__` does no hidden work (factories do generation/normalization). `to()` and `replace()` share arrays; `clone()` copies mutable waveform/reference arrays.
- **Alignment invariant:** reference symbol *k* matches symbol period *k*; trailing-trim transforms slice via `inp.wrap(y, num_symbols=n)`. Metrics raise on mismatch and never align, rotate or permute silently.
- **Dimensionless samples:** impairments never rescale the signal component. Absolute-power models take `<where>_power_dbm` (`launch_`, `received_`, `lo_`, summed over channels) and return samples in input units (square-law: input power units). PSDs are in sample units per Hz.
- **One reference scale, the constellation's:** whatever relates samples to a constellation (`noise_var`, decisions, distances, LLRs, overlays) is on its scale: `Es` = its average power at the symbol rate, `Es/sps` per sample on a waveform. A block that needs that scale fits it itself, by the data-aided gain against a reference (`math._data_aided_gain`) or the blind moment gain (`math._blind_gain`), never by measured average power, which counts the noise as signal (symbols `1/sqrt(1 + 1/SNR)` inside), and returns its data unrescaled (BPS, PLL, metrics, overlays). Metric and estimate gains measure magnitude only; a rotation stays visible.
- **No measured rescaling inside blocks:** blocks take no `normalize=` flag; a user rescales explicitly with `math.normalize`. The one exception is the adaptive equalizers' AGC (their step sizes need unit-power input), which returns its factor and accepts it back (`EqualizerResult.input_norm_factor`, `state`, `apply_taps(input_norm_factor=)`), so an absolute calibration (shot-noise units through frozen taps) survives the chain. Exact known gains (`correct_power`) are fine, and an estimate carries a meaningful scale itself rather than leaving one for the data to be rescaled by (tone polarization matrices have unit-norm columns: unitary for a lossless channel).

### Signatures, Signal awareness & objects

- `f(data, other_data, *, params)`: keyword-only after data arguments (no-data functions may keep one primary positional arg, e.g. `barker_sequence(13)`).
- **Signal awareness:** waveform/symbol functions unwrap once with `inp = SignalInput(samples, "f()")`, resolve metadata via `inp` methods, run array math, and return via `inp.wrap()` without re-entering the public function. Transforms type as `def f(samples: S, ...) -> S` (never reassign `samples`; name unwrapped array `x`). Derived-quantity and synthesis functions stay array-only.
- **Properties vs defaults:** sample properties (`sampling_rate`, `symbol_rate`, `sps`, `center_frequency`, `domain`, `wavelength_nm`) come from `Signal` (conflicts raise `ValueError`; required for arrays). Defaults (`constellation`, `pulse`, `reference`) come from `Signal` and explicit args win. Neither warns. Resolve through `inp.<field>()` rather than `inp.signal` (except where `SignalInput` lacks an optional-property or container accessor). Validate integer SPS with `inp.integer_sps()` / `require_integer_sps()`.
- **Shapes:** SISO `(N,)`, MIMO `(C, N)`. Use `_array.as_2d`, `restore_1d`, `broadcast_channels`, `require_channels`.
- **Value equality:** every frozen dataclass compares by value; never bare `eq=False`. Array-bearing dataclasses inherit `_value._Value` (hashable, read-only host copies via `freeze_host`: codes, interleavers, array-bearing algorithm objects, `FrameStructure`, `ExitCurve`, `ErrorRateCurve`; `Constellation` keeps an equivalent ignoring `family` and `-0.0`) or `_value._Record` (field-wise equality, `NaN == NaN`, cross-device unequal without transfer, unhashable: `Signal`, `Reference`, estimates, results).
- **Value objects:** `Constellation` (`.qam`, `.psk`, `.pam`, `.apsk`, custom `points`, unit-power `.shaped()`), pulses (`RRC`, `RC`, `Gaussian`, `Rect`, `SmoothRect`; raw taps accepted too), and algorithm objects (validated on construction, globally unique class names). Design and apply stay separate (`RRC().taps(sps)` + `fir_filter`, `butterworth_sos` + `iir_filter`).
- **Randomness:** `rng: int | np.random.Generator | None` (never global RNG). Transmitted payloads and fiber PMD waveplates are drawn on host (same across devices); channel noise is drawn on the data's device via `_random`. Seeds reproduce within one version only.
- **Device follows data:** no `backend=` arg or global switch; foreign arrays (JAX, PyTorch) raise `TypeError`. Only factories with no input data take `device: str = "cpu"` (`generate`, `generate_phase_noise`, `Preamble`/`SingleCarrierFrame.to_signal`, `load_npz`, `decoder_exit_curve`, `demapper_exit_curve`, `error_rate_curve`), validated by `backend.require_device()`.

### Returns, naming & glossary

- **Returns:** transforms preserve type/device/rank (updating `sampling_rate` on rate change); estimators reduce time on input device (`(N,) -> 0-d`, `(C, N) -> (C,)`); metrics & analysis summaries (`evm`, `snr`, `noise_variance`, `esn0`, `ber`, `fer`, `ser`, `gmi`, `ngmi`, `mi`, `estimate_linewidth`, `allan_deviation`, `frequency_drift`) return host `float` or `np.ndarray (C,)` and raise on empty selections (error rates return their subclasses `ErrorRate`/`ErrorRates`, which keep the counts and display as an error-rate tester does, `BER 2.4 × 10⁻³ (336 of 140,000 bits)`, whatever the log level; derived arrays are plain); sample-rate outputs stay on device. Multi-value returns are frozen dataclasses (no dicts; no >2-tuples except `backend.dispatch()`). Equalizers return `EqualizerResult`.
- **Estimate subclasses:** method-specific diagnostics live in subclasses with no `None` fields (named for one method like `MthPowerEstimate` or a family like `BlockPhaseEstimate`). Verbs and plots accept the base class: one `plot_<quantity>_estimate` per quantity dispatches on subclass, and estimates carry the metadata their plot needs.
- **Verbs:** `apply_*` (impairment/model), `estimate_<q>(x, method)` (measure -> `<Q>Estimate`), `correct_<q>(x, how)` (remove via estimate or method -> corrected data), `resolve_*` (discrete ambiguity), `generate` (synthesis), `encode`/`decode` (FEC), `plot_*` (all plots except `apply_default_theme`). Choose algorithms by object, never function-name suffix or string (no `recover_*`/`compensate_*`); `method=` strings select numerical flavors or implementation modes (`"maxlog"|"exact"`, `"fir"|"fft"`, `"blocks"|"whole_record"`). Plain nouns for computations (`allan_deviation`).
- **Glossary:** `num_taps`, `step_size`, `sps`, `constellation`, `pulse`, `rng`, `<part>_rng`, `num_symbols`, `num_channels` (never `streams`), `sampling_rate`, `symbol_rate`, `nfft`, `regularization`, `max_iterations`. Noise (definitions in the `commkit.metrics` docstring): `noise_var` = E|n|² per sample in the samples received, which constellation-relating consumers (`compute_llr`, `mi`/`gmi`, EXIT, MMSE `correct_channel`, linewidth) take on the constellation's scale (`metrics.noise_variance` reports it there; `apply_awgn(noise_var=)` adds it in the samples' units, a fixed floor); `snr_db` = power ratio in the samples it is about (per sample over the simulated band for `apply_awgn`, per symbol for `metrics.snr`); `esn0_db` = textbook Es/N0 per symbol, independent of dtype (real samples carry N0/2; demapping/information funcs accept `noise_var` or `esn0_db`); Eb/N0 = Es/N0 per information bit (`ErrorRateCurve.ebn0_db`); `osnr_db` = signal over ASE power in `reference_bandwidth`. A blind variant of a data-aided metric is `blind=True` with a `constellation`, never a separate name. Unit-named sizes: `num_symbols`, `num_blocks`, `info_bits`, `blocks_per_frame`, `num_variables`, `num_segments` (in `coding`, `length`/`n` = codeword bits, `k` = info bits). Scaling: `math.normalize` (explicit measured rescale, never a block flag), `correct_power` (known rate-change gain), `*_normalization` (coefficient scale); plots use `relative` and `annotations` (`gid` via `_guide`). Windows: `search_range` `(start, stop)`, `search_band` (Hz half-width). SI values have no suffix (`_s` only if paired with samples); non-SI use `_db`, `_dbm`, `_deg`, `_nm`, `_km`, `_ps_nm_km`, `_ppm`, `_db_hz` (or `normalized_*`).

### Code style & simplicity

- **No unnecessary wrappers or single-use helpers:** write direct NumPy/CuPy/SciPy code rather than wrapping trivial expressions or single call sites in pass-through functions. Extract a helper only to eliminate real duplication, enforce a shared invariant (`SignalInput`, `require_int`, `_dispersion`), or isolate a compiled kernel.
- **No speculative abstractions or dead shims:** never add base classes, factories, registries or flags "for future use" when one concrete path exists. Delete dead code, unused aliases and obsolete compatibility shims outright rather than commenting them out.
- **Flat, pure, explicit flow:** validate inputs early with guard clauses and keep nesting shallow. Never mutate caller inputs (`samples`, `Signal`, arrays); avoid mutable module globals outside explicit, thread-safe caches for compiled kernels and device tables.
- **Modern Python 3.15+ & comments:** use built-in generics (`list[...]`, `X | Y`), follow `ruff` (`E/F/I/UP/B/G/TID255`, 88-char lines), and comment *why* (sign conventions, numerical stability, edge cases), never *what* obvious lines do.

### Typing, docstrings, errors & logging

- **Typing:** `py.typed` package, strict `mypy` on every module (`pyproject.toml`). Annotate new code, use PEP 810 module-level `lazy import` / `lazy from` for re-exports, optional backends (`cupy`, `scipy.*`), and cycle-breaking imports (Ruff `TID255` flags module-load reification; keep `if TYPE_CHECKING:` with quoted field strings only for `@dataclass` field annotations, which Python 3.15 evaluates eagerly), and list a new Numba `_numba_*` module by name in the kernel-body exemption override (an exact name in both overrides makes mypy drop the configuration).
- **Docstrings:** NumPy (numpydoc) order: Parameters, Returns, Raises, Warns, See Also, Notes, References, Examples. One-line summary ending in a period (imperative for functions; noun phrase for classes/modules/noun-functions). `Parameters` on functions & configurable objects; `Attributes` (stored types) on result dataclasses. Types: `array_like` / `array_like or Signal` in; `ndarray` / `ndarray or Signal` / `numpy.ndarray` (host) out; shapes in double backticks (``(C, N)``); plots `(fig, ax) or None` / `(fig, axes) or None`; defaults `name : type, default value` or `optional` for `None`. Private module summaries end with `(private)`.
- **Errors:** wrong type (incl. `bool` for int, `str` for number) raises `TypeError`; wrong value raises `ValueError`, naming the argument. Validate scalars with `_array.require_int` / `require_finite`; reject empty data early.
- **No fallbacks for a broken environment:** never catch CuPy, CUDA compile/load/launch, or graph-capture failures to run another path; let them raise. (Dispatch on documented *input* limits is allowed.)
- **Logging & warnings:** `logger` for diagnostics only; wrap per-channel D2H logs in `if logger.isEnabledFor(logging.INFO):`. `DEBUG` = call trace, `INFO` = one summary per public call, `WARNING` = returned but suspect result. Value objects and pure helpers never log. `warnings.warn` is reserved for `PrecisionWarning`. Zero side effects at import time.

---

## 5. Numerics

- **Storage defaults:** `complex64` (IQ) and `float32` (real). `generate` and frames produce them; `load_npz` preserves the saved dtype.
- **Precision contract:**
  - **Transforms** preserve input precision throughout (`complex64` or `complex128`).
  - **Fixed-precision blocks** compute in single precision: equalizers, Gardner loop (`correct_sampling_clock_offset` interpolates in input precision), `compute_llr`/`Constellation.llr`, `coding.decode`. Double input emits `PrecisionWarning` (`_array.warn_if_double`, errored in `tests/conftest.py`). Training/reference symbols are exempt.
  - **Deliberate `float64`/`complex128`** (documented in place; never promote sample-rate data only to cast back): phases before `unwrap`, phase trajectories/ramps (wrap in float64, rotate in input precision via `math._derotate`), interpolation instants & clock strobes, frequency grids/estimates, recursion state (PLL, Tikhonov/Kalman, IIR sections/state), RLS `P`/gain/regressors, sequential LMS/CMA/RDE butterfly dot-product accumulators (tap updates and block equalizers stay complex64), metric reduction sums. `complex128` fiber propagation runs plain CuPy stages on GPU.
- **NEP 50 trap:** under NumPy 2, NumPy scalars (`np.float64`, `np.sqrt(...)`, `np.pi * ...`) and float64 arrays (`fftfreq`) promote `complex64` to `complex128`. Combine single-precision data only with Python scalars or cast arrays; cast frequency responses before multiplying.
- **Precision audit:** run `tests/plugins/precision_trace.py` after numeric changes (CPU-only and report-only: inspect every reported site; deliberate float64 sites recur in each report).
- **Normalization invariant:** `E[|x|²] = 1/sps` at `sps` samples/symbol; `E[|x|²] = 1` at symbol rate.

---

## 6. Performance

| Algorithm structure | Implementation | Device |
| --- | --- | --- |
| Vectorized (filters, resampling, spectra, impairments, metrics, FD equalizers, MC sweeps) | NumPy/CuPy via `x, xp, sp = dispatch(samples)` | input (`device` for factories) |
| Per-symbol small-table search (LLRs, non-lattice decisions, BPS metrics) | CPU: parallel Numba / chunked NumPy; GPU: 1 thread/symbol CUDA (`llr`, `bps_min_d2`) | input |
| Sequential recursions (LMS/RLS/CMA/RDE, PLL, Gardner, Tikhonov, cycle slips, trellis/tree/CCDM) | Numba `@njit(cache=True, nogil=True)` + `prange`; `fastmath=True` only if Inf/NaN, unwrap, integer math and running sums stay exact | CPU (1 round trip for GPU) |
| Linear recursion (IIR) | CPU: strict Numba (bit-exact to SciPy in float64); GPU: block-scan `iir` (<= 16 sections; > 16 routes to CPU) | input |
| Arbitrary-instant interpolation | CPU: parallel Numba windowed sinc; GPU: `interpolate` kernel (shared taps across channels) | input |
| GF(2) algebra (`coding._gf2`) | Chunked float32 GEMM (exact for dim < 2^24) + cached device tables (`backend._device_tables`) | input |
| Algebraic / layered LDPC / ML decoding | CPU: parallel Numba; GPU: `algebraic_correct`, `ldpc_layered`, or GEMM + `ReductionKernel` | input |
| Chains between multi-core FFTs (Kerr/PMD) | NumPy on CPU (Numba competes with `scipy.fft`/BLAS; adopt only on paired A/B) | CPU / CuPy |
| Launch-/intermediate-bound GPU hot spots | CUDA C++ via CuPy `RawModule` (`commkit/_cuda/src`) | GPU |

- **Numba hygiene:** keep `@njit` kernels at module level in private `_numba_*.py` modules, imported lazily at module level via PEP 810 (`lazy from ... import _numba_*`), keeping `import commkit` Numba-free and cross-process `cache=True` working.
- **Host-sync hygiene:** never pull scalars (`.item()`, `float(x[c])`) in loops; reduce/gather (`xp.take_along_axis`) on device; chunk `(N, M)` over `N`; build grids/windows on device; route all FFTs through `commkit._fft` (`scipy.fft` single-precision on CPU, `cupy.fft` on GPU); pass whole records to compiled code; replay fixed-buffer GPU loops via `_cuda.graphs.GraphRunner` (warm, capture, replay; failed capture raises; reuse stream per device/thread); reduce plots on device (`TestDeviceReduction`). Audit GPU paths with `tests/plugins/transfer_trace.py` (fails on undocumented >= 512-element copies; lists scalar syncs, `.item()`/`float(x)`, for review by hand).
- **Kernel policy:** `.cu` kernels need a benchmark vs CuPy and CPU-reference tests (`--device=all`). `_cuda.get_kernel` returns the wrapper or raises (CuPy input only); wrappers validate dtype/contiguity/shape/size, guard empty inputs, and grid-stride `y`/`z` > 65535. Documented input limits may route to an existing general path or raise (`compute_llr` > 16 bits/sym on GPU). Use `float32` literals; enable `--use_fast_math` per kernel after accuracy checks; use CuPy `ElementwiseKernel`/`ReductionKernel` (`commkit_*`) for short fused GPU chains. Never port whole-record sequential recursions to GPU (linear IIR and per-block scans replacing per-block round trips like `cs_block`/`bps_anchor` excepted). Changed kernels must pass `scripts/sanitize.sh`.

---

## 7. Tests

- **Fixtures & skips:** use `backend_device`, `xp`, `xpt` (`xpt.assert_allclose`, `float(...)`). GPU legs skip only when CuPy is absent and fail under `--device=gpu`; broken CuPy fails everywhere. `gpu_only`/`cpu_only`/`slow` are deselected at collection. Never call `pytest.skip` for configuration.
- **Layout & contracts:** mirror source (`tests/<pkg>/test_<mod>.py`, unique basenames); shared builders in `tests/common/`. Every public callable has a row in `tests/test_api_contracts.py`; generic checks run only on rows with a `call` builder (do not repeat them per module for covered rows; add `call` builders for new behavioral functions).
- **Oracles & mathematical rigor:** test sequential kernels against `tests/common/reference_impl.py`, CUDA kernels against CPU references, and definitions against independently derived expectations.
- **Algorithm tests must fail on a plausibly wrong implementation:** score against ground truth (`tests/common/scoring.py`), resolve legitimate ambiguities once over the scored interval, assert a failing baseline, derive tolerances from theory (`tests/common/theory.py`) and document derivation + measured value, use realistic channels (`make_channel_signal`), verify failure by monkeypatching wrong behavior, and mark newly exposed faults `pytest.mark.xfail(strict=True, reason=...)` (fix in a dedicated commit).
- **Monte Carlo, chains & warnings:** state sample bounds and check operating point (`slow` for full trials); end-to-end chains live in `tests/test_receiver_chain.py`. Any `commkit` `WARNING` log fails tests unless marked `allow_warnings` or checked via `caplog`. API changes never alter expected numerical values.
- **Notebooks (`examples/`):** ordered course (`NN-lowercase-words.ipynb`), committed stripped (`nbstripout`), executed by `tests/test_examples.py` (<= ~20 s CPU, `to_device(x, "cpu")` for hand-computed plot arrays, printed numbers match prose, update `examples/README.md` and neighbor links).
- **Coverage floors (CI):** >= 78 % package, >= 85 % Numba kernel modules (`NUMBA_DISABLE_JIT=1`).

---

## 8. Benchmarks

`benchmarks/` tracks GPU-relevant hot paths; baselines live in `benchmarks/baselines/` (current reference: `0009` / `audit_2026_12`, RTX 4070 Ti, 7800X3D, WSL2).

- Equalizer benchmarks assert convergence (`benchutils.assert_converged`); random workloads come from `benchmarks/workloads.py` with fixed seeds.
- Record baselines with `benchmarks/record_baseline.py` (separate process per file, best of `--passes`). End GPU timed bodies with `sync`; session fixture warms Numba's thread pool. `benchutils.py` provides `CudaEventTimer` and `nvtx_range`.
- Never trust a single run: confirm deltas with an isolated re-run, a paired A/B (>= 7 alternating runs) or `CudaEventTimer`. A single `pytest benchmarks/` process slows small GPU benchmarks that follow the equalizer workloads (2-12x), so compare a recorded baseline or paired runs; on WSL2 the GPU also has stretches of consecutive calls at about twice their time. Hot-path commits quote deltas against the reference baseline (or paired A/B across versions/unbaselined benchmarks); tolerance 5 % CPU, 10 % GPU.

---

## 9. Release

1. On `main`: `uv run pytest -rs --run-slow` passes on CPU & GPU with no unexpected skips/failures; `scripts/sanitize.sh` clean if kernels changed; `uv build` and `uv run --with twine twine check dist/*` pass.
2. Update `CHANGELOG.md` (`## [X.Y.Z] - YYYY-MM-DD`: breaking/migration, Added, Performance as new/old ratio, Fixed, Development, compare link) and commit.
3. Run `uv run bump-my-version bump {patch|minor|major}`.
4. `git push origin main --tags` (admins bypass PR ruleset for release commits).
5. `gh release create vX.Y.Z --title vX.Y.Z --notes-file notes.md` (triggers `.github/workflows/publish.yml` via PyPI Trusted Publishing).
