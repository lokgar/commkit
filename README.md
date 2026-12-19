<p align="center">
  <img src="https://raw.githubusercontent.com/lokgar/commkit/main/.github/logo.svg" alt="CommKit" width="520">
</p>

<p align="center">Digital communications research kit for Python with CUDA acceleration.</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.15%2B-blue" alt="Python 3.15+">
  <img src="https://img.shields.io/badge/backend-NumPy%20%7C%20CuPy-orange" alt="Backends">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/CUDA-13.x-76B900?logo=nvidia" alt="CUDA">
</p>

## The model

Data is a NumPy or CuPy array, or a `Signal` that wraps the samples together with what is known about them. Algorithms are plain functions that take the data and return a new `Signal` or array, or a typed result such as `EqualizerResult` or an `*Estimate`. Plotting functions draw those results or call the public compute functions needed to produce them.

- **Things that describe** a modulation, a pulse or a sub-algorithm are small frozen objects written in the call: `lms(rx, cpr=BPS(test_phases=64))`. The same object works standalone: `correct_carrier_phase(y, BPS())`.
- **A `Signal` carries properties and ground truth.** Its properties are `sampling_rate`, `symbol_rate`, `center_frequency` and `domain`; the carrier of an optical Signal gives its `center_wavelength_nm`, which dispersion, fiber propagation and OSNR noise read. The description is `constellation` and `pulse`. The ground truth is `reference`: the transmitted symbols, the bits on the air and the source bits before coding or distribution matching (the same array when there is neither). Functions take properties from the Signal and raise on a conflicting argument. Defaults such as the decision constellation come from the Signal too, and an explicit argument wins.
- **Results with several values are frozen dataclasses** with named fields. Metrics return host floats: one per channel for `(C, N)` input.
- **The device follows the data.** Processing functions have no `backend=` or `device=` argument. Only factories, which have no input data to follow, take `device=`: `generate(..., device="gpu")`. Move existing data with `sig.to("gpu")`.
- **Plots draw results.** `plot_*` functions take a Signal, an array or a result object; numerical code never imports plotting.
- There is no pipeline object, receiver class or configuration file: the orchestration stays in your script.

## Quickstart

```python
import commkit as ck
from commkit import RRC, Constellation
from commkit.recovery import BPS, CycleSlip

tx = ck.generate(
    Constellation.qam(16),
    num_symbols=2**16,
    symbol_rate=32e9,
    sps=2,
    pulse=RRC(rolloff=0.1),
    rng=1,
    device="gpu",
)
rx = ck.impairments.apply_phase_noise(tx, linewidth=100e3, rng=2)
rx = ck.impairments.apply_awgn(rx, esn0_db=18, rng=3)  # on the GPU, like tx
rx = ck.filtering.matched_filter(rx)  # pulse from rx

cpr = BPS(test_phases=64, cycle_slip=CycleSlip(history=100))
res = ck.equalization.lms(
    rx,
    num_taps=21,
    step_size=1e-3,
    training_symbols=rx.reference.symbols[..., :2000],
    cpr=cpr,
)
y = res.signal  # 1-SPS Signal, reference aligned
print(
    f"EVM {ck.metrics.evm(y, num_skip_symbols=2000):.1f} %, "
    f"BER {ck.metrics.ber(y, num_skip_symbols=2000):.1e}"
)
# EVM 12.7 %, BER 2.0e-04 (on the CPU; the GPU draws other noise)

# The next record continues from the converged taps and CPR state.
res2 = ck.equalization.lms(rx, num_taps=21, step_size=1e-3, cpr=cpr, state=res.state)
```

Without CuPy, pass `device="cpu"` (the default): the same code runs on the CPU.

## Comparing filter responses

Calculate a response on the coefficients' device, or overlay selected panels
of several filters:

```python
short = ck.filtering.fir_taps(sampling_rate=1e6, num_taps=21, cutoff=100e3)
long = ck.filtering.fir_taps(sampling_rate=1e6, num_taps=101, cutoff=100e3)
response = ck.filtering.filter_response(long, sampling_rate=1e6)
print(response.frequencies, response.response, response.group_delay)

ck.plotting.apply_default_theme()  # dark=False for dark text on white
_, ax = ck.plotting.plot_filter_response(
    short,
    sampling_rate=1e6,
    quantity="magnitude",
    label="21 taps",
    relative=True,
    annotations=True,
)
ck.plotting.plot_filter_response(
    long,
    sampling_rate=1e6,
    quantity="magnitude",
    ax=ax,
    label="101 taps",
    legend=True,
    relative=True,
    annotations=True,
    show=True,
)
```

`relative=True` draws each magnitude relative to its peak, 0 dB, so taps of
any scaling compare, and `annotations=True` adds a dashed line at -3 dB. An FIR
filter is drawn as `fir_filter` applies it, aligned on its centre tap;
`causal=True` shows the causal convolution's delay. `plot_psd` and
`plot_spectrogram` take `relative=True` too, the spectrogram also
`dynamic_range_db=`. See notebook 03 for filter and smoothing comparisons
and notebook 04 for pulses on symbol-rate axes (`sps=`). The multi-panel
equalizer, timing, recovery and coding diagnostics take `quantity=` in the
same way: draw a second result on the returned axis with its own `label=`,
and `annotations=False` to leave out repeated fits and guides.

## CPU and GPU

CommKit never picks a device for you: data stays where you put it, and each function runs on the device of its input. A few habits get the speed out of a GPU:

- **Put data on the GPU once, at the source.** Build it there with `generate(..., device="gpu")`, `frame.to_signal(..., device="gpu")` or `load_npz(path, device="gpu")`; move a capture with `sig.to("gpu")`. Do not move data back and forth between stages. Building on the GPU is faster than `generate(...).to("gpu")`: about 26 ms instead of 370 ms for 4M symbols, because mapping and pulse shaping run there.
- **You do not need to move results back.** Metrics (`evm`, `ber`, ...) and analysis summaries return host floats, and plots reduce on the device and transfer only what they draw.
- **Know what runs where.**

  | Work | GPU input |
  | --- | --- |
  | Generation, filters, resampling, spectra, impairments, BPS, LLRs, metrics, analysis | runs on the GPU |
  | Frequency-domain equalizers `block_lms`, `block_cma`, `block_rde` | runs on the GPU (CUDA graphs) |
  | Sequential recursions: the equalizers `lms`, `rls`, `cma`, `rde`, `mlse`; `PLL`, `Tikhonov` (the default exact smoother), cycle-slip correction; `Gardner` clock recovery; convolutional, turbo and polar decoding, `CCDM`; IIR filters above 16 sections | runs on the CPU (Numba): one copy to the host and back, no speedup |

  A sample-by-sample recursion has no parallel work per step. `Tikhonov(smoother="steady_state")` stays on the GPU, and the block equalizers' cycle-slip correction runs as a GPU scan. For long records on the GPU, prefer the block equalizers with `block_size=1024` or more. Each block costs a fixed overhead: at 256 the GPU is about 2x faster than the CPU without carrier recovery and 5x with BPS, at 2048 about 4x and 13x. A larger block also lowers the stable `step_size`.
- **Short records do not pay off.** Launch overhead dominates below roughly 10⁴-10⁵ samples, where the CPU is as fast.
- **Batch channels and records.** Pass `(C, N)` arrays rather than looping over channels in Python: one call does the work of C.
- **Keep scalars on the device inside loops.** `float(x)`, `x.item()` and `if x > 0:` on a CuPy array wait for the GPU and copy. Collect values in an array and transfer once.
- **The first call compiles.** Numba and CUDA kernels compile on first use and are cached on disk. Warm up once before timing anything.
- **Seeds and devices.** The same `rng` gives the same bits and symbols on both devices. Channel noise (AWGN, phase noise) is drawn on the device, so its realization differs between CPU and GPU while its statistics match. For the exact same phase-noise trajectory on both, draw it on the CPU with `generate_phase_noise(...)` and move it.

---

## Modules

| Module | Contents |
| --- | --- |
| [`commkit.core`](https://github.com/lokgar/commkit/tree/main/commkit/core) | `Signal`, `Reference`, `generate` (uniform, shaped through a distribution matcher, or coded with `code=`), `SingleCarrierFrame` and `Preamble` (pilots, guard intervals, MIMO channels), `extract_payload`, and looped captures scored over whole frames (`Reference.tile`). |
| [`commkit.mapping`](https://github.com/lokgar/commkit/tree/main/commkit/mapping) | `Constellation` (QAM, PSK, PAM, DVB-S2 APSK, arbitrary points; Gray labels; probabilistic shaping with `.shaped()`), bit mapping, nearest-point and MAP hard decisions (`noise_var=`), max-log and exact LLRs. |
| [`commkit.filtering`](https://github.com/lokgar/commkit/tree/main/commkit/filtering) | Pulses (`RRC`, `RC`, `Gaussian`, `Rect`, `SmoothRect`), FIR and IIR design (Butterworth, Chebyshev I/II, elliptic, Bessel), numerical filter responses, `fir_filter` (direct, FFT or overlap-save convolution after the sizes), `iir_filter`, `matched_filter`. Generic filters only: the compensation of an impairment is in `equalization`. |
| [`commkit.multirate`](https://github.com/lokgar/commkit/blob/main/commkit/multirate.py) | `resample` (fractional), `decimate`, `upsample`, `decimate_to_symbol_rate`. |
| [`commkit.spectral`](https://github.com/lokgar/commkit/blob/main/commkit/spectral.py) | Welch PSD, spectrograms, frequency shifting, pilot tones. |
| [`commkit.impairments`](https://github.com/lokgar/commkit/tree/main/commkit/impairments) | AWGN at an Es/N0 (measured as energy per symbol) or of an absolute variance, ASE at an OSNR (`apply_ase`), phase noise, carrier frequency offset, IQ imbalance, sampling-clock offset and jitter, ADC quantization, Mach-Zehnder intensity modulation, photodetection (PIN and avalanche), balanced photodetection, coherent detection and intensity noise, chromatic dispersion, PMD and polarization mixing, and nonlinear fiber propagation over amplified spans (split-step Kerr effect with dispersion, loss, PMD and ASE) of a `Fiber`. Forward models only: each effect's estimation and correction is in the receiver module of its quantity. |
| [`commkit.timing`](https://github.com/lokgar/commkit/tree/main/commkit/timing) | Barker and Zadoff-Chu sequences, `estimate_timing` / `correct_timing`, `cross_correlate`, `peak_offset` and `apply_delay`, sampling-clock recovery (`estimate_sampling_clock_offset` / `correct_sampling_clock_offset` with `Gardner`). |
| [`commkit.frequency`](https://github.com/lokgar/commkit/blob/main/commkit/frequency.py) | `estimate_frequency_offset` / `correct_frequency_offset` with `MthPower`, `MengaliMorelli`, `PilotSlope` and `SpectralPeak`; static and blockwise. |
| [`commkit.recovery`](https://github.com/lokgar/commkit/tree/main/commkit/recovery) | `estimate_carrier_phase` / `correct_carrier_phase` with `ViterbiViterbi`, `BPS`, `PLL`, `Tikhonov`, `ConstantPhase`, `PilotInterpolation`, `PilotTone(s)`; cycle-slip correction; the Wiener phase smoother `smooth_phase`; `resolve_phase_ambiguity` and `resolve_channel_permutation`. |
| [`commkit.equalization`](https://github.com/lokgar/commkit/tree/main/commkit/equalization) | Sequential `lms`, `rls`, `cma`, `rde` (Numba; `lms` and `rls` with decision feedback, `num_feedback_taps=`) and frequency-domain `block_lms`, `block_cma`, `block_rde` (CuPy, CUDA graphs), butterfly MIMO, inline carrier recovery (`cpr=PLL()` / `BPS()`), continuation with `state=`, pilot-aided and pilot-only equalization from a frame's pilots (`EqualizerPilots`, supported across all adaptive equalizers including CUDA-graph block runs), `estimate_channel` and `correct_channel` (ZF / MMSE), data-aided and blind M2M4 gain (`estimate_gain` / `correct_gain`); polarization demultiplexing on pilot tones (`estimate_polarization(x, PolarizationTones(...))` / `correct_polarization`); chromatic-dispersion estimation (blind scans, data-aided fit) and compensation, digital backpropagation (`correct_fiber_propagation`); blind IQ-imbalance estimate and correction (inverse, Löwdin, Gram-Schmidt); maximum-likelihood sequence estimation (`mlse`) with its noise-whitening filter; self-coherent single-sideband receivers (`correct_square_law` with `KramersKronig` or `SSBICancellation`). |
| [`commkit.metrics`](https://github.com/lokgar/commkit/tree/main/commkit/metrics) | `evm`, `snr`, `ber`, `fer`, `ser`, `gmi`, `ngmi`, `mi`, including shaped constellations and MAP decisions (`ser`/`ber` with `noise_var=` or `esn0_db=`); `extinction_ratio`, `q_factor` and `eye_opening` for intensity modulation; error rates that keep their counts and display them (`BER 2.4 × 10⁻³ (336 of 140,000 bits)`); pre-FEC and post-FEC (`ber(decoded, sig)`); `noise_variance` for LLRs; blind estimates (`blind=True`) and the spectral Es/N0 (`esn0`); the AWGN closed forms `awgn_ser`, `awgn_ber`, `awgn_mi`, `awgn_gmi`; host values per channel. |
| [`commkit.analysis`](https://github.com/lokgar/commkit/tree/main/commkit/analysis) | Laser and carrier-phase characterization: `estimate_linewidth` (increment slope, β-separation, delayed self-heterodyne FM-PSD / increment / Lorentzian), FM-noise PSDs, drift separation, Allan deviation. |
| [`commkit.math`](https://github.com/lokgar/commkit/blob/main/commkit/math.py) | `rms`, `normalize`, dB conversions. |
| [`commkit.smoothing`](https://github.com/lokgar/commkit/blob/main/commkit/smoothing.py) | Display and estimation smoothers (moving average, Savitzky-Golay, 2-D density). Signal-chain filters are in `filtering`. |
| [`commkit.io`](https://github.com/lokgar/commkit/blob/main/commkit/io.py) | `save_npz` / `load_npz` for Signals. |
| [`commkit.plotting`](https://github.com/lokgar/commkit/tree/main/commkit/plotting) | Constellations and decision regions, eye diagrams, spectra, filter responses, equalizer convergence, synchronization and laser diagnostics that draw the estimates, and coding diagnostics: LLR distributions and their consistency, parity-check matrices, EXIT charts. Imported on first use. |
| [`commkit.coding`](https://github.com/lokgar/commkit/tree/main/commkit/coding) | Channel coding: `encode` / `decode` dispatched on a code object, `LinearBlockCode` (Hamming, extended and shortened), syndrome and maximum-likelihood decoding; `LDPCCode` (DVB-S2, the 802.3ca / 50G-PON code, any parity-check or quasi-cyclic matrix) with layered min-sum and sum-product decoding on the CPU (Numba) and GPU (CUDA); `ReedSolomonCode` (G.709, KR4, KP4, 10G-EPON, XGS-PON) and `BCHCode` with Berlekamp-Massey decoding; Chase-Pyndiah soft decoding; the G.709.2 `StaircaseCode` and `Concatenated` codes (400ZR C-FEC with its exact Hamming(128,119), 802.3dj); `PolarCode` (5G NR information set) with SC and CRC-aided SCL decoding; `ConvolutionalCode` (K = 7, terminated or tail-biting) with Viterbi and BCJR, `TurboCode` (LTE); `CRC` (NR, LTE, Ethernet), `Interleaver`, `Punctured` and `Shortened`; distribution matching (`CCDM`) and probabilistic amplitude shaping (`PAS`); EXIT charts of measured decoder and demapper curves, and of LDPC codes in closed form with their threshold. Coded payloads through `generate(..., code=)`. |

Importing `commkit` has no side effects: it configures no logging, Matplotlib or warning filters, and does not touch the GPU.

---

## Installation

**Requires Python 3.15+.**

```bash
pip install commkit                 # CPU
pip install "commkit[gpu]"          # CuPy with the CUDA 13 toolkit libraries
pip install "commkit[notebook]"     # to run the example notebooks
pip install "commkit[full]"         # everything
```

With [`uv`](https://github.com/astral-sh/uv), use `uv pip install` in place of `pip install`. Extras combine, e.g. `commkit[gpu,notebook]`.

> [!NOTE]
> **WSL2 and CUDA.** With NVIDIA drivers and CUDA installed on Windows, there is no need to install CUDA inside WSL2. To let the Python CUDA packages find the bundled NVIDIA libraries, add to `~/.bashrc`:
>
> ```bash
> export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(echo $HOME/commkit/.venv/lib/python3.*/site-packages/nvidia/cu13/lib)
> ```
>
> *(This assumes the repository is cloned to `$HOME/commkit`; adjust the path otherwise.)*

## Examples

[`examples/`](https://github.com/lokgar/commkit/tree/main/examples) is a course in 32 Jupyter notebooks, one topic each, in teaching order (install the `notebook` extra and run `jupyter lab examples`):

- **00-05, signals and DSP**: the `Signal`, constellations and bit mapping, spectra, filters, pulse shaping and matched filtering, resampling;
- **06-10, channel, coding and performance**: AWGN and the metrics (SNR, BER, LLRs, GMI), channel coding, probabilistic shaping and coded modulation, laser phase noise, front-end impairments;
- **11-19, receiver algorithms**: frame synchronization, sampling-clock recovery, frequency-offset estimation, blind and pilot-aided carrier recovery, linear, adaptive and blind equalization, polarization demultiplexing;
- **20-24, optical fiber systems**: chromatic dispersion, the nonlinear fiber with digital backpropagation, direct and self-coherent detection, FEC in optical standards, and an end-to-end coherent transceiver;
- **25, measuring performance**: noise, SNR and the metrics in a receiver (the data-aided model, rotations, the spectral Es/N0, blind estimates, keeping the absolute scale);
- **26-31, characterization**: carrier phase and laser linewidth measurements, with templates for real captures.

[`examples/README.md`](https://github.com/lokgar/commkit/blob/main/examples/README.md) lists every notebook with its topics.  The quickstart above appears cell by cell in `00-getting-started` and `17-adaptive-equalization`.  The notebooks are committed without outputs and run in CI.

## Development

```bash
git clone https://github.com/lokgar/commkit.git
cd commkit
uv sync --all-extras
uv run nbstripout --install      # once per clone: strip outputs and local kernel metadata on commit
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info.version"

uv run pytest                    # CPU and GPU tests
uv run pytest --device=cpu       # what CI runs
uv run ruff check . && uv run mypy commkit/
```

Contributor and coding-agent guidance (architecture, API rules, numerics, performance and test conventions) is in [AGENTS.md](https://github.com/lokgar/commkit/blob/main/AGENTS.md).

## License

[MIT](https://github.com/lokgar/commkit/blob/main/LICENSE)
