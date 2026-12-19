# CommKit examples

A course in notebooks, from the `Signal` object to a complete coherent transceiver and laser measurements. Each notebook covers one topic, builds on the ones before it, and links to the next. Read them in order the first time; later, jump to the topic you need.

Install the `notebook` extra and start Jupyter in this folder:

```bash
uv sync --extra notebook
uv run jupyter lab examples
```

The notebooks run on the GPU when CuPy works and on the CPU otherwise. They are committed without outputs, and `tests/test_examples.py` runs every one.

## I. Signals and DSP fundamentals

| # | notebook | topics |
| --- | --- | --- |
| 00 | [Getting started](00-getting-started.ipynb) | `Signal` (properties, description, reference), `generate`, devices, functions that return new data, the dark and light plot themes, files, logging |
| 01 | [Constellations and bit mapping](01-constellations-and-bit-mapping.ipynb) | QAM, PSK, PAM; Gray labels; mapping and hard decisions; rotational symmetry; probabilistic shaping |
| 02 | [Spectral analysis](02-spectral-analysis.ipynb) | Welch PSD (resolution and variance), absolute levels, the 3 dB bandwidth, spectra relative to their peak, frequency shifts, pilot tones, spectrograms and their dynamic range |
| 03 | [Digital filters](03-digital-filters.ipynb) | FIR window design and where its cutoff lies, overlap-save, aligned and causal group delay, IIR families and what their cutoff means, causal and zero-phase filtering, smoothing |
| 04 | [Pulse shaping and matched filtering](04-pulse-shaping-and-matched-filtering.ipynb) | pulses on symbol-rate axes, the Nyquist criterion and its zero crossings, eye diagrams, the matched filter, roll-off and timing, pulse length |
| 05 | [Multirate processing and resampling](05-multirate-and-resampling.ipynb) | upsampling, decimation and aliasing, the symbol-rate slicer, rational resampling, periodic AWG records |

## II. Channel and performance

| # | notebook | topics |
| --- | --- | --- |
| 06 | [AWGN and performance metrics](06-awgn-and-performance-metrics.ipynb) | Es/N0 at any oversampling, Es/N0, SNR and noise variance for real and complex samples, SNR and EVM, BER against theory, LLRs and their consistency, GMI and MI against capacity |
| 07 | [Channel coding](07-channel-coding.ipynb) | `encode` / `decode`, coded `generate`, post-FEC BER and FER, hard and soft decoding, error-rate curves and the decoding outcome, Reed-Solomon, LDPC, NGMI as a threshold, EXIT charts, polar, convolutional and turbo codes against Eb/N0, block length |
| 08 | [Probabilistic shaping and coded modulation](08-probabilistic-shaping-and-coded-modulation.ipynb) | the CCDM, shaped `generate`, probabilistic amplitude shaping with LDPC, the shaping gain at the decoder, MAP decision regions |
| 09 | [Laser phase noise](09-laser-phase-noise.ipynb) | the Wiener model, the Lorentzian line, `Δν·T`, a shared LO, flicker noise and the FM-noise PSD |
| 10 | [Front-end impairments](10-front-end-impairments.ipynb) | IQ imbalance in the constellation and the eye, and its correction, IQ skew across the band, DC offsets, electrical bandwidth, carrier frequency offset, ADC quantization and loading, sampling jitter and ENOB |

## III. Receiver algorithms

| # | notebook | topics |
| --- | --- | --- |
| 11 | [Frame synchronization and timing](11-frame-synchronization-and-timing.ipynb) | Barker and Zadoff-Chu preambles, frames, `estimate_timing` / `correct_timing`, payload extraction |
| 12 | [Sampling-clock recovery](12-sampling-clock-recovery.ipynb) | the eye and the sampling instant, the clock offset and the drifting eye, how the Gardner detector tells early from late, S-curves and detector gain against rolloff, the loop and its bandwidth (acquisition, jitter, cycle slips), resampling, why the equalizer cannot follow a drift, a known offset |
| 13 | [Frequency-offset estimation](13-frequency-offset-estimation.ipynb) | M-th power and Mengali-Morelli, lock range, accuracy, pilot symbols, pilot tones, drift tracking |
| 14 | [Blind carrier-phase recovery](14-blind-carrier-phase-recovery.ipynb) | Viterbi-Viterbi, BPS, block size, Tikhonov, the 90° ambiguity, cycle slips, joint polarizations |
| 15 | [Pilot-aided carrier recovery](15-pilot-aided-carrier-recovery.ipynb) | pilot symbols, data-aided rotation, the decision-directed PLL, pilot tones |
| 16 | [Linear channel equalization](16-linear-channel-equalization.ipynb) | ISI channels, zero forcing, MMSE, channel sounding |
| 17 | [Adaptive equalization](17-adaptive-equalization.ipynb) | LMS training and decisions, step size, RLS, block LMS, inline CPR, continuation with `state=`, pilot-aided and pilot-only equalization (`EqualizerPilots`) |
| 18 | [Blind equalization](18-blind-equalization.ipynb) | CMA and RDE, CMA pre-convergence handed over to RDE, step sizes, shaped constellations |
| 19 | [Polarization multiplexing](19-polarization-multiplexing.ipynb) | Jones matrices, the 2x2 butterfly, PMD, SOP drift, channel permutation |

## IV. Optical fiber systems

| # | notebook | topics |
| --- | --- | --- |
| 20 | [Chromatic dispersion](20-chromatic-dispersion.ipynb) | the dispersion spread, the all-pass response, compensation of captures and simulated records, blind estimation, the compensating FIR and its length, residual dispersion |
| 21 | [Nonlinear fiber and backpropagation](21-nonlinear-fiber-and-backpropagation.ipynb) | the Kerr effect, the optimum launch power, digital backpropagation |
| 22 | [Direct and self-coherent detection](22-direct-and-self-coherent-detection.ipynb) | what a photodiode loses, the square law and its bandwidth, unipolar PAM-4 levels and eyes, sensitivity at the KP4 threshold, thermal against shot noise, laser RIN and its BER floor, coherent detection and the shot-noise limit, balanced photodiodes, self-coherent detection, the guard band, CSPR and the signal-signal beat, SSBI cancellation and the Kramers-Kronig receiver, DPSK with a delay-line interferometer, the balanced homodyne and the shot-noise unit, the Mach-Zehnder modulator and the extinction ratio, chromatic dispersion and power fading in the C and O bands, a bandwidth-limited transmitter with FFE, DFE and MLSE, avalanche photodiodes and optical pre-amplifiers |
| 23 | [FEC in optical standards](23-fec-in-optical-standards.ipynb) | KP4 and IEEE 802.3dj, G.709 RS and the staircase code, the 400ZR C-FEC, PON RS and LDPC, their thresholds against overhead |
| 24 | [End-to-end coherent transceiver](24-coherent-transceiver-end-to-end.ipynb) | every impairment and the full receiver DSP chain in one link, an LDPC-coded payload, the SNR budget |

## V. Measuring performance

| # | notebook | topics |
| --- | --- | --- |
| 25 | [Noise, SNR and metrics in the receiver](25-noise-snr-and-metrics-in-the-receiver.ipynb) | the data-aided model (gain fitted, rotation kept), SNR precision and the Cramér-Rao bound, rotations, cycle slips and lost alignment, the effective SNR and its budget, noise per constellation point, the spectral Es/N0 and the receiver's penalty, blind estimates (decisions, moments, maximum likelihood) and their blind spot, MMSE regularization, the LMS bias, LLR scaling, keeping the absolute scale through frozen taps, NGMI as the FEC threshold, a received-power sweep |

## VI. Laser and carrier-phase characterization

| # | notebook | topics |
| --- | --- | --- |
| 26 | [Carrier-phase characterization](26-carrier-phase-characterization.ipynb) | data-aided phase, drift and phase noise, linewidth estimators, Allan deviation |
| 27 | [Self-heterodyne linewidth](27-laser-linewidth-self-heterodyne.ipynb) | the delayed self-heterodyne setup and its three linewidth estimators |
| 28 | [Short delays, flicker and fading](28-laser-linewidth-short-delay-and-flicker.ipynb) | the coherent regime, flicker FM noise, Allan deviation, polarization fading |
| 29 | [Self-homodyne IQ linewidth](29-laser-linewidth-self-homodyne-iq.ipynb) | the AOM-free setup with a 90° hybrid, front-end calibration |
| 30 | [Template: self-heterodyne](30-measurement-template-self-heterodyne.ipynb) | a lean notebook for real captures |
| 31 | [Template: self-homodyne IQ](31-measurement-template-self-homodyne-iq.ipynb) | a lean notebook for real captures |
