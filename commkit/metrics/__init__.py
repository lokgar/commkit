"""Performance metrics: EVM, SNR, Es/N0, BER, FER, SER, GMI, NGMI and MI,
their closed forms over AWGN, and the levels of intensity modulation.

:mod:`~commkit.metrics.quality` holds :func:`evm`, :func:`snr`,
:func:`noise_variance` and :func:`esn0`; :mod:`~commkit.metrics.error_rates`
:func:`ber`, :func:`fer` and :func:`ser`; :mod:`~commkit.metrics.information`
:func:`mi`, :func:`gmi` and :func:`ngmi`; :mod:`~commkit.metrics.awgn` the
expected values over AWGN at an Es/N0, :func:`awgn_ser`, :func:`awgn_ber`,
:func:`awgn_mi` and :func:`awgn_gmi`; :mod:`~commkit.metrics.intensity`
the eye of an intensity-modulated signal, :func:`extinction_ratio`,
:func:`q_factor` and :func:`eye_opening`.  Import them from
:mod:`commkit.metrics`.

Metrics are the reporting layer.  They take received symbols (or bits, or
LLRs) at one sample per symbol and their reference, as arrays or as a 1-SPS
:class:`~commkit.core.Signal` whose ``reference`` holds the transmitted
symbols and bits; :func:`esn0` takes the oversampled waveform instead, and
:func:`evm`, :func:`snr` and :func:`noise_variance` with ``blind=True`` a
constellation instead of a reference.  They return host values: a ``float``
for ``(N,)`` input and a ``(C,)`` NumPy array for ``(C, N)`` input.  The
error rates return their subclasses :class:`ErrorRate` and
:class:`ErrorRates`, which keep the error and total counts and display as a
bit error rate tester does: ``BER 2.4 × 10⁻³ (336 of 140,000 bits)``.

Metrics never align, rotate or permute the received symbols against the
reference: synchronization, phase-ambiguity and channel-permutation
resolution are explicit receiver steps.  Lengths that disagree, empty
selections and frame Signals (use :func:`~commkit.core.extract_payload`)
raise.

Units and scaling
-----------------
Units are carried by argument names (``esn0_db``, ``snr_db``,
``noise_var``, ``osnr_db``); there is no units object.  Each noise quantity
has one meaning:

* ``esn0_db`` is the *channel's* textbook Es/N0, per symbol: the symbol
  energy over the noise spectral density ``N0``, the same whether the
  samples are complex or real (error rates at an Es/N0 do not depend on the
  dtype).  ``apply_awgn`` sets it, :func:`esn0` reads it off the spectrum.
* ``snr_db`` is a power ratio in *the samples it is about*:
  ``apply_awgn(snr_db=)`` per sample, the noise filling the whole simulated
  band; :func:`snr` per symbol at the symbol rate.  On a waveform at
  ``sps`` samples per symbol, :func:`snr` after a matched filter therefore
  reads ``snr_db + 10 log10(sps)``.
* ``noise_var`` is ``E[|n|^2]`` per sample in the samples a function
  receives.  Functions that compare samples with a constellation, or
  assume the signal has its nominal power, take samples on the
  *constellation's scale* (``Es`` = the constellation's average power at
  the symbol rate, ``Es / sps`` per sample on a waveform):
  :func:`~commkit.mapping.compute_llr`, :func:`mi`, :func:`gmi`,
  :func:`ngmi`, the decoder EXIT curves, the MMSE of
  :func:`~commkit.equalization.correct_channel` and
  :func:`~commkit.analysis.estimate_linewidth`.  :func:`noise_variance`
  reports it for symbols brought there by
  :func:`~commkit.equalization.correct_gain`.  ``apply_awgn(noise_var=)``
  adds it in the samples' own units: a fixed floor.
* Eb/N0 is Es/N0 per *information* bit, ``esn0_db - 10 log10(R m)`` with
  code rate ``R`` and ``m`` bits per symbol
  (:attr:`~commkit.coding.ErrorRateCurve.ebn0_db`,
  ``plot_error_rate(x_axis="ebn0")``); uncoded (``R = 1``) it is per bit on
  the air.  It compares formats of different spectral efficiency at the
  same energy per bit.
* ``osnr_db`` (:func:`~commkit.impairments.apply_ase`) is the total signal
  power over the ASE power in a reference bandwidth ``B_ref`` (12.5 GHz,
  0.1 nm at 1550 nm) summed over ``M`` guided modes (both polarizations of
  a single-mode fiber by default): ``Es/N0 = M B_ref / (C R_s) · OSNR``
  per channel for ``C`` channels.

For complex samples at one sample per symbol, ``snr_db = esn0_db`` and
``noise_var = Es / (Es/N0)``.  Real samples carry the in-phase half of
the noise: ``snr_db = esn0_db + 3.01 dB`` and ``noise_var = Es / (2
Es/N0)``.  The library converts where it takes ``esn0_db``
(``apply_awgn``, ``compute_llr``, :func:`mi`, :func:`gmi`, :func:`ngmi`,
:func:`commkit.coding.error_rate_curve`), so the conversion is never
written by hand.

==========================  =================================================
Quantity                    Definition in commkit
==========================  =================================================
Sample power ``P``          ``E[|x|^2]`` per sample.  At ``sps``
                            samples per symbol a normalized waveform has
                            ``P = 1/sps``; at the symbol rate ``P = 1``.
Symbol energy ``Es``        ``sps * P``: 1 for normalized waveforms and for
                            symbols on a constellation's scale.  Every
                            factory constellation, shaped ones included, has
                            unit average power under its pmf.
``Es/N0`` (``esn0_db``)     Symbol energy over noise spectral density
                            ``N0``.  ``apply_awgn`` adds noise of variance
                            ``N0 = sps * P / (Es/N0)`` per complex sample
                            (``N0 / 2`` in I and in Q) and ``N0 / 2`` per
                            real sample, which is ``Es/N0`` per symbol
                            after a matched filter and decimation.  In
                            physical terms ``N0`` is the two-sided noise
                            density of complex samples (twice that of real
                            ones) and ``Es = P / R_s``.
Spectral Es/N0              :func:`esn0`: ``P_s / (N0 R_s)`` with the noise
(:func:`esn0`, dB)          density read from the spectrum outside the
                            signal band and ``P_s`` the power above it in
                            the band.  Needs no reference or lock: the
                            channel before the DSP.
Eb/N0 (dB)                  ``esn0_db - 10 log10(R m)``, per information
                            bit.
Noise variance              ``noise_var = sigma^2 = E[|n|^2]`` per symbol on
(``noise_var``)             the constellation's scale: ``Es * 10 **
                            (-esn0_db / 10)`` for complex symbols, half of
                            it for real ones; ``Es * 10 ** (-SNR_dB / 10)``
                            measured (:func:`noise_variance`).  The LLRs
                            and information rates use the likelihood of
                            complex or real noise after the symbols' dtype.
SNR (:func:`snr`, dB)       ``Es / E[|r/g - s|^2]`` at the symbol rate, with
                            ``g`` the data-aided gain (below): a power ratio
                            in the samples, equal to ``Es/N0`` for complex
                            AWGN after a matched filter, 3.01 dB above it
                            for real samples.  A common rotation ``θ``
                            against the reference counts as error and caps
                            it at ``-10 log10(2 - 2 cos θ)``: -3.01 dB at
                            90°, -6.02 dB at 180°.  Blind, ``g`` and the
                            error power come from the maximum-likelihood fit
                            of the symbols to the constellation.
EVM (:func:`evm`, %)        ``100 sqrt(E[|r/g - s|^2] / Es)``, RMS, relative
                            to the reference's average power (blind: the
                            constellation's); ``= 100 * 10 ** (-SNR_dB /
                            20)``.
MI, GMI (bits/symbol)       At most ``H(X)``: ``log2(M)`` when uniform, the
                            entropy of the pmf when shaped.  GMI is the
                            bit-metric decoding rate
                            ``H(X) - sum_b H(B_b | Y)``.
NGMI                        ``1 - (H(X) - GMI) / m`` for ``m`` bits per
                            symbol: the FEC threshold metric of soft
                            decoders, 1 for error-free LLRs.
==========================  =================================================

Pre-FEC and post-FEC.  ``ber``, ``gmi`` and ``ngmi`` of a Signal measure
the channel and demapper before decoding: they compare with
``reference.bits``, the bits on the air.  Post-FEC, ``ber`` and ``fer``
take the :class:`~commkit.coding.DecodeResult` of
:func:`commkit.coding.decode` and the transmitted Signal (or its
``Reference``): ``ber(res, sig)`` compares with ``reference.info_bits``,
and ``fer(res, sig)`` counts blocks of the code's ``k`` bits.
:func:`noise_variance` gives the ``noise_var`` of ``compute_llr``
and the information rates.  :func:`commkit.coding.error_rate_curve`
measures a code's error rates against Es/N0 by Monte Carlo.

Which scale each metric reads.  The constellation is the one reference
scale: no metric rescales the symbols by their measured power, which would
count the noise as signal and shrink them by ``1/sqrt(1 + 1/SNR)``.

* ``evm``, ``snr`` and ``noise_variance`` divide the received symbols by
  the data-aided gain ``g = |<r s*>| / <|s|^2>`` (per channel, after
  ``num_skip_symbols``) and measure the error power relative to the
  reference's power, so neither scale matters; ``noise_variance`` reports
  it on the constellation's scale.  This is unbiased at any SNR.  Only the
  magnitude is used, so a rotation stays an error, and one beyond 22.5°
  that the noise cannot explain logs a WARNING naming its angle (a 90°
  rotation reads -3.01 dB however clean the symbols are).
  :func:`commkit.equalization.correct_gain` applies the same gain to
  symbols before computing LLRs.  With ``blind=True`` the gain and the
  noise are fitted to the constellation instead, unbiased wherever the
  symbols show the constellation; where they do not (far below 0 dB, a
  shaped constellation below its operating point) a WARNING says so.
* ``mi`` and ``gmi`` of a Signal with a reference divide by the same gain,
  which puts the symbols on the constellation's scale whatever their
  normalization; ``noise_var`` is then on that scale.  Arrays are read as
  given.
* ``ser`` and ``ber`` decide on the symbols as given, against the
  constellation's points: decision thresholds are the receiver's.
* :func:`esn0` is a ratio of powers in one spectrum: no scale matters.
"""

lazy from .awgn import awgn_ber, awgn_gmi, awgn_mi, awgn_ser
lazy from .error_rates import ErrorRate, ErrorRates, ber, fer, ser
lazy from .information import gmi, mi, ngmi
lazy from .intensity import extinction_ratio, eye_opening, q_factor
lazy from .quality import esn0, evm, noise_variance, snr

__all__ = [
    "ErrorRate",
    "ErrorRates",
    "awgn_ber",
    "awgn_gmi",
    "awgn_mi",
    "awgn_ser",
    "ber",
    "esn0",
    "evm",
    "extinction_ratio",
    "eye_opening",
    "fer",
    "gmi",
    "mi",
    "ngmi",
    "noise_variance",
    "q_factor",
    "ser",
    "snr",
]
