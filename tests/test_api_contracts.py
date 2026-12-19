"""API contract registry: one row per public callable, generic checks per row.

Every public function and class has a row in ``ROWS``. The row records what
kind of API it is and how many leading *data* arguments it takes. Rows for
processing functions also carry a ``call`` builder, so behavioral checks can
invoke them.

The checks encode the API rules in AGENTS.md section 4:

- ``signature``: every parameter after the data arguments is keyword-only.
- ``array_roundtrip``: a waveform transform returns an array on the input's
  device, with the input's rank.
- ``signal_roundtrip``: a Signal-aware transform returns a new Signal and
  leaves the input Signal unchanged.
- ``no_mutation``: input arrays are not modified.
- ``foreign_array``: array types other than NumPy/CuPy raise ``TypeError``.
- ``property_conflict``: a property of a Signal (its ``sps`` or
  ``sampling_rate``) passed again with a different value raises ``ValueError``.
- ``trajectory``: per-symbol estimates keep the input's shape and device.
- ``estimate_rank``: per-channel estimates reduce the time axis, giving 0-d for
  ``(N,)`` and ``(C,)`` for ``(C, N)``, and stay on the input device.
- ``metric_host``: metrics return a ``float`` for 1-D input and an
  ``np.ndarray (C,)`` for 2-D input.
- ``equalizer_result``: ``EqualizerResult.y_hat`` is an array on the input
  device, and ``result.signal`` is a Signal for Signal input.
- ``codec``: ``encode`` returns, and ``decode`` returns in its
  ``DecodeResult``, arrays on the input's device with the input's rank.

A row whose call logs a WARNING on the shared inputs says why in ``warns``;
only its cases allow the warning.

Once a function is deleted, ``test_rows_resolve`` fails until its row is
deleted too.
"""

import importlib
import inspect
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import pytest

import commkit
from commkit.analysis import DshIncrement
from commkit.backend import to_device
from commkit.coding import DecodeResult, Interleaver, LinearBlockCode
from commkit.core import Signal
from commkit.equalization import (
    ClockToneScan,
    EqualizerResult,
    KramersKronig,
    Lowdin,
    PolarizationTones,
)
from commkit.frequency import MthPower
from commkit.impairments import Fiber
from commkit.mapping import Constellation
from commkit.metrics import ErrorRate, ErrorRates
from commkit.recovery import BPS
from commkit.timing import Gardner
from tests.common.conversions import to_numpy

# -----------------------------------------------------------------------------
# Kinds and checks
# -----------------------------------------------------------------------------

TRANSFORM = "transform"  # waveform/symbols in, same-length out
RATE_CHANGE = "rate_change"  # waveform in, resampled or trimmed waveform out
TRAJECTORY = "trajectory"  # per-symbol estimate (e.g. carrier phase)
ESTIMATE = "estimate"  # per-channel estimate (array, or an Estimate with .value)
METRIC = "metric"  # reporting-layer figure of merit
EQUALIZER = "equalizer"  # returns EqualizerResult
MULTI = "multi"  # returns several values (2.0: a frozen dataclass)
CODEC = "codec"  # coding.encode / coding.decode: bits or LLRs in, blocks out
DESIGN = "design"  # builds coefficients/sequences/values from parameters
SYNTHESIS = "synthesis"  # generates signals or data from parameters
PLOT = "plot"
VALUE = "value"  # classes / value objects
HELPER = "helper"  # array/math utilities (moving out of helpers.py)
INFRA = "infra"  # backend, logging, io

BEHAVIORAL = {
    TRANSFORM,
    RATE_CHANGE,
    TRAJECTORY,
    ESTIMATE,
    METRIC,
    EQUALIZER,
    MULTI,
    CODEC,
}

Builder = Callable[["Inputs", Any], tuple[tuple, dict]]


@dataclass(frozen=True)
class Row:
    target: str  # defining module + qualname
    kind: str
    data: int = 1  # leading parameters that may stay positional
    call: Builder | None = None
    # A property passed again with a conflicting value: (kwarg, value).  Not
    # named ``property``, which would shadow the decorator in this class.
    conflict: tuple[str, Any] | None = None
    dims: tuple[int, ...] = (1, 2)  # accepted input ranks: (N,) and/or (C, N)
    symbols: bool = False  # primary input is 1-SPS symbols, not a waveform
    real: bool = False  # primary input is a real phase record, not a waveform
    # Why the shared inputs make the call log a WARNING (allowed for it alone).
    warns: str = ""

    @property
    def obj(self) -> Any:
        module, _, name = self.target.rpartition(".")
        return getattr(importlib.import_module(module), name)

    @property
    def signal_aware(self) -> bool:
        """The first parameter accepts a Signal: ``ArrayType | Signal`` or the
        transform TypeVar ``S`` (bound to ``np.ndarray | Signal``)."""
        params = list(inspect.signature(self.obj).parameters.values())
        if not params:
            return False
        annotation = params[0].annotation
        if annotation == "S":  # postponed annotations
            return True
        if isinstance(annotation, TypeVar):
            annotation = annotation.__bound__
        return "Signal" in str(annotation)

    def __str__(self) -> str:
        return self.target.removeprefix("commkit.")


# -----------------------------------------------------------------------------
# Shared inputs
# -----------------------------------------------------------------------------

SPS = 2
N_SYM = 512
RS = 1e9
FS = RS * SPS
C16 = Constellation.qam(16)
HAMMING = LinearBlockCode.hamming(3)  # (7, 4)
INTERLEAVER = Interleaver.block(rows=2, columns=4)


class Inputs:
    """Deterministic 16-QAM test data on the active backend."""

    def __init__(self, xp: Any):
        rng = np.random.default_rng(0)
        const = Constellation.qam(16).points.astype(np.complex64)
        sym = const[rng.integers(0, 16, (2, N_SYM))]
        wave = np.repeat(sym, SPS, axis=-1)
        noise = rng.standard_normal(wave.shape) + 1j * rng.standard_normal(wave.shape)
        self.xp = xp
        self.sym2 = xp.asarray(sym.astype(np.complex64))
        self.sym1 = self.sym2[0].copy()
        self.wave2 = xp.asarray((wave + 0.02 * noise).astype(np.complex64))
        self.wave1 = self.wave2[0].copy()
        self.taps = xp.asarray(np.array([0.1, 1.0, 0.1], dtype=np.float32))
        self.bits1 = xp.asarray(rng.integers(0, 2, N_SYM * 4).astype(np.int8))
        self.bits2 = xp.asarray(rng.integers(0, 2, (2, N_SYM * 4)).astype(np.int8))
        walk = np.cumsum(rng.standard_normal((2, N_SYM * SPS)), axis=-1) * 1e-2
        self.phase2 = xp.asarray(walk)  # float64, as phases before unwrap are
        self.phase1 = self.phase2[0].copy()

    def primary(self, row: Row, ndim: int) -> Any:
        """The row's primary array input with ``ndim`` dimensions."""
        if row.real:
            return self.phase1 if ndim == 1 else self.phase2
        if row.symbols:
            return self.sym1 if ndim == 1 else self.sym2
        return self.wave1 if ndim == 1 else self.wave2

    def primary_signal(self, row: Row, ndim: int) -> Signal:
        """The row's primary input as a Signal (1-SPS for symbol inputs)."""
        sps = 1 if row.symbols else SPS
        return Signal(
            samples=self.primary(row, ndim),
            sampling_rate=RS * sps,
            symbol_rate=RS,
            constellation=Constellation.qam(16),
        )


def _a(*args: Any, **kwargs: Any) -> tuple[tuple, dict]:
    return args, kwargs


def _arr(x: Any) -> Any:
    return x.samples if isinstance(x, Signal) else x


def _ref(c: Inputs, x: Any) -> Any:
    """Known symbols with the channel count of ``x``."""
    return c.sym1 if _arr(x).ndim == 1 else c.sym2


def _gain(c: Inputs, x: Any) -> Any:
    """A gain estimate with the channel count of ``x``."""
    from commkit.equalization import GainEstimate

    value = 2.0 if _arr(x).ndim == 1 else [2.0, 0.5]
    return GainEstimate(value=c.xp.asarray(value, dtype=c.xp.float64))


def _bits(c: Inputs, x: Any) -> Any:
    return c.bits1 if _arr(x).ndim == 1 else c.bits2


def _codeword_llrs(c: Inputs, x: Any) -> Any:
    """LLRs of ``x``, cut to whole (7, 4) Hamming blocks."""
    llrs = C16.llr(x, noise_var=0.1)
    return llrs[..., : llrs.shape[-1] // 7 * 7]


def _two_levels(c: Inputs, x: Any) -> Any:
    """Binary levels of a real record, split at each channel's median."""
    a = _arr(x)
    return (a > c.xp.median(a, axis=-1, keepdims=True)).astype(a.dtype)


def _shifted(x: Any, offset: float) -> Any:
    """``x`` plus a constant, as an array or a Signal (a positive intensity
    from the real phase record)."""
    if isinstance(x, Signal):
        return x.replace(samples=x.samples + offset)
    return x + offset


def _identity_taps(c: Inputs, x: Any) -> Any:
    """Centre-tap identity: (T,) for SISO, (C, C, T) for MIMO."""
    if _arr(x).ndim == 1:
        return c.xp.asarray(np.array([0, 0, 1, 0, 0], np.complex64))
    w = np.zeros((2, 2, 5), np.complex64)
    w[0, 0, 2] = w[1, 1, 2] = 1
    return c.xp.asarray(w)


CD = {"dispersion_ps_nm_km": 17, "fiber_length_km": 1, "center_wavelength_nm": 1550}
CDC = {"dispersion_ps_nm": 17, "center_wavelength_nm": 1550}
FIBER_LINK = {
    "fiber": Fiber(),
    "span_length_km": 10.0,
    "num_spans": 2,
    "launch_power_dbm": 0.0,
    "steps_per_span": 3,
    "center_wavelength_nm": 1550.0,
}
FS_CONFLICT = ("sampling_rate", 3 * FS)
SPS_CONFLICT = ("sps", 4)

# -----------------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------------

ROWS: list[Row] = [
    # --- analysis (array-only: inputs are derived quantities) ---------------
    Row("commkit.analysis.allan.AllanDeviation", VALUE),
    Row("commkit.analysis.drift.FrequencyDrift", VALUE),
    Row("commkit.analysis.fm_noise.DshFmNoisePsd", VALUE),
    Row("commkit.analysis.linewidth.phase.BetaSeparation", VALUE),
    Row("commkit.analysis.linewidth.dsh.DshFmFit", VALUE),
    Row("commkit.analysis.linewidth.dsh.DshIncrement", VALUE),
    Row("commkit.analysis.linewidth.dsh.DshLorentzian", VALUE),
    Row("commkit.analysis.linewidth.phase.IncrementSlope", VALUE),
    Row("commkit.analysis.linewidth.phase.IncrementSubtract", VALUE),
    Row("commkit.analysis.linewidth.result.BetaSeparationEstimate", VALUE),
    Row("commkit.analysis.linewidth.result.DshFmFitEstimate", VALUE),
    Row("commkit.analysis.linewidth.result.DshIncrementEstimate", VALUE),
    Row("commkit.analysis.linewidth.result.DshLorentzianEstimate", VALUE),
    Row("commkit.analysis.linewidth.result.FmNoiseFitEstimate", VALUE),
    Row("commkit.analysis.linewidth.result.IncrementEstimate", VALUE),
    Row("commkit.analysis.linewidth.result.IncrementSlopeEstimate", VALUE),
    Row("commkit.analysis.linewidth.result.LinewidthEstimate", VALUE),
    Row(
        "commkit.analysis.allan.allan_deviation",
        MULTI,
        call=lambda c, x: _a(x, sampling_rate=FS, num_taus=5),
        real=True,
    ),
    Row(
        "commkit.analysis.drift.frequency_drift",
        MULTI,
        call=lambda c, x: _a(x, sampling_rate=FS),
        real=True,
    ),
    Row(
        "commkit.analysis.drift.separate_drift_phase_noise",
        MULTI,
        call=lambda c, x: _a(x, sampling_rate=FS, cutoff=FS / 100),
        real=True,
    ),
    Row(
        "commkit.analysis.fm_noise.dsh_fm_noise_psd",
        MULTI,
        call=lambda c, x: _a(x, sampling_rate=FS, delay=16 / FS, nperseg=256),
        real=True,
    ),
    Row(
        "commkit.analysis.fm_noise.fm_noise_psd",
        MULTI,
        call=lambda c, x: _a(x, sampling_rate=FS, nperseg=256),
        real=True,
    ),
    Row("commkit.analysis.interferometry.dsh_beat", DESIGN),
    Row(
        "commkit.analysis.interferometry.dsh_phase",
        MULTI,
        call=lambda c, x: _a(x, sampling_rate=FS, f_shift=0.0),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.analysis.linewidth.estimate_linewidth",
        MULTI,
        data=2,
        call=lambda c, x: _a(
            x,
            DshIncrement(delay=16 / FS, f_shift=0.0, lags=(1, 2, 4)),
            sampling_rate=FS,
        ),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.analysis.trajectory.carrier_phase_trajectory",
        TRAJECTORY,
        data=2,
        call=lambda c, x: _a(x, _ref(c, x)),
        symbols=True,
    ),
    # --- backend / logging / io --------------------------------------------
    Row("commkit.backend.dispatch", INFRA),
    Row("commkit.backend.get_array_module", INFRA),
    Row("commkit.backend.get_scipy_module", INFRA),
    Row("commkit.backend.is_cupy_available", INFRA, data=0),
    Row("commkit.backend.to_device", INFRA, data=2),
    Row("commkit.logger.set_log_level", INFRA),
    Row("commkit.io.load_npz", INFRA),
    Row("commkit.io.save_npz", INFRA, data=2),
    # --- coding (array-only: bits and LLRs are derived quantities) -----------
    Row("commkit.coding.algebraic.BCHCode", VALUE),
    Row("commkit.coding.algebraic.BerlekampMassey", VALUE),
    Row("commkit.coding.algebraic.ReedSolomonCode", VALUE),
    Row("commkit.coding.base.DecodeResult", VALUE),
    Row("commkit.coding.convolutional.BCJR", VALUE),
    Row("commkit.coding.convolutional.ConvolutionalCode", VALUE),
    Row("commkit.coding.convolutional.Viterbi", VALUE),
    Row("commkit.coding.crc.CRC", VALUE),
    Row("commkit.coding.interleaving.Interleaver", VALUE),
    Row(
        "commkit.coding.interleaving.deinterleave",
        TRANSFORM,
        call=lambda c, x: _a(x, interleaver=INTERLEAVER),
        symbols=True,
    ),
    Row(
        "commkit.coding.interleaving.interleave",
        TRANSFORM,
        call=lambda c, x: _a(x, interleaver=INTERLEAVER),
        symbols=True,
    ),
    Row("commkit.coding.polar.PolarCode", VALUE),
    Row("commkit.coding.polar.SC", VALUE),
    Row("commkit.coding.polar.SCL", VALUE),
    Row("commkit.coding.product.Concatenated", VALUE),
    Row("commkit.coding.product.HardIterations", VALUE),
    Row("commkit.coding.product.StageDecoders", VALUE),
    Row("commkit.coding.product.StaircaseCode", VALUE),
    Row("commkit.coding.ratematch.Punctured", VALUE),
    Row("commkit.coding.shaping.CCDM", VALUE),
    Row("commkit.coding.shaping.PAS", VALUE),
    Row("commkit.coding.turbo.TurboCode", VALUE),
    Row("commkit.coding.turbo.TurboIterations", VALUE),
    Row("commkit.coding.ratematch.Shortened", VALUE),
    Row(
        "commkit.coding.base.decode",
        CODEC,
        call=lambda c, x: _a(_codeword_llrs(c, x), code=HAMMING),
        symbols=True,
    ),
    Row(
        "commkit.coding.base.encode",
        CODEC,
        call=lambda c, x: _a(_bits(c, x), code=HAMMING),
        symbols=True,
    ),
    Row("commkit.coding.performance.ErrorRateCurve", VALUE),
    Row("commkit._error_rate.ErrorRate", VALUE),
    Row("commkit._error_rate.ErrorRates", VALUE),
    Row("commkit.coding.performance.error_rate_curve", DESIGN),
    Row("commkit.coding.exit.ExitChart", VALUE),
    Row("commkit.coding.exit.ExitCurve", VALUE),
    Row("commkit.coding.exit.decoder_exit_curve", DESIGN),
    Row("commkit.coding.exit.demapper_exit_curve", DESIGN),
    Row("commkit.coding.exit.exit_chart", DESIGN, data=2),
    Row("commkit.coding.exit.ldpc_exit_curves", DESIGN),
    Row("commkit.coding.exit.ldpc_threshold", DESIGN),
    Row("commkit.coding.ldpc.LDPCCode", VALUE),
    Row("commkit.coding.ldpc.MinSum", VALUE),
    Row("commkit.coding.ldpc.SumProduct", VALUE),
    Row("commkit.coding.linear.Chase", VALUE),
    Row("commkit.coding.linear.LinearBlockCode", VALUE),
    Row("commkit.coding.linear.MaximumLikelihood", VALUE),
    Row("commkit.coding.linear.Syndrome", VALUE),
    # --- core ---------------------------------------------------------------
    Row("commkit.core.preamble.Preamble", VALUE),
    Row("commkit.core.signal.Reference", VALUE),
    Row("commkit.core.frame.FrameStructure", VALUE),
    Row("commkit.core.frame.SingleCarrierFrame", VALUE),
    # Signal only: the frame layout lives on the Signal.
    Row("commkit.core.frame.extract_payload", DESIGN),
    Row("commkit.core.signal.Signal", VALUE),
    Row("commkit.core._signal_input.SignalInput", VALUE),
    Row("commkit.core.generation.expand", DESIGN),
    Row("commkit.core.generation.shape_pulse", DESIGN),
    # The constellation is the primary positional parameter.
    Row("commkit.core.generation.generate", SYNTHESIS, data=1),
    # --- equalization -------------------------------------------------------
    Row(
        "commkit.equalization.adaptive._sequential._dd.lms",
        EQUALIZER,
        data=2,
        call=lambda c, x: _a(
            x, _ref(c, x)[..., :200], num_taps=5, sps=SPS, constellation=C16
        ),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.equalization.adaptive._sequential._dd.rls",
        EQUALIZER,
        data=2,
        call=lambda c, x: _a(
            x, _ref(c, x)[..., :200], num_taps=5, sps=SPS, constellation=C16
        ),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.equalization.adaptive._sequential._blind.cma",
        EQUALIZER,
        call=lambda c, x: _a(x, num_taps=5, sps=SPS, constellation=C16),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.equalization.adaptive._sequential._blind.rde",
        EQUALIZER,
        call=lambda c, x: _a(x, num_taps=5, sps=SPS, constellation=C16),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.equalization.adaptive._block._dd.block_lms",
        EQUALIZER,
        data=2,
        call=lambda c, x: _a(
            x,
            _ref(c, x)[..., :256],
            num_taps=5,
            sps=SPS,
            block_size=64,
            constellation=C16,
        ),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.equalization.adaptive._block._blind.block_cma",
        EQUALIZER,
        call=lambda c, x: _a(x, num_taps=5, sps=SPS, block_size=64, constellation=C16),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.equalization.adaptive._block._blind.block_rde",
        EQUALIZER,
        call=lambda c, x: _a(x, num_taps=5, sps=SPS, block_size=64, constellation=C16),
        conflict=SPS_CONFLICT,
    ),
    Row("commkit.equalization.adaptive.pilots.EqualizerPilots", VALUE),
    Row(
        "commkit.equalization.linear.apply_taps",
        RATE_CHANGE,
        data=2,
        call=lambda c, x: _a(x, _identity_taps(c, x), sps=SPS),
        conflict=SPS_CONFLICT,
    ),
    Row("commkit.equalization.linear.ChannelEstimate", VALUE),
    Row(
        "commkit.equalization.linear.estimate_channel",
        MULTI,
        data=2,
        call=lambda c, x: _a(x, x, nfft=128),
    ),
    Row(
        "commkit.equalization.sequence.mlse",
        TRANSFORM,
        call=lambda c, x: _a(x, channel_taps=[1.0, 0.3], constellation=C16),
        symbols=True,
    ),
    Row(
        "commkit.equalization.sequence.prediction_error_filter",
        HELPER,
        call=lambda c, x: _a(x, num_taps=4),
    ),
    Row("commkit.equalization.gain.GainEstimate", VALUE),
    Row(
        "commkit.equalization.gain.estimate_gain",
        ESTIMATE,
        data=2,
        call=lambda c, x: _a(x, _ref(c, x)),
        symbols=True,
    ),
    Row(
        "commkit.equalization.gain.correct_gain",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, _gain(c, x)),
    ),
    Row(
        "commkit.equalization.linear.correct_channel",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, c.taps),
        dims=(1,),
    ),
    Row(
        "commkit.equalization.polarization.correct_polarization",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, np.eye(2)),
        conflict=FS_CONFLICT,
        dims=(2,),
    ),
    Row(
        "commkit.equalization.polarization.estimate_polarization",
        MULTI,
        data=2,
        call=lambda c, x: _a(
            x, PolarizationTones(tone_frequencies=(1e8, 2e8)), sampling_rate=FS
        ),
        conflict=FS_CONFLICT,
        dims=(2,),
    ),
    Row("commkit.equalization.polarization.PolarizationEstimate", VALUE),
    Row("commkit.equalization.polarization.PolarizationTonesEstimate", VALUE),
    Row("commkit.equalization.polarization.PolarizationTones", VALUE),
    Row("commkit.equalization.adaptive.result.EqualizerState", VALUE),
    Row("commkit.equalization.adaptive.result.EqualizerResult", VALUE),
    # --- filtering ----------------------------------------------------------
    Row("commkit.filtering.pulses.Gaussian", VALUE),
    Row("commkit.filtering.pulses.Pulse", VALUE),
    Row("commkit.filtering.pulses.RC", VALUE),
    Row("commkit.filtering.pulses.RRC", VALUE),
    Row("commkit.filtering.pulses.Rect", VALUE),
    Row("commkit.filtering.pulses.SmoothRect", VALUE),
    Row("commkit.filtering.response.FilterResponse", VALUE, data=0),
    Row("commkit.filtering.response.filter_response", HELPER),
    Row("commkit.filtering.response.impulse_response", HELPER),
    Row("commkit.filtering.response.step_response", HELPER),
    Row("commkit.filtering.linear.bessel_sos", DESIGN, data=0),
    Row("commkit.filtering.linear.butterworth_sos", DESIGN, data=0),
    Row("commkit.filtering.linear.chebyshev1_sos", DESIGN, data=0),
    Row("commkit.filtering.linear.chebyshev2_sos", DESIGN, data=0),
    Row("commkit.filtering.linear.elliptic_sos", DESIGN, data=0),
    Row("commkit.filtering.linear.fir_taps", DESIGN, data=0),
    Row(
        "commkit.filtering.linear.fir_filter",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, c.taps),
    ),
    Row(
        "commkit.filtering.linear.iir_filter",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(
            x, c.xp.asarray(np.array([[0.2, 0.2, 0, 1, -0.6, 0]], np.float64))
        ),
    ),
    Row(
        "commkit.filtering.linear.matched_filter",
        TRANSFORM,
        call=lambda c, x: _a(x, pulse=c.taps),
    ),
    Row(
        "commkit.equalization.fiber.compensation.correct_chromatic_dispersion",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, sampling_rate=FS, **CDC),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.equalization.fiber.compensation.dispersion_compensation_taps",
        DESIGN,
        data=0,
    ),
    Row("commkit.equalization.fiber.estimation.ClockToneScan", VALUE),
    Row("commkit.equalization.fiber.estimation.FourthMomentScan", VALUE),
    Row("commkit.equalization.fiber.estimation.QuadraticPhaseFit", VALUE),
    Row(
        "commkit.equalization.fiber.estimation.ChromaticDispersionEstimate",
        VALUE,
        data=0,
    ),
    Row(
        "commkit.equalization.fiber.estimation.QuadraticPhaseFitEstimate", VALUE, data=0
    ),
    Row("commkit.equalization.fiber.estimation.DispersionScanEstimate", VALUE, data=0),
    Row(
        "commkit.equalization.fiber.estimation.estimate_chromatic_dispersion",
        ESTIMATE,
        data=2,
        call=lambda c, x: _a(
            x,
            ClockToneScan(search_range=(-1e6, 1e6)),
            sampling_rate=FS,
            symbol_rate=RS,
            center_wavelength_nm=1550.0,
        ),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.equalization.fiber.compensation.correct_fiber_propagation",
        TRANSFORM,
        call=lambda c, x: _a(x, sampling_rate=FS, **FIBER_LINK),
        conflict=FS_CONFLICT,
    ),
    # --- frequency ----------------------------------------------------------
    Row("commkit.frequency.SpectralPeak", VALUE),
    Row("commkit.frequency.BlockwiseFrequencyEstimate", VALUE),
    Row("commkit.frequency.FrequencyOffsetEstimate", VALUE),
    Row("commkit.frequency.MengaliMorelliEstimate", VALUE),
    Row("commkit.frequency.MthPowerEstimate", VALUE),
    Row("commkit.frequency.PilotSlopeEstimate", VALUE),
    Row("commkit.frequency.MengaliMorelli", VALUE),
    Row("commkit.frequency.MthPower", VALUE),
    Row("commkit.frequency.PilotSlope", VALUE),
    Row(
        "commkit.frequency.correct_frequency_offset",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, 1e6, sampling_rate=FS),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.frequency.estimate_frequency_offset",
        ESTIMATE,
        data=2,
        call=lambda c, x: _a(x, MthPower(), sampling_rate=FS, constellation=C16),
        conflict=FS_CONFLICT,
    ),
    # --- math -------------------------------------------------------------
    Row("commkit.backend.PrecisionWarning", VALUE),
    Row("commkit.math.db_to_linear", HELPER),
    Row("commkit.math.linear_to_db", HELPER),
    Row(
        "commkit.math.normalize",
        HELPER,
        call=lambda c, x: _a(x, mode="average_power", axis=-1),
    ),
    Row("commkit.math.rms", HELPER, call=lambda c, x: _a(x, axis=-1)),
    # --- impairments --------------------------------------------------------
    Row(
        "commkit.impairments.fiber_channel.apply_chromatic_dispersion",
        TRANSFORM,
        call=lambda c, x: _a(x, sampling_rate=FS, **CD),
        conflict=FS_CONFLICT,
    ),
    Row("commkit._fiber.Fiber", VALUE),
    Row(
        "commkit.impairments.fiber_channel.apply_fiber_propagation",
        TRANSFORM,
        call=lambda c, x: _a(
            x, sampling_rate=FS, noise_figure_db=5.0, rng=1, **FIBER_LINK
        ),
        conflict=FS_CONFLICT,
        warns="the rectangular 2-sps test waveform has power beyond 0.4 f_s",
    ),
    Row(
        "commkit.impairments.source.apply_intensity_noise",
        TRANSFORM,
        call=lambda c, x: _a(x, rin_db_hz=-140.0, sampling_rate=FS, rng=1),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.impairments.fiber_channel.apply_pmd",
        TRANSFORM,
        call=lambda c, x: _a(x, sampling_rate=FS, dgd=1e-12, theta=0.3),
        conflict=FS_CONFLICT,
        dims=(2,),
    ),
    Row(
        "commkit.impairments.fiber_channel.apply_polarization_mixing",
        TRANSFORM,
        call=lambda c, x: _a(x, theta=0.3),
        conflict=FS_CONFLICT,
        dims=(2,),
    ),
    Row(
        "commkit.impairments.frontend.apply_iq_imbalance",
        TRANSFORM,
        call=lambda c, x: _a(
            x,
            amplitude_imbalance_db=0.5,
            phase_imbalance_deg=3,
            skew=2e-12,
            sampling_rate=FS,
        ),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.impairments.frontend.apply_quantization",
        TRANSFORM,
        call=lambda c, x: _a(x, num_bits=6, full_scale=1.0, enob=5.0, rng=1),
    ),
    Row(
        "commkit.impairments.frontend.apply_sampling_jitter",
        TRANSFORM,
        call=lambda c, x: _a(x, jitter=1e-12, sampling_rate=FS, rng=1),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.impairments.frontend.apply_sampling_clock_offset",
        RATE_CHANGE,
        call=lambda c, x: _a(x, offset_ppm=200.0),
    ),
    Row(
        "commkit.equalization.square_law.correct_square_law",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(_shifted(x, 1.0), KramersKronig(upsampling=2)),
        real=True,
    ),
    Row("commkit.equalization.square_law.KramersKronig", VALUE),
    Row("commkit.equalization.square_law.SSBICancellation", VALUE),
    Row("commkit.equalization.iq.GramSchmidt", VALUE),
    Row("commkit.equalization.iq.Lowdin", VALUE),
    Row("commkit.equalization.iq.IQImbalanceEstimate", VALUE),
    Row(
        "commkit.equalization.iq.correct_iq_imbalance",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, Lowdin()),
    ),
    Row(
        "commkit.equalization.iq.estimate_iq_imbalance",
        MULTI,
        data=1,
        call=lambda c, x: _a(x),
    ),
    # Optical Signals only, like extract_payload: tested in test_noise.py.
    Row("commkit.impairments.noise.apply_ase", DESIGN),
    Row(
        "commkit.impairments.noise.apply_photodetection",
        TRANSFORM,
        call=lambda c, x: _a(x, received_power_dbm=-10.0, sampling_rate=FS, rng=1),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.impairments.frontend.apply_intensity_modulation",
        TRANSFORM,
        call=lambda c, x: _a(x, extinction_ratio_db=20.0, chirp=0.5),
        real=True,
    ),
    Row(
        "commkit.impairments.noise.apply_balanced_photodetection",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(
            x, 0.5 * _arr(x), received_power_dbm=-10.0, sampling_rate=FS, rng=1
        ),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.impairments.noise.apply_coherent_detection",
        TRANSFORM,
        call=lambda c, x: _a(
            x, received_power_dbm=-20.0, lo_power_dbm=10.0, sampling_rate=FS, rng=1
        ),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.impairments.noise.apply_awgn",
        TRANSFORM,
        call=lambda c, x: _a(x, sps=SPS, esn0_db=20, rng=1),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.impairments.source.apply_frequency_offset",
        TRANSFORM,
        call=lambda c, x: _a(x, offset=1e6, sampling_rate=FS),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.impairments.source.apply_phase_noise",
        TRANSFORM,
        call=lambda c, x: _a(x, sampling_rate=FS, linewidth=1e5, rng=1),
        conflict=FS_CONFLICT,
    ),
    Row("commkit.impairments.source.generate_phase_noise", SYNTHESIS, data=0),
    # --- mapping ------------------------------------------------------------
    Row(
        "commkit.mapping.bits.demap_symbols",
        MULTI,
        call=lambda c, x: _a(x, constellation=C16),
        symbols=True,
    ),
    Row("commkit.mapping.bits.map_bits", DESIGN),
    Row("commkit.mapping.constellation.Constellation", VALUE),
    Row("commkit.mapping.gray.gray_code", DESIGN),
    Row("commkit.mapping.gray.gray_to_binary", DESIGN),
    Row(
        "commkit.mapping.llr.compute_llr",
        MULTI,
        call=lambda c, x: _a(x, noise_var=0.1, constellation=C16),
        symbols=True,
    ),
    Row("commkit.mapping.shaping.maxwell_boltzmann", DESIGN),
    Row("commkit.mapping.shaping.optimal_nu", DESIGN),
    # --- metrics -----------------------------------------------------------
    Row(
        "commkit.metrics.error_rates.ber",
        METRIC,
        data=2,
        call=lambda c, x: _a(_bits(c, x), _bits(c, x)),
        symbols=True,
    ),
    Row(
        "commkit.metrics.quality.esn0",
        METRIC,
        call=lambda c, x: _a(
            x, sampling_rate=FS, symbol_rate=RS, signal_band=0.3 * RS, nperseg=64
        ),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.metrics.quality.evm",
        METRIC,
        data=2,
        call=lambda c, x: _a(x * 1.01, _ref(c, x)),
        symbols=True,
    ),
    Row(
        "commkit.metrics.quality.noise_variance",
        METRIC,
        data=2,
        call=lambda c, x: _a(x * 1.01, _ref(c, x)),
        symbols=True,
    ),
    Row(
        "commkit.metrics.intensity.extinction_ratio",
        METRIC,
        data=2,
        call=lambda c, x: _a(x, _two_levels(c, x)),
        symbols=True,
        real=True,
    ),
    Row(
        "commkit.metrics.intensity.q_factor",
        METRIC,
        data=2,
        call=lambda c, x: _a(x, _two_levels(c, x)),
        symbols=True,
        real=True,
    ),
    Row(
        "commkit.metrics.intensity.eye_opening",
        METRIC,
        data=2,
        call=lambda c, x: _a(x, _two_levels(c, x)),
        symbols=True,
        real=True,
    ),
    Row(
        "commkit.metrics.quality.snr",
        METRIC,
        data=2,
        call=lambda c, x: _a(x * 1.01, _ref(c, x)),
        symbols=True,
    ),
    Row(
        "commkit.metrics.error_rates.fer",
        METRIC,
        data=2,
        call=lambda c, x: _a(_bits(c, x), _bits(c, x), info_bits=8),
        symbols=True,
    ),
    Row(
        "commkit.metrics.information.ngmi",
        METRIC,
        data=2,
        call=lambda c, x: _a(C16.llr(x, noise_var=0.1), _bits(c, x), constellation=C16),
        symbols=True,
    ),
    Row(
        "commkit.metrics.error_rates.ser",
        METRIC,
        data=2,
        call=lambda c, x: _a(x * 1.01, _ref(c, x), constellation=C16),
        symbols=True,
    ),
    Row(
        "commkit.metrics.information.gmi",
        METRIC,
        data=2,
        call=lambda c, x: _a(C16.llr(x, noise_var=0.1), _bits(c, x), constellation=C16),
        symbols=True,
    ),
    Row(
        "commkit.metrics.information.mi",
        METRIC,
        data=2,
        call=lambda c, x: _a(x, _ref(c, x), noise_var=0.1, constellation=C16),
        symbols=True,
    ),
    Row("commkit.metrics.awgn.awgn_ber", DESIGN),
    Row("commkit.metrics.awgn.awgn_gmi", DESIGN),
    Row("commkit.metrics.awgn.awgn_mi", DESIGN),
    Row("commkit.metrics.awgn.awgn_ser", DESIGN),
    # --- multirate ----------------------------------------------------------
    Row(
        "commkit.multirate.decimate",
        RATE_CHANGE,
        call=lambda c, x: _a(x, factor=2),
    ),
    Row(
        "commkit.multirate.decimate_to_symbol_rate",
        RATE_CHANGE,
        call=lambda c, x: _a(x, sps=SPS),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.multirate.resample",
        RATE_CHANGE,
        call=lambda c, x: _a(x, sps_in=SPS, sps_out=3),
        conflict=("sps_in", 4),
    ),
    Row(
        "commkit.multirate.upsample",
        RATE_CHANGE,
        call=lambda c, x: _a(x, factor=2),
    ),
    # --- plotting (consume data; never produce it) ---------------------------
    Row("commkit.plotting.analysis.plot_allan_deviation", PLOT),
    Row("commkit.plotting.analysis.plot_carrier_phase_characterization", PLOT),
    Row("commkit.plotting.analysis.plot_frequency_drift", PLOT),
    Row("commkit.plotting.analysis.plot_linewidth_estimate", PLOT),
    Row("commkit.plotting.coding.plot_error_rate", PLOT),
    Row("commkit.plotting.coding.plot_exit_chart", PLOT),
    Row("commkit.plotting.coding.plot_llr_distribution", PLOT, data=2),
    Row("commkit.plotting.coding.plot_parity_check", PLOT),
    Row("commkit.plotting.constellation.plot_constellation", PLOT),
    Row("commkit.plotting.constellation.plot_decision_regions", PLOT),
    Row("commkit.plotting.constellation.plot_ideal_constellation", PLOT),
    Row("commkit.plotting.equalizer.plot_equalizer_result", PLOT),
    Row("commkit.plotting.equalizer.plot_channel_correction", PLOT),
    Row("commkit.plotting.eye.plot_eye_diagram", PLOT),
    Row("commkit.plotting.filter_response.plot_filter_response", PLOT),
    Row("commkit.plotting.spectral.plot_psd", PLOT),
    Row("commkit.plotting.spectral.plot_spectrogram", PLOT),
    Row("commkit.plotting.analysis.plot_carrier_phase_decomposition", PLOT, data=2),
    Row("commkit.plotting.recovery.plot_carrier_phase_trajectory", PLOT),
    Row("commkit.plotting.frequency.plot_frequency_offset_estimate", PLOT),
    Row("commkit.plotting.recovery.plot_carrier_phase_estimate", PLOT, data=2),
    Row("commkit.plotting.timing.plot_timing_estimate", PLOT),
    Row("commkit.plotting.theme.apply_default_theme", PLOT, data=0),
    Row("commkit.plotting.waveform.plot_time_domain", PLOT),
    # --- recovery -----------------------------------------------------------
    Row("commkit.recovery.bps.BPS", VALUE),
    Row("commkit.recovery.estimates.BlockPhaseEstimate", VALUE),
    Row("commkit.recovery.estimates.CarrierPhaseEstimate", VALUE),
    Row("commkit.recovery.estimates.PilotTonesEstimate", VALUE),
    Row("commkit.recovery.estimates.PilotInterpolationEstimate", VALUE),
    Row("commkit.recovery.estimates.PilotToneEstimate", VALUE),
    Row(
        "commkit.recovery.carrier_phase.correct_carrier_phase",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, 0.1),
        conflict=("sampling_rate", 3 * RS),
        symbols=True,
    ),
    Row(
        "commkit.recovery.carrier_phase.estimate_carrier_phase",
        TRAJECTORY,
        data=2,
        call=lambda c, x: _a(x, BPS(), constellation=C16),
        conflict=("sampling_rate", 3 * RS),
        symbols=True,
    ),
    Row("commkit.recovery.corrections.CycleSlip", VALUE),
    Row("commkit.recovery.corrections.ConstantPhase", VALUE),
    Row("commkit.recovery.pilots.PilotInterpolation", VALUE),
    Row("commkit.recovery.pilots.PilotTone", VALUE),
    Row("commkit.recovery.pilots.PilotTones", VALUE),
    Row("commkit.recovery.pll.PLL", VALUE),
    Row("commkit.recovery.tikhonov.Tikhonov", VALUE),
    Row("commkit.recovery.viterbi_viterbi.ViterbiViterbi", VALUE),
    Row("commkit.recovery.corrections.correct_cycle_slips", DESIGN),
    Row(
        "commkit.recovery.corrections.resolve_channel_permutation",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, _ref(c, x)),
        symbols=True,
    ),
    Row(
        "commkit.recovery.corrections.resolve_phase_ambiguity",
        TRANSFORM,
        data=2,
        call=lambda c, x: _a(x, _ref(c, x), constellation=C16),
        symbols=True,
    ),
    Row(
        "commkit.recovery.corrections.smooth_phase",
        TRAJECTORY,
        call=lambda c, x: _a(x, process_variance=1e-4, measurement_variance=1e-2),
        real=True,
    ),
    # --- smoothing ----------------------------------------------------------
    Row("commkit.smoothing.moving_average", HELPER, call=lambda c, x: _a(x, window=5)),
    Row(
        "commkit.smoothing.savgol_smooth",
        HELPER,
        call=lambda c, x: _a(x, window=7, polyorder=2),
        real=True,
    ),
    Row("commkit.smoothing.smooth_density_2d", HELPER),
    # --- spectral -----------------------------------------------------------
    Row(
        "commkit.spectral.add_pilot_tone",
        TRANSFORM,
        call=lambda c, x: _a(x, sampling_rate=FS, frequency=1e8, power_ratio_db=-10),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.spectral.shift_frequency",
        TRANSFORM,
        call=lambda c, x: _a(x, frequency=1e7, sampling_rate=FS),
        conflict=FS_CONFLICT,
    ),
    Row("commkit.spectral.grid_frequency", DESIGN, data=1),
    Row("commkit.spectral.Spectrogram", VALUE),
    Row(
        "commkit.spectral.spectrogram",
        MULTI,
        call=lambda c, x: _a(x, sampling_rate=FS, nperseg=64),
        conflict=FS_CONFLICT,
    ),
    Row(
        "commkit.spectral.welch_psd",
        MULTI,
        call=lambda c, x: _a(x, sampling_rate=FS, nperseg=64),
        conflict=FS_CONFLICT,
    ),
    # --- timing -------------------------------------------------------------
    Row("commkit._sequences.barker_sequence", DESIGN),
    Row("commkit._sequences.zadoff_chu_sequence", DESIGN),
    Row("commkit.timing.clock_recovery.Gardner", VALUE),
    Row("commkit.timing.clock_recovery.SamplingClockOffsetEstimate", VALUE),
    Row(
        "commkit.timing.clock_recovery.estimate_sampling_clock_offset",
        ESTIMATE,
        data=2,
        call=lambda c, x: _a(x, Gardner(), sps=SPS),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.timing.clock_recovery.correct_sampling_clock_offset",
        RATE_CHANGE,
        data=2,
        call=lambda c, x: _a(x, Gardner(), sps=SPS),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.timing.synchronization.cross_correlate",
        HELPER,
        data=2,
        call=lambda c, x: _a(x, _arr(x)[..., :16]),
    ),
    Row(
        "commkit.timing.synchronization.correct_timing",
        RATE_CHANGE,
        data=2,
        call=lambda c, x: _a(x, 3),
    ),
    Row(
        "commkit.timing.synchronization.peak_offset",
        ESTIMATE,
        data=2,
        call=lambda c, x: _a(x, c.xp.asarray(100 if _arr(x).ndim == 1 else [100, 200])),
    ),
    Row("commkit.timing.synchronization.TimingEstimate", VALUE),
    Row(
        "commkit.timing.synchronization.estimate_timing",
        ESTIMATE,
        # Each channel's own opening: a template absent from a channel has a
        # prominent but incoherent peak there, which warns.
        call=lambda c, x: _a(x, template=_arr(x)[..., :64], threshold=1.0),
        conflict=SPS_CONFLICT,
    ),
    Row(
        "commkit.timing.synchronization.apply_delay",
        TRANSFORM,
        call=lambda c, x: _a(x, delay=0.25),
    ),
    # --- user code ----------------------------------------------------------
    # A transform written outside the package on SignalInput passes the
    # checks of a library transform.
    Row(
        "tests.common.user_block.apply_gain_ramp",
        TRANSFORM,
        call=lambda c, x: _a(x, ramp_db_per_s=1e6, sampling_rate=FS),
        conflict=FS_CONFLICT,
    ),
]

ROW_BY_TARGET = {r.target: r for r in ROWS}


def _param(r: Row) -> Any:
    marks = [pytest.mark.allow_warnings] if r.warns else []
    return pytest.param(r, id=str(r), marks=marks)


def _rows(kinds: set[str], *, predicate: Callable[[Row], bool] | None = None) -> list:
    return [
        _param(r)
        for r in ROWS
        if r.kind in kinds
        and r.call is not None
        and (predicate is None or predicate(r))
    ]


# -----------------------------------------------------------------------------
# Registry completeness
# -----------------------------------------------------------------------------


def _public_callables() -> dict[str, Any]:
    """Public callables: a module's ``__all__``, else its own public functions."""
    found: dict[str, Any] = {}
    for info in pkgutil.walk_packages(commkit.__path__, "commkit."):
        parts = info.name.split(".")[1:]
        if any(p.startswith("_") for p in parts):
            continue
        mod = importlib.import_module(info.name)
        names = getattr(mod, "__all__", None)
        if names is None:
            names = [
                n
                for n, o in vars(mod).items()
                if not n.startswith("_")
                and (inspect.isfunction(o) or inspect.isclass(o))
                and o.__module__ == info.name
            ]
        for n in names:
            obj = getattr(mod, n)
            if inspect.ismodule(obj) or not callable(obj):
                continue
            found[f"{obj.__module__}.{obj.__qualname__}"] = obj
    return found


def test_every_public_callable_is_registered():
    missing = sorted(set(_public_callables()) - set(ROW_BY_TARGET))
    assert not missing, (
        "Public callables missing from tests/test_api_contracts.py ROWS "
        f"(add a row with its kind and data-argument count): {missing}"
    )


def test_rows_resolve():
    """Every row names an existing object; delete rows of removed functions."""
    stale = []
    for r in ROWS:
        try:
            _ = r.obj
        except ImportError, AttributeError:
            stale.append(r.target)
    assert not stale, f"Registry rows for objects that no longer exist: {stale}"


def test_rows_are_unique():
    assert len(ROW_BY_TARGET) == len(ROWS)


@pytest.mark.parametrize("row", [_param(r) for r in ROWS if r.call is not None])
def test_call_builder_smoke(row: Row, xp):
    """Each builder's plain array call works, so check failures are real."""
    c = Inputs(xp)
    for ndim in row.dims:
        row.call(c, c.primary(row, ndim))  # builder itself
        args, kwargs = row.call(c, c.primary(row, ndim))
        row.obj(*args, **kwargs)


# -----------------------------------------------------------------------------
# Signature rule
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(r, id=str(r))
        for r in ROWS
        if r.kind != VALUE and inspect.isfunction(r.obj)
    ],
)
def test_signature_keyword_only(row: Row):
    params = [
        p
        for p in inspect.signature(row.obj).parameters.values()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    positional = [p.name for p in params[row.data :] if p.kind != p.KEYWORD_ONLY]
    assert not positional, f"must be keyword-only: {positional}"


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(r, id=str(r))
        for r in ROWS
        if r.kind != VALUE and inspect.isfunction(r.obj)
    ],
)
def test_data_count_matches_signature(row: Row):
    """A row's ``data`` is the number of parameters that may be positional,
    exactly: one too many would let the keyword-only check above pass on a
    parameter that should be keyword-only (``estimate_iq_imbalance`` was
    once recorded with two)."""
    positional = [
        p.name
        for p in inspect.signature(row.obj).parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    assert len(positional) == row.data, (positional, row.data)


# -----------------------------------------------------------------------------
# Behavioral rules
# -----------------------------------------------------------------------------


class _ForeignArray:
    """An array from another framework: array protocols, but not NumPy/CuPy."""

    def __init__(self, data: Any):
        self._a = to_numpy(data)
        self.shape, self.dtype, self.ndim = self._a.shape, self._a.dtype, self._a.ndim

    def __array__(self, dtype=None, copy=None):
        return self._a if dtype is None else self._a.astype(dtype)

    def __dlpack__(self, **kwargs):
        return self._a.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._a.__dlpack_device__()

    def __len__(self):
        return len(self._a)


def _call(row: Row, c: Inputs, x: Any) -> Any:
    args, kwargs = row.call(c, x)
    return row.obj(*args, **kwargs)


def _module(a: Any) -> str:
    return type(a).__module__.split(".")[0]


@pytest.mark.parametrize("row", _rows({TRANSFORM, RATE_CHANGE}))
def test_array_roundtrip(row: Row, xp):
    c = Inputs(xp)
    for ndim in row.dims:
        out = _call(row, c, c.primary(row, ndim))
        assert _module(out) == xp.__name__, f"returned {type(out)}"
        assert out.ndim == ndim


@pytest.mark.parametrize(
    "row",
    _rows({TRANSFORM, RATE_CHANGE, TRAJECTORY}, predicate=lambda r: r.signal_aware),
)
def test_signal_roundtrip(row: Row, xp):
    """Transforms return a new Signal; estimates return their documented type."""
    c = Inputs(xp)
    sig = c.primary_signal(row, row.dims[0])
    before = to_device(sig.samples, "cpu").copy()
    out = _call(row, c, sig)
    if row.kind == TRAJECTORY:
        out = getattr(out, "value", out)  # CarrierPhaseEstimate
        assert _module(out) == xp.__name__, f"returned {type(out)}"
    else:
        assert isinstance(out, Signal), f"returned {type(out)}"
        assert out is not sig
    np.testing.assert_array_equal(to_device(sig.samples, "cpu"), before)


@pytest.mark.parametrize("row", _rows(BEHAVIORAL | {HELPER}))
def test_no_mutation(row: Row, xp):
    c = Inputs(xp)
    snapshot = {
        k: to_device(v, "cpu").copy() for k, v in vars(c).items() if hasattr(v, "shape")
    }
    for ndim in row.dims:
        _call(row, c, c.primary(row, ndim))
    for k, v in snapshot.items():
        np.testing.assert_array_equal(to_device(getattr(c, k), "cpu"), v, err_msg=k)


@pytest.mark.parametrize("row", _rows(BEHAVIORAL | {HELPER}))
def test_foreign_array_rejected(row: Row, xp):
    c = Inputs(xp)
    args, kwargs = row.call(c, c.primary(row, row.dims[0]))
    args = (_ForeignArray(args[0]), *args[1:])
    with pytest.raises(TypeError):
        row.obj(*args, **kwargs)


@pytest.mark.parametrize(
    "row",
    _rows(BEHAVIORAL, predicate=lambda r: r.conflict is not None and r.signal_aware),
)
def test_property_conflict_raises(row: Row, xp):
    c = Inputs(xp)
    args, kwargs = row.call(c, c.primary_signal(row, row.dims[0]))
    name, wrong = row.conflict
    kwargs[name] = wrong
    with pytest.raises(ValueError):
        row.obj(*args, **kwargs)


@pytest.mark.parametrize("row", _rows({TRAJECTORY}))
def test_trajectory_shape_and_device(row: Row, xp):
    c = Inputs(xp)
    for ndim in row.dims:
        x = c.primary(row, ndim)
        out = _call(row, c, x)
        out = getattr(out, "value", out)  # CarrierPhaseEstimate
        assert _module(out) == xp.__name__, f"returned {type(out)}"
        assert out.shape == x.shape


@pytest.mark.parametrize("row", _rows({ESTIMATE}))
def test_estimate_rank_rule(row: Row, xp):
    c = Inputs(xp)
    for ndim in row.dims:
        out = _call(row, c, c.primary(row, ndim))
        out = getattr(out, "value", out)  # <Quantity>Estimate dataclasses
        assert _module(out) == xp.__name__, f"returned {type(out)}"
        assert out.shape == (() if ndim == 1 else (2,))


@pytest.mark.parametrize("row", _rows({METRIC}))
def test_metric_host_values(row: Row, xp):
    c = Inputs(xp)
    for ndim in row.dims:
        out = _call(row, c, c.primary(row, ndim))
        if ndim == 1:
            # Error rates are ErrorRate, a float that keeps its counts.
            assert type(out) is float or type(out) is ErrorRate, f"returned {type(out)}"
        else:
            assert type(out) is np.ndarray or type(out) is ErrorRates, type(out)
            assert out.shape == (2,)


@pytest.mark.parametrize("row", _rows({EQUALIZER}))
def test_equalizer_result(row: Row, xp):
    """``y_hat`` on the input device with the input's rank, and a Signal
    in ``result.signal`` for Signal input, SISO and MIMO."""
    c = Inputs(xp)
    for ndim in row.dims:
        res = _call(row, c, c.primary(row, ndim))
        assert isinstance(res, EqualizerResult)
        assert _module(res.y_hat) == xp.__name__
        assert res.y_hat.ndim == ndim
        res_sig = _call(row, c, c.primary_signal(row, ndim))
        assert _module(res_sig.y_hat) == xp.__name__, f"y_hat is {type(res_sig.y_hat)}"
        assert isinstance(getattr(res_sig, "signal", None), Signal)


@pytest.mark.parametrize("row", _rows({CODEC}))
def test_codec_device_and_rank(row: Row, xp):
    c = Inputs(xp)
    for ndim in row.dims:
        out = _call(row, c, c.primary(row, ndim))
        arrays = [out]
        if isinstance(out, DecodeResult):
            arrays = [out.bits, out.valid, out.iterations]
        for a in arrays:
            assert _module(a) == xp.__name__, f"returned {type(a)}"
            assert a.ndim == ndim


def test_every_public_module_declares_all():
    """Each public module lists its API in ``__all__``, so helpers it imports
    (``np``, ``dispatch``, ...) are not part of it."""
    import ast
    from pathlib import Path

    root = Path(commkit.__file__).parent
    missing = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent).with_suffix("")
        parts = rel.parts
        if any(p.startswith("_") for p in parts if p != "__init__"):
            continue
        name = ".".join(p for p in parts if p != "__init__")
        tree = ast.parse(path.read_text())
        declared = any(
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", None) == "__all__" for t in n.targets)
            for n in tree.body
        )
        if not declared:
            missing.append(name)
    assert not missing, f"Modules without __all__: {missing}"


def _numeric_field_cases() -> list[Any]:
    """``(class, field, base kwargs)`` for every ``int``/``float`` field of a
    public value object that can be built from numeric arguments alone."""
    import dataclasses
    import typing

    packages = ["filtering", "impairments", "equalization", "mapping", "timing",
                "frequency", "recovery", "coding", "core", "analysis", "metrics"]  # fmt: skip
    cases, seen = [], set()
    for package in packages:
        module = importlib.import_module(f"commkit.{package}")
        for name in module.__all__:
            cls = getattr(module, name)
            if not (inspect.isclass(cls) and dataclasses.is_dataclass(cls)):
                continue
            if cls in seen:
                continue
            seen.add(cls)
            try:
                hints = typing.get_type_hints(cls)
            except NameError:  # forward references to unloaded types
                continue
            kinds = {}
            for f in dataclasses.fields(cls):
                hint = hints.get(f.name)
                if hint in (int, int | None):
                    kinds[f.name] = "int"
                elif hint in (float, float | None):
                    kinds[f.name] = "float"
            required = [
                f.name
                for f in dataclasses.fields(cls)
                if f.init
                and f.default is dataclasses.MISSING
                and f.default_factory is dataclasses.MISSING
            ]
            if any(r not in kinds for r in required):
                continue
            base = {r: 1 if kinds[r] == "int" else 0.5 for r in required}
            try:
                cls(**base)
            except TypeError, ValueError:
                continue
            cases += [
                pytest.param(cls, f, kinds[f], base, id=f"{cls.__name__}.{f}")
                for f in kinds
            ]
    return cases


@pytest.mark.parametrize(("cls", "field", "kind", "base"), _numeric_field_cases())
def test_value_object_scalars_are_validated(
    cls: type, field: str, kind: str, base: dict[str, Any]
) -> None:
    """A ``bool`` or a string for a number raises ``TypeError``; a NaN or an
    infinity for a float, a fraction for an int, raise too (AGENTS.md)."""
    for bad in (True, "3"):
        with pytest.raises(TypeError):
            cls(**{**base, field: bad})
    for bad in (float("nan"), float("inf")) if kind == "float" else (2.5,):
        with pytest.raises((TypeError, ValueError)):
            cls(**{**base, field: bad})
