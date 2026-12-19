"""The :class:`Signal` container and its :class:`Reference` ground truth.

A Signal is a waveform plus the properties and description needed to process it:
sampling and symbol rate, center frequency, the constellation and pulse it
was built with, the transmitted reference and the frame layout.  It never
holds pipeline results.

Containers are frozen dataclasses: every update returns a new object through
:meth:`Signal.replace`, which validates the changed fields.
"""

import copy
import dataclasses
import types
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .._array import require_finite, require_int, validate_array
from .._constants import SPEED_OF_LIGHT
from .._value import _Record
from ..backend import (
    ArrayType,
    get_array_module,
    get_scipy_module,
    to_device,
)

__all__ = ["Reference", "Signal"]

lazy from ..coding.base import _Code as _CodeType
lazy from ..filtering.pulses import Pulse as _Pulse
lazy from ..mapping import Constellation as _Constellation
lazy from .frame import SingleCarrierFrame as _SingleCarrierFrame

if TYPE_CHECKING:
    from ..coding.base import _Code
    from ..filtering.pulses import Pulse
    from ..mapping import Constellation
    from .frame import SingleCarrierFrame


@dataclass(frozen=True, eq=False)
class Reference(_Record):
    """Ground truth of a Signal: the transmitted symbols and bits.

    Parameters
    ----------
    symbols : array_like
        Transmitted symbols at one sample per symbol, ``(N,)`` or ``(C, N)``,
        NumPy or CuPy.  Symbol *k* corresponds to symbol period *k* of the
        Signal's samples.
    bits : array_like, optional
        The bits on the air: the labels mapped onto ``symbols``, ``(N * m,)``
        or ``(C, N * m)`` for ``m`` bits per symbol, on the same device as
        ``symbols``.
    info_bits : array_like, optional
        The source bits, before distribution matching and channel coding,
        ``(..., B * k)``, on the same device.  Given together with
        ``code_block``.  ``None`` with ``bits`` given means nothing
        transformed the bits: ``info_bits`` is then ``bits`` itself (the same
        array) and ``code_block`` is ``(1, 1)``.
    code_block : tuple of int, optional
        ``(n, k)``: every ``n`` bits of ``bits`` carry ``k`` bits of
        ``info_bits``, so ``info_bits`` holds ``bits.shape[-1] // n`` blocks
        of ``k`` bits (:attr:`num_blocks`, whole blocks only; bits after the
        last whole block are uncoded filler).  Taken from ``code`` when
        that is given.
    code : code object, optional
        The code that turned ``info_bits`` into ``bits`` (a FEC code, a
        distribution matcher or their composition from
        :mod:`commkit.coding`), to decode with: ``decode(llrs,
        code=ref.code)``.  Needs ``info_bits``.  ``None`` when the bits are
        uncoded, or the code is not known (``code_block`` alone).

    Notes
    -----
    Pre-FEC metrics (``ber`` and ``gmi`` of a Signal) compare with ``bits``;
    post-FEC metrics compare decoded bits with ``info_bits``, which for an
    uncoded payload is the same array.
    """

    symbols: Any
    bits: Any | None = None
    info_bits: Any | None = None
    code_block: tuple[int, int] | None = None
    code: _Code | None = None

    def __post_init__(self) -> None:
        symbols = validate_array(self.symbols, name="symbols")
        if symbols.ndim not in (1, 2):
            raise ValueError(
                f"symbols must have shape (N,) or (C, N), got {symbols.shape}."
            )
        object.__setattr__(self, "symbols", symbols)
        if self.code is not None:
            self._take_code_block()
        if (self.info_bits is None) != (self.code_block is None):
            raise ValueError("info_bits and code_block must be given together.")
        if self.bits is None:
            if self.info_bits is not None:
                raise ValueError("info_bits needs bits (the bits on the air).")
            return
        bits = self._checked(self.bits, "bits")
        if symbols.shape[-1] > 0 and bits.shape[-1] % symbols.shape[-1] != 0:
            raise ValueError(
                f"bits length {bits.shape[-1]} is not a multiple of symbols "
                f"length {symbols.shape[-1]}."
            )
        object.__setattr__(self, "bits", bits)
        if self.info_bits is None:
            object.__setattr__(self, "info_bits", bits)
            object.__setattr__(self, "code_block", (1, 1))
            return
        info_bits = (
            bits
            if self.info_bits is self.bits
            else self._checked(self.info_bits, "info_bits")
        )
        object.__setattr__(self, "info_bits", info_bits)
        code_block = self.code_block
        if not isinstance(code_block, tuple) or len(code_block) != 2:
            raise ValueError(
                f"code_block must be a tuple (n, k) of positive integers, got {code_block!r}."
            )
        n, k = (require_int(v, "code_block", low=1) for v in code_block)
        object.__setattr__(self, "code_block", (n, k))
        if info_bits.shape[-1] != (bits.shape[-1] // n) * k:
            raise ValueError(
                f"info_bits has {info_bits.shape[-1]} bits per channel; code_block "
                f"{(n, k)} with {bits.shape[-1]} bits on the air needs "
                f"{(bits.shape[-1] // n) * k}."
            )

    def _take_code_block(self) -> None:
        """``code_block`` from ``code``, which must agree with a given one."""
        code = self.code
        if not isinstance(code, _CodeType):
            raise TypeError(
                f"code must be a code object from commkit.coding, got "
                f"{type(code).__name__}."
            )
        if self.info_bits is None:
            raise ValueError("code needs info_bits (the bits before the code).")
        block = (int(code.n), int(code.k))  # type: ignore[attr-defined]
        if self.code_block is not None and tuple(self.code_block) != block:
            raise ValueError(
                f"code_block {self.code_block!r} disagrees with the code's (n, k) "
                f"{block}."
            )
        object.__setattr__(self, "code_block", block)

    def _checked(self, value: Any, name: str) -> Any:
        """``value`` as an array laid out and placed like ``symbols``."""
        arr = validate_array(value, name=name)
        symbols = self.symbols
        if arr.ndim != symbols.ndim or arr.shape[:-1] != symbols.shape[:-1]:
            raise ValueError(
                f"{name} shape {arr.shape} does not match symbols shape "
                f"{symbols.shape} on the channel axis."
            )
        if get_array_module(arr) is not get_array_module(symbols):
            raise ValueError(f"{name} and symbols must be on the same device.")
        return arr

    @property
    def _uncoded(self) -> bool:
        # A rate-1 code may hand info_bits over as bits itself: the code
        # still has to travel with the Reference.
        return (
            self.code is None
            and self.code_block == (1, 1)
            and self.info_bits is self.bits
        )

    @property
    def num_blocks(self) -> int | None:
        """Whole code blocks per channel, ``bits.shape[-1] // n``.

        The bits of the blocks are the first ``num_blocks * n`` of ``bits``,
        what a decoder takes; any bits after them are filler (``generate``
        with ``pad=True``).  ``None`` without bits; for an uncoded payload,
        one block per bit.
        """
        if self.bits is None or self.code_block is None:
            return None
        return int(self.bits.shape[-1] // self.code_block[0])

    def _copy(self) -> Reference:
        """A Reference with copies of the arrays (``info_bits`` that is
        ``bits`` stays the same array)."""
        if self.bits is None:
            return Reference(symbols=self.symbols.copy())
        bits = self.bits.copy()
        if self.info_bits is None or self.info_bits is self.bits:
            info_bits = None if self.info_bits is None else bits
        else:
            info_bits = self.info_bits.copy()
        return Reference(
            symbols=self.symbols.copy(),
            bits=bits,
            info_bits=info_bits,
            code_block=self.code_block,
            code=self.code,
        )

    def to(self, device: str) -> Reference:
        """Return a Reference with its arrays on ``device`` ("cpu" or "gpu").

        Arrays already on ``device`` are shared, not copied; ``info_bits``
        that is ``bits`` stays the same array.
        """
        if self.bits is None:
            return Reference(symbols=to_device(self.symbols, device))
        bits = to_device(self.bits, device)
        if self._uncoded:
            return Reference(symbols=to_device(self.symbols, device), bits=bits)
        return Reference(
            symbols=to_device(self.symbols, device),
            bits=bits,
            info_bits=to_device(self.info_bits, device),
            code_block=self.code_block,
            code=self.code,
        )

    def tile(self, num_periods: int) -> Reference:
        """Return the Reference of ``num_periods`` periods of a looped transmission.

        A transmitter that replays one record (an AWG looping a frame or a
        ``periodic=True`` waveform) sends its symbols, bits and source bits
        again in every period, so a capture aligned to a period start spans
        the Reference repeated whole.  Symbols, ``bits`` and ``info_bits``
        are each concatenated ``num_periods`` times along time; ``code``
        and ``code_block`` stay, as every period holds the same whole code
        blocks.  Trim a capture that ends inside a period with
        :meth:`head`: ``ref.tile(4).head(num_symbols)``.

        Parameters
        ----------
        num_periods : int
            Number of periods, at least 1.  1 returns the Reference itself.

        Returns
        -------
        Reference
            ``num_periods`` times as many symbols and bits, on the same
            device.

        Raises
        ------
        ValueError
            If a coded period ends in filler bits after its last whole block
            (``bits`` not a multiple of ``n``): repeated, the filler would
            fall between blocks and misalign the decoder.
        """
        num_periods = require_int(num_periods, "num_periods", low=1)
        if num_periods == 1:
            return self
        xp = get_array_module(self.symbols)

        def tiled(a: Any) -> Any:
            return xp.concatenate([a] * num_periods, axis=-1)

        symbols = tiled(self.symbols)
        if self.bits is None:
            return Reference(symbols=symbols)
        if self._uncoded:
            return Reference(symbols=symbols, bits=tiled(self.bits))
        assert self.code_block is not None
        n = self.code_block[0]
        if self.bits.shape[-1] % n:
            raise ValueError(
                f"tile(): a period has {self.bits.shape[-1] % n} filler bits after "
                f"its last whole block of {n}; repeated, they would fall between "
                "blocks."
            )
        return Reference(
            symbols=symbols,
            bits=tiled(self.bits),
            info_bits=tiled(self.info_bits),
            code_block=self.code_block,
            code=self.code,
        )

    def head(self, num_symbols: int) -> Reference:
        """Return the first ``num_symbols`` symbols, their bits and source bits.

        ``info_bits`` keeps the blocks carried whole by the kept bits.  The
        Reference itself when it has no more symbols than that.
        """
        num_symbols = require_int(num_symbols, "num_symbols", low=0)
        if num_symbols >= self.symbols.shape[-1]:
            return self
        symbols = self.symbols[..., :num_symbols]
        if self.bits is None:
            return Reference(symbols=symbols)
        m = self.bits.shape[-1] // self.symbols.shape[-1]
        bits = self.bits[..., : num_symbols * m]
        if self._uncoded:
            return Reference(symbols=symbols, bits=bits)
        assert self.code_block is not None and self.info_bits is not None
        n, k = self.code_block
        return Reference(
            symbols=symbols,
            bits=bits,
            info_bits=self.info_bits[..., : (bits.shape[-1] // n) * k],
            code_block=self.code_block,
            code=self.code,
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class Signal(_Record):
    """A sampled waveform with its properties, description and ground truth.

    Parameters
    ----------
    samples : array_like
        IQ (or real) samples, NumPy or CuPy, ``(N,)`` for one channel or
        ``(C, N)`` for C channels.  Time is always the last axis.
    sampling_rate : float
        Sampling rate in Hz (a property).
    symbol_rate : float, optional
        Symbol rate in Hz (a property).  ``sps`` is derived from the two
        rates.  ``None`` for a waveform without symbols (a CW laser or beat
        note capture); functions that need it then raise.
    constellation : Constellation, optional
        The constellation the symbols were drawn from.  Functions use it as
        their default decision constellation; an explicit argument wins.
    pulse : Pulse, optional
        The transmit pulse (``RRC``, ``RC``, ``Gaussian``, ``Rect``,
        ``SmoothRect``).  Used as the default for matched filtering.
    reference : Reference, optional
        The transmitted symbols and bits.  Symbol *k* corresponds to symbol
        period *k* of ``samples``; functions that drop or shift symbol periods
        slice the reference to match.
    frame : SingleCarrierFrame, optional
        The frame that generated the samples (a layout snapshot).
    center_frequency : float, default 0.0
        Carrier frequency in Hz (a property), used to label spectra.  Only an
        ``"RF"`` or ``"OPT"`` signal has a carrier; a ``"DIG"`` one keeps 0.
    domain : {"DIG", "RF", "OPT"}, default "DIG"
        Where the samples live (a property): ``"DIG"`` a digital baseband signal,
        ``"RF"`` the complex envelope of a radio-frequency signal and
        ``"OPT"`` that of an optical field, both around
        ``center_frequency``.  Spectra of an RF or optical signal are drawn
        at their physical frequencies (or wavelengths), and channel models
        can use the band.  Case-insensitive; stored upper-case.

    Notes
    -----
    Construction does no hidden work: no bit-to-symbol mapping, no
    normalization, no device move and no shape guessing.  The factories
    (``generate``, ``SingleCarrierFrame.to_signal``) do that work.
    """

    samples: Any
    sampling_rate: float
    symbol_rate: float | None = None

    constellation: Constellation | None = None
    pulse: Pulse | None = None
    reference: Reference | None = None
    frame: SingleCarrierFrame | None = field(default=None, repr=False)
    center_frequency: float = 0.0
    domain: str = "DIG"

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            object.__setattr__(self, f.name, _validate_field(f.name, value))
        _check_carrier(self)
        _check_reference(self)

    def replace(self, **changes: Any) -> Signal:
        """Return a new Signal with ``changes`` applied.

        Changed fields are validated; unchanged arrays and the frame are shared
        with this Signal, not copied (use :meth:`clone` for that).

        Raises
        ------
        TypeError
            If a name is not a Signal field.
        ValueError
            If a value is invalid.
        """
        unknown = set(changes) - _FIELD_NAMES
        if unknown:
            raise TypeError(f"Signal has no field(s) {sorted(unknown)}.")
        new = copy.copy(self)
        for name, value in changes.items():
            object.__setattr__(new, name, _validate_field(name, value))
        _check_carrier(new)
        if "samples" in changes or "reference" in changes:
            _check_reference(new)
        return new

    __replace__ = replace

    # -------------------------------------------------------------------------
    # Convenience
    # -------------------------------------------------------------------------

    def time_axis(self) -> ArrayType:
        """Time of each sample in seconds from 0, ``(N,)``."""
        n_samples = self.samples.shape[-1]
        return self.xp.arange(0, n_samples) / self.sampling_rate

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    def _info_rows(self) -> list[tuple[str, str]]:
        """Summary rows rendered by ``str(sig)`` and ``_repr_html_``."""

        def _yn(v: Any) -> str:
            return "yes" if v is not None else "no"

        rows: list[tuple[str, str]] = [
            (
                "Constellation",
                repr(self.constellation) if self.constellation else "None",
            ),
            ("Pulse", repr(self.pulse) if self.pulse else "None"),
            ("Symbol rate", _format_si(self.symbol_rate, "Baud")),
        ]
        if self.constellation is not None and self.symbol_rate is not None:
            rows.append(
                (
                    "Bit rate",
                    _format_si(
                        self.symbol_rate * self.constellation.bits_per_symbol, "bps"
                    ),
                )
            )
        rows += [
            ("Sampling rate", _format_si(self.sampling_rate, "Hz")),
            ("Samples per symbol", "None" if self.sps is None else f"{self.sps:.2f}"),
            ("Duration", _format_si(self.duration, "s")),
            ("Domain", _DOMAIN_NAMES[self.domain]),
        ]
        if self.domain != "DIG":
            carrier = _format_si(self.center_frequency, "Hz")
            if self.center_wavelength_nm is not None:
                carrier += f"  ({self.center_wavelength_nm:.2f} nm)"
            rows.append(("Center frequency", carrier))
        rows += [
            ("Device", self.device),
            (
                "Configuration",
                "SISO" if self.num_channels == 1 else f"MIMO ({self.num_channels}x)",
            ),
            ("Samples shape", str(self.samples.shape)),
        ]

        frame = self.frame
        if frame is not None:
            rows.append(("--- Frame structure", ""))
            if frame.preamble is not None:
                p = frame.preamble
                preamble_str = f"{p.sequence_type.upper()}  len={p.num_symbols}"
                if p.sequence_type == "zc":
                    preamble_str += f"  root={p.root}"
                rows.append(("Preamble", preamble_str))
            else:
                rows.append(("Preamble", "none"))
            length = f"{frame.payload_num_symbols} symbols"
            if frame.payload_code is not None:
                bits = (
                    frame.payload_num_symbols
                    * frame.payload_constellation.bits_per_symbol
                )
                length += f"  ({bits // frame.payload_code.n} code blocks)"
            rows.append(("Payload length", length))
            if frame.payload_code is not None:
                pad = "  (filler after the last codeword)" if frame.payload_pad else ""
                rows.append(("Payload code", f"{frame.payload_code!r}{pad}"))
            if frame.pilot_pattern != "none":
                mask, _ = frame._generate_pilot_mask()
                pilot_str = (
                    f"{frame.pilot_pattern}  count={int(np.sum(mask))}"
                    + (f"  period={frame.pilot_period}" if frame.pilot_period else "")
                    + f"  gain={frame.pilot_gain_db} dB"
                )
                rows.append(("Pilots", pilot_str))
            else:
                rows.append(("Pilots", "none"))
            if frame.guard_num_symbols:
                rows.append(
                    ("Guard", f"{frame.guard_type}  len={frame.guard_num_symbols}")
                )
            else:
                rows.append(("Guard", "none"))

        rows.append(("--- Reference data", ""))
        ref = self.reference
        rows.append(("reference symbols", _yn(ref and ref.symbols)))
        rows.append(("reference bits", _yn(ref and ref.bits)))
        if ref is not None and ref.bits is not None and ref.code_block != (1, 1):
            assert ref.code_block is not None and ref.num_blocks is not None
            assert ref.info_bits is not None
            n, k = ref.code_block
            filler = ref.bits.shape[-1] - ref.num_blocks * n
            if ref.code is not None:
                rows.append(("Code", repr(ref.code)))
            rows.append(("Code block", f"n={n}  k={k}  (rate {k / n:.4g})"))
            rows.append(
                (
                    "Code blocks",
                    f"{ref.num_blocks} per channel"
                    + (f"  + {filler} filler bits" if filler else ""),
                )
            )
            # An empty record has no rate to show.
            if ref.bits.shape[-1] and self.symbol_rate is not None:
                info = ref.info_bits.shape[-1] / ref.bits.shape[-1]
                m = ref.bits.shape[-1] / ref.symbols.shape[-1]
                rows.append(
                    ("Information rate", _format_si(self.symbol_rate * m * info, "bps"))
                )
        rows.append(("frame attached", _yn(frame)))
        return rows

    def __str__(self) -> str:
        rows = self._info_rows()
        width = max(len(prop) for prop, _ in rows)
        return "\n".join(f"{prop.ljust(width)}  {val}" for prop, val in rows)

    def _repr_html_(self) -> str:
        body = "".join(
            f"<tr><td><b>{prop}</b></td><td>{val}</td></tr>"
            for prop, val in self._info_rows()
        )
        return f"<table>{body}</table>"

    # -------------------------------------------------------------------------
    # Copies and device moves
    # -------------------------------------------------------------------------

    def clone(self) -> Signal:
        """Return an independent copy of the waveform and the reference.

        The samples and the reference's arrays are copied; the immutable
        description (constellation, pulse, frame, codes) is shared.
        """
        ref = self.reference
        return self.replace(
            samples=self.samples.copy(), reference=None if ref is None else ref._copy()
        )

    def to(self, device: str) -> Signal:
        """Return a new Signal with its arrays on ``device``.

        Moves the samples and the reference.  Host metadata (constellation,
        pulse, frame) stays where it is.  The original Signal is unchanged;
        arrays already on ``device`` are shared, not copied.

        Parameters
        ----------
        device : {"cpu", "gpu"}
            Target device, case-insensitive.

        Raises
        ------
        ImportError
            If ``device`` is ``"gpu"`` and CuPy is not installed or finds no
            usable GPU.
        """
        moved: dict[str, Any] = {}
        if self.reference is not None:
            moved["reference"] = self.reference.to(device)
        return self.replace(samples=to_device(self.samples, device), **moved)

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def xp(self) -> types.ModuleType:
        """The array module of the samples (``numpy`` or ``cupy``)."""
        return get_array_module(self.samples)

    @property
    def sp(self) -> types.ModuleType:
        """The SciPy module matching the samples (``scipy`` or ``cupyx.scipy``)."""
        return get_scipy_module(self.xp)

    @property
    def device(self) -> str:
        """``"cpu"`` or ``"gpu"``: where the samples live (as ``to()`` takes it)."""
        return "cpu" if self.xp is np else "gpu"

    @property
    def num_samples(self) -> int:
        """Samples per channel, ``samples.shape[-1]``."""
        return int(self.samples.shape[-1])

    @property
    def num_channels(self) -> int:
        """Number of channels: 1 for ``(N,)`` samples, C for ``(C, N)``."""
        if self.samples.ndim == 1:
            return 1
        return int(self.samples.shape[0])

    @property
    def center_wavelength_nm(self) -> float | None:
        """Carrier wavelength in nm of an optical (``"OPT"``) Signal with a
        carrier, ``c / center_frequency``; ``None`` otherwise."""
        if self.domain != "OPT" or self.center_frequency <= 0:
            return None
        return SPEED_OF_LIGHT / self.center_frequency * 1e9

    @property
    def duration(self) -> float:
        """Duration in seconds."""
        return float(self.samples.shape[-1] / self.sampling_rate)

    @property
    def sps(self) -> float | None:
        """Samples per symbol, ``sampling_rate / symbol_rate``; ``None``
        without a symbol rate."""
        if self.symbol_rate is None:
            return None
        return self.sampling_rate / self.symbol_rate

    @property
    def bits_per_symbol(self) -> int | None:
        """Bits per symbol of the constellation, or ``None`` without one."""
        if self.constellation is None:
            return None
        return self.constellation.bits_per_symbol


# -----------------------------------------------------------------------------
# Field validation (shared by construction and Signal.replace)
# -----------------------------------------------------------------------------

_FIELD_NAMES = frozenset(f.name for f in dataclasses.fields(Signal))

# Summary label of each domain.
_DOMAIN_NAMES = frozendict(
    {"DIG": "DIG (digital baseband)", "RF": "RF", "OPT": "OPT (optical)"}
)


def _validate_samples(v: Any) -> Any:
    """Coerce samples to a NumPy/CuPy array with time on the last axis."""
    arr = validate_array(v, name="samples")
    if arr.ndim not in (1, 2):
        raise ValueError(
            f"Samples array has {arr.ndim} dimensions. "
            "Only 1D (SISO) or 2D (MIMO/Dual-Pol) arrays are supported."
        )
    if arr.ndim == 2:
        s0, s1 = arr.shape
        # A record of many samples on a few channels, transposed; a short
        # capture of many channels, (64, 32), is valid as it is.
        if s0 > s1 and s0 > 32 and s1 <= 16:
            raise ValueError(
                f"samples has shape {arr.shape}, which looks like (N, C). "
                "Time is the last axis: pass (C, N), e.g. samples.T."
            )
    return arr


def _check_carrier(signal: Signal) -> None:
    """A carrier needs a band: a digital signal keeps ``center_frequency`` 0."""
    if signal.domain == "DIG" and signal.center_frequency != 0:
        raise ValueError(
            f"center_frequency={signal.center_frequency!r} needs domain='RF' or "
            "'OPT'; a digital ('DIG') signal has no carrier."
        )


def _check_reference(signal: Signal) -> None:
    """The reference lives where the samples do, with their channel layout."""
    ref = signal.reference
    if ref is None:
        return
    samples, symbols = signal.samples, ref.symbols
    if get_array_module(symbols) is not get_array_module(samples):
        raise ValueError(
            "reference and samples must be on the same device; move them "
            "together with Signal.to()."
        )
    if symbols.ndim != samples.ndim or symbols.shape[:-1] != samples.shape[:-1]:
        raise ValueError(
            f"reference symbols {symbols.shape} and samples {samples.shape} have "
            "different channels: (N,) goes with (N_s,), (C, N) with (C, N_s)."
        )


def _validate_field(name: str, value: Any) -> Any:
    """Validate and coerce one Signal field."""
    if name == "samples":
        return _validate_samples(value)
    if name == "symbol_rate" and value is None:
        return None
    if name in ("sampling_rate", "symbol_rate"):
        return require_finite(value, name, low=0.0)
    if name == "center_frequency":
        return require_finite(value, name, low=0.0, inclusive=True)
    if name == "domain":
        if not isinstance(value, str) or value.upper() not in _DOMAIN_NAMES:
            raise ValueError(f"domain must be 'DIG', 'RF' or 'OPT', got {value!r}.")
        return value.upper()
    if value is None:
        return None
    if name == "constellation":
        if not isinstance(value, _Constellation):
            raise TypeError(
                f"constellation must be a Constellation, got {type(value).__name__}."
            )
    elif name == "pulse":
        if not isinstance(value, _Pulse):
            raise TypeError(f"pulse must be a Pulse, got {type(value).__name__}.")
    elif name == "reference":
        if not isinstance(value, Reference):
            raise TypeError(
                f"reference must be a Reference, got {type(value).__name__}."
            )
    elif name == "frame":
        if not isinstance(value, _SingleCarrierFrame):
            raise TypeError(
                f"frame must be a SingleCarrierFrame, got {type(value).__name__}."
            )
    return value


# -----------------------------------------------------------------------------
# Display
# -----------------------------------------------------------------------------


def _format_si(value: float | None, unit: str = "Hz") -> str:
    """Format a numeric value into a human-readable string with SI prefixes.

    Automatically selects the appropriate SI prefix (e.g., k, M, G, m, u, n)
    based on the magnitude of the value. Supports a wide range from
    femto (10^-15) to Peta (10^15).

    Parameters
    ----------
    value : float or None
        The numeric value to format. If `None`, returns "None".
    unit : str, default "Hz"
        The unit suffix to append (e.g., 'Hz', 'Baud', 's', 'W').

    Returns
    -------
    str
        The formatted string (e.g., '10.00 MHz', '50.00 ns').
    """
    if value is None:
        return "None"

    if abs(value) == 0:
        return f"0.00 {unit}"

    # Standard SI prefixes
    si_units = {
        -5: "f",
        -4: "p",
        -3: "n",
        -2: "µ",
        -1: "m",
        0: "",
        1: "k",
        2: "M",
        3: "G",
        4: "T",
        5: "P",
    }

    rank = int(np.floor(np.log10(abs(value)) / 3))
    # clamp to supported range
    rank = max(min(si_units.keys()), min(rank, max(si_units.keys())))

    scaled = value / (1000.0**rank)
    return f"{scaled:.2f} {si_units[rank]}{unit}"
