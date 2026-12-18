"""Signal storage: :func:`save_npz` and :func:`load_npz`.

A Signal is stored as a NumPy ``.npz`` archive with these entries:

``samples``
    The samples (always present).
``reference_symbols``, ``reference_bits``
    The reference (omitted without one; bits omitted when ``None``).
``reference_info_bits``, ``reference_code_block``
    The reference's source bits and ``(n, k)`` (omitted when ``info_bits``
    is ``bits``, as for an uncoded payload).
``reference_code.*``
    The array fields of the reference's ``code``, which is in
    ``__metadata__`` as its class name and fields.
``constellation_points``, ``constellation_bit_labels``, ``constellation_pmf``
    The constellation (omitted when ``None``; the pmf only when shaped).
``__metadata__``
    A 0-d unicode array holding a JSON string with the rates, the center
    frequency, the constellation family and the pulse (type name and fields).
``__frame_metadata__``
    A 0-d unicode array holding a JSON string with the fields of the
    Signal's frame (omitted without a frame).
``frame_payload_symbols``, ``frame_payload_bits``
    The frame's generated payload (omitted without a frame).
``frame_pilot_symbols``, ``frame_pilot_bits``
    The frame's pilots (omitted without a frame, or without pilots).
``frame_payload_info_bits``, ``frame_payload_reference_code.*``
    The payload's source bits, for a coded or shaped payload, and the
    arrays of the code between them when it is not the ``payload_code``
    (the matcher of a shaped payload without one).
``frame_payload_constellation_*``, ``frame_pilot_constellation_*``
    The frame's constellations, stored as the Signal's.
``frame_payload_code.*``
    The array fields of the frame's ``payload_code`` (an LDPC code's
    parity checks, a polar code's information positions, ...), named by
    their dotted path in the code; the code itself is in ``__frame_metadata__`` as
    its class name and fields.

The archive contains only numeric and unicode arrays, so it is read with
``allow_pickle=False``: loading a file never executes code from it.  Code
objects are rebuilt only from the classes of :mod:`commkit.coding`, by
calling their constructors with the stored fields.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import backend as _backend
from . import core as _core
from .backend import require_device
from .core import Reference, Signal
from .logger import logger
from .mapping.constellation import Constellation
lazy from . import coding as _coding
lazy from . import filtering as _filtering
lazy from .coding.base import _CODECS

__all__ = ["load_npz", "save_npz"]

# -----------------------------------------------------------------------------
# Internal constants
# -----------------------------------------------------------------------------

# Scalar metadata fields round-tripped through JSON.
_META_FIELDS: tuple[str, ...] = (
    "sampling_rate",
    "symbol_rate",
    "center_frequency",
    "domain",
)

# Archive layout version, stored in the metadata: a newer archive is refused
# rather than misread.  Archives without it predate 3.12 and read as 0.
_FORMAT_VERSION = 1

# Pulse classes that may be reconstructed from an archive.
_PULSE_TYPES: tuple[str, ...] = ("RRC", "RC", "Gaussian", "Rect", "SmoothRect")


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------


def save_npz(
    signal: Signal,
    path: str | Path,
    *,
    compressed: bool = True,
) -> None:
    """Save a :class:`Signal` to a NumPy archive (``.npz``).

    The layout is described in the module docstring of :mod:`commkit.io`.
    Samples on the GPU are copied to the host first.

    Parameters
    ----------
    signal : Signal
        The signal to persist.
    path : str or Path
        Destination path; ``.npz`` is appended when missing.
    compressed : bool, default True
        Write with ``savez_compressed`` (zlib).  ``False`` writes
        uncompressed with ``savez``: faster, but a larger file.

    Raises
    ------
    TypeError
        If ``signal`` is not a Signal.
    ValueError
        If a code holds a field that cannot be stored.

    Notes
    -----
    When the Signal has a ``frame`` (one built by
    :meth:`SingleCarrierFrame.to_signal`), the frame is stored too
    (``__frame_metadata__``, ``frame_payload_symbols``, ...).
    :func:`load_npz` rebuilds it, so ``estimate_timing``, ``extract_payload``
    and the frame-aware equalizer steps work on a loaded Signal as on a
    freshly generated one.  A ``payload_code`` (FEC code, distribution
    matcher or their composition) and a reference's ``code`` are stored as
    their class and fields, so the loaded Signal decodes as the original.

    Examples
    --------
    >>> save_npz(sig, "capture.npz")
    >>> save_npz(sig, "capture", compressed=False)
    """
    if not isinstance(signal, Signal):
        raise TypeError(
            f"save_npz(): signal must be a Signal, got {type(signal).__name__}."
        )
    path = _npz_path(path)

    # -------------------------------------------------------------------------
    # Collect arrays
    # -------------------------------------------------------------------------
    arrays: dict[str, Any] = {"samples": _backend._to_host(signal.samples)}

    meta: dict[str, Any] = {f: getattr(signal, f) for f in _META_FIELDS}
    meta["format_version"] = _FORMAT_VERSION

    ref = signal.reference
    if ref is not None:
        arrays["reference_symbols"] = _backend._to_host(ref.symbols)
        if ref.bits is not None:
            arrays["reference_bits"] = _backend._to_host(ref.bits)
        if ref.bits is not None and not ref._uncoded:
            arrays["reference_info_bits"] = _backend._to_host(ref.info_bits)
            arrays["reference_code_block"] = np.asarray(ref.code_block, np.int64)
        meta["reference_code"] = _put_code(ref.code, "reference_code", arrays)

    _put_constellation(signal.constellation, "constellation", arrays, meta)

    pulse = signal.pulse
    meta["pulse"] = (
        None
        if pulse is None
        else {"type": type(pulse).__name__, **dataclasses.asdict(pulse)}
    )

    # -------------------------------------------------------------------------
    # Serialize originating SingleCarrierFrame (if present)
    # -------------------------------------------------------------------------
    # The frame holds the complete transmit-side description (structure map,
    # pilot masks, preamble sequence, generated payload/pilot symbols).
    # Saving it ensures that correct_timing() and pilot extraction all work
    # after a save/load round-trip without requiring the caller to keep a
    # reference to the original frame object.
    frame = signal.frame
    if frame is not None:
        # All public fields are JSON-serializable primitives; the nested
        # Preamble dataclass becomes a dict.
        # _frame_type stores the class name so load_npz can reconstruct the
        # correct type when multiple frame classes exist (SingleCarrierFrame,
        # future OFDMFrame, etc.) without hardcoding the class.
        frame_dict = _init_fields(frame)
        for name in ("payload_constellation", "pilot_constellation"):
            _put_constellation(
                frame_dict.pop(name), f"frame_{name}", arrays, frame_dict
            )
        if frame_dict.get("preamble") is not None:
            frame_dict["preamble"] = _init_fields(frame_dict["preamble"])
        frame_dict["payload_code"] = _put_code(
            frame_dict["payload_code"], "frame_payload_code", arrays
        )
        frame_dict["_frame_type"] = type(frame).__name__

        # The generated payload and pilots from the frame's cache, which the
        # fields above do not include: the payload symbols and both bit
        # streams, and the code between them (the payload_code, or the
        # matcher of a shaped payload without one).
        payload = frame._payload_reference()
        arrays["frame_payload_symbols"] = payload.symbols
        arrays["frame_payload_bits"] = payload.bits
        if payload.code is not None:
            arrays["frame_payload_info_bits"] = payload.info_bits
            frame_dict["_payload_reference_code"] = (
                "payload_code"
                if payload.code is frame.payload_code
                else _put_code(payload.code, "frame_payload_reference_code", arrays)
            )
        if frame.pilot_symbols is not None:
            arrays["frame_pilot_symbols"] = frame.pilot_symbols
            arrays["frame_pilot_bits"] = frame.pilot_bits
        arrays["__frame_metadata__"] = _json_array(frame_dict)

    # -------------------------------------------------------------------------
    # Build metadata dict and serialize to JSON
    # -------------------------------------------------------------------------
    arrays["__metadata__"] = _json_array(meta)

    # -------------------------------------------------------------------------
    # Write
    # -------------------------------------------------------------------------
    # Through a file object: given a path, NumPy appends ".npz" to any other
    # spelling of the suffix (".NPZ").
    with open(path, "wb") as f:
        if compressed:
            np.savez_compressed(f, **arrays)
        else:
            np.savez(f, **arrays)
    logger.info("Saved Signal %s to %s.", signal.samples.shape, path)


def _npz_path(path: str | Path) -> Path:
    """``path`` with ``.npz`` appended unless it has that suffix (any case)."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        path = path.with_name(path.name + ".npz")
    return path


def _put_constellation(
    c: Any, key: str, arrays: dict[str, Any], meta: dict[str, Any]
) -> None:
    """Store constellation ``c`` (or ``None``) under ``key``."""
    meta[f"{key}_family"] = None if c is None else c.family
    if c is not None:
        arrays[f"{key}_points"] = c.points
        arrays[f"{key}_bit_labels"] = c.bit_labels
        if c.pmf is not None:
            arrays[f"{key}_pmf"] = c.pmf


def _get_constellation(key: str, data: Any, meta: dict[str, Any]) -> Any:
    """The constellation stored under ``key``, or ``None``."""

    if f"{key}_points" not in data:
        return None
    return Constellation(
        data[f"{key}_points"],
        bit_labels=data[f"{key}_bit_labels"],
        pmf=data[f"{key}_pmf"] if f"{key}_pmf" in data else None,
        family=meta[f"{key}_family"],
    )


def _code_class(name: str) -> type | None:
    """Resolve a stored code class by name, loading only its coding module."""
    for cls in _CODECS:
        if cls.__name__ == name:
            return cls
    if name in _coding.__all__:
        cls = getattr(_coding, name)
        if isinstance(cls, type) and (cls in _CODECS or cls is _coding.Interleaver):
            return cls
    # _Repeat is private in coding.product and appears in Concatenated.ieee_802_3dj.
    if name == "_Repeat":
        _ = _coding.Concatenated
        for cls in _CODECS:
            if cls.__name__ == name:
                return cls
    return None


def _put_code(value: Any, key: str, arrays: dict[str, Any]) -> Any:
    """``value``, a code object or one of its fields, as JSON.

    Arrays go to ``arrays`` under ``key`` extended by the field path
    (``frame_payload_code.code.checks``);
    a code becomes ``{"type": class name, "fields": ...}``.
    """

    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return {
            "tuple": [_put_code(v, f"{key}.{i}", arrays) for i, v in enumerate(value)]
        }
    if isinstance(value, np.ndarray):
        arrays[key] = value
        return {"array": key}
    if isinstance(value, Constellation):
        meta: dict[str, Any] = {}
        _put_constellation(value, key, arrays, meta)
        return {"constellation": key, "family": meta[f"{key}_family"]}
    name = type(value).__name__
    if _code_class(name) is type(value):
        fields = {
            f: _put_code(v, f"{key}.{f}", arrays)
            for f, v in _init_fields(value).items()
        }
        return {"type": name, "fields": fields}
    raise ValueError(f"save_npz(): cannot store a {name} in a code.")


def _get_code(value: Any, data: Any, path: Path) -> Any:
    """The code object (or field) that :func:`_put_code` stored as ``value``."""
    if not isinstance(value, dict):
        return value
    if "tuple" in value:
        return tuple(_get_code(v, data, path) for v in value["tuple"])
    if "array" in value:
        return data[value["array"]]
    if "constellation" in value:
        key = value["constellation"]
        return _get_constellation(key, data, {f"{key}_family": value["family"]})
    cls = _code_class(value["type"])
    if cls is None:
        raise ValueError(f"Unknown code type {value['type']!r} in {path}.")
    return cls(**{f: _get_code(v, data, path) for f, v in value["fields"].items()})


def _init_fields(obj: Any) -> dict[str, Any]:
    """The constructor arguments of a dataclass instance (no derived fields)."""
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj) if f.init}


def load_npz(
    path: str | Path,
    *,
    device: str = "cpu",
) -> Signal:
    """Load a :class:`Signal` from a ``.npz`` archive written by :func:`save_npz`.

    Parameters
    ----------
    path : str or Path
        Path to the archive; ``.npz`` is appended when missing.
    device : {"cpu", "gpu"}, default "cpu"
        Device of the loaded Signal's arrays.

    Returns
    -------
    Signal
        The stored samples (in their stored dtype), properties, constellation,
        pulse, reference and frame.

    Raises
    ------
    ValueError
        On an unknown device, pulse type, frame type or code type, a file
        that is not a Signal archive or misses an entry, an archive written
        by a newer commkit (a higher ``format_version``), or one whose
        metadata is not JSON (written by commkit < 2.0, which pickled it).

    Notes
    -----
    If the archive contains ``__frame_metadata__``, the frame is rebuilt
    (its class named by the ``_frame_type`` key of the metadata) with its
    stored payload and pilots, and attached as ``sig.frame``.

    Examples
    --------
    >>> sig = load_npz("capture.npz")                   # on the CPU
    >>> sig_gpu = load_npz("capture.npz", device="gpu")
    """

    device = require_device(device, "load_npz()")
    path = _npz_path(path)

    # Metadata is stored as plain unicode arrays, so pickle is never needed:
    # loading an untrusted archive cannot execute code.
    with np.load(path, allow_pickle=False) as data:
        if "__metadata__" not in data or "samples" not in data:
            raise ValueError(f"{path} is not a Signal archive written by save_npz().")
        try:
            sig = _read_signal(data, path)
        except KeyError as exc:
            raise ValueError(
                f"{path} is incomplete or malformed: missing {exc.args[0]!r}."
            ) from exc
    logger.info("Loaded Signal %s from %s, on %s.", sig.samples.shape, path, device)
    return sig.to(device)


def _read_signal(data: Any, path: Path) -> Signal:
    """The host Signal stored in the open archive ``data``."""
    # -------------------------------------------------------------------------
    # Parse JSON metadata
    # -------------------------------------------------------------------------
    meta: dict[str, Any] = _read_json(data, "__metadata__")
    version = meta.get("format_version", 0)  # archives before 3.12 have none
    if not isinstance(version, int) or version > _FORMAT_VERSION:
        raise ValueError(
            f"{path} has archive format {version!r}; this commkit reads up to "
            f"{_FORMAT_VERSION}.  Update commkit."
        )

    # Build Signal constructor kwargs
    # -------------------------------------------------------------------------

    kwargs: dict[str, Any] = {f: meta[f] for f in _META_FIELDS}
    kwargs["samples"] = data["samples"]

    if "reference_symbols" in data:
        coded = "reference_info_bits" in data
        kwargs["reference"] = Reference(
            symbols=data["reference_symbols"],
            bits=data["reference_bits"] if "reference_bits" in data else None,
            info_bits=data["reference_info_bits"] if coded else None,
            code_block=(
                (
                    int(data["reference_code_block"][0]),
                    int(data["reference_code_block"][1]),
                )
                if coded
                else None
            ),
            code=_get_code(meta["reference_code"], data, path),
        )
    kwargs["constellation"] = _get_constellation("constellation", data, meta)
    if meta["pulse"] is not None:
        pulse_fields = dict(meta["pulse"])
        pulse_type = pulse_fields.pop("type")
        if pulse_type not in _PULSE_TYPES:
            raise ValueError(f"Unknown pulse type {pulse_type!r} in {path}.")
        kwargs["pulse"] = getattr(_filtering, pulse_type)(**pulse_fields)

    # 1.x archives may hold resolved_symbols/resolved_bits caches; they are
    # derived data and not restored.
    sig = Signal(**kwargs)

    # -------------------------------------------------------------------------
    # Reconstruct originating frame (if serialized)
    # -------------------------------------------------------------------------
    if "__frame_metadata__" in data:
        frame_dict = _read_json(data, "__frame_metadata__")
        frame_type_name = frame_dict.pop("_frame_type", "SingleCarrierFrame")
        if frame_type_name != "SingleCarrierFrame":
            raise ValueError(
                f"Cannot reconstruct frame of type {frame_type_name!r} in {path}: "
                "only SingleCarrierFrame is stored."
            )
        if "pilot_seed" in frame_dict:  # files written before 3.8
            frame_dict["pilot_rng"] = frame_dict.pop("pilot_seed")
        for name in ("payload_constellation", "pilot_constellation"):
            frame_dict[name] = _get_constellation(f"frame_{name}", data, frame_dict)
            frame_dict.pop(f"frame_{name}_family")
        if frame_dict.get("preamble") is not None:
            frame_dict["preamble"] = _core.Preamble(**frame_dict["preamble"])
        frame_dict["payload_code"] = _get_code(frame_dict["payload_code"], data, path)
        reference_code = frame_dict.pop("_payload_reference_code", None)
        frame = _core.SingleCarrierFrame(**frame_dict)
        # The stored payload and pilots, not generated again.
        coded = "frame_payload_info_bits" in data
        pilots = "frame_pilot_symbols" in data
        frame = frame._with_stored(
            payload_symbols=data["frame_payload_symbols"],
            payload_bits=data["frame_payload_bits"],
            payload_info_bits=data["frame_payload_info_bits"] if coded else None,
            payload_reference_code=(
                frame.payload_code
                if reference_code == "payload_code"
                else _get_code(reference_code, data, path)
            )
            if coded
            else None,
            pilot_symbols=data["frame_pilot_symbols"] if pilots else None,
            pilot_bits=data["frame_pilot_bits"] if pilots else None,
        )
        sig = sig.replace(frame=frame)
    return sig


# -----------------------------------------------------------------------------
# JSON metadata helpers
# -----------------------------------------------------------------------------


def _json_array(obj: dict[str, Any]) -> np.ndarray:
    """A 0-d unicode array holding ``obj`` as JSON (no pickling needed).

    NumPy scalars (``np.float64``, ...) are stored as Python values; any other
    non-JSON value raises ``TypeError``.
    """

    def scalar(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot store {type(value).__name__} in npz metadata.")

    return np.array(json.dumps(obj, default=scalar))


def _read_json(data: Any, key: str) -> dict[str, Any]:
    try:
        loaded: dict[str, Any] = json.loads(str(data[key]))
        return loaded
    except ValueError as exc:
        raise ValueError(
            f"{key!r} in this archive is not JSON. It was probably written by "
            "commkit < 2.0, which stored YAML in a pickled object array; such "
            "files are not loaded because unpickling can execute code."
        ) from exc
