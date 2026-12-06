"""Symbol mapping, demapping and constellations.

A modulation is described by a :class:`Constellation` (points, bit labels and
an optional shaping prior); every function here takes one, never a
``modulation`` string plus an ``order``:

- :class:`Constellation`: factories ``.qam`` / ``.psk`` / ``.pam``,
  ``.shaped()``, and the array-level ``map`` / ``demap`` / ``llr``.
- :func:`map_bits`, :func:`demap_symbols`, :func:`compute_llr`: the same
  operations as functions; demapping and LLRs also accept a Signal.
- :func:`maxwell_boltzmann`, :func:`optimal_nu`: probabilistic shaping.
- :func:`gray_code`, :func:`gray_to_binary`: Gray code sequences.

Constellations live on the host; operations run on the data's device.

The Signal-aware functions (:func:`map_bits`, :func:`demap_symbols`,
:func:`compute_llr`) are loaded on first access (PEP 562): they import
``commkit.core``, and :mod:`commkit.coding`, which sits below ``core``,
imports :class:`Constellation` from here.
"""

import importlib as _importlib
from typing import TYPE_CHECKING
from typing import Any as _Any

from .constellation import Constellation
from .gray import gray_code, gray_to_binary
from .shaping import maxwell_boltzmann, optimal_nu

if TYPE_CHECKING:
    from .bits import demap_symbols, map_bits
    from .llr import compute_llr

_LAZY_NAMES = {"demap_symbols": "bits", "map_bits": "bits", "compute_llr": "llr"}


def __getattr__(name: str) -> _Any:
    if name in _LAZY_NAMES:
        module = _importlib.import_module(f".{_LAZY_NAMES[name]}", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_NAMES))


__all__ = [
    "Constellation",
    "compute_llr",
    "demap_symbols",
    "gray_code",
    "gray_to_binary",
    "map_bits",
    "maxwell_boltzmann",
    "optimal_nu",
]
