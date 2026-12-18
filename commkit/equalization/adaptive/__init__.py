"""Adaptive equalizers: sequential (CPU Numba) and frequency-domain block (FDAF).

- Sequential: :func:`lms`, :func:`rls`, :func:`cma` and :func:`rde`.
- Frequency-domain block: :func:`block_lms`, :func:`block_cma` and
  :func:`block_rde`.
- Shared value and result types: :class:`EqualizerPilots`,
  :class:`EqualizerResult` and :class:`EqualizerState`.

Users import these names from :mod:`commkit.equalization`.
"""

lazy from ._block import block_cma, block_lms, block_rde
lazy from ._sequential import cma, lms, rde, rls
lazy from .pilots import EqualizerPilots
lazy from .result import EqualizerResult, EqualizerState

__all__ = [
    "EqualizerPilots",
    "EqualizerResult",
    "EqualizerState",
    "block_cma",
    "block_lms",
    "block_rde",
    "cma",
    "lms",
    "rde",
    "rls",
]
