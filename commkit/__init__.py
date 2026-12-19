"""Digital-communications research library for NumPy (CPU) and CuPy (GPU).

CommKit covers the signal chain of coherent and IM/DD links: waveform
generation (:mod:`commkit.core`, :mod:`commkit.mapping`), filters and
resampling (:mod:`commkit.filtering`, :mod:`commkit.multirate`,
:mod:`commkit.spectral`), channel impairments (:mod:`commkit.impairments`),
synchronization and carrier recovery (:mod:`commkit.timing`,
:mod:`commkit.frequency`, :mod:`commkit.recovery`), equalization
(:mod:`commkit.equalization`), channel coding (:mod:`commkit.coding`),
metrics (:mod:`commkit.metrics`), laser and phase characterization
(:mod:`commkit.analysis`) and plots of their results (:mod:`commkit.plotting`).

Data is an array or a :class:`Signal`, which carries the samples with their
properties (sampling and symbol rate), their description (constellation, pulse)
and the transmitted reference.  Algorithms are plain functions; a
modulation, a pulse or a sub-algorithm is described by a frozen value object
written in the call.  Every function runs on the device of its input.

The top level re-exports :class:`Signal`, :class:`Reference`,
:func:`generate`, :class:`SingleCarrierFrame`, :class:`Preamble`,
:class:`Constellation`, the pulses (:class:`RRC`, :class:`RC`,
:class:`Gaussian`, :class:`Rect`, :class:`SmoothRect`), :func:`save_npz`,
:func:`load_npz`, :func:`set_log_level` and :class:`PrecisionWarning`.  The
subpackages and modules are imported on first attribute access
(``commkit.plotting``, ...).

Importing commkit has no side effects: it does not configure logging or
Matplotlib, change warning filters, or touch the GPU.
"""

__version__ = "3.16.1"

# Imported lazily (PEP 810), so ``import commkit`` stays cheap and never loads
# NumPy, Matplotlib, SciPy, Numba, or CuPy until an attribute is accessed.
lazy from . import (
    analysis,
    backend,
    coding,
    core,
    equalization,
    filtering,
    frequency,
    impairments,
    io,
    logger,
    mapping,
    math,
    metrics,
    multirate,
    plotting,
    recovery,
    smoothing,
    spectral,
    timing,
)
lazy from .backend import PrecisionWarning
lazy from .core import (
    Preamble,
    Reference,
    Signal,
    SingleCarrierFrame,
    generate,
)
lazy from .filtering import RC, RRC, Gaussian, Rect, SmoothRect
lazy from .io import load_npz, save_npz
lazy from .logger import set_log_level
lazy from .mapping import Constellation

__all__ = [
    "Constellation",
    "Gaussian",
    "Preamble",
    "PrecisionWarning",
    "RC",
    "RRC",
    "Rect",
    "Reference",
    "Signal",
    "SingleCarrierFrame",
    "SmoothRect",
    "__version__",
    "analysis",
    "backend",
    "coding",
    "core",
    "equalization",
    "filtering",
    "frequency",
    "generate",
    "impairments",
    "io",
    "load_npz",
    "logger",
    "mapping",
    "math",
    "metrics",
    "multirate",
    "plotting",
    "recovery",
    "save_npz",
    "set_log_level",
    "smoothing",
    "spectral",
    "timing",
]
