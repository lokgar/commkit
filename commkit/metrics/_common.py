"""Input resolution and logging shared by the metrics (private).

The reference, constellation and data-aided gain lookups, the warning on a
rotation against the reference, and the per-channel log lines of
:mod:`commkit.metrics.quality`, :mod:`commkit.metrics.error_rates` and
:mod:`commkit.metrics.information`.
"""

import functools
import logging
import math
from typing import Any

import numpy as np

from .._array import require_int
from ..backend import ArrayType, to_device
from ..core._signal_input import SignalInput, reference_of
from ..core.signal import Reference
from ..logger import logger
from ..mapping import Constellation
from ..math import _data_aided_gain


def _log_per_channel(
    label: str, fmt: str, *arrays: ArrayType, extra: tuple[Any, ...] = ()
) -> None:
    """Log one INFO line with every channel's values, after one D2H per array.

    The line reads ``"<label>: ch0 <fmt % values>, ch1 ..."``, where
    ``values`` are each array's per-channel scalar (Python ``int`` for integer
    dtypes, ``float`` otherwise) followed by ``extra``, constants such as a
    fixed symbol or bit count.  No device transfer happens at all when INFO
    logging is disabled.
    """
    if not logger.isEnabledFor(logging.INFO):
        return
    arrays_np = [to_device(a, "cpu") for a in arrays]
    parts = []
    for ch in range(arrays_np[0].shape[0]):
        values = [
            int(a[ch]) if np.issubdtype(a.dtype, np.integer) else float(a[ch])
            for a in arrays_np
        ]
        parts.append(f"ch{ch} " + fmt % (*values, *extra))
    logger.info("%s: %s", label, ", ".join(parts))


# A common rotation against the reference beyond this (and significant) warns.
_ROTATION_LIMIT = math.pi / 8
# Standard deviations of the angle's noise a flagged rotation must exceed.
_ROTATION_SIGNIFICANCE = 5.0
# N rho^2 a flagged channel must exceed: noise alone has N rho^2 ~ Exp(1)
# (complex) or chi^2_1 (real), beyond 30 with probability below 1e-7.
_SIGNAL_PRESENT = 30.0


def _correlation(rx: ArrayType, tx: ArrayType, xp: Any) -> ArrayType:
    """``<r s*>`` per channel, ``(..., 1)`` complex128 on the device."""
    return xp.mean(rx * xp.conj(tx), axis=-1, keepdims=True, dtype=xp.complex128)


def _warn_if_rotated(
    rx: ArrayType,
    xp: Any,
    name: str,
    correlation: ArrayType,
    tx_power: ArrayType,
) -> None:
    """Log a WARNING for channels whose symbols are rotated against the reference.

    The data-aided metrics fit only the magnitude of the gain, so a common
    rotation ``θ = arg <r s*>`` counts as error and caps the SNR at
    ``-10 log10(2 - 2 cos θ)`` dB: -3.01 dB at 90°, a reading easily taken
    for noise.  ``θ`` is flagged beyond ``π/8`` when it is also significant.
    With ``ρ² = |<r s*>|² / (<|r|²> <|s|²>)``, the reference must be present
    in the symbols, ``N ρ² > 30`` (noise alone has ``N ρ² ~ Exp(1)``, the
    angle of its correlation is uniform and would often pass the next test,
    whose deviation is estimated from that same correlation), and ``θ`` must
    exceed 5 standard deviations of its noise, ``sqrt((1/ρ² - 1) / 2N)``
    with ``1/ρ² - 1`` the noise-to-signal ratio left after a complex gain
    fit.  ``correlation`` and ``tx_power`` are ``<r s*>`` and ``<|s|²>``,
    ``(..., 1)``.  One reduction and one small host transfer; none when
    WARNING logging is off.
    """
    if not logger.isEnabledFor(logging.WARNING):
        return
    rx_power = xp.mean(xp.abs(rx) ** 2, axis=-1, keepdims=True, dtype=xp.float64)
    theta = xp.angle(correlation)
    # NaN for a channel without power on either side: never flagged.
    with np.errstate(divide="ignore", invalid="ignore"):
        rho2 = xp.abs(correlation) ** 2 / (rx_power * tx_power)
        angle_var = (1.0 / rho2 - 1.0) / (2.0 * rx.shape[-1])
    present = rho2 * rx.shape[-1] > _SIGNAL_PRESENT
    flagged = (
        present
        & (xp.abs(theta) > _ROTATION_LIMIT)
        & (theta**2 > _ROTATION_SIGNIFICANCE**2 * angle_var)
    )
    degrees = to_device(xp.where(flagged, xp.rad2deg(theta), xp.nan), "cpu")
    degrees = degrees.reshape(-1)
    if not np.any(np.isfinite(degrees)):
        return
    if rx.ndim == 1:
        where = f"{degrees[0]:.1f}°"
    else:
        where = ", ".join(
            f"ch{ch} {d:.1f}°" for ch, d in enumerate(degrees) if np.isfinite(d)
        )
    logger.warning(
        "%s: the symbols are rotated against the reference (%s).  The rotation "
        "counts as error and caps the SNR at -10 log10(2 - 2 cos θ) dB (-3.01 dB "
        "at 90°): correct the carrier phase or its ambiguity, or check the "
        "alignment with the reference.",
        name,
        where,
    )


# -----------------------------------------------------------------------------
# Input resolution shared by the metrics
# -----------------------------------------------------------------------------


def _reference(
    inp: SignalInput[Any], reference: Any, field: str, name: str, hint: str = ""
) -> Any:
    """The explicit reference, else the Signal's ``reference.<field>``."""
    if reference is not None:
        return reference
    ref = inp.reference()
    value = None if ref is None else getattr(ref, field)
    if value is None:
        raise ValueError(
            f"{name} needs reference {field}: pass reference= or a Signal whose "
            f"reference has {field}{hint}."
        )
    return value


def _decoded(bits: Any, reference: Any, name: str) -> tuple[Any, Any, Any] | None:
    """For a :class:`~commkit.coding.DecodeResult`: its bits, the reference's
    information bits and the reference's code (``None`` for an array
    reference); ``None`` for any other ``bits``."""
    from ..coding import DecodeResult

    if not isinstance(bits, DecodeResult):
        return None
    ref = reference_of(reference)
    if isinstance(ref, Reference):
        info = ref.info_bits if ref.info_bits is not None else ref.bits
        if info is None:
            raise ValueError(f"{name}: the reference has no bits.")
        return bits.bits, info, ref.code
    if ref is None:
        raise ValueError(
            f"{name}: a DecodeResult needs the transmitted Signal, its Reference "
            "or the information bits as reference."
        )
    return bits.bits, ref, None


@functools.lru_cache(maxsize=64)
def _min_distance(constellation: Constellation) -> float:
    """Smallest distance between two points, in rows of 256 (host)."""
    p = constellation.points.astype(np.complex128)
    best = np.inf
    for i in range(0, p.size, 256):
        d = np.abs(p[i : i + 256, None] - p[None, :])
        d[d == 0.0] = np.inf  # each point against itself
        best = min(best, float(d.min()))
    return best


def _require_points(
    tx: ArrayType,
    constellation: Constellation,
    xp: Any,
    name: str,
    decisions: ArrayType | None = None,
) -> None:
    """Raise unless every reference symbol is a point of ``constellation``.

    A reference left on another constellation (samples remapped, a unipolar
    set shifted to bipolar, but the reference kept) would be decided as the
    wrong points and inflate the SER and EVM.  The tolerance, a quarter of
    the minimum distance between points, keeps each reference symbol well
    inside its own decision region: rounding and a reference rescaled to its
    measured power pass, a remapping fails.  ``decisions``
    (``constellation._nearest(tx)``) are reused when the caller has them.
    One pass over the reference and one host sync.
    """
    real = np.result_type(tx.real.dtype, np.float32)
    points = constellation.points
    dtype = np.result_type(real, np.complex64) if np.iscomplexobj(points) else real
    pts = xp.asarray(points.astype(dtype))
    if decisions is None:
        decisions = constellation._nearest(tx.reshape(-1)).reshape(tx.shape)
    worst = float(xp.max(xp.abs(tx - pts[decisions]))) if tx.size else 0.0
    if worst > 0.25 * _min_distance(constellation):
        raise ValueError(
            f"{name}: the reference symbols are not points of the decision "
            f"constellation (up to {worst:.3g} away); remap the reference with "
            "the samples, or pass the constellation they were drawn from."
        )


def _paired(
    rx: ArrayType, reference: Any, xp: Any, name: str
) -> tuple[ArrayType, ArrayType]:
    """Move the reference to ``rx``'s device and precision.

    The precision is matched when both are floating point, so a complex128
    reference does not promote complex64 data.  The shapes must agree.
    """
    ref = to_device(reference, "cpu" if xp is np else "gpu")
    if rx.shape != ref.shape:
        raise ValueError(
            f"{name}: shape mismatch: received {rx.shape} != reference {ref.shape}."
        )
    if ref.dtype.kind in "fc" and rx.dtype.kind in "fc":
        base = np.complex64 if ref.dtype.kind == "c" else np.float32
        ref = ref.astype(np.result_type(base, rx.real.dtype), copy=False)
    return rx, ref


def _reference_scaled(
    inp: SignalInput[Any], rx: ArrayType, xp: Any, name: str, num_skip: int
) -> ArrayType:
    """Divide a Signal's symbols by their data-aided gain.

    The gain is estimated against the reference symbols after the first
    ``num_skip``, warning on a rotation against them.  Arrays and Signals
    without a reference are returned as given.
    """
    reference = inp.reference_symbols()
    if reference is None:
        return rx
    _, ref = _paired(rx, reference, xp, name)
    measured, ref = _skip(rx, num_skip, name), _skip(ref, num_skip, name)
    corr = _correlation(measured, ref, xp)
    ref_pwr = xp.mean(xp.abs(ref) ** 2, axis=-1, keepdims=True, dtype=xp.float64)
    _warn_if_rotated(measured, xp, name, corr, ref_pwr)
    return rx / _data_aided_gain(measured, ref, xp, ref_pwr, correlation=corr)


def _skip(x: ArrayType, n: int, name: str) -> ArrayType:
    """Drop the first ``n`` entries of the last axis; nothing left raises."""
    n = require_int(n, f"{name}: num_skip_symbols", low=0)
    x = x[..., n:]
    if x.shape[-1] == 0:
        raise ValueError(f"{name}: nothing to measure (no symbols after skipping).")
    return x
