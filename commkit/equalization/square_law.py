"""Field recovery after a square-law detector: Kramers-Kronig and SSBI cancellation.

:func:`correct_square_law` recovers the optical field of a self-coherent
single-sideband signal, a carrier plus a signal on one side of it, from its
detected intensity: exactly by the Kramers-Kronig relations
(:class:`KramersKronig`) or approximately by iterative cancellation of the
signal-signal beat interference (:class:`SSBICancellation`).
"""

from dataclasses import dataclass

from .. import _fft
from .._array import as_2d, require_int, restore_1d
from ..backend import dispatch
from ..core._signal_input import S, SignalInput
from ..logger import logger
from ..multirate import _resample_periodic

__all__ = ["KramersKronig", "SSBICancellation", "correct_square_law"]


@dataclass(frozen=True)
class KramersKronig:
    """Kramers-Kronig field reconstruction (Mecozzi et al.).

    The field ``E = A + s`` of a carrier ``A`` and a single-sideband signal
    ``s`` is minimum phase when it does not wind around the origin (``|s| <
    A`` always is enough).  Its logarithm is then analytic, so the phase is
    the Hilbert transform of ``ln|E| = ln(I)/2``, and the field follows
    from the intensity alone: ``E = sqrt(I) exp(j H{ln(I)/2})``.  Exact up
    to the aliasing of the logarithm, whose spectrum is wider than the
    signal's: the error falls with the carrier-to-signal power ratio and
    the oversampling.

    The intensity is band-limited to the signal's bandwidth ``±B``, so it
    can be interpolated exactly before the logarithm and the field brought
    back to the input's rate after it (both by Fourier interpolation over
    the record), which is how a receiver sampling at a few times ``B`` reaches
    the accuracy of a higher rate.

    Parameters
    ----------
    upsampling : int, default 1
        Interpolation factor of the intensity before the logarithm, at
        least 1.  For a Gaussian single sideband at a carrier-to-signal
        power ratio of 16 dB sampled at 4 times its bandwidth, the error
        is -38 dB without, -100 dB with ``upsampling=2`` and -188 dB (the
        float64 floor) with 4; at 12 dB, -29, -63 and -92 dB.
    """

    upsampling: int = 1

    def __post_init__(self) -> None:
        require_int(self.upsampling, "KramersKronig: upsampling", low=1)


@dataclass(frozen=True)
class SSBICancellation:
    """Iterative cancellation of the signal-signal beat interference.

    The intensity ``I = A² + 2 Re(A* s) + |s|²`` is linear in ``s`` but for
    the beat ``|s|²``.  Each iteration subtracts the previous estimate's
    beat and the carrier power ``A² = mean(I - |s|²)``, and rebuilds the
    single sideband from the real part, ``s = r + j H{r}``, ``r = (I - A² -
    |s|²) / (2A)``.  ``num_iterations=0`` is the plain linear receiver.
    It converges only well above the minimum-phase condition, where
    :class:`KramersKronig` is exact.

    Parameters
    ----------
    num_iterations : int, default 2
        Cancellation iterations, at least 0.
    """

    num_iterations: int = 2

    def __post_init__(self) -> None:
        require_int(self.num_iterations, "SSBICancellation: num_iterations", low=0)


def correct_square_law(
    samples: S,
    how: KramersKronig | SSBICancellation,
    *,
    sideband: str = "upper",
) -> S:
    """Recover a single-sideband optical field from its detected intensity.

    The input is the intensity ``I = |A + s|²`` of a carrier ``A`` and a
    signal ``s`` whose spectrum lies on one side of it, as
    :func:`~commkit.impairments.apply_photodetection` returns it (in the
    field's power units).  The output is the signal field ``s`` with the
    carrier removed (its mean over the record), still at its offset from the
    carrier: shift it to baseband with
    :func:`~commkit.spectral.shift_frequency` before the matched filter.

    Parameters
    ----------
    samples : array_like or Signal
        Real intensity, ``(N,)`` or ``(C, N)``, sampled above twice the
        signal's bandwidth ``B`` (the intensity's band is ``±B``).
        :class:`KramersKronig` takes the logarithm, whose spectrum is
        wider: give it ``upsampling`` rather than a higher input rate.
    how : KramersKronig or SSBICancellation
        The reconstruction.
    sideband : {"upper", "lower"}, default "upper"
        The side of the carrier the signal lies on.

    Returns
    -------
    ndarray or Signal
        The complex signal field, in the input's precision (``complex64``
        for ``float32``), on its device; a Signal keeps its properties and
        reference.

    Raises
    ------
    TypeError
        If the input is complex or ``how`` is not one of the methods.
    ValueError
        If ``sideband`` is not ``"upper"`` or ``"lower"``, or a channel's
        mean intensity is not positive.

    Notes
    -----
    Noise can make the intensity negative where the field nears zero; the
    logarithm then takes a floor of ``10^-12`` times the mean intensity, a
    point where the reconstruction fails in any case.  If
    :class:`SSBICancellation` diverges (the estimated carrier power becomes
    non-positive), it logs a warning and returns ``NaN`` on that channel.
    The Hilbert transform is circular over the record.

    References
    ----------
    .. [1] A. Mecozzi, C. Antonelli and M. Shtaif, "Kramers-Kronig coherent
       receiver," Optica 3(11), 1220-1227 (2016).
    """
    name = "correct_square_law()"
    if not isinstance(how, KramersKronig | SSBICancellation):
        raise TypeError(
            f"{name}: how must be KramersKronig or SSBICancellation, got "
            f"{type(how).__name__}."
        )
    if sideband not in ("upper", "lower"):
        raise ValueError(
            f"{name}: sideband must be 'upper' or 'lower', got {sideband!r}."
        )
    inp = SignalInput(samples, name)
    x, xp, sp = dispatch(inp.samples)
    if x.dtype.kind == "c":
        raise TypeError(f"{name}: needs the real intensity, got complex samples.")
    if x.dtype.kind != "f":
        x = x.astype(xp.float64)
    x, was_1d = as_2d(x, name="samples")
    mean = xp.mean(x, axis=-1, keepdims=True)
    if not bool(xp.all(mean > 0)):
        raise ValueError(f"{name}: needs a positive mean intensity on every channel.")
    # The one-sided spectrum of an upper sideband; a lower one is its
    # conjugate, so it takes the conjugate Hilbert pair.
    sign = 1.0 if sideband == "upper" else -1.0
    if isinstance(how, KramersKronig):
        up = how.upsampling
        # The intensity is band-limited but its logarithm is not: Fourier
        # interpolation (circular, one period) before the log keeps its
        # spectrum from aliasing, and the field returns to the input's band.
        dense = _resample_periodic(x, up, 1, sp, name) if up > 1 else x
        floor = 1e-12 * mean
        log_amplitude = 0.5 * xp.log(xp.maximum(dense, floor))
        phase = sign * _fft.analytic_signal(log_amplitude).imag
        field = xp.exp(log_amplitude + 1j * phase)
        if up > 1:
            field = _resample_periodic(field, 1, up, sp, name)
        out = field - xp.mean(field, axis=-1, keepdims=True)
    else:
        diverged = xp.zeros((), dtype=bool)
        out = xp.zeros(x.shape, dtype=xp.result_type(x.dtype, xp.complex64))
        for _ in range(how.num_iterations + 1):
            beat = out.real**2 + out.imag**2
            carrier_power = xp.mean(x - beat, axis=-1, keepdims=True)
            diverged = diverged | xp.any(carrier_power <= 0)
            # Replace non-positive power with NaN (Python float preserves float32)
            # so sqrt does not emit a RuntimeWarning and healthy channels survive.
            carrier = xp.sqrt(xp.where(carrier_power > 0, carrier_power, xp.nan))
            r = (x - carrier**2 - beat) / (2 * carrier)
            out = _fft.analytic_signal(r)
            if sign < 0:
                out = xp.conj(out)
        if bool(diverged):
            logger.warning(
                "%s: SSBICancellation diverged (estimated carrier power became "
                "non-positive on a channel); use a higher carrier-to-signal "
                "power ratio or KramersKronig.",
                name,
            )
    logger.info(
        "Square-law correction (%s, %s sideband).", type(how).__name__, sideband
    )
    return inp.wrap(restore_1d(was_1d, out))
