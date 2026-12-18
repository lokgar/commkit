"""Error rates that carry their counts and show an instrument readout (private).

:class:`ErrorRate` (a ``float``) and :class:`ErrorRates` (a float64
``ndarray``) are what :func:`commkit.metrics.ber`, ``ser`` and ``fer`` and
the rates of :class:`commkit.coding.ErrorRateCurve` return: plain numbers in
arithmetic, which also keep the error and total counts they are the exact
ratio of and display as a bit error rate tester does, in powers of ten with
the counts (``BER 2.4 × 10⁻³ (336 of 140,000 bits)``), whatever the log
level.  An error rate rests on few errors and spans decades, so the counts
carry its precision, not the rate's digits.  Here, in the private layer,
because ``coding`` sits below ``metrics``.
"""

from typing import Any, cast

import numpy as np

__all__ = ["ErrorRate", "ErrorRates"]

_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _power_of_ten(rate: float) -> str:
    """``rate`` as ``m × 10ⁿ``, ``m`` to at most five significant digits
    with trailing zeros dropped (exact when the ratio is short)."""
    mantissa, exponent = f"{rate:.4e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    n = int(exponent)
    return mantissa if n == 0 else f"{mantissa} × 10{str(n).translate(_SUPERSCRIPT)}"


def _error_rate_text(errors: int, total: int, unit: str) -> str:
    """The readout of an error rate without its label.

    ``"3.3333 × 10⁻⁴ (1 of 3,000 bits)"``; a record without errors reads
    ``0`` with its resolution ``1/total``, since a short record cannot show a
    rate below it.
    """
    if errors == 0:
        return f"0 (0 of {total:,} {unit}; resolution {_power_of_ten(1 / total)})"
    return f"{_power_of_ten(errors / total)} ({errors:,} of {total:,} {unit})"


class ErrorRate(float):
    """An error rate: a ``float`` that keeps its counts.

    ``errors / total`` in float64, exactly as a plain float in arithmetic,
    comparisons and format specs (``f"{r:.2e}"``).  Printed, displayed in a
    notebook or put in an f-string without a spec, it reads as an
    instrument does: ``BER 2.4 × 10⁻³ (336 of 140,000 bits)``.

    Attributes
    ----------
    errors : int
        Bits, symbols or blocks in error.
    total : int
        Bits, symbols or blocks compared.
    unit : str
        What is counted: ``"bits"``, ``"symbols"`` or ``"blocks"``.
    label : str
        The rate's name in the readout: ``"BER"``, ``"post-FEC BER"``,
        ``"SER"``, ``"FER"``.
    """

    errors: int
    total: int
    unit: str
    label: str

    def __new__(cls, errors: int, total: int, unit: str, label: str) -> ErrorRate:
        out = super().__new__(cls, errors / total)
        out.errors, out.total, out.unit, out.label = (
            int(errors),
            int(total),
            unit,
            label,
        )
        return out

    def __repr__(self) -> str:
        return f"{self.label} {_error_rate_text(self.errors, self.total, self.unit)}"

    __str__ = __repr__

    def __reduce__(self) -> tuple[Any, ...]:
        return ErrorRate, (self.errors, self.total, self.unit, self.label)


class ErrorRates(np.ndarray):
    """Error rates of several channels or points: a float64 ``ndarray`` that
    keeps its counts.

    Arithmetic, reductions and slices give plain ``ndarray``; an integer
    index gives the entry's :class:`ErrorRate`.  Printed or displayed, it
    lists the readout of every entry under its name (``ch0``, ``ch1`` for
    channels, the Es/N0 of a curve's points).

    Attributes
    ----------
    errors : numpy.ndarray
        Counts in error, int64, the shape of the rates.
    total : numpy.ndarray
        Counts compared, int64, the shape of the rates.
    unit : str
        What is counted: ``"bits"``, ``"symbols"`` or ``"blocks"``.
    label : str
        The rates' name in the readout.
    names : tuple of str
        The name of each entry in the readout.
    """

    errors: np.ndarray
    total: np.ndarray
    unit: str
    label: str
    names: tuple[str, ...]

    def __new__(
        cls,
        errors: Any,
        total: Any,
        unit: str,
        label: str,
        names: tuple[str, ...] | None = None,
    ) -> ErrorRates:
        e = np.array(errors, dtype=np.int64).reshape(-1)
        t = np.broadcast_to(np.asarray(total, dtype=np.int64), e.shape).copy()
        out = cast(ErrorRates, (e / t).view(cls))
        e.flags.writeable = t.flags.writeable = False
        out.errors, out.total, out.unit, out.label = e, t, unit, label
        out.names = (
            tuple(f"ch{i}" for i in range(e.size)) if names is None else tuple(names)
        )
        return out

    def __array_finalize__(self, obj: Any) -> None:
        # A copy or view does not keep the counts: only __new__ pairs them
        # with the rates, so they can never go stale.
        self.errors = None  # type: ignore[assignment]

    def __array_wrap__(
        self, array: Any, context: Any = None, return_scalar: bool = False
    ) -> Any:
        # Arithmetic and reductions give plain arrays and scalars.
        array = array.view(np.ndarray)
        return array[()] if return_scalar else array

    def __getitem__(self, key: Any) -> Any:
        if self.errors is not None and isinstance(key, int | np.integer):
            i = int(key)
            return ErrorRate(self.errors[i], self.total[i], self.unit, self.label)
        return self.view(np.ndarray)[key]

    def __repr__(self) -> str:
        if self.errors is None:
            return repr(self.view(np.ndarray))
        width = max(len(n) for n in self.names)
        pad = " " * (len(self.label) + 1)
        return (
            self.label
            + " "
            + f"\n{pad}".join(
                f"{n:>{width}}  {_error_rate_text(int(e), int(t), self.unit)}"
                for n, e, t in zip(self.names, self.errors, self.total, strict=True)
            )
        )

    def __str__(self) -> str:
        if self.errors is None:
            return str(self.view(np.ndarray))
        return repr(self)

    def __reduce__(self) -> tuple[Any, ...]:
        if self.errors is None:
            return self.view(np.ndarray).__reduce__()
        return ErrorRates, (self.errors, self.total, self.unit, self.label, self.names)
