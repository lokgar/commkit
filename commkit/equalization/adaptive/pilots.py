"""Known pilots of the adaptive equalizers: :class:`EqualizerPilots`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._array import broadcast_channels, freeze_host, host_array, require_finite
from ..._value import _Value
from ...backend import ArrayType, to_device

__all__ = ["EqualizerPilots"]


@dataclass(frozen=True, eq=False)
class EqualizerPilots(_Value):
    """Known pilot symbols at known positions for the adaptive equalizers.

    Accepted by ``lms``, ``rls``, ``block_lms``, ``cma``, ``rde``,
    ``block_cma`` and ``block_rde``.  At the pilot positions the equalizer
    always adapts towards the known symbol (LMS or RLS residual), resolving
    phase ambiguity and preventing decision errors there.  At the data
    positions:

    * ``pilots_only=False`` (default, hybrid): ``lms``, ``rls`` and
      ``block_lms`` run decision-directed adaptation; ``cma``, ``rde``,
      ``block_cma`` and ``block_rde`` run their blind update.
    * ``pilots_only=True``: the weights stay frozen on data positions (zero
      error, no tap update, and no RLS ``P`` update).  On ``cma``, ``rde``,
      ``block_cma`` and ``block_rde`` this bypasses the blind criterion on
      data and adapts only on pilots with the LMS residual.

    Parameters
    ----------
    values : array_like
        The pilot symbols in transmission order, ``(K,)`` (the same on every
        channel) or ``(C, K)``, on the scale of the unit-power
        constellation (without the boost).
    mask : array_like of bool
        ``(N_sym,)``, True at the ``K`` pilot positions among the
        equalizer's output symbols.
    gain_db : float, default 0.0
        Pilot boost in dB relative to the payload.  At ``sps == 1`` the
        received samples at the pilot positions are scaled down by it before
        the input's RMS normalization, so boosted pilots neither inflate the
        RMS nor bias the Godard target, ring radii or slicer levels of the
        data positions; at ``sps > 1`` the pilot reference is scaled up
        instead so the pulse-shaped waveform is not notched.
    pilots_only : bool, default False
        If ``True``, adapt taps (and inline PLL, when present) only at known
        positions (pilots and any leading ``training_symbols``) and keep them
        frozen on data positions.  Useful at low SNR or with high-order or
        shaped constellations where decision-directed or blind data updates
        introduce noise or fail to converge.

    Notes
    -----
    :meth:`from_frame` takes ``values``, ``mask`` and ``gain_db`` from a
    ``SingleCarrierFrame``, so the gain cannot disagree with the frame's.
    """

    values: np.ndarray
    mask: np.ndarray
    gain_db: float = 0.0
    pilots_only: bool = False

    def __post_init__(self) -> None:
        values = freeze_host(self, "values", self.values, np.complex64)
        mask = host_array(self.mask)
        if mask.ndim != 1 or mask.dtype.kind not in "bui":
            raise ValueError(f"mask must be a 1-D boolean array, got {mask.shape}.")
        mask = freeze_host(self, "mask", mask, bool)
        count = int(mask.sum())
        if values.ndim not in (1, 2) or values.shape[-1] != count:
            raise ValueError(
                f"values must have shape (K,) or (C, K) with K = {count} pilots "
                f"(the True entries of mask), got {values.shape}."
            )
        gain_db = require_finite(self.gain_db, "EqualizerPilots: gain_db")
        if not isinstance(self.pilots_only, bool):
            raise TypeError(
                "EqualizerPilots: pilots_only must be a bool, got "
                f"{type(self.pilots_only).__name__}."
            )
        object.__setattr__(self, "gain_db", float(gain_db))

    @classmethod
    def from_frame(
        cls,
        frame: Any,
        *,
        include_preamble: bool = True,
        pilots_only: bool = False,
    ) -> EqualizerPilots:
        """The pilots of a ``SingleCarrierFrame``: positions, symbols, gain.

        Parameters
        ----------
        frame : SingleCarrierFrame
            A frame with pilots.
        include_preamble : bool, default True
            Count positions from the frame start (the preamble's first
            symbol, as after ``correct_timing(mode="slice")``), the mask
            spanning the whole frame; ``False`` counts from the end of the
            preamble.
        pilots_only : bool, default False
            Adapt only on known positions (pilots and any leading training)
            and freeze weights on data symbols.

        Returns
        -------
        EqualizerPilots

        Raises
        ------
        ValueError
            If the frame has no pilots.
        """
        if frame.pilot_symbols is None:
            raise ValueError("EqualizerPilots.from_frame(): the frame has no pilots.")
        mask = frame.get_structure_map(include_preamble=include_preamble).pilots
        return cls(
            np.asarray(frame.pilot_symbols),
            mask,
            frame.pilot_gain_db,
            pilots_only=pilots_only,
        )

    def _dense(
        self, num_channels: int, num_symbols: int, function_name: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """The dense ``(C, N_sym)`` complex64 reference (zeros at the data)
        and the uint8 mask the kernels take."""
        if self.mask.size != num_symbols:
            raise ValueError(
                f"{function_name}: pilots.mask has {self.mask.size} entries for "
                f"{num_symbols} output symbols."
            )
        values = self.values
        if values.ndim == 1:
            values = broadcast_channels(values, num_channels, np, name="pilots.values")
        elif values.shape[0] != num_channels:
            raise ValueError(
                f"{function_name}: pilots.values has {values.shape[0]} channels "
                f"for {num_channels}."
            )
        reference = np.zeros((num_channels, num_symbols), dtype=np.complex64)
        reference[:, self.mask] = values
        return reference, self.mask.astype(np.uint8)


def _check_pilots(
    samples: Any,
    sps: int,
    pilots: EqualizerPilots | None,
    function_name: str,
    state: Any = None,
) -> tuple[np.ndarray | None, np.ndarray | None, float, bool]:
    """The dense pilot reference, uint8 mask, de-boost gain and ``pilots_only``
    flag of ``pilots``, checked before any work is done;
    ``(None, None, 0.0, False)`` without pilots.

    The mask covers the output symbols of this call (a ``state`` adds its
    pending input).  The returned gain is what the samples are de-boosted
    by: at one sample per symbol each pilot is one sample, divided exactly.
    Oversampled, a pulse spreads every pilot over its neighbors, so
    dividing the pilots' own samples would notch the waveform; the
    reference is boosted instead (gain 0 returned).
    """
    if pilots is None:
        return None, None, 0.0, False
    if not isinstance(pilots, EqualizerPilots):
        raise TypeError(
            f"{function_name}: pilots must be EqualizerPilots, got "
            f"{type(pilots).__name__}."
        )
    num_ch = 1 if samples.ndim == 1 else samples.shape[0]
    offset = 0 if state is None else state.pending.shape[-1] - state.lead
    n_sym = (offset + samples.shape[-1]) // sps
    reference, mask = pilots._dense(num_ch, n_sym, function_name)
    if sps > 1 and pilots.gain_db != 0.0:
        amp = 10.0 ** (pilots.gain_db / 20.0)
        return reference * reference.dtype.type(amp), mask, 0.0, pilots.pilots_only
    return reference, mask, pilots.gain_db, pilots.pilots_only


def _deboost_pilot_samples(
    samples: Any,
    pilot_mask: np.ndarray | None,
    pilot_gain_db: float,
    sps: int,
    *,
    state: Any = None,
    offset: int = 0,
    xp: Any = np,
) -> Any:
    """Scale down boosted pilot samples on a copy before RMS normalization."""
    if pilot_mask is None or pilot_gain_db == 0.0:
        return samples
    n_new = samples.shape[-1]
    amp = xp.float32(10.0 ** (pilot_gain_db / 20.0))
    smask_np = np.repeat(np.asarray(pilot_mask, dtype=bool), sps)
    if state is not None:
        # Pending samples were already de-boosted by the previous call.
        full = np.zeros(offset + n_new, dtype=bool)
        full[: smask_np.size] = smask_np[: offset + n_new]
        smask_np = full[offset:]
    elif smask_np.size != n_new:
        full = np.zeros(n_new, dtype=bool)
        full[: smask_np.size] = smask_np[:n_new]
        smask_np = full
    out = samples.copy()
    out[..., xp.asarray(smask_np)] /= amp
    return out


def _pilots_to_device(
    pilot_ref: np.ndarray,
    pilot_mask: np.ndarray,
    num_ch: int,
    xp: Any,
) -> tuple[ArrayType, ArrayType]:
    """Upload dense pilots to ``xp`` as ``(pref (C, N) complex64, pmask (1, N) uint8)``.

    Storing the mask as a 2-D ``(1, N)`` uint8 array lets ``_Block.take``
    stage each block's mask with the device block-window kernel so pilot-aided
    block equalizers remain CUDA-graph capturable.
    """
    pref = xp.asarray(
        np.ascontiguousarray(to_device(pilot_ref, "cpu"), dtype=np.complex64)
    )
    pref = xp.ascontiguousarray(broadcast_channels(pref, num_ch, xp, name="pilots"))
    pmask = xp.ascontiguousarray(
        xp.asarray(np.asarray(pilot_mask, dtype=np.uint8)[None, :])
    )
    return pref, pmask
