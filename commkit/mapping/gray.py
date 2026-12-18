"""Gray codes and Gray-labeled constellation geometry.

:func:`gray_code` and its inverse :func:`gray_to_binary`, and the private
generators of the Gray-mapped PSK, ASK (PAM), square-, 8-rect- and cross-QAM
constellations behind the :class:`Constellation` factories, together with
the nearest-point search of hard decisions.  Codes and constellations are
built with NumPy on the host.
"""

from functools import lru_cache
from types import ModuleType

import numpy as np

from .._array import require_int
from ..backend import ArrayType, dispatch
from ..logger import logger
from ..math import normalize as _normalize
lazy from .. import _cuda

__all__ = ["gray_code", "gray_to_binary"]


def _read_only(a: np.ndarray) -> np.ndarray:
    """``a`` made read-only: the cached functions share one array per call."""
    a.setflags(write=False)
    return a


@lru_cache(maxsize=128)
def gray_code(n: int) -> np.ndarray:
    """Generate the binary-reflected Gray code of ``n`` bits.

    ``gray_code(n)[i] = i ^ (i >> 1)``: consecutive entries differ in one
    bit, so neighboring constellation points labeled in this order differ
    in one bit, which minimizes the bit errors per symbol error.

    Parameters
    ----------
    n : int
        Number of bits, ``>= 0``.

    Returns
    -------
    numpy.ndarray
        Host integer code words, ``(2**n,)``, read-only (cached).

    Examples
    --------
    >>> gray_code(2)
    array([0, 1, 3, 2])
    """
    n = require_int(n, "gray_code(): n", low=0)
    if n == 0:
        return _read_only(np.array([0], dtype=int))

    # Vectorized implementation: s ^ (s >> 1)
    i = np.arange(1 << n, dtype=int)

    return _read_only(i ^ (i >> 1))


@lru_cache(maxsize=128)
def gray_to_binary(n: int) -> np.ndarray:
    """Invert the Gray code: the binary index of each Gray code word.

    ``gray_to_binary(n)[gray_code(n)[i]] = i``, so ``gray_to_binary(n)[g]``
    is the position of code word ``g`` in the Gray sequence.

    Parameters
    ----------
    n : int
        Number of bits, ``>= 0``.

    Returns
    -------
    numpy.ndarray
        Host integers, ``(2**n,)``, read-only (cached).

    Examples
    --------
    >>> gray_to_binary(3)
    array([0, 1, 3, 2, 7, 6, 4, 5])
    """
    n = require_int(n, "gray_to_binary(): n", low=0)
    if n == 0:
        return _read_only(np.array([0], dtype=int))

    # gray_code gives: natural_binary -> gray_symbol
    # We want: gray_symbol -> natural_binary (inverse)
    gray = gray_code(n)
    inverse = np.zeros(1 << n, dtype=int)
    inverse[gray] = np.arange(1 << n)

    return _read_only(inverse)


@lru_cache(maxsize=128)
def _gray_points(
    family: str,
    order: int,
    normalize: bool = True,
    unipolar: bool = False,
) -> np.ndarray:
    """Gray-labeled constellation points, indexed by their label.

    ``points[i]`` is the point whose bit label is the binary value of ``i``.

    Parameters
    ----------
    family : {"qam", "psk", "pam"}
        Constellation family, as :class:`Constellation` names it.
    order : int
        Number of points, a power of 2.  QAM of an even number of bits is a
        square grid; 8-QAM is a 4 x 2 rectangle, and higher odd orders are
        cross constellations.
    normalize : bool, default True
        Scale QAM and PAM to unit average power ``Es = 1``, so that formats
        combined in one frame (PSK pilots with a QAM payload) start at the
        same power.  PSK lies on the unit circle already.
    unipolar : bool, default False
        Shift PAM points to non-negative values.

    Returns
    -------
    numpy.ndarray
        Points, ``(order,)``: complex for PSK and QAM, real for PAM.
    """
    logger.debug(
        "Generating Gray-coded constellation: family=%s, order=%s, normalize=%s",
        family,
        order,
        normalize,
    )
    if order < 2:
        raise ValueError("Order must be at least 2 for modulation")
    match family:
        case "psk":
            return _read_only(_gray_psk(order))
        case "pam":
            points = _gray_ask(order, unipolar=unipolar)
        case "qam":
            k = int(np.log2(order))
            if 2**k != order:
                raise ValueError("Order must be power of 2 for qam")
            if order == 8:  # 4 x 2 rectangle: I from the two MSBs, Q from the LSB
                points = (_gray_ask(4)[:, None] + 1j * _gray_ask(2)[None, :]).ravel()
            elif k % 2 == 0:
                points = _gray_qam_square(order)
            else:
                points = _gray_qam_cross(order)
        case _:
            raise ValueError(f"Unsupported modulation type: {family}")
    if normalize:
        points = _normalize(points, mode="average_power")
    return _read_only(points)


# GPU input outside the kernel's limits (double precision, more than 1024
# points): budget of the (chunk, M) distance matrix per chunk, in elements.
_GPU_CHUNK_ELEMENTS = 1 << 22


def _nearest_index(
    x: ArrayType, constellation: ArrayType, chunk: int = 4096
) -> ArrayType:
    """Nearest-constellation-point index for each element of ``x``.

    On the CPU, chunking over the ``N`` axis bounds the peak memory of the
    ``(N, M)`` distance matrix.  On the GPU, single-precision input and up
    to 1024 points take one launch of the ``bps_min_d2`` kernel's
    nearest-point mode (no distance matrix; it computes in float32, the
    limit of its table); other input runs the chunked loop with chunks of
    ``_GPU_CHUNK_ELEMENTS`` distances, so a long record is not hundreds of
    small launches.

    Parameters
    ----------
    x : array_like
        Flat query points, ``(N,)``, NumPy or CuPy.
    constellation : array_like
        Reference constellation points, ``(M,)``.  Moved to ``x``'s device.
    chunk : int, default 4096
        ``N``-axis chunk size on the CPU (and the minimum on the GPU).

    Returns
    -------
    ndarray
        int64 index into ``constellation`` of the nearest point, ``(N,)``, on
        the device of ``x``.  Ties go to the lower index.
    """
    x, xp, _ = dispatch(x)
    constellation = xp.asarray(constellation)
    if (
        xp is not np
        and x.dtype in (np.complex64, np.float32)
        and constellation.size <= 1024
    ):
        return _nearest_index_kernel(x, constellation, xp)
    return _biased_nearest_index(x, constellation, None, chunk)


def _biased_nearest_index(
    x: ArrayType, points: ArrayType, bias: ArrayType | None, chunk: int = 4096
) -> ArrayType:
    """Index of the point minimising ``|x - c|² - bias``, ``(N,)`` int64.

    The chunked search behind every decision that has no compiled path:
    with ``bias = σ² log P(c)`` the minimum is the most probable point
    given ``x`` (a ``-inf`` bias, from a zero prior, never wins), and
    without a bias the nearest point (by ``|x - c|``, as it always was).
    ``x`` is flat, ``(N,)``; ``points`` and ``bias`` are ``(M,)`` on its
    device, in its precision.  Chunking over ``N`` bounds the ``(chunk,
    M)`` metric's memory; on the GPU the chunks hold ``_GPU_CHUNK_ELEMENTS``
    metrics, so a long record is not hundreds of small launches.  Ties go
    to the lower index.
    """
    x, xp, _ = dispatch(x)
    if xp is not np:
        chunk = max(chunk, _GPU_CHUNK_ELEMENTS // points.size)
    indices = xp.empty(len(x), dtype=xp.int64)
    for n0 in range(0, len(x), chunk):
        n1 = min(n0 + chunk, len(x))
        d = xp.abs(x[n0:n1, xp.newaxis] - points[xp.newaxis, :])
        if bias is not None:
            d = d**2 - bias[xp.newaxis, :]
        indices[n0:n1] = xp.argmin(d, axis=1)
    return indices


def _nearest_index_kernel(
    x: ArrayType, constellation: ArrayType, xp: ModuleType
) -> ArrayType:
    """GPU nearest-point indices from ``bps_min_d2``, ``(N,)`` int64.

    For single-precision ``x`` and at most 1024 points.  The kernel compares
    squared distances in float32, which can break a tie of the distances
    differently from ``abs`` only where two points are equally near up to
    float32 rounding.
    """
    if x.size == 0:
        return xp.empty(0, dtype=xp.int64)
    kernel = _cuda.get_kernel("bps_min_d2", mode="table", return_argmin=True)
    _, idx = kernel(
        x.astype(np.complex64, copy=False).reshape(1, -1),
        xp.ones(1, dtype=np.complex64),
        constellation.astype(np.complex64, copy=False),
    )
    return idx.reshape(-1).astype(np.int64)


def _gray_psk(order: int) -> np.ndarray:
    """Generate an M-PSK constellation with Gray mapping.

    Parameters
    ----------
    order : int
        Modulation order (must be a power of 2).

    Returns
    -------
    numpy.ndarray
        Complex array of PSK constellation points.
    """
    # Bits per symbol
    k = int(np.log2(order))
    if 2**k != order:
        raise ValueError("Order must be power of 2 for psk")

    # Gray codes for k bits
    gray = gray_code(k)

    # BPSK Special Case: strictly real values
    if order == 2:
        points = np.array([-1.0, 1.0], dtype=float)
        constellation = np.zeros(order, dtype=float)
        constellation[gray] = points
        return constellation

    # Geometric points (phases)
    # Phases are 0, 2pi/M, ..., 2pi(M-1)/M
    phases = np.arange(order) * 2 * np.pi / order
    points = np.exp(1j * phases)

    constellation = np.zeros(order, dtype=complex)
    constellation[gray] = points

    return constellation


def _gray_ask(order: int, unipolar: bool = False) -> np.ndarray:
    """Generate an M-ASK constellation with Gray mapping.

    By default, returns bipolar values centered at zero. If unipolar=True,
    shifts values to start from zero.

    Parameters
    ----------
    order : int
        Modulation order (must be a power of 2).
    unipolar : bool, default False
        Shift the levels to start at zero.

    Returns
    -------
    numpy.ndarray
        Real-valued array of ASK constellation points.
    """
    k = int(np.log2(order))
    if 2**k != order:
        raise ValueError("Order must be power of 2 for ask")

    gray = gray_code(k)
    # Points are symmetric: -M+1, -M+3, ..., M-3, M-1
    points = np.linspace(-order + 1, order - 1, order)

    if unipolar:
        points = points - np.min(points)

    constellation = np.zeros(order, dtype=float)
    constellation[gray] = points

    return constellation


def _gray_qam_square(order: int) -> np.ndarray:
    """Generate a Square M-QAM constellation with Gray mapping.

    Constructed as the Cartesian product of two Gray-coded ASK
    constellations. Valid for orders where log2(M) is even.

    Parameters
    ----------
    order : int
        Modulation order (must be an even power of 2, e.g., 16, 64).

    Returns
    -------
    numpy.ndarray
        Complex array of square QAM constellation points.
    """
    # M = 2^(2k). I bits = k, Q bits = k.
    k_total = int(np.log2(order))
    n = k_total // 2  # bits per axis

    # Generate ASK for each axis
    m_axis = 2**n
    pam = _gray_ask(m_axis)

    # Cartesian product
    # Symbol s (2n bits). High n bits -> I, Low n bits -> Q.
    s = np.arange(order)
    mask_q = (1 << n) - 1

    idx_i = s >> n
    idx_q = s & mask_q

    i_vals = pam[idx_i]
    q_vals = pam[idx_q]

    constellation = i_vals + 1j * q_vals

    return np.asarray(constellation)


def _gray_qam_cross(order: int) -> np.ndarray:
    """Generate a Cross-QAM constellation using a Quasi-Gray mapping.

    8-QAM uses a 4 x 2 Gray rectangle.  Higher odd powers of 2 (32, 128,
    512, ...) use Smith / Vitthaladevuni's four-quadrant mirrored 8-block
    Quasi-Gray construction, giving nearest-neighbour Hamming distance at
    most 2.

    Parameters
    ----------
    order : int
        Modulation order (must be an odd power of 2).

    Returns
    -------
    numpy.ndarray
        Complex array of cross QAM constellation points.
    """
    k_total = int(np.log2(order))
    if k_total == 3:
        inv_i = gray_to_binary(2)
        inv_q = gray_to_binary(1)
        s = np.arange(8)
        geo_i = inv_i[s >> 1]
        geo_q = inv_q[s & 1]
        return np.asarray((-3 + 2 * geo_i).astype(float) + 1j * (-1 + 2 * geo_q))

    m = k_total // 2  # order = 2^(2m + 1), m >= 2
    b_sub = m - 2
    S = 1 << b_sub
    inv_sub = gray_to_binary(b_sub)
    s = np.arange(order)

    # 2 quadrant MSBs reflected symmetrically across I = 0 and Q = 0.
    qi = (s >> (k_total - 1)) & 1
    qq = (s >> (k_total - 2)) & 1

    # 3 sub-block bits mapped to {(0,0),(1,0),(2,0),(0,1),(1,1),(2,1),(0,2),(1,2)}.
    blk = (s >> (2 * b_sub)) & 7
    bx_lut = np.array([0, 1, 2, 2, 0, 1, 0, 1], dtype=int)
    by_lut = np.array([0, 0, 0, 1, 1, 1, 2, 2], dtype=int)
    bx = bx_lut[blk]
    by = by_lut[blk]

    # 2 * (m - 2) intra-block Gray bits mirrored across odd block seams.
    mask_sub = (1 << b_sub) - 1
    lx = inv_sub[(s >> b_sub) & mask_sub]
    ly = inv_sub[s & mask_sub]
    lx = np.where((bx & 1) == 1, S - 1 - lx, lx)
    ly = np.where((by & 1) == 1, S - 1 - ly, ly)

    mag_i = (2 * (bx * S + lx) + 1).astype(float)
    mag_q = (2 * (by * S + ly) + 1).astype(float)
    val_i = np.where(qi == 0, mag_i, -mag_i)
    val_q = np.where(qq == 0, mag_q, -mag_q)
    return np.asarray(val_i + 1j * val_q)
