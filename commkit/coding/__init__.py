"""Channel coding: forward error correction (FEC) codes and their decoders.

The bit-level neighbor of :mod:`commkit.mapping`: :func:`encode` turns
information bits into the transmitted bits of a code, which
``Constellation.map`` maps to symbols; :func:`decode` takes the LLRs of
:func:`commkit.mapping.compute_llr` (positive means bit 0) or hard
decisions back to information bits, as a :class:`DecodeResult`.  Both
dispatch on the code object, and :func:`decode` on an optional decoder
object::

    code = LinearBlockCode.hamming(7, extended=True)
    res = decode(compute_llr(rx, noise_var=nv), code=code, method=Syndrome())

Codes: :class:`LinearBlockCode` (Hamming), :class:`LDPCCode` (DVB-S2, PON),
:class:`ReedSolomonCode` (G.709, KR4, KP4, PON), :class:`BCHCode`,
:class:`StaircaseCode` (G.709.2), :class:`Concatenated` (400ZR C-FEC,
802.3dj), :class:`PolarCode` (5G NR), :class:`ConvolutionalCode` (K = 7),
:class:`TurboCode` (LTE), :class:`CRC` (error detection), and the rate-matching wrappers
:class:`Punctured` and :class:`Shortened`.  Distribution matching:
:class:`CCDM` and probabilistic amplitude shaping, :class:`PAS`.  Decoders: :class:`Syndrome`,
:class:`MaximumLikelihood`, :class:`MinSum`, :class:`SumProduct`,
:class:`BerlekampMassey`, :class:`Chase`, :class:`HardIterations`,
:class:`StageDecoders`, :class:`SC`, :class:`SCL`, :class:`Viterbi`, :class:`BCJR`,
:class:`TurboIterations`.  Bit
permutations: :func:`interleave` and :func:`deinterleave` with an
:class:`Interleaver`.  EXIT analysis: :func:`exit_chart` of two
:class:`ExitCurve` objects, from :func:`decoder_exit_curve` (any soft-output
decoder), :func:`demapper_exit_curve` (iterative demapping) or
:func:`ldpc_exit_curves` (LDPC nodes, closed form, with
:func:`ldpc_threshold`).  Error rates over AWGN: :func:`error_rate_curve`,
an :class:`ErrorRateCurve` of counts by Monte Carlo.
"""

lazy from .algebraic import BCHCode, BerlekampMassey, ReedSolomonCode
lazy from .base import DecodeResult, decode, encode
lazy from .convolutional import BCJR, ConvolutionalCode, Viterbi
lazy from .crc import CRC
lazy from .exit import (
    ExitChart,
    ExitCurve,
    decoder_exit_curve,
    demapper_exit_curve,
    exit_chart,
    ldpc_exit_curves,
    ldpc_threshold,
)
lazy from .interleaving import Interleaver, deinterleave, interleave
lazy from .ldpc import LDPCCode, MinSum, SumProduct
lazy from .linear import Chase, LinearBlockCode, MaximumLikelihood, Syndrome
lazy from .performance import ErrorRateCurve, error_rate_curve
lazy from .polar import SC, SCL, PolarCode
lazy from .product import Concatenated, HardIterations, StageDecoders, StaircaseCode
lazy from .ratematch import Punctured, Shortened
lazy from .shaping import CCDM, PAS
lazy from .turbo import TurboCode, TurboIterations

__all__ = [
    "BCHCode",
    "BCJR",
    "BerlekampMassey",
    "CCDM",
    "CRC",
    "Chase",
    "Concatenated",
    "ConvolutionalCode",
    "DecodeResult",
    "ErrorRateCurve",
    "ExitChart",
    "ExitCurve",
    "HardIterations",
    "Interleaver",
    "LDPCCode",
    "LinearBlockCode",
    "MaximumLikelihood",
    "MinSum",
    "PAS",
    "PolarCode",
    "Punctured",
    "ReedSolomonCode",
    "SC",
    "SCL",
    "Shortened",
    "StageDecoders",
    "StaircaseCode",
    "SumProduct",
    "Syndrome",
    "TurboCode",
    "TurboIterations",
    "Viterbi",
    "decode",
    "deinterleave",
    "encode",
    "error_rate_curve",
    "decoder_exit_curve",
    "demapper_exit_curve",
    "exit_chart",
    "interleave",
    "ldpc_exit_curves",
    "ldpc_threshold",
]
