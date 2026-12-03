"""Off-grid invariance defects of circle pairs, Fourier tails, and the numerical acceptance gate.

``circle_quality`` interpolates the grids directly at theta = 2 pi (j + offset) / m, j = 0..m-1,
m = max(2048, 4 M), for three offsets, and reports the exchange defect max |G(K1(t)) - K2(t + omega)|,
|G(K2(t)) - K1(t + omega)|, the tail ratio, the minimum tangent norm |K1'| and the minimum memory coordinate.
``verify_pair_fft`` repeats the exchange defect and the return defect |G(G(K1(t))) - K1(t + 2 omega)| with FFT
resampling and spectral shifts, plus a direct check at random phases. ``invariance_gate`` accepts a circle
when Newton converged, the worst of the three off-grid defects is below 1e-10, the tail is below 1e-8, the
minimum tangent norm exceeds 1e-8 and the minimum memory coordinate is positive. Defects are max norms over
states and phases. G is that of model.maps with explicit sums; the saved values used BLAS for A X, so
defects agree with them to rounding level.
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..model.maps import rmsprop_step
from ..numerics import fp_flags_silenced, require_finite
from ..results import ResultBase
from . import fourier
from .correct import CircleCorrectionOptions, CircleCorrectionResult, correct_circle_pair

QUALITY_OFFSETS = (float(np.sqrt(2) / 10), 0.371, float((np.sqrt(5) - 1) / 2))


@dataclass(frozen=True)
class QualityOptions:
    """Settings of ``circle_quality``: the phases at which the pair is tested."""


    min_test_nodes: int = 2048  # m = max(min_test_nodes, 4 M)
    test_nodes: object = None  # explicit m overriding the rule above
    offsets: tuple = QUALITY_OFFSETS  # grid offsets in units of 2 pi / m

    def __post_init__(self):
        """Check that the test grid has at least 3 points and at least one offset is given."""
        require(int(self.min_test_nodes) >= 3 and (self.test_nodes is None or int(self.test_nodes) >= 3)
                and len(self.offsets) >= 1, "rmsprop_dynamics:circles:BadQualityOptions", f"{self}")

    def grid(self, nodes):
        """Return the number m of test phases per offset for a circle with ``nodes`` nodes."""
        return int(self.test_nodes) if self.test_nodes is not None else max(int(self.min_test_nodes), 4 * int(nodes))


@dataclass(frozen=True)
class CircleQualityResult(ResultBase):
    """Invariance defects and geometric diagnostics of a circle pair, from ``circle_quality``."""


    offgrid: float = None  # max exchange defect over the offsets
    offgrid_each: tuple = ()  # exchange defect per offset
    test_nodes: int = None  # m
    offsets: tuple = ()
    tail: float = None  # larger Fourier tail ratio of K1, K2
    min_tangent: float = None  # min |K1'(t)| at the test phases
    min_memory: float = None  # min memory coordinate of K1, K2 at the test phases

    def as_dict(self):
        """Return the results as a dict for JSON, with the key names of the saved files."""
        return dict(offgrid=self.offgrid, offgrid_each=list(self.offgrid_each), test_nodes=self.test_nodes,
                    tail=self.tail, min_tangent=self.min_tangent, min_memory=self.min_memory)


def circle_quality(k1, k2, omega, h, spec, options=QualityOptions()):
    """Measure the exchange defect of a circle pair between its nodes, its Fourier tail, tangent and memory.

    K1 and K2 are (M, 6) grids and omega the rotation in radians per step of G. The grids are interpolated
    directly at the test phases given at the top of this module. Returns a ``CircleQualityResult``.
    """
    m = options.grid(len(k1))
    tangent_grid = fourier.spectral_derivative(k1)
    defects, tangents, memories = [], [], []
    with fp_flags_silenced():
        for offset in options.offsets:
            theta = 2 * np.pi * (np.arange(m) + offset) / m
            a = fourier.evaluate_grid(k1, theta)
            b = fourier.evaluate_grid(k2, theta)
            defect_a = np.max(np.abs(rmsprop_step(a, h, spec) - fourier.evaluate_grid(k2, theta + omega)))
            defect_b = np.max(np.abs(rmsprop_step(b, h, spec) - fourier.evaluate_grid(k1, theta + omega)))
            defects.append(float(np.max([defect_a, defect_b])))
            tangents.append(float(np.min(np.linalg.norm(fourier.evaluate_grid(tangent_grid, theta), axis=1))))
            memories.append(float(min(a[:, 3:].min(), b[:, 3:].min())))
    require_finite(defects + tangents + memories, "rmsprop_dynamics:circles:NonFiniteDefect", "non-finite quality values")
    return CircleQualityResult(
        schema="rmsprop-circle-quality-v1", offgrid=float(np.max(defects)), offgrid_each=tuple(defects),
        test_nodes=m, offsets=tuple(float(o) for o in options.offsets),
        tail=float(max(fourier.tail_ratio(k1), fourier.tail_ratio(k2))),
        min_tangent=float(min(tangents)), min_memory=float(min(memories)))


def direct_point_defects(k1, k2, omega, h, spec, theta):
    """Return the largest exchange defect and return defect of a circle pair over the phases ``theta``.

    The first float is the max over t of |G(K1(t)) - K2(t + omega)| and |G(K2(t)) - K1(t + omega)|, the second
    the max of |G(G(K1(t))) - K1(t + 2 omega)|, all by direct Fourier interpolation.
    """
    theta = np.asarray(theta, dtype=float)
    with fp_flags_silenced():
        a = fourier.evaluate_grid(k1, theta)
        b = fourier.evaluate_grid(k2, theta)
        fa = rmsprop_step(a, h, spec)
        r1 = fa - fourier.evaluate_grid(k2, theta + omega)
        r2 = rmsprop_step(b, h, spec) - fourier.evaluate_grid(k1, theta + omega)
        p = rmsprop_step(fa, h, spec) - fourier.evaluate_grid(k1, theta + 2 * omega)
    exchange = float(np.max([np.max(np.abs(r1)), np.max(np.abs(r2))]))
    returned = float(np.max(np.abs(p)))
    require_finite([exchange, returned], "rmsprop_dynamics:circles:NonFiniteDefect", "non-finite direct-point defects")
    return exchange, returned


def exchange_defect_at_phases(k1, k2, omega, h, spec, theta):
    """Return the largest exchange defect of a circle pair over the phases ``theta``, by direct interpolation.

    Used, for example, to check the circles of Figure 4 against the bound of Section SM3.2 (512 phases, offset 0.213).
    """
    theta = np.asarray(theta, dtype=float)
    with fp_flags_silenced():
        a = fourier.evaluate_grid(k1, theta)
        b = fourier.evaluate_grid(k2, theta)
        value = float(np.max([np.max(np.abs(rmsprop_step(a, h, spec) - fourier.evaluate_grid(k2, theta + omega))),
                              np.max(np.abs(rmsprop_step(b, h, spec) - fourier.evaluate_grid(k1, theta + omega)))]))
    require_finite(value, "rmsprop_dynamics:circles:NonFiniteDefect", "non-finite exchange defect")
    return value


@dataclass(frozen=True)
class FFTVerificationOptions:
    """Settings of ``verify_pair_fft``: the test grid and the random phases of its direct check."""

    min_test_nodes: int = 2048  # m = max(min_test_nodes, 4 M); the circle scripts use 4096, as the saved runs did
    test_nodes: object = None  # explicit m overriding the rule above
    offsets: tuple = QUALITY_OFFSETS  # grid offsets in units of 2 pi / m
    direct_points: int = 41  # random phases of the direct check
    direct_seed: int = 935  # numpy default_rng seed of those phases

    def __post_init__(self):
        """Check that the test grid has at least 3 points and at least one random phase is used."""
        require(int(self.min_test_nodes) >= 3 and (self.test_nodes is None or int(self.test_nodes) >= 3)
                and int(self.direct_points) >= 1, "rmsprop_dynamics:circles:BadVerificationOptions", f"{self}")

    def grid(self, nodes):
        """Return the FFT grid size m for a circle with ``nodes`` nodes."""
        return int(self.test_nodes) if self.test_nodes is not None else max(int(self.min_test_nodes), 4 * int(nodes))


@dataclass(frozen=True)
class FFTVerificationResult(ResultBase):
    """Exchange and return defects of a circle pair by FFT resampling, from ``verify_pair_fft``."""

    grid: int = None  # m
    rows: tuple = ()  # per offset: offset, exchange_defect, return_defect
    offgrid: float = None  # max exchange defect over the offsets
    return_offgrid: float = None  # max return defect over the offsets
    direct_point_exchange: float = None  # defects at the random phases
    direct_point_return: float = None
    direct_points: int = None
    direct_seed: int = None

    def as_dict(self):
        """Return the grid size, rows and defects as a dict for JSON, with the key names of the saved files."""
        return dict(grid=self.grid, rows=[dict(r) for r in self.rows], offgrid=self.offgrid,
                    return_offgrid=self.return_offgrid, direct_point_exchange=self.direct_point_exchange,
                    direct_point_return=self.direct_point_return)


def verify_pair_fft(k1, k2, omega, h, spec, options=FFTVerificationOptions()):
    """Measure the exchange and return defects of a circle pair on FFT-resampled grids.

    This is a second method, independent of ``circle_quality``. With B1, B2 the pair resampled to m nodes and
    s = 2 pi offset/m, the defects are |G(S_s B1) - S_{s+omega} B2| (and with 1 and 2 swapped) and
    |G(G(S_s B1)) - S_{s+2 omega} B1|. They are also computed by ``direct_point_defects`` at random phases.
    Returns an ``FFTVerificationResult``.
    """
    m = options.grid(max(len(k1), len(k2)))
    base_a = fourier.resample(k1, m)
    base_b = fourier.resample(k2, m)
    rows = []
    for offset in options.offsets:
        shift = 2 * np.pi * offset / m
        aa = fourier.spectral_shift(base_a, shift)
        bb = fourier.spectral_shift(base_b, shift)
        r1 = rmsprop_step(aa, h, spec) - fourier.spectral_shift(base_b, shift + omega)
        r2 = rmsprop_step(bb, h, spec) - fourier.spectral_shift(base_a, shift + omega)
        p = rmsprop_step(rmsprop_step(aa, h, spec), h, spec) - fourier.spectral_shift(base_a, shift + 2 * omega)
        rows.append(dict(offset=float(offset), exchange_defect=float(np.max([np.max(np.abs(r1)), np.max(np.abs(r2))])),
                         return_defect=float(np.max(np.abs(p)))))
    require_finite([r["exchange_defect"] for r in rows] + [r["return_defect"] for r in rows],
                   "rmsprop_dynamics:circles:NonFiniteDefect", "non-finite FFT verification defects")
    theta = np.random.default_rng(options.direct_seed).uniform(0, 2 * np.pi, options.direct_points)
    exchange, returned = direct_point_defects(k1, k2, omega, h, spec, theta)
    return FFTVerificationResult(
        schema="rmsprop-circle-fft-verification-v1", grid=m, rows=tuple(rows),
        offgrid=float(np.max([r["exchange_defect"] for r in rows])),
        return_offgrid=float(np.max([r["return_defect"] for r in rows])),
        direct_point_exchange=exchange, direct_point_return=returned, direct_points=int(options.direct_points),
        direct_seed=int(options.direct_seed))


@dataclass(frozen=True)
class InvarianceGateOptions:
    """Thresholds of the acceptance test ``invariance_gate`` (the values of the saved runs)."""

    max_offgrid: float = 1e-10  # bound on the worst of the three off-grid defects
    max_tail: float = 1e-8  # bound on the Fourier tail ratio
    min_tangent: float = 1e-8  # lower bound on the sampled tangent norm
    min_memory: float = 0.0  # strict lower bound on the sampled memory coordinates

    def __post_init__(self):
        """Check that the bounds on defect and tail are positive and the tangent bound is not negative."""
        require(self.max_offgrid > 0 and self.max_tail > 0 and self.min_tangent >= 0,
                "rmsprop_dynamics:circles:BadGate", "gate thresholds must be positive")


@dataclass(frozen=True)
class InvarianceGateResult(ResultBase):
    """Outcome of the acceptance test ``invariance_gate``; ``converged`` is the Newton flag passed in."""

    passed: bool = None  # convergence and all four thresholds hold
    max_offgrid: float = None  # max(offgrid, FFT exchange, FFT return defect)
    offgrid_pass: bool = None
    tail: float = None
    tail_pass: bool = None
    min_tangent: float = None
    tangent_pass: bool = None
    min_memory: float = None
    memory_pass: bool = None
    options: InvarianceGateOptions = None

    def as_dict(self):
        """Return the outcome and the thresholds as a dict for JSON, with the key names of the saved files."""
        return dict(converged=self.converged, max_offgrid=self.max_offgrid, offgrid_pass=self.offgrid_pass,
                    tail=self.tail, tail_pass=self.tail_pass, min_tangent=self.min_tangent,
                    tangent_pass=self.tangent_pass, min_memory=self.min_memory, memory_pass=self.memory_pass,
                    passed=self.passed, thresholds=dict(max_offgrid=self.options.max_offgrid,
                                                        max_tail=self.options.max_tail,
                                                        min_tangent=self.options.min_tangent,
                                                        min_memory=self.options.min_memory))


def invariance_gate(converged, quality, independent, options=InvarianceGateOptions()):
    """Decide whether a circle pair is accepted as invariant and return an ``InvarianceGateResult``.

    ``converged`` is the Newton flag, ``quality`` a ``CircleQualityResult`` and ``independent`` an
    ``FFTVerificationResult``. The pair passes when Newton converged and the worst defect, the Fourier tail,
    the minimum tangent norm and the minimum memory coordinate all satisfy the bounds in ``options``.
    """
    worst = float(np.max([quality.offgrid, independent.offgrid, independent.return_offgrid]))
    offgrid_pass = bool(worst < options.max_offgrid)
    tail_pass = bool(quality.tail < options.max_tail)
    tangent_pass = bool(quality.min_tangent > options.min_tangent)
    memory_pass = bool(quality.min_memory > options.min_memory)
    passed = bool(converged) and offgrid_pass and tail_pass and tangent_pass and memory_pass
    return InvarianceGateResult(schema="rmsprop-circle-invariance-gate-v1", converged=bool(converged),
                                residual=worst, passed=passed, max_offgrid=worst, offgrid_pass=offgrid_pass,
                                tail=quality.tail, tail_pass=tail_pass, min_tangent=quality.min_tangent,
                                tangent_pass=tangent_pass, min_memory=quality.min_memory, memory_pass=memory_pass,
                                options=options)


@dataclass(frozen=True)
class VerifiedCircleResult(ResultBase):
    """A corrected circle pair with all its checks, from ``solve_and_verify``.

    ``converged`` and ``residual`` are those of the Newton correction.
    """

    correction: CircleCorrectionResult = None
    quality: CircleQualityResult = None
    independent: FFTVerificationResult = None
    gate: InvarianceGateResult = None

    def record(self):
        """Return the correction summary, both defect measurements and the acceptance test as a dict for JSON."""
        return dict(corrector=self.correction.summary(), on_grid_quality=self.quality.as_dict(),
                    independent_offgrid=self.independent.as_dict(), gate=self.gate.as_dict(),
                    numerical_invariance_gate_pass=self.gate.passed, rho_P=self.correction.omega / np.pi)


def solve_and_verify(k1, k2, omega, h, spec, correction=CircleCorrectionOptions(), quality=QualityOptions(),
                     verification=FFTVerificationOptions(), gate=InvarianceGateOptions(), anchor=None,
                     direction=None):
    """Correct a circle pair at fixed h and check the result; returns a ``VerifiedCircleResult``.

    Calls ``correct_circle_pair`` (which uses ``anchor`` and ``direction``), ``circle_quality``,
    ``verify_pair_fft`` and ``invariance_gate`` in this order, that of the saved runs.
    """
    result = correct_circle_pair(k1, k2, omega, h, spec, correction, anchor=anchor, direction=direction)
    q = circle_quality(result.k1, result.k2, result.omega, h, spec, quality)
    independent = verify_pair_fft(result.k1, result.k2, result.omega, h, spec, verification)
    verdict = invariance_gate(result.converged, q, independent, gate)
    return VerifiedCircleResult(schema="rmsprop-verified-circle-v1", converged=result.converged,
                                residual=result.residual, correction=result, quality=q, independent=independent,
                                gate=verdict)
