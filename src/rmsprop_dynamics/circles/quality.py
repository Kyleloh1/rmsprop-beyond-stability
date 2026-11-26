"""Off-grid invariance defects, Fourier tails and the numerical acceptance gate.

Equations
---------
``circle_quality`` (legacy ``AF.quality``)
    Direct trigonometric interpolation of the grid data at m phases
    theta = 2 pi (j + offset)/m, j = 0..m-1, for three offsets, with
    m = max(2048, 4 M):

        offgrid = max over offsets of max( |G(K1(t)) - K2(t+omega)|_max,
                                           |G(K2(t)) - K1(t+omega)|_max )

    together with the Fourier tail ratio (``fourier.tail_ratio``, the larger
    of K1 and K2), the minimum tangent norm |K1'(t)| and the minimum memory
    coordinate W over both components at the test phases.

``verify_pair_fft`` (legacy ``fft_offgrid.verify_pair``)
    FFT resampling (scipy.signal.resample) to m points and spectral phase
    shifts; reports the exchange defect and the P = G o G return defect

        |G(G(K1(t))) - K1(t + 2 omega)|_max

    on three displaced grids, plus the same quantities at random phases
    (``direct_point_defects``, numpy default_rng(935), 41 phases) evaluated
    by direct interpolation.

``invariance_gate`` applies the legacy acceptance thresholds:
converged Newton, max(offgrid, independent offgrid, independent return
offgrid) < 1e-10, tail < 1e-8, min tangent > 1e-8, min memory > 0.

``solve_and_verify`` runs the sequence correct -> circle_quality ->
verify_pair_fft -> invariance_gate used by every circle workflow.

Conventions
-----------
State order X1..W3; F (code) == G (paper); P = G o G; grids theta_j =
2 pi j / M; test offsets (sqrt(2)/10, 0.371, (sqrt(5)-1)/2) in units of
2 pi / m; defects are max norms over states and phases.

Arithmetic
----------
binary64; G from ``model.maps.rmsprop_step`` (explicit sums; the legacy code
used BLAS for A X, so defects agree with legacy receipts to rounding level).
Complex products run inside ``numerics.fp_flags_silenced`` and every reported
quantity passes ``numerics.require_finite``.

Not claimed
-----------
Sampled floating-point defects; no enclosure of the defect between samples.
Passing the gate is an acceptance criterion, not a proof that an invariant
circle exists.

Legacy source
-------------
empirical_stages_A_F_2026-09-05/code/common.py:quality,
five_questions_2026-09-26/code/fft_offgrid.py:verify_pair and the gate of
symmetric_routes_to_chaos_2026-09-27/code/port_h10514_three_circles.py.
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
    """Options of ``circle_quality`` (defaults = legacy AF.quality).

    Fields
    ------
    min_test_nodes  lower bound of the test grid, m = max(min_test_nodes, 4 M) (2048)
    test_nodes      explicit m overriding the rule above (None)
    offsets         grid offsets in units of 2 pi / m (sqrt(2)/10, 0.371, (sqrt(5)-1)/2)
    """

    min_test_nodes: int = 2048
    test_nodes: object = None
    offsets: tuple = QUALITY_OFFSETS

    def __post_init__(self):
        require(int(self.min_test_nodes) >= 3 and (self.test_nodes is None or int(self.test_nodes) >= 3)
                and len(self.offsets) >= 1, "rmsprop_dynamics:circles:BadQualityOptions", f"{self}")

    def grid(self, nodes):
        """Test-grid size m for an M-node circle (Inputs: nodes M; Outputs: int m)."""
        return int(self.test_nodes) if self.test_nodes is not None else max(int(self.min_test_nodes), 4 * int(nodes))


@dataclass(frozen=True)
class CircleQualityResult(ResultBase):
    """Output of ``circle_quality`` (schema 'rmsprop-circle-quality-v1').

    Fields (besides ResultBase)
    ------
    offgrid        max exchange defect over the offsets
    offgrid_each   per-offset exchange defects
    test_nodes     m
    offsets        offsets used
    tail           max Fourier tail ratio of K1, K2
    min_tangent    min |K1'(t)| at the test phases
    min_memory     min memory coordinate W of K1, K2 at the test phases
    """

    offgrid: float = None
    offgrid_each: tuple = ()
    test_nodes: int = None
    offsets: tuple = ()
    tail: float = None
    min_tangent: float = None
    min_memory: float = None

    def as_dict(self):
        """JSON-friendly dict with the legacy key names."""
        return dict(offgrid=self.offgrid, offgrid_each=list(self.offgrid_each), test_nodes=self.test_nodes,
                    tail=self.tail, min_tangent=self.min_tangent, min_memory=self.min_memory)


def circle_quality(k1, k2, omega, h, spec, options=QualityOptions()):
    """Direct-interpolation off-grid exchange defect and circle diagnostics.

    Inputs
    ------
    k1, k2  : (M,6) grid values;  omega : rotation (radians);  h : learning rate
    spec    : RMSPropMapSpec
    options : QualityOptions (test grid and offsets)

    Outputs
    -------
    CircleQualityResult (see module docstring for the formulas).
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
    """Exchange and return defects at explicit phases by direct interpolation.

    Equations
    ---------
    exchange = max(|G(K1(t)) - K2(t+omega)|, |G(K2(t)) - K1(t+omega)|)
    return   = |G(G(K1(t))) - K1(t + 2 omega)|,   max over t in theta

    Inputs
    ------
    k1, k2, omega, h, spec : circle pair, rotation, learning rate, map spec
    theta : (n,) phases (radians)

    Outputs
    -------
    (exchange, return) floats; rmsprop_dynamics:circles:NonFiniteDefect when
    either is not finite.

    Legacy source: the direct-point block of fft_offgrid.verify_pair and the
    replay of verify_asym_c0_secondary_normal_crossing.py.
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
    """Max exchange defect of a pair at explicit phases (direct interpolation).

    Inputs
    ------
    k1, k2, omega, h, spec : circle pair, rotation, learning rate, map spec
    theta : (n,) phases (radians)

    Outputs
    -------
    float max(|G(K1(t)) - K2(t+omega)|, |G(K2(t)) - K1(t+omega)|) over t in
    theta. Used for caption checks such as Figure 4 (512 phases, offset 0.213).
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
    """Options of ``verify_pair_fft`` (defaults = legacy fft_offgrid.verify_pair).

    Fields
    ------
    min_test_nodes  lower bound of the FFT grid, m = max(min_test_nodes, 4 max(M1, M2))
                    (2048; the circle workflows use 4096 as the legacy scripts did)
    test_nodes      explicit m overriding the rule above (None)
    offsets         grid offsets in units of 2 pi / m (as QUALITY_OFFSETS)
    direct_points   random phases of the direct check (41)
    direct_seed     numpy default_rng seed of those phases (935)
    """

    min_test_nodes: int = 2048
    test_nodes: object = None
    offsets: tuple = QUALITY_OFFSETS
    direct_points: int = 41
    direct_seed: int = 935

    def __post_init__(self):
        require(int(self.min_test_nodes) >= 3 and (self.test_nodes is None or int(self.test_nodes) >= 3)
                and int(self.direct_points) >= 1, "rmsprop_dynamics:circles:BadVerificationOptions", f"{self}")

    def grid(self, nodes):
        """FFT grid size m for an M-node circle (Inputs: nodes M; Outputs: int m)."""
        return int(self.test_nodes) if self.test_nodes is not None else max(int(self.min_test_nodes), 4 * int(nodes))


@dataclass(frozen=True)
class FFTVerificationResult(ResultBase):
    """Output of ``verify_pair_fft`` (schema 'rmsprop-circle-fft-verification-v1').

    Fields (besides ResultBase)
    ------
    grid                    m
    rows                    per offset: offset, exchange_defect, return_defect
    offgrid, return_offgrid max over the offsets
    direct_point_exchange, direct_point_return   defects at the random phases
    direct_points, direct_seed                   their number and seed
    """

    grid: int = None
    rows: tuple = ()
    offgrid: float = None
    return_offgrid: float = None
    direct_point_exchange: float = None
    direct_point_return: float = None
    direct_points: int = None
    direct_seed: int = None

    def as_dict(self):
        """JSON-friendly dict with the legacy key names."""
        return dict(grid=self.grid, rows=[dict(r) for r in self.rows], offgrid=self.offgrid,
                    return_offgrid=self.return_offgrid, direct_point_exchange=self.direct_point_exchange,
                    direct_point_return=self.direct_point_return)


def verify_pair_fft(k1, k2, omega, h, spec, options=FFTVerificationOptions()):
    """FFT-resampled exchange and return defects (independent of ``circle_quality``).

    Equations
    ---------
    With B1 = resample(K1, m), B2 = resample(K2, m) and s = 2 pi offset / m:
        exchange = max(|G(S_s B1) - S_{s+omega} B2|, |G(S_s B2) - S_{s+omega} B1|)
        return   = |G(G(S_s B1)) - S_{s+2 omega} B1|

    Inputs
    ------
    k1, k2, omega, h, spec : as in ``circle_quality``
    options : FFTVerificationOptions

    Outputs
    -------
    FFTVerificationResult.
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
    """Numerical acceptance thresholds (legacy values).

    Fields
    ------
    max_offgrid   bound on max(offgrid, independent offgrid, independent
                  return offgrid) (1e-10)
    max_tail      bound on the Fourier tail ratio (1e-8)
    min_tangent   lower bound on the sampled tangent norm (1e-8)
    min_memory    strict lower bound on the sampled memory coordinates (0)
    """

    max_offgrid: float = 1e-10
    max_tail: float = 1e-8
    min_tangent: float = 1e-8
    min_memory: float = 0.0

    def __post_init__(self):
        require(self.max_offgrid > 0 and self.max_tail > 0 and self.min_tangent >= 0,
                "rmsprop_dynamics:circles:BadGate", "gate thresholds must be positive")


@dataclass(frozen=True)
class InvarianceGateResult(ResultBase):
    """Output of ``invariance_gate`` (schema 'rmsprop-circle-invariance-gate-v1').

    Fields (besides ResultBase; converged = the Newton flag passed in)
    ------
    passed          all five criteria hold
    max_offgrid     max(offgrid, FFT exchange, FFT return defect); offgrid_pass
    tail            Fourier tail ratio; tail_pass
    min_tangent     sampled minimum tangent norm; tangent_pass
    min_memory      sampled minimum memory coordinate; memory_pass
    options         the InvarianceGateOptions applied
    """

    passed: bool = None
    max_offgrid: float = None
    offgrid_pass: bool = None
    tail: float = None
    tail_pass: bool = None
    min_tangent: float = None
    tangent_pass: bool = None
    min_memory: float = None
    memory_pass: bool = None
    options: InvarianceGateOptions = None

    def as_dict(self):
        """JSON-friendly dict (legacy gate keys plus the thresholds)."""
        return dict(converged=self.converged, max_offgrid=self.max_offgrid, offgrid_pass=self.offgrid_pass,
                    tail=self.tail, tail_pass=self.tail_pass, min_tangent=self.min_tangent,
                    tangent_pass=self.tangent_pass, min_memory=self.min_memory, memory_pass=self.memory_pass,
                    passed=self.passed, thresholds=dict(max_offgrid=self.options.max_offgrid,
                                                        max_tail=self.options.max_tail,
                                                        min_tangent=self.options.min_tangent,
                                                        min_memory=self.options.min_memory))


def invariance_gate(converged, quality, independent, options=InvarianceGateOptions()):
    """Apply the legacy numerical invariance gate.

    Inputs
    ------
    converged   : Newton convergence flag
    quality     : CircleQualityResult
    independent : FFTVerificationResult
    options     : InvarianceGateOptions

    Outputs
    -------
    InvarianceGateResult; ``passed`` requires convergence and all four
    thresholds.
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
    """Output of ``solve_and_verify`` (schema 'rmsprop-verified-circle-v1').

    Fields (besides ResultBase; converged and residual are the corrector's)
    ------
    correction   CircleCorrectionResult
    quality      CircleQualityResult
    independent  FFTVerificationResult
    gate         InvarianceGateResult
    """

    correction: CircleCorrectionResult = None
    quality: CircleQualityResult = None
    independent: FFTVerificationResult = None
    gate: InvarianceGateResult = None

    def record(self):
        """JSON-friendly record (corrector summary, quality, FFT check, gate)."""
        return dict(corrector=self.correction.summary(), on_grid_quality=self.quality.as_dict(),
                    independent_offgrid=self.independent.as_dict(), gate=self.gate.as_dict(),
                    numerical_invariance_gate_pass=self.gate.passed, rho_P=self.correction.omega / np.pi)


def solve_and_verify(k1, k2, omega, h, spec, correction=CircleCorrectionOptions(), quality=QualityOptions(),
                     verification=FFTVerificationOptions(), gate=InvarianceGateOptions(), anchor=None,
                     direction=None):
    """Newton-correct a circle pair and apply the quality, FFT and gate checks.

    Inputs
    ------
    k1, k2, omega, h, spec : seed pair, rotation, learning rate, RMSPropMapSpec
    correction   : CircleCorrectionOptions (``correct.correct_circle_pair``)
    quality      : QualityOptions (``circle_quality``)
    verification : FFTVerificationOptions (``verify_pair_fft``)
    gate         : InvarianceGateOptions (``invariance_gate``)
    anchor, direction : optional phase condition passed to the corrector

    Outputs
    -------
    VerifiedCircleResult. The sequence is exactly the one of the legacy
    port_h10514_three_circles.py and bracket_asym_c0_secondary_normal_crossing.py.
    """
    result = correct_circle_pair(k1, k2, omega, h, spec, correction, anchor=anchor, direction=direction)
    q = circle_quality(result.k1, result.k2, result.omega, h, spec, quality)
    independent = verify_pair_fft(result.k1, result.k2, result.omega, h, spec, verification)
    verdict = invariance_gate(result.converged, q, independent, gate)
    return VerifiedCircleResult(schema="rmsprop-verified-circle-v1", converged=result.converged,
                                residual=result.residual, correction=result, quality=q, independent=independent,
                                gate=verdict)
