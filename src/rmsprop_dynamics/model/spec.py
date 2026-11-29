"""The exact A_sym model and the parameter record of the RMSProp map.

A_sym = (A_old + A_old^T)/2 is stored in exact rational form in
``inputs/frozen/model/exact_model.json``; numerics round each entry once to binary64.
beta = 0.98 and epsilon = 1e-7 are exact binary64 values. ``RMSPropMapSpec`` carries
every map parameter explicitly.
"""

import hashlib
import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..constants import BETA, EPSILON, EXACT_MODEL_SHA256, ONE_MINUS_BETA_LITERAL, ONE_MINUS_BETA_RUNTIME
from ..errors import require

COMMON_DENOMINATOR = 144115188075855872  # 2**57


@dataclass(frozen=True)
class ExactModelSpec:
    """Exact rational A_sym with its binary64 rounding, as read from the model file."""

    schema: str
    a_fraction: tuple  # 3x3 tuple of Fraction, the exact entries
    a: np.ndarray  # (3,3) read-only float64, each entry rounded once
    a_hex: tuple  # hex strings of a
    beta_fraction: Fraction  # Fraction of binary64 0.98
    beta: float
    epsilon_fraction: Fraction  # Fraction of binary64 1e-7
    epsilon: float
    tracks: dict  # name -> dict(h_fraction, h) of the proof tracks
    source_path: str
    source_sha256: str  # SHA-256 of the file at source_path


def load_exact_model(path, expected_sha256=EXACT_MODEL_SHA256):
    """Load ``exact_model.json`` and check it bitwise; ``expected_sha256=None`` skips the hash check.

    Each entry must equal integer_numerator/2**57, the matrix must be symmetric before and
    after rounding, the rounded matrix must equal the C++ literal ``num.0/144115188075855872.0``
    of the published sweeps, and beta and epsilon must be binary64 0.98 and 1e-7.
    """
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        require(digest == expected_sha256, "rmsprop_dynamics:model:SpecHashMismatch",
                f"{path} has sha256 {digest}, expected {expected_sha256}")
    spec = json.loads(raw)
    a_fraction = tuple(tuple(Fraction(v) for v in row) for row in spec["A"])
    require(len(a_fraction) == 3 and all(len(r) == 3 for r in a_fraction),
            "rmsprop_dynamics:model:WrongShape", "A must be 3x3")
    denominator = int(spec["common_denominator"])
    require(denominator == COMMON_DENOMINATOR, "rmsprop_dynamics:model:WrongDenominator",
            f"common denominator {denominator} != 2**57")
    numerators = spec["integer_numerator"]
    for i in range(3):
        for j in range(3):
            require(a_fraction[i][j] == Fraction(int(numerators[i][j]), denominator),
                    "rmsprop_dynamics:model:NumeratorMismatch", f"entry ({i},{j}) mismatch")
            require(a_fraction[i][j] == a_fraction[j][i], "rmsprop_dynamics:model:NotSymmetric",
                    f"entry ({i},{j}) not symmetric")
    a = np.array([[float(v) for v in row] for row in a_fraction], dtype=np.float64)
    literal = np.array([[float(numerators[i][j]) / float(denominator) for j in range(3)] for i in range(3)])
    require(np.array_equal(a, a.T), "rmsprop_dynamics:model:NotSymmetric", "rounded A not symmetric")
    require(np.array_equal(a, literal), "rmsprop_dynamics:model:LiteralMismatch",
            "rounded A differs from the C++ literal num/2**57")
    beta_fraction = Fraction(spec["beta"])
    epsilon_fraction = Fraction(spec["epsilon"])
    require(beta_fraction == Fraction.from_float(BETA), "rmsprop_dynamics:model:BetaMismatch", "beta != 0.98")
    require(epsilon_fraction == Fraction.from_float(EPSILON), "rmsprop_dynamics:model:EpsilonMismatch",
            "epsilon != 1e-7")
    tracks = {name: dict(h_fraction=Fraction(t["h"]), h=float(Fraction(t["h"])))
              for name, t in spec.get("tracks", {}).items()}
    a.setflags(write=False)
    return ExactModelSpec(
        schema="rmsprop-exact-model-spec-v1", a_fraction=a_fraction, a=a,
        a_hex=tuple(tuple(float(v).hex() for v in row) for row in a),
        beta_fraction=beta_fraction, beta=float(beta_fraction),
        epsilon_fraction=epsilon_fraction, epsilon=float(epsilon_fraction),
        tracks=tracks, source_path=str(path), source_sha256=digest)


@dataclass(frozen=True)
class RMSPropMapSpec:
    """Parameters of the normalized RMSProp map of ``model.maps``."""

    a: np.ndarray  # (d,d) symmetric positive-definite Hessian
    beta: float = BETA  # memory decay
    # binary64 value used for 1-beta; None means 1.0-beta at run time (see constants.py)
    one_minus_beta: object = None
    epsilon: float = EPSILON
    placement: str = "outside"  # 'outside': X' = X - g/(W'+eps/h); 'inside': X' = X - g/sqrt(W'W' + eps/h^2)
    label: str = "A_sym"  # name recorded in receipts
    q: float = field(init=False)  # the value used for 1-beta, set in __post_init__

    def __post_init__(self):
        a = np.array(self.a, dtype=np.float64, copy=True)
        require(a.ndim == 2 and a.shape[0] == a.shape[1], "rmsprop_dynamics:model:WrongShape",
                f"A must be square, got {a.shape}")
        require(np.all(np.isfinite(a)), "rmsprop_dynamics:model:NonFinite", "A has non-finite entries")
        require(0.0 <= self.beta < 1.0, "rmsprop_dynamics:model:BadBeta", f"beta={self.beta}")
        require(self.epsilon > 0, "rmsprop_dynamics:model:BadEpsilon", f"epsilon={self.epsilon}")
        require(self.placement in ("outside", "inside"), "rmsprop_dynamics:model:BadPlacement",
                f"placement={self.placement!r}")
        a.setflags(write=False)
        object.__setattr__(self, "a", a)
        q = (1.0 - self.beta) if self.one_minus_beta is None else float(self.one_minus_beta)
        require(0.0 < q <= 1.0 and abs(q - (1.0 - self.beta)) <= 1e-12, "rmsprop_dynamics:model:BadOneMinusBeta",
                f"one_minus_beta={q!r} must be a binary64 value of 1-beta (beta={self.beta!r})")
        object.__setattr__(self, "q", q)

    @property
    def dimension(self):
        """Number of parameters d (the state has 2d coordinates)."""
        return self.a.shape[0]

    def describe(self):
        """JSON-friendly record of every parameter, with hex bit patterns."""
        return dict(label=self.label, placement=self.placement,
                    a_hex=[[float(v).hex() for v in row] for row in self.a],
                    beta_hex=float(self.beta).hex(), one_minus_beta_hex=float(self.q).hex(),
                    epsilon_hex=float(self.epsilon).hex())


def a_sym_spec(model, one_minus_beta="runtime", placement="outside"):
    """The ``RMSPropMapSpec`` of A_sym.

    ``one_minus_beta`` is 'runtime' (1.0-0.98, used by the trajectory kernels) or 'literal'
    (0.02, used by the master sweep and the d4-d5 and adaptive figures).
    """
    require(one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:model:BadOneMinusBeta",
            f"one_minus_beta={one_minus_beta!r}")
    q = ONE_MINUS_BETA_RUNTIME if one_minus_beta == "runtime" else ONE_MINUS_BETA_LITERAL
    return RMSPropMapSpec(a=model.a, beta=model.beta, one_minus_beta=q, epsilon=model.epsilon,
                          placement=placement, label=f"A_sym ({one_minus_beta} 1-beta, {placement})")
