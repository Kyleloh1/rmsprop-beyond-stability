"""The exact A model and the parameter record of the RMSProp map.

The symmetric matrix A is stored in exact rational form in
``inputs/saved/model/exact_model.json``; numerics round each entry once to binary64.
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
    """The paper's model as read from the model file: A, beta and eps, exactly and rounded to double precision."""

    schema: str
    a_fraction: tuple  # 3x3 tuple of Fraction, the exact entries
    a: np.ndarray  # (3,3) read-only float64, each entry rounded once
    a_hex: tuple  # hex strings of a
    beta_fraction: Fraction  # Fraction of binary64 0.98
    beta: float
    epsilon_fraction: Fraction  # Fraction of binary64 1e-7
    epsilon: float
    source_path: str
    source_sha256: str  # SHA-256 of the file at source_path


def load_exact_model(path, expected_sha256=EXACT_MODEL_SHA256):
    """Read the matrix A, beta and eps from ``exact_model.json``, check them and return an ``ExactModelSpec``.

    The SHA-256 of the file must equal ``expected_sha256`` (None skips this check). Each entry must
    equal integer_numerator/2**57, the matrix must be symmetric before and after rounding, the
    rounded matrix must equal ``num.0/144115188075855872.0`` evaluated in binary64, and beta and
    epsilon must be binary64 0.98 and 1e-7.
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
            "rounded A differs from num/2**57 in binary64")
    beta_fraction = Fraction(spec["beta"])
    epsilon_fraction = Fraction(spec["epsilon"])
    require(beta_fraction == Fraction.from_float(BETA), "rmsprop_dynamics:model:BetaMismatch", "beta != 0.98")
    require(epsilon_fraction == Fraction.from_float(EPSILON), "rmsprop_dynamics:model:EpsilonMismatch",
            "epsilon != 1e-7")
    a.setflags(write=False)
    return ExactModelSpec(
        schema="rmsprop-exact-model-spec-v1", a_fraction=a_fraction, a=a,
        a_hex=tuple(tuple(float(v).hex() for v in row) for row in a),
        beta_fraction=beta_fraction, beta=float(beta_fraction),
        epsilon_fraction=epsilon_fraction, epsilon=float(epsilon_fraction),
        source_path=str(path), source_sha256=digest)


@dataclass(frozen=True)
class RMSPropMapSpec:
    """All parameters of the normalized RMSProp map of ``model.maps`` except the learning rate h."""

    a: np.ndarray  # (d,d) symmetric positive-definite Hessian
    beta: float = BETA  # memory decay
    # binary64 value used for 1-beta; None means 1.0-beta at run time (see constants.py)
    one_minus_beta: object = None
    epsilon: float = EPSILON
    placement: str = "outside"  # 'outside': X' = X - g/(W'+eps/h); 'inside': X' = X - g/sqrt(W'W' + eps/h^2)
    label: str = "A"  # name recorded in receipts
    q: float = field(init=False)  # the value used for 1-beta, set in __post_init__

    def __post_init__(self):
        """Check the parameters, replace ``a`` by a read-only float64 copy and set ``q``, the value of 1 - beta."""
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
        """Number d of parameters X_1..X_d; the state has 2d coordinates."""
        return self.a.shape[0]

    def describe(self):
        """Return a dict of all parameters for JSON receipts, with each float as a hex string."""
        return dict(label=self.label, placement=self.placement,
                    a_hex=[[float(v).hex() for v in row] for row in self.a],
                    beta_hex=float(self.beta).hex(), one_minus_beta_hex=float(self.q).hex(),
                    epsilon_hex=float(self.epsilon).hex())


def model_spec(model, one_minus_beta="runtime", placement="outside"):
    """Return the ``RMSPropMapSpec`` of the paper's matrix A.

    ``model`` is the ``ExactModelSpec`` of ``load_exact_model``. ``one_minus_beta`` chooses the
    double-precision value of 1 - beta: 'runtime' is 1.0-0.98, used by the trajectory kernels, and
    'literal' is 0.02, used by the master sweep and the d4-d5 and adaptive figures.
    ``placement`` is 'outside' or 'inside', where the regularizer stands relative to the root.
    """
    require(one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:model:BadOneMinusBeta",
            f"one_minus_beta={one_minus_beta!r}")
    q = ONE_MINUS_BETA_RUNTIME if one_minus_beta == "runtime" else ONE_MINUS_BETA_LITERAL
    return RMSPropMapSpec(a=model.a, beta=model.beta, one_minus_beta=q, epsilon=model.epsilon,
                          placement=placement, label=f"A ({one_minus_beta} 1-beta, {placement})")
