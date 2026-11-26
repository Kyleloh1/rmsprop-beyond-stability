"""Exact A_sym model specification and the map-parameter record.

The fixed-matrix figures of the paper use A_sym = (A_old + A_old^T)/2 computed
in exact rational arithmetic. The exact entries live in
``inputs/frozen/model/exact_model.json`` (copied from
``RMSProp-Dynamics/CAP_results/d3/source_bundle/exact_model.json``). Numerics
round each exact entry once to binary64.

Conventions
-----------
A is 3x3 symmetric; beta = 0.98 and epsilon = 1e-7 as exact binary64 values;
``RMSPropMapSpec`` carries every map parameter explicitly (no globals).

Arithmetic
----------
Exact rational arithmetic (fractions.Fraction) for the checks; one rounding
per entry to binary64.

Not claimed
-----------
The specification defines the map; it makes no statement about dynamics.

Legacy source
-------------
investigations/symmetric_routes_to_chaos_2026-09-27/code/sym_model_adapter.py
(A_SYM, the hash check and model_binding), without its monkey-patching.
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
    """Exact rational model with its binary64 rounding.

    Fields
    ------
    schema          'rmsprop-exact-model-spec-v1'
    a_fraction      3x3 tuple of Fraction, the exact A_sym entries
    a               (3,3) read-only float64, each entry rounded once
    a_hex           3x3 tuple of hex strings of ``a``
    beta_fraction   Fraction(0.98 as binary64)
    beta            0.98
    epsilon_fraction, epsilon  likewise for 1e-7
    tracks          dict name -> dict(h_fraction, h) for the proof tracks
    source_path     path of the JSON file read
    source_sha256   its SHA-256
    """

    schema: str
    a_fraction: tuple
    a: np.ndarray
    a_hex: tuple
    beta_fraction: Fraction
    beta: float
    epsilon_fraction: Fraction
    epsilon: float
    tracks: dict
    source_path: str
    source_sha256: str


def load_exact_model(path, expected_sha256=EXACT_MODEL_SHA256):
    """Load and check the exact A_sym specification.

    Inputs
    ------
    path : path-like
        ``exact_model.json``.
    expected_sha256 : str or None
        Required SHA-256 of the file (``None`` skips the check).

    Outputs
    -------
    ExactModelSpec

    Checks (all bitwise)
    --------------------
    * file SHA-256;
    * each Fraction entry equals integer_numerator / 2**57;
    * symmetry of the Fractions and of the rounded matrix;
    * the rounded matrix equals the C++ literal ``num.0/144115188075855872.0``
      used by the legacy sweep kernels;
    * beta and epsilon equal binary64 0.98 and 1e-7 exactly.

    Not claimed
    -----------
    Loading the specification makes no statement about the dynamics.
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
    """Parameters of the normalized RMSProp map, passed explicitly everywhere.

    Fields
    ------
    a               (d,d) float64 symmetric positive-definite Hessian
    beta            memory decay (default 0.98)
    one_minus_beta  binary64 value used for (1-beta); None means ``1.0-beta``
                    evaluated at run time (see constants.py for why this matters)
    epsilon         regularizer (default 1e-7)
    placement       'outside': X' = X - g/(W'+eps/h)
                    'inside' : X' = X - g/sqrt(W'*W' + eps/h**2)
    label           human-readable name recorded in receipts (e.g. 'A_sym')
    """

    a: np.ndarray
    beta: float = BETA
    one_minus_beta: object = None
    epsilon: float = EPSILON
    placement: str = "outside"
    label: str = "A_sym"
    q: float = field(init=False)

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
    """Return the ``RMSPropMapSpec`` of A_sym.

    Inputs
    ------
    model : ExactModelSpec
        From ``load_exact_model``.
    one_minus_beta : {'runtime', 'literal'}
        'runtime' uses 1.0-0.98 (kernel.cpp convention); 'literal' uses 0.02
        (asym_master_sweep.cpp / d4-d5 / adaptive convention).
    placement : {'outside', 'inside'}

    Outputs
    -------
    RMSPropMapSpec with the binary64 A_sym, beta = 0.98, the chosen binary64
    value of 1 - beta, epsilon = 1e-7 and a descriptive label.
    """
    require(one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:model:BadOneMinusBeta",
            f"one_minus_beta={one_minus_beta!r}")
    q = ONE_MINUS_BETA_RUNTIME if one_minus_beta == "runtime" else ONE_MINUS_BETA_LITERAL
    return RMSPropMapSpec(a=model.a, beta=model.beta, one_minus_beta=q, epsilon=model.epsilon,
                          placement=placement, label=f"A_sym ({one_minus_beta} 1-beta, {placement})")
