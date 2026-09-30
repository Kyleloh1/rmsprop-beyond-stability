"""Requalify a stored period-two branch table under another matrix (diagnostic).

The legacy period-two synthesis (Case A) was computed with the A_old Euler
matrix. Its 28 MB point table ``all_branch_points.csv`` was later re-evaluated
under A_sym: every stored orbit X at its stored h is inserted into the A_sym
reduced equation and its Floquet spectral radius is recomputed with the A_sym
Jacobian. This module is the saved form of that unsaved requalification.

Equations
---------
    g        = A X                             (numpy.einsum('ij,kj->ki', optimize=False))
    residual = max_i | g_i - (2 eps / h) X_i / (1 - 2|X_i|) |     (gradient form, c = eps/h;
               the legacy receipt called its maximum 'max_reduced_residual')
    M        = DG(-X,|g|) DG(X,|g|),  radius = max |eig M|   (``symmetric.period_two_multipliers``
               with W = |g|, the memory coordinates of the heredoc)
    change   = | radius_new - radius_stored |
    flips(t) = #{ rows with |radius_new - 1| > t and |radius_stored - 1| > t
                  whose sides of 1 differ },  t in (1e-3, 1e-5, 1e-7)

Inputs
------
A CSV file with columns case_id, X1, X2, X3, h and spectral_radius (rows with an
empty spectral_radius are skipped, as in the legacy heredoc).

Conventions
-----------
Multipliers per P = G o G. The stored table's own map (A_old) is not used.

Arithmetic
----------
binary64; the product A X uses einsum with optimize=False, the operation of the
legacy heredoc, for the residual and for the memory coordinates W = |g| passed
to ``symmetric.period_two_multipliers`` (whose Jacobians form A X with
``model.maps.matvec``). With W = |A X| from matvec instead, the p99
spectral-radius change becomes 6.82e-13 instead of the legacy 7.89e-13: the
einsum product (which may fuse multiply-adds on arm64) and matvec differ in
the last bit and near-singular rows amplify that.

Not claimed
-----------
A residual/spectrum re-evaluation of stored floating-point points; it does not
re-solve the branches under A_sym and certifies nothing.

Legacy source
-------------
Unsaved heredoc in RMSProp-Dynamics/.specstory/history/
2026-09-28_02-27-26Z-can-you-conduct-a.md (about line 4411), which wrote
investigations/symmetric_routes_to_chaos_2026-09-27/data/
A_sym_period_two_figure_requalification.json.
"""

import csv
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ..errors import require
from ..io.manifest import sha256_file
from ..results import History, ResultBase
from .symmetric import StabilityOptions, _positive, period_two_multipliers


@dataclass(frozen=True)
class Requalification(ResultBase):
    """Summary of a branch-table requalification.

    Fields (besides ResultBase; residual = max gradient-form residual)
    ------
    rows                        number of rows used
    max_gradient_residual       max over rows of the gradient-form residual
                                (legacy receipt key 'max_reduced_residual')
    p99_gradient_residual       its 99th percentile (numpy.quantile, linear)
                                (legacy receipt key 'p99_reduced_residual')
    max_spectral_radius_change, p99_spectral_radius_change
    undefined_rows              rows whose multipliers are undefined (zero memory)
    sign_flips                  read-only mapping tolerance -> (flips, rows compared)
    source_sha256               SHA-256 of the CSV read ('' for arrays)
    """

    rows: int = 0
    max_gradient_residual: float = float("nan")
    p99_gradient_residual: float = float("nan")
    max_spectral_radius_change: float = float("nan")
    p99_spectral_radius_change: float = float("nan")
    undefined_rows: int = 0
    sign_flips: object = None
    source_sha256: str = ""


def read_branch_table(path, case_id="A"):
    """Read the stored orbits of one case from a legacy branch CSV.

    Inputs
    ------
    path    : CSV with columns case_id, X1, X2, X3, h, spectral_radius
    case_id : case to read ('A'); rows with an empty spectral_radius are skipped

    Outputs
    -------
    (X (n,3), h (n,), stored spectral radius (n,)) float64 arrays.
    """
    xs, hs, radius = [], [], []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row["case_id"] != case_id or not row["spectral_radius"]:
                continue
            xs.append([float(row[f"X{j}"]) for j in (1, 2, 3)])
            hs.append(float(row["h"]))
            radius.append(float(row["spectral_radius"]))
    return np.array(xs), np.array(hs), np.array(radius)


def requalify_arrays(x, h, stored_radius, spec, tolerances=(1e-3, 1e-5, 1e-7)):
    """Requalify stored orbits (X, h, stored spectral radius) under ``spec`` (see module docstring).

    Inputs
    ------
    x : (n,3);  h : (n,) learning rates > 0;  stored_radius : (n,)
    spec : RMSPropMapSpec of the new matrix (its 1-beta choice is part of the spec)
    tolerances : sign-flip thresholds (1e-3, 1e-5, 1e-7)

    Outputs
    -------
    Requalification (source_sha256 empty).
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    require(x.ndim == 2 and x.shape[1] == spec.dimension and len(h) == len(x) == len(stored_radius) and len(x) > 0,
            "rmsprop_supp:period_two:BadTable", "x (n,d), h (n,) and radius (n,) must agree and be non-empty")
    require(np.all(h > 0) and all(_positive(t) for t in tolerances), "rmsprop_supp:period_two:BadTable",
            "h and tolerances must be positive")
    g = np.einsum("ij,kj->ki", spec.a, x, optimize=False)
    two_eps = 2 * spec.epsilon
    res = np.max(np.abs(g - two_eps / h[:, None] * x / (1 - 2 * np.abs(x))), axis=1)
    new = np.empty(len(x))
    stability = StabilityOptions()
    for k in range(len(x)):
        values, _ = period_two_multipliers(x[k], h[k], spec, stability, w=np.abs(g[k]))
        new[k] = float(np.max(np.abs(values)))
    old = np.asarray(stored_radius, dtype=float)
    defined = np.isfinite(new)
    change = np.abs(new[defined] - old[defined])
    flips = {}
    for tol in tolerances:
        mask = defined & (np.abs(new - 1) > tol) & (np.abs(old - 1) > tol)
        flips[repr(tol)] = (int(np.count_nonzero((new[mask] < 1) != (old[mask] < 1))), int(mask.sum()))
    history = History().append(0, "rows", len(x)).append(0, "undefined_rows", int(np.sum(~defined)))
    return Requalification(schema="rmsprop-period-two-requalification-v1", converged=None,
                           residual=float(res.max()), history=history, rows=len(x),
                           max_gradient_residual=float(res.max()), p99_gradient_residual=float(np.quantile(res, .99)),
                           max_spectral_radius_change=float(change.max()),
                           p99_spectral_radius_change=float(np.quantile(change, .99)),
                           undefined_rows=int(np.sum(~defined)), sign_flips=MappingProxyType(flips))


def requalify_branch_table(path, spec, case_id="A", tolerances=(1e-3, 1e-5, 1e-7)):
    """Read a legacy branch CSV and requalify its ``case_id`` rows under ``spec``.

    Inputs
    ------
    path : legacy all_branch_points.csv;  spec : RMSPropMapSpec of the new matrix
    case_id : legacy case ('A');  tolerances : sign-flip thresholds

    Outputs
    -------
    Requalification with ``source_sha256`` of the CSV.
    """
    path = Path(path)
    require(path.is_file(), "rmsprop_supp:period_two:MissingTable", f"missing branch table {path}")
    x, h, radius = read_branch_table(path, case_id)
    result = requalify_arrays(x, h, radius, spec, tolerances)
    return replace(result, source_sha256=sha256_file(path))
