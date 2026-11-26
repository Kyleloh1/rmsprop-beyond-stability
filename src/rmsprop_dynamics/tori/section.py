"""Physical sections of a torus component and of a circle component.

Equations
---------
Section plane  { z : z_c = cut }  for one state coordinate c (default X1).

Torus section (``torus_section``). For each phi_k = 2 pi k / n_phi the torus
restricted to theta2 = phi_k is the closed curve

    theta1 -> K(theta1, phi_k) = Re sum_{m1} c_{m1}(phi_k) exp(i m1 theta1),
    c_{m1}(phi) = sum_{m2} C_{m1 m2} exp(i m2 phi),   C = fft2(K)/(n1 n2).

Sign changes of K_c(theta1, phi_k) - cut are bracketed on ``bracket_nodes``
equally spaced points of [0, 2 pi] (endpoint included), refined with Brent's
method, and filtered by  z_f > filter_lower  (default X2 > -0.5). The torus
section requires exactly one accepted root per phi_k (an increasing crossing,
i.e. positive d K_c / d theta1, by default); the result is a closed curve
of n_phi points.

Circle section (``circle_section``). The same construction for one circle
component K(theta) (M, 6) on theta_j = 2 pi j / M, returning every filtered
crossing (default: crossings in either direction on 2049 bracket nodes).

Conventions
-----------
State order X1..W3 (coordinate indices 0..5); product grid
(2 pi i/n1, 2 pi j/n2) and circle grid 2 pi j/M; FFT mode order.

Arithmetic
----------
binary64; ``scipy.optimize.brentq`` with ``xtol`` (default 1e-14) on the
exact trigonometric interpolant. The torus curves are evaluated as in the
legacy script (complex vector-matrix products inside
``numerics.fp_flags_silenced``, then ``require_finite``); circle components
are evaluated with ``circles.fourier.evaluate_grid`` (the bracket values as
one vectorized call, so their last bits can differ from the legacy
point-by-point loop; the refined roots agree to about 1e-15).

Not claimed
-----------
Floating-point root finding on a numerical parametrization; no enclosure of
the section and no transversality statement.

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_h10514_torus_pair.py:section (torus) and plot_h10514_saddle_torus_c0.py
(circle roots inside main).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ..circles import fourier as circle_fourier
from ..errors import require
from ..numerics import fp_flags_silenced, require_finite
from ..results import ResultBase, freeze
from . import fourier2


@dataclass(frozen=True)
class TorusSectionOptions:
    """Options of ``torus_section`` (defaults = legacy plot_h10514_torus_pair.section).

    Fields
    ------
    coordinate       section coordinate index (0 = X1)
    phi_count        number of theta2 values phi_k = 2 pi k/phi_count (257)
    bracket_nodes    bracketing points on [0, 2 pi], endpoint included (513)
    direction        'increasing' (legacy: values[:-1] < 0 < values[1:]),
                     'decreasing' or 'either'
    filter_coordinate, filter_lower
                     keep roots with z[filter_coordinate] > filter_lower
                     (X2 > -0.5)
    xtol             brentq absolute tolerance in theta (1e-14)
    require_single   raise unless exactly one root is kept per phi (True)
    """

    coordinate: int = 0
    phi_count: int = 257
    bracket_nodes: int = 513
    direction: str = "increasing"
    filter_coordinate: int = 1
    filter_lower: float = -0.5
    xtol: float = 1e-14
    require_single: bool = True

    def __post_init__(self):
        _validate_common(self)
        require(self.phi_count >= 3, "rmsprop_dynamics:tori:BadSection", f"phi_count={self.phi_count}")


@dataclass(frozen=True)
class CircleSectionOptions:
    """Options of ``circle_section`` (defaults = legacy plot_h10514_saddle_torus_c0.py).

    Fields
    ------
    coordinate, filter_coordinate, filter_lower, xtol : as TorusSectionOptions
    bracket_nodes    2049 (legacy np.linspace(0, 2 pi, 2049))
    direction        'either' (legacy: values[:-1] * values[1:] < 0)
    """

    coordinate: int = 0
    bracket_nodes: int = 2049
    direction: str = "either"
    filter_coordinate: int = 1
    filter_lower: float = -0.5
    xtol: float = 1e-14

    def __post_init__(self):
        _validate_common(self)


def _validate_common(options):
    require(0 <= options.coordinate < 6 and 0 <= options.filter_coordinate < 6, "rmsprop_dynamics:tori:BadSection",
            "coordinate indices must lie in 0..5")
    require(options.bracket_nodes >= 3, "rmsprop_dynamics:tori:BadSection", f"bracket_nodes={options.bracket_nodes}")
    require(options.direction in ("increasing", "decreasing", "either"), "rmsprop_dynamics:tori:BadSection",
            f"direction={options.direction!r}")
    require(options.xtol > 0, "rmsprop_dynamics:tori:BadSection", f"xtol={options.xtol}")


def _brackets(values, direction):
    if direction == "increasing":
        return np.where((values[:-1] < 0) & (values[1:] > 0))[0]
    if direction == "decreasing":
        return np.where((values[:-1] > 0) & (values[1:] < 0))[0]
    return np.where(values[:-1] * values[1:] < 0)[0]


@dataclass(frozen=True)
class TorusSectionResult(ResultBase):
    """Output of ``torus_section`` (schema 'rmsprop-torus-section-v1').

    Fields: points (n_phi, 6) states on the section (row k at phi_k); phi
    (n_phi,); theta1 (n_phi,) root phases; cut; coordinate; roots_found
    (n_phi,) number of filtered roots at each phi; max_plane_error
    (max |z_c - cut|).
    """

    points: np.ndarray = None
    phi: np.ndarray = None
    theta1: np.ndarray = None
    cut: float = 0.0
    coordinate: int = 0
    roots_found: tuple = ()
    max_plane_error: float = 0.0


def torus_section(K, cut, options=TorusSectionOptions()):
    """Section of one torus component by the plane z_c = cut (module docstring).

    Inputs
    ------
    K       : (n1, n2, 6) torus component on the product grid
    cut     : float, plane value of coordinate ``options.coordinate``
    options : TorusSectionOptions

    Outputs
    -------
    TorusSectionResult. Raises ``rmsprop_dynamics:tori:SectionRootCount`` if
    ``require_single`` and some phi_k does not have exactly one kept root
    (legacy ``assert len(roots) == 1``).
    """
    K = np.asarray(K, dtype=np.float64)
    require(K.ndim == 3 and K.shape[2] == 6, "rmsprop_dynamics:tori:WrongShape", f"K must be (n1,n2,6), got {K.shape}")
    co = fourier2.coefficients(K)
    m1, m2 = fourier2.modes(*K.shape[:2])
    ts = np.linspace(0, 2 * np.pi, options.bracket_nodes)
    c_idx = options.coordinate
    points, thetas, counts = [], [], []
    phis = np.arange(options.phi_count) * 2 * np.pi / options.phi_count
    with fp_flags_silenced():
        for phi in phis:
            _torus_phi(co, m1, m2, phi, ts, cut, options, points, thetas, counts)
    points = np.array(points)
    kept = np.array(counts) > 0
    require_finite(points[kept], "rmsprop_dynamics:tori:NonFinite", "non-finite section point")
    return TorusSectionResult(
        schema="rmsprop-torus-section-v1", points=freeze(points), phi=freeze(phis), theta1=freeze(thetas),
        cut=float(cut), coordinate=c_idx, roots_found=tuple(counts),
        max_plane_error=float(np.nanmax(np.abs(points[:, c_idx] - cut))))


def _torus_phi(co, m1, m2, phi, ts, cut, options, points, thetas, counts):
    """Roots of one theta2 = phi curve (appends to points, thetas, counts)."""
    c_idx, f_idx = options.coordinate, options.filter_coordinate
    c = np.einsum("ijc,j->ic", co, np.exp(1j * m2[0] * phi))

    def val(theta, c=c):
        return np.real(np.exp(1j * m1[:, 0] * theta) @ c)

    values = np.real(np.exp(1j * ts[:, None] * m1[:, 0]) @ c[:, c_idx]) - cut
    roots = [brentq(lambda theta: val(theta)[c_idx] - cut, ts[j], ts[j + 1], xtol=options.xtol)
             for j in _brackets(values, options.direction)]
    roots = [theta for theta in roots if val(theta)[f_idx] > options.filter_lower]
    counts.append(len(roots))
    if options.require_single:
        require(len(roots) == 1, "rmsprop_dynamics:tori:SectionRootCount",
                f"phi={phi}: {len(roots)} filtered roots, expected exactly one")
    if roots:
        points.append(val(roots[0]))
        thetas.append(roots[0])
    else:
        points.append(np.full(6, np.nan))
        thetas.append(np.nan)


@dataclass(frozen=True)
class CircleSectionResult(ResultBase):
    """Output of ``circle_section`` (schema 'rmsprop-circle-section-v1').

    Fields: points (k, 6) filtered section states in increasing theta; theta
    (k,); cut; coordinate; unfiltered_count (roots before the filter);
    max_plane_error.
    """

    points: np.ndarray = None
    theta: np.ndarray = None
    cut: float = 0.0
    coordinate: int = 0
    unfiltered_count: int = 0
    max_plane_error: float = 0.0


def circle_section(K, cut, options=CircleSectionOptions()):
    """Section of one circle component by the plane z_c = cut (module docstring).

    Inputs
    ------
    K       : (M, 6) circle component on theta_j = 2 pi j / M
    cut     : float
    options : CircleSectionOptions

    Outputs
    -------
    CircleSectionResult with every filtered crossing. Evaluation is
    ``circles.fourier.evaluate_grid``, Re(sum_m c_m exp(i m theta)) with
    c = fft(K)/M (legacy ``val``).
    """
    K = np.asarray(K, dtype=np.float64)
    require(K.ndim == 2 and K.shape[1] == 6, "rmsprop_dynamics:tori:WrongShape", f"K must be (M,6), got {K.shape}")
    c_idx, f_idx = options.coordinate, options.filter_coordinate

    def val(theta):
        return circle_fourier.evaluate_grid(K, theta)[0]

    grid = np.linspace(0, 2 * np.pi, options.bracket_nodes)
    values = circle_fourier.evaluate_grid(K, grid)[:, c_idx] - cut
    roots = [brentq(lambda theta: val(theta)[c_idx] - cut, grid[i], grid[i + 1], xtol=options.xtol)
             for i in _brackets(values, options.direction)]
    kept = [theta for theta in roots if val(theta)[f_idx] > options.filter_lower]
    points = np.array([val(theta) for theta in kept]).reshape(-1, 6)
    return CircleSectionResult(
        schema="rmsprop-circle-section-v1", points=freeze(points), theta=freeze(np.array(kept, dtype=float)),
        cut=float(cut), coordinate=c_idx, unfiltered_count=len(roots),
        max_plane_error=float(np.max(np.abs(points[:, c_idx] - cut))) if len(points) else 0.0)
