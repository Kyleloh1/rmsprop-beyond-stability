"""Distance and phase of points relative to a circle pair (basin screens).

Equations
---------
For a point z and a component K (spline of the FFT-resampled grid data):

1. nearest sample: a k-d tree over resample(K1, grid) and resample(K2, grid)
   gives the nearest sampled point, hence a component c and a phase t_0;
2. refinement: ``newton_steps`` Newton steps on the stationarity condition

       f(t) = < K(t) - z, K'(t) >,   f'(t) = |K'(t)|^2 + < K(t) - z, K''(t) >

   with each iterate clipped to [t_0 - 2 dt, t_0 + 2 dt], dt = 2 pi / grid;
3. distance d = |K(t) - z| (Euclidean in R^6); the phase is reported
   modulo 2 pi in [0, 2 pi).

Diagnostics: ``max_stationarity`` = max |f(t)| at the returned phases and
``max_grid_distance_excess`` = max(nearest-sample distance - d).

Conventions
-----------
State order X1..W3; phases in radians on the grid convention of
circles.fourier; distances in the ambient Euclidean norm.

Arithmetic
----------
binary64 (scipy cKDTree, CubicSpline).

Not claimed
-----------
A small distance after a finite orbit is a numerical observation; it is not
a proof that the orbit lies in the basin of the circle.

Legacy source
-------------
empirical_stages_A_F_2026-09-05/code/common.py:project.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..errors import require
from ..results import ResultBase, freeze
from . import fourier
from .cocycle import periodic_spline


@dataclass(frozen=True)
class ProjectionResult(ResultBase):
    """Output of ``CircleProjector.project`` (schema 'rmsprop-circle-projection-v1').

    Fields
    ------
    distance    (...) Euclidean distances to the pair (read-only)
    phase       (...) refined phases in [0, 2 pi) (radians, read-only)
    component   (...) int, 0 for K1 and 1 for K2 (read-only)
    max_stationarity, max_grid_distance_excess : diagnostics (module docstring)
    """

    distance: np.ndarray = None
    phase: np.ndarray = None
    component: np.ndarray = None
    max_stationarity: float = None
    max_grid_distance_excess: float = None

    def diagnostics(self):
        """Legacy diagnostic dict."""
        return dict(max_stationarity=self.max_stationarity, max_grid_distance_excess=self.max_grid_distance_excess)


@dataclass(frozen=True)
class ProjectionOptions:
    """Options of the projection (defaults = legacy AF.project).

    Fields
    ------
    grid          resampled points per component for the k-d tree and splines (32768)
    newton_steps  Newton refinements of the phase (8)
    workers       k-d tree query threads (4)
    """

    grid: int = 32768
    newton_steps: int = 8
    workers: int = 4

    def __post_init__(self):
        require(int(self.grid) >= 16 and int(self.newton_steps) >= 0 and int(self.workers) >= 1,
                "rmsprop_dynamics:circles:BadProjectionOptions", f"{self}")


def _wrap(phase):
    """Phases modulo 2 pi in [0, 2 pi) (np.mod can round up to 2 pi exactly)."""
    wrapped = np.mod(phase, 2 * np.pi)
    wrapped[wrapped >= 2 * np.pi] = 0.0
    return wrapped


class CircleProjector:
    """Precomputed k-d tree and splines of a circle pair (legacy AF.project).

    Inputs
    ------
    k1, k2  : (M,6) circle pair
    options : ProjectionOptions
    """

    def __init__(self, k1, k2, options=ProjectionOptions()):
        self.options = options
        grid = int(options.grid)
        self.reference = np.vstack([fourier.resample(k1, grid), fourier.resample(k2, grid)])
        self.tree = cKDTree(self.reference)
        self.splines = (periodic_spline(k1, grid), periodic_spline(k2, grid))

    def project(self, points):
        """Project points onto the pair.

        Inputs: points (..., 6). Outputs: ProjectionResult.
        """
        points = np.asarray(points, dtype=float)
        require(points.shape[-1] == 6, "rmsprop_dynamics:circles:WrongShape", "points must have last axis 6")
        shape = points.shape[:-1]
        z = points.reshape(-1, 6)
        grid = int(self.options.grid)
        discrete, index = self.tree.query(z, workers=int(self.options.workers))
        phase = 2 * np.pi * (index % grid) / grid
        component = index // grid
        distance = np.empty(len(z))
        stationarity = np.empty(len(z))
        width = 2 * np.pi / grid
        for comp, spline in enumerate(self.splines):
            mask = component == comp
            zz = z[mask]
            theta = phase[mask].copy()
            anchor = theta.copy()
            for _ in range(int(self.options.newton_steps)):
                v = spline(theta % (2 * np.pi))
                d = spline(theta % (2 * np.pi), 1)
                dd = spline(theta % (2 * np.pi), 2)
                f = np.sum((v - zz) * d, axis=1)
                df = np.sum(d * d + (v - zz) * dd, axis=1)
                step = np.divide(f, df, out=np.zeros_like(f), where=abs(df) > 1e-15)
                theta = np.clip(theta - step, anchor - 2 * width, anchor + 2 * width)
            v = spline(theta % (2 * np.pi))
            d = spline(theta % (2 * np.pi), 1)
            distance[mask] = np.linalg.norm(v - zz, axis=1)
            stationarity[mask] = abs(np.sum((v - zz) * d, axis=1))
            phase[mask] = theta
        return ProjectionResult(
            schema="rmsprop-circle-projection-v1", distance=freeze(distance.reshape(shape)),
            phase=freeze(_wrap(phase).reshape(shape)),
            component=freeze(component.reshape(shape), dtype=None),
            max_stationarity=float(np.max(stationarity)) if len(z) else 0.0,
            max_grid_distance_excess=float(np.max(discrete - distance)) if len(z) else 0.0)


def project_points(k1, k2, points, options=ProjectionOptions()):
    """Distance and phase of points relative to a circle pair.

    Inputs
    ------
    k1, k2  : (M,6) circle pair
    points  : (..., 6) states
    options : ProjectionOptions

    Outputs
    -------
    ProjectionResult of ``CircleProjector(k1, k2, options).project(points)``.
    """
    return CircleProjector(k1, k2, options).project(points)
