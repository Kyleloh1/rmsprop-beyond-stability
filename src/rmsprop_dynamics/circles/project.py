"""Distance and phase of points relative to a circle pair, for basin screens.

A k-d tree over the FFT-resampled components gives the nearest sample, hence a component and a phase t_0.
Newton steps on f(t) = <K(t) - z, K'(t)> = 0 for a periodic spline K refine the phase, each iterate clipped
to [t_0 - 2 dt, t_0 + 2 dt] with dt = 2 pi / grid. The distance is |K(t) - z| in R^6 and the phase is
reported in [0, 2 pi). The diagnostics are max |f(t)| and the largest excess of the nearest-sample distance
over the refined one.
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
    """Nearest points of a circle pair to given states, from ``CircleProjector.project``.

    The arrays have the shape of the points without their last axis.
    """

    distance: np.ndarray = None  # Euclidean distances to the pair
    phase: np.ndarray = None  # refined phases in [0, 2 pi)
    component: np.ndarray = None  # 0 for K1, 1 for K2
    max_stationarity: float = None  # max |f(t)| at the returned phases
    max_grid_distance_excess: float = None  # max(nearest-sample distance - distance)

    def diagnostics(self):
        """Return the two accuracy measures of the projection as a dict for JSON."""
        return dict(max_stationarity=self.max_stationarity, max_grid_distance_excess=self.max_grid_distance_excess)


@dataclass(frozen=True)
class ProjectionOptions:
    """Settings of ``CircleProjector``."""


    grid: int = 32768  # resampled points per component for the k-d tree and splines
    newton_steps: int = 8  # Newton refinements of the phase
    workers: int = 4  # k-d tree query threads

    def __post_init__(self):
        """Check that the grid, step count and thread count are in range."""
        require(int(self.grid) >= 16 and int(self.newton_steps) >= 0 and int(self.workers) >= 1,
                "rmsprop_dynamics:circles:BadProjectionOptions", f"{self}")


def _wrap(phase):
    """Return the phases modulo 2 pi, in [0, 2 pi); ``np.mod`` alone can round up to 2 pi."""
    wrapped = np.mod(phase, 2 * np.pi)
    wrapped[wrapped >= 2 * np.pi] = 0.0
    return wrapped


class CircleProjector:
    """Finds the nearest point of a circle pair, given as (M, 6) grids, to any number of states.

    The k-d tree and splines described at the top of this module are built once and used for every call.
    """

    def __init__(self, k1, k2, options=ProjectionOptions()):
        """Resample K1 and K2 to ``options.grid`` points and build the k-d tree and the periodic splines."""
        self.options = options
        grid = int(options.grid)
        self.reference = np.vstack([fourier.resample(k1, grid), fourier.resample(k2, grid)])
        self.tree = cKDTree(self.reference)
        self.splines = (periodic_spline(k1, grid), periodic_spline(k2, grid))

    def project(self, points):
        """Return the distance, phase and component of the nearest point of the pair to each (..., 6) state.

        The result is a ``ProjectionResult``; the method is at the top of this module.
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
    """Return the ``ProjectionResult`` of (..., 6) states relative to a circle pair, with a new ``CircleProjector``."""
    return CircleProjector(k1, k2, options).project(points)
