"""Invariance defects and geometric diagnostics of a torus component.

The nodal residual is max |E| of the invariance defect E of tori.invariance on the computational nodes. The
off-grid defect is max |E| after Fourier-resampling K to the grids (2 n1 + 1, 2 n2 + 1) and (3 n1, 3 n2) and
shifting the resampled field by the phase offsets (0.371, 0.237) and (0.1414, 0.618) radians, so that no
evaluation point is a computational node. The tangent singular value is the smallest singular value of
[D_1 K, D_2 K] over the grid (an immersion check), the memory is min W_i (the map needs W > 0), and the tails
are those of ``fourier2.tail_amplitudes``. The map uses explicit sums for A X; the saved values used BLAS,
so they can differ in the last bits.
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..results import ResultBase
from . import fourier2
from .invariance import invariance_defect, torus_return, validate_torus


@dataclass(frozen=True)
class TorusQualityOptions:
    """Settings of ``torus_quality``: the test grids, phase offsets and Fourier tail ranges."""


    grid_rules: tuple = (((2, 1), (2, 1)), ((3, 0), (3, 0)))  # test grid (a1 n1 + b1, a2 n2 + b2) per rule
    offsets: tuple = ((0.371, 0.237), (0.1414, 0.618))  # phase offsets (radians) applied to each resampled field
    tail_margins: tuple = (2, 1)  # (margin1, margin2) of ``fourier2.tail_amplitudes``

    def __post_init__(self):
        """Check that grid rules, offsets and tail margins have the right form."""
        require(len(self.grid_rules) >= 1 and all(len(r) == 2 and all(len(p) == 2 for p in r)
                                                  for r in self.grid_rules),
                "rmsprop_dynamics:tori:BadGridRules", f"grid_rules={self.grid_rules}")
        require(len(self.offsets) >= 1 and all(len(o) == 2 for o in self.offsets),
                "rmsprop_dynamics:tori:BadOffsets", f"offsets={self.offsets}")
        require(len(self.tail_margins) == 2 and min(self.tail_margins) >= 0,
                "rmsprop_dynamics:tori:BadTailMargins", f"tail_margins={self.tail_margins}")


@dataclass(frozen=True)
class TorusQualityResult(ResultBase):
    """Invariance errors and geometric diagnostics of a torus component, from ``torus_quality``."""


    shape: tuple = ()  # (n1, n2) of the computational grid
    h: float = 0.0
    nodal_residual: float = 0.0  # max |E| on the computational nodes
    offgrid: float = 0.0  # max over all test grids and offsets
    offgrid_each: tuple = ()  # one value per (grid, offset), grids outer, offsets inner
    test_grids: tuple = ()  # (n1', n2') per grid rule
    offsets: tuple = ()
    min_tangent_singular: float = 0.0  # smallest singular value of [D_1 K, D_2 K]
    min_memory: float = 0.0  # min over nodes of W1, W2, W3
    tail1: float = 0.0  # spectral tail amplitudes
    tail2: float = 0.0

    def as_dict(self):
        """Return the results as a dict for JSON, with the key names of the saved files plus the nodal residual."""
        return dict(shape=list(self.shape), h_hex=float(self.h).hex(), nodal_residual=self.nodal_residual,
                    offgrid=self.offgrid, offgrid_each=list(self.offgrid_each),
                    test_grids=[list(g) for g in self.test_grids], offsets=[list(o) for o in self.offsets],
                    min_tangent_singular=self.min_tangent_singular, min_memory=self.min_memory,
                    tail1=self.tail1, tail2=self.tail2)


def torus_quality(K, omega, h, spec, options=TorusQualityOptions()):
    """Measure the invariance error of a torus on and between its nodes, its immersion, memory and tails.

    ``K`` is (n1, n2, 6) and ``omega`` (2,) in radians per P return; the quantities are defined at the top of
    this module. ``offgrid`` decides acceptance; the paper reports values below 3e-12 for the tori it shows.
    """
    K, omega = validate_torus(K, omega, h, spec)
    n1, n2 = K.shape[:2]
    nodal = float(np.max(np.abs(invariance_defect(K, omega, h, spec))))
    each, grids = [], []
    for (a1, b1), (a2, b2) in options.grid_rules:
        m1, m2 = a1 * n1 + b1, a2 * n2 + b2
        grids.append((m1, m2))
        fine = fourier2.resize(K, m1, m2)
        for offset in options.offsets:
            shifted = fourier2.spectral_shift(fine, np.asarray(offset, dtype=float))
            each.append(float(np.max(np.abs(torus_return(shifted, h, spec)
                                            - fourier2.spectral_shift(shifted, omega)))))
    tangent = np.stack([fourier2.spectral_derivative(K, 0), fourier2.spectral_derivative(K, 1)], axis=-1)
    singular = np.linalg.svd(tangent.reshape(-1, 6, 2), compute_uv=False)
    tail1, tail2 = fourier2.tail_amplitudes(K, *options.tail_margins)
    return TorusQualityResult(
        schema="rmsprop-torus-quality-v1", shape=(n1, n2), h=float(h), nodal_residual=nodal,
        offgrid=max(each), offgrid_each=tuple(each), test_grids=tuple(grids),
        offsets=tuple(tuple(map(float, o)) for o in options.offsets),
        min_tangent_singular=float(singular[:, -1].min()), min_memory=float(K[:, :, 3:].min()),
        tail1=tail1, tail2=tail2)
