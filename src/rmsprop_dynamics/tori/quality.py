"""Invariance defects and geometric quality diagnostics of a torus component.

Equations
---------
For a torus component K on the (n1, n2) grid with rotation vector Omega
(radians per P return) the invariance defect is

    E(theta) = P(K(theta)) - K(theta + Omega),     P = G o G.

* nodal residual   max |E| over the computational grid nodes;
* off-grid defect  max |E| after Fourier-resampling K to finer grids and
                   shifting the resampled field by a fixed phase offset, so
                   that the evaluation points are not computational nodes;
* tangent singular value  smallest singular value of the 6x2 tangent matrix
                   [D_1 K, D_2 K] over the grid (immersion diagnostic);
* memory           min W_i over the grid (the map needs W' > 0);
* spectral tails   largest coefficient modulus near the Nyquist edge of each
                   axis (``fourier2.tail_amplitudes``).

Legacy grid rules and offsets (torus.quality)
---------------------------------------------
test grids   (2 n1 + 1, 2 n2 + 1) and (3 n1, 3 n2)
offsets      (0.371, 0.237) and (0.1414, 0.618) radians, applied as the
             spectral shift K(theta + offset) of the resampled field
tails        |m1| >= n1//2 - 2 and |m2| >= n2//2 - 1

Conventions
-----------
State order X1..W3; code F == paper G; P = G o G; Omega per P return.

Arithmetic
----------
binary64; the map is ``model.maps.rmsprop_return`` through
``tori.invariance`` (explicit left-to-right sums A X, no BLAS), so values can
differ from the legacy BLAS evaluation in the last bits.

Not claimed
-----------
Sampled floating-point defects; no enclosure of the defect between samples,
no existence or normal-hyperbolicity statement.

Legacy source
-------------
RMSProp-Dynamics/investigations/torus_downward_2026-09-05/code/torus.py:
quality (P and DP now live in ``tori.invariance``).
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..results import ResultBase
from . import fourier2
from .invariance import invariance_defect, torus_return, validate_torus


@dataclass(frozen=True)
class TorusQualityOptions:
    """Options of ``torus_quality`` (defaults = legacy torus.quality).

    Fields
    ------
    grid_rules   tuple of ((a1, b1), (a2, b2)): test grid (a1 n1 + b1, a2 n2 + b2);
                 default (((2,1),(2,1)), ((3,0),(3,0)))
    offsets      phase offsets (radians) applied to each resampled field;
                 default ((0.371, 0.237), (0.1414, 0.618))
    tail_margins (margin1, margin2) of ``fourier2.tail_amplitudes``; default (2, 1)
    """

    grid_rules: tuple = (((2, 1), (2, 1)), ((3, 0), (3, 0)))
    offsets: tuple = ((0.371, 0.237), (0.1414, 0.618))
    tail_margins: tuple = (2, 1)

    def __post_init__(self):
        require(len(self.grid_rules) >= 1 and all(len(r) == 2 and all(len(p) == 2 for p in r)
                                                  for r in self.grid_rules),
                "rmsprop_dynamics:tori:BadGridRules", f"grid_rules={self.grid_rules}")
        require(len(self.offsets) >= 1 and all(len(o) == 2 for o in self.offsets),
                "rmsprop_dynamics:tori:BadOffsets", f"offsets={self.offsets}")
        require(len(self.tail_margins) == 2 and min(self.tail_margins) >= 0,
                "rmsprop_dynamics:tori:BadTailMargins", f"tail_margins={self.tail_margins}")


@dataclass(frozen=True)
class TorusQualityResult(ResultBase):
    """Output of ``torus_quality`` (schema 'rmsprop-torus-quality-v1').

    Fields (besides ResultBase)
    ------
    shape                 (n1, n2) of the computational grid
    h                     learning rate used
    nodal_residual        max |E| on the computational nodes
    offgrid               max over all test grids and offsets
    offgrid_each          tuple, one value per (grid, offset) in loop order
                          (grids outer, offsets inner, as the legacy code)
    test_grids            tuple of (n1', n2')
    offsets               tuple of offsets (radians)
    min_tangent_singular  smallest singular value of [D_1 K, D_2 K]
    min_memory            min over nodes of W1, W2, W3
    tail1, tail2          spectral tail amplitudes
    """

    shape: tuple = ()
    h: float = 0.0
    nodal_residual: float = 0.0
    offgrid: float = 0.0
    offgrid_each: tuple = ()
    test_grids: tuple = ()
    offsets: tuple = ()
    min_tangent_singular: float = 0.0
    min_memory: float = 0.0
    tail1: float = 0.0
    tail2: float = 0.0

    def as_dict(self):
        """JSON-friendly dict with the legacy key names plus the nodal residual."""
        return dict(shape=list(self.shape), h_hex=float(self.h).hex(), nodal_residual=self.nodal_residual,
                    offgrid=self.offgrid, offgrid_each=list(self.offgrid_each),
                    test_grids=[list(g) for g in self.test_grids], offsets=[list(o) for o in self.offsets],
                    min_tangent_singular=self.min_tangent_singular, min_memory=self.min_memory,
                    tail1=self.tail1, tail2=self.tail2)


def torus_quality(K, omega, h, spec, options=TorusQualityOptions()):
    """Nodal and off-grid invariance defects, immersion, memory and tails of a torus.

    Inputs
    ------
    K       : (n1, n2, 6) torus component on the product grid
    omega   : (2,) rotation vector of P (radians per P return)
    h       : learning rate (> 0)
    spec    : RMSPropMapSpec (A_sym for the paper), d = 3, epsilon outside
    options : TorusQualityOptions

    Outputs
    -------
    TorusQualityResult (see class docstring). The quantities are defined in
    the module docstring; ``offgrid`` is the legacy acceptance quantity
    (paper: "the two-tori shown nearby have defects below 3e-12").

    Conventions / arithmetic / not claimed: see module docstring.
    Legacy source: torus.py:quality (plus the nodal residual of
    plot_h10514_torus_pair.py).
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
