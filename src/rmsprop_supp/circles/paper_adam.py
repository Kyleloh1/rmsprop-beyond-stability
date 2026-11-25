"""Plot samples from the archived November manuscript's Adam continuation paths.

Conventions
-----------
The autonomous Adam state is (X, M, W). One iterate is G_beta1; P is its square.
The angular shift at a stored node is for P.

Arithmetic
----------
NumPy binary64 Fourier interpolation and the fixed symmetric Hessian.

Not claimed
-----------
An off-grid residual check does not certify existence or termination of a branch.
"""

import numpy as np

from .adam_palc import offgrid_defect
from .adam_circle import circle_pair_curves
from ..verification import check_bound


def paper_adam_branch(ctx, branch, indices, spec):
    """Return plotted pairs under G and verify their sampled P = G² defects.

    Inputs
    ------
    ctx : output context; records receipted input and checks
    branch : 0 for the lower learning rate, 1 for the higher
    indices : source indices of plotted nodes; 0 selects the initial point
    spec : autonomous Adam map specification

    Outputs
    -------
    Learning rate, selected triples (K, G_beta1(K), beta1), and the last triple.
    """
    with np.load(ctx.frozen("paper_2026_11/adam_continuation.npz")) as data:
        h = float(data[f"h_{branch}"])
        path = data[f"path_{branch}"]
        points = [data[f"matched_{branch}_{i}"] if i else path[0] for i in indices]
    curves = []
    for label, point in zip((*indices, "last"), (*points, path[-1]), strict=True):
        k = point[:-2].reshape(-1, 9)
        delta, beta1 = map(float, point[-2:])
        defect = offgrid_defect(k, delta, beta1, h, spec, offsets=(0.371,))
        ctx.check(check_bound(f"Branch {branch}, node {label}: shifted-grid return defect",
                              defect, "Adam continuation figure", upper=1e-10))
        curves.append((*circle_pair_curves(k, beta1, h, spec, ctx.options.samples), beta1))
    return h, curves[:-1], curves[-1]
