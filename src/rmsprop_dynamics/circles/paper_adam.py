"""Plot samples from the saved Adam continuation paths (inputs/saved/adam/adam_continuation.npz).

The autonomous Adam state is (X, M, W); one iterate is G_beta1 and P is its square. The angular shift
stored at a node is that of P.
"""

import numpy as np

from .adam_circle import circle_pair_curves, offgrid_defect
from ..verification import check_bound


def paper_adam_branch(ctx, branch, indices, spec):
    """Read one saved Adam continuation branch and return the circles that the paper plots.

    ``branch`` is 0 for the lower learning rate and 1 for the higher; ``indices`` selects the saved nodes of the
    branch, and index 0 is its initial point. For each selected circle and for the last one, the defect of
    P = G o G on a shifted phase grid is recorded as a check in ``ctx``. Returns h, the list of
    (K, G_beta1(K), beta1) with the curves sampled at ``ctx.options.samples`` phases, and the same triple for
    the last node of the branch.
    """
    with np.load(ctx.saved("adam/adam_continuation.npz")) as data:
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
