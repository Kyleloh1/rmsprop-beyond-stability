"""Plot samples from the saved Adam continuation paths (inputs/saved/adam/adam_continuation.npz).

The autonomous Adam state is (X, M, W); one iterate is G_beta1 and P is its square. The angular shift
stored at a node is that of P.
"""

import numpy as np

from .adam_circle import circle_pair_curves, offgrid_defect
from ..verification import check_bound


def paper_adam_branch(ctx, branch, indices, spec):
    """Plotted pairs of one Adam branch, with a shifted-grid check of the P = G² defect at each node.

    ``branch`` is 0 for the lower learning rate and 1 for the higher; index 0 in ``indices`` selects the initial
    point. Returns h, the selected triples (K, G_beta1(K), beta1), and the triple of the last node.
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
