"""Axis labels and panel letters of the six-projection panels (Figures SM4 and SM5).

Coordinates are indexed 0..5 in the order X1, X2, X3, W1, W2, W3, and a projection (i, j) puts
coordinate i on the horizontal axis and j on the vertical axis.
"""

import numpy as np

from ..errors import require

STATE_LABELS = ("$X_1$", "$X_2$", "$X_3$", "$W_1$", "$W_2$", "$W_3$")
SIX_PROJECTIONS = ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5))


def label_projection_axes(axes, projections, labels=STATE_LABELS, panel_letters=True, letter_position=(.02, .98)):
    """Write panel letters "(a)", "(b)", ... and coordinate names on projection panels; return the axes used.

    ``axes`` is taken in row-major order, one per (i, j) in ``projections``; the letter sits at
    ``letter_position`` in axes fractions, aligned top-left. Call it after the data are drawn, as
    the paper's figures add the letters after the curves.
    """
    flat = list(np.ravel(axes))
    projections = [tuple(p) for p in projections]
    require(len(flat) >= len(projections), "rmsprop_dynamics:plotting:TooFewAxes",
            f"{len(projections)} projections but only {len(flat)} axes")
    for panel, (ax, (i, j)) in enumerate(zip(flat, projections)):
        if panel_letters:
            ax.text(letter_position[0], letter_position[1], f"({chr(97 + panel)})", transform=ax.transAxes,
                    va="top", ha="left")
        ax.set_xlabel(labels[i])
        ax.set_ylabel(labels[j])
    return flat[:len(projections)]
