"""Axis set-up of the six-projection panels (Figures SM4 and SM5).

The legacy scripts plot_h10514_four_circles_projections.py and
plot_h10514_six_sets.py (RMSProp-Dynamics/investigations/
symmetric_routes_to_chaos_2026-09-27/code) label each panel with a letter
"(a)", "(b)", ... in the upper-left corner and name the projected state
coordinates on the axes. This module holds that code once.

Conventions
-----------
State coordinates are indexed 0..5 in the order X1, X2, X3, W1, W2, W3
(``STATE_LABELS``). A projection is a pair (i, j): coordinate i on the
horizontal axis and coordinate j on the vertical axis.

Not claimed
-----------
Drawing only.
"""

import numpy as np

from ..errors import require

STATE_LABELS = ("$X_1$", "$X_2$", "$X_3$", "$W_1$", "$W_2$", "$W_3$")
SIX_PROJECTIONS = ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5))


def label_projection_axes(axes, projections, labels=STATE_LABELS, panel_letters=True, letter_position=(.02, .98)):
    """Label a grid of projection panels with panel letters and coordinate names.

    Inputs
    ------
    axes            : array-like of matplotlib axes (any shape; used in row-major
                      order, e.g. the ``axes`` of ``plt.subplots(2, 3)``)
    projections     : sequence of (i, j) coordinate index pairs, one per panel
                      (default layout of Figs. SM4/SM5: ``SIX_PROJECTIONS``)
    labels          : axis label of each state coordinate (``STATE_LABELS``)
    panel_letters   : draw "(a)", "(b)", ... in the upper-left corner (True)
    letter_position : axes-fraction position of the letter ((0.02, 0.98);
                      text aligned top-left)

    Outputs
    -------
    list of the configured axes, in panel order. Call it after the data are
    drawn: the letters are text artists with the default zorder 3, and the
    published figures add them after the curves.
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
