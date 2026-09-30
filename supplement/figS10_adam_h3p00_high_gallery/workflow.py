"""Supplementary Figure S10: autonomous-Adam orbit clouds at h = 3e-6.

Paper
-----
Supplement Figure S10, label ``fig:adam_fixed_h3p00_beta1_high_gallery``, asset ``Adam/adam_fixed_h3p00_beta1_high_gallery.pdf``.
Caption: Autonomous-Adam orbit clouds at h = 3e-6 and beta1 in {.4, .5, .6, .7, .8, .9}, with the S9 start, burn and window. "The beta1 = .9 trajectory numerically reaches the origin for this initial condition."

Computation
-----------
A thin call of ``plotting.adam.run_gallery`` (see its docstring): the h = 3e-6
orbits of ``shared/adam_gallery`` (autonomous Adam G_{beta1}, A = A_sym,
beta2 = 0.98, eps = 1e-7), drawn as X1-X2 clouds of the final 50,000 G steps with
the states at G steps 0, 4, 8, ... in blue and 1, 5, 9, ... in orange (every
fourth G step of each parity class), in the legacy layout.

Verification
------------
config: h, the beta1 list and the plotted stride against the caption values
in reference_values.json; (full runs) the upstream burn / measure / kept.
statistical: per panel, the means and standard deviations of X1 and X2 lie
within 2% of the legacy orbit's scale and the number of occupied cells of a
200 x 200 grid over the legacy cloud's box is within a factor 1.33 of the
legacy number (``diagnostics.clouds``; skipped for clouds at the origin).
bitwise (decisive): with fp_contract='legacy_clang' (and for a companion
figure) every orbit equals the legacy orbit (content SHA-256).
bound (caption claim): the beta1 = 0.9 orbit is at the origin (max |X| < 1e-12;
contraction, FMA-insensitive).

Arithmetic
----------
fp_contract='off' (default) plots the FMA-free reference arithmetic;
fp_contract='legacy_clang' plots the orbits recomputed with the fused
multiply-adds of the legacy clang build, which regenerates the published
panels exactly and exists only for that purpose.

Inputs
------
outputs/adam_gallery/<version>/data/adam_gallery.npz (or adam_gallery_legacy_clang.npz).

Outputs
-------
figures/adam_fixed_h3p00_beta1_high_gallery.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py, gallery(g, 3e-6, [.4,.5,.6,.7,.8,.9], 'adam_fixed_h3p00_beta1_high_gallery_A_sym.pdf').

Evidence: REPRODUCIBLE_FLOATING_POINT (floating-point orbits; post-transient
orbit clouds, not validated attractors).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_supp.errors import require
from rmsprop_supp.model.adam import adam_sym_spec
from rmsprop_supp.model.spec import load_exact_model
from rmsprop_supp.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_supp.verification import check_bound
from rmsprop_supp.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "figS10_adam_h3p00_high_gallery"
TITLE = "Figure S10: Adam orbit clouds at h = 3e-6, beta1 = 0.4 ... 0.9"
REQUIRES = ("adam_gallery",)
PAPER_FIGURES = {"adam_fixed_h3p00_beta1_high_gallery.pdf": "Adam/adam_fixed_h3p00_beta1_high_gallery.pdf"}
CAPTION = "supplement caption fig:adam_fixed_h3p00_beta1_high_gallery"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure S10 workflow (all other fields: plotting.adam.GalleryFigureOptions).

    Fields
    ------
    h       learning rate of the panels (3e-6)
    beta1s  momenta in reading order (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    origin_beta1   momentum whose orbit the caption says reaches the origin (0.9)
    origin_bound   max |X| of that orbit accepted as "at the origin" (1e-12)
    """

    h: float = 3e-06
    beta1s: tuple = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    origin_beta1: float = 0.9
    origin_bound: float = 1e-12

    def __post_init__(self):
        super().__post_init__()
        require(self.origin_bound > 0 and self.origin_beta1 in self.beta1s,
                "rmsprop_supp:adam_gallery_figure:BadClaim", "caption-claim momenta must be panels; bounds > 0")


def run(options=None):
    """Draw Figure S10 and verify its panels (module docstring).

    Inputs
    ------
    options : Options (default Options())

    Outputs
    -------
    workflow.WorkflowResult.
    """
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    gallery = run_gallery(ctx, options, "adam_fixed_h3p00_beta1_high_gallery.pdf", ctx.reference(), CAPTION)
    if not options.quick:
        at_origin = float(np.max(np.abs(gallery.panel(options.h, options.origin_beta1))))
        ctx.check(check_bound(f"beta1={options.origin_beta1:g} orbit at the origin (max |X|)", at_origin, CAPTION,
                              upper=options.origin_bound, mode="bound",
                              note="contraction to the origin; FMA-insensitive"))
    return ctx.finish(model_binding(adam_sym_spec(model), model))
