"""Supplementary Figure S13: autonomous-Adam orbit clouds at h = 1.05e-6.

Paper
-----
Supplement Figure S13, label ``fig:supp-adam_fixed_h1p05_beta1_near_0p3_attractors``, asset ``Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf``.
Caption: A closer momentum survey at h = 1.05e-6 for beta1 in {.270, .272, .274, .276, .278, .280}; 100,000-step transient; every fourth state of 50,000 measured one-step iterates.

Computation
-----------
A thin call of ``plotting.adam.run_gallery`` (see its docstring): the h = 1.05e-6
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

Rounding-sensitive panel: at h = 1.05e-6, beta1 = 0.272 the FMA-free orbit from the
caption's start settles on a different coexisting attractor than the published
(legacy) orbit (occupancy ratio 1.79); that occupancy check is a warn, and the
companion figure (fp_contract='legacy_clang') reproduces the published orbit bit
for bit (decisive).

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
figures/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf
figures/adam_fixed_h1p05_beta1_near_0p3_attractors_legacy_clang.pdf   companion (fp_contract='legacy_clang')

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py, gallery(g, 1.05e-6, [.270,.272,.274,.276,.278,.280], 'adam_fixed_h1p05_beta1_near_0p3_attractors_A_sym.pdf').

Evidence: REPRODUCIBLE_FLOATING_POINT (floating-point orbits; post-transient
orbit clouds, not validated attractors).
"""

from dataclasses import dataclass

from rmsprop_supp.model.adam import adam_sym_spec
from rmsprop_supp.model.spec import load_exact_model
from rmsprop_supp.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_supp.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "figS13_adam_h1p05_near_0p3"
TITLE = "Figure S13: Adam orbit clouds at h = 1.05e-6, beta1 = 0.27 ... 0.28"
REQUIRES = ("adam_gallery",)
PAPER_FIGURES = {"adam_fixed_h1p05_beta1_near_0p3_attractors.pdf": "Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf",
                 "adam_fixed_h1p05_beta1_near_0p3_attractors_legacy_clang.pdf": "Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf"}
CAPTION = "supplement caption fig:supp-adam_fixed_h1p05_beta1_near_0p3_attractors"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure S13 workflow (all other fields: plotting.adam.GalleryFigureOptions).

    Fields
    ------
    h       learning rate of the panels (1.05e-6)
    beta1s  momenta in reading order (0.27, 0.272, 0.274, 0.276, 0.278, 0.28)
    companion_figure  also draw the legacy_clang companion figure (True here)
    """

    h: float = 1.05e-06
    beta1s: tuple = (0.27, 0.272, 0.274, 0.276, 0.278, 0.28)
    companion_figure: bool = True


def run(options=None):
    """Draw Figure S13 and verify its panels (module docstring).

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
    run_gallery(ctx, options, "adam_fixed_h1p05_beta1_near_0p3_attractors.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_sym_spec(model), model))
