"""Supplementary Figure S15: autonomous-Adam orbit clouds at h = 1.92e-6.

Paper
-----
Supplement Figure S15, label ``fig:supp-adam_fixed_h1p92_beta1_0_0p025_0p05_attractors``, asset ``Adam/adam_fixed_h1p92_beta1_0_0p025_0p05_attractors.pdf``.
Caption: Parity-resolved spatial projections at h = 1.92e-6 and beta1 = 0, .025, .05; start X = (.3, .4, -.3), M = 0, W = (.2, .2, .2); 100,000 discarded one-step iterates, 240,000 further steps, every fourth state of the final 50,000; colours distinguish the two parity classes.

Computation
-----------
A thin call of ``plotting.adam.run_gallery`` (see its docstring): the h = 1.92e-6
orbits of ``workflows/shared/adam_gallery`` (autonomous Adam G_{beta1}, A = A_sym,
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
figures/adam_fixed_h1p92_beta1_0_0p025_0p05_attractors.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py, gallery(g, 1.92e-6, [0,.025,.05], 'adam_fixed_h1p92_beta1_0_0p025_0p05_attractors_A_sym.pdf').

Evidence: REPRODUCIBLE_FLOATING_POINT (floating-point orbits; post-transient
orbit clouds, not validated attractors).
"""

from dataclasses import dataclass

from rmsprop_supp.model.adam import adam_sym_spec
from rmsprop_supp.model.spec import load_exact_model
from rmsprop_supp.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_supp.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "adam_h1p92_small_beta1"
TITLE = "Figure S15: Adam orbit clouds at h = 1.92e-6, beta1 = 0 ... 0.05"
REQUIRES = ("adam_gallery",)
PAPER_FIGURES = {}  # the figure was removed from the manuscript; its last asset is in git tag pre-release-2026-11-18
# Options of the submitted manuscript's version (``reproduce.py paper``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = {}  # not in the submitted manuscript
CAPTION = "supplement caption fig:supp-adam_fixed_h1p92_beta1_0_0p025_0p05_attractors"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure S15 workflow (all other fields: plotting.adam.GalleryFigureOptions).

    Fields
    ------
    h       learning rate of the panels (1.92e-6)
    beta1s  momenta in reading order (0.0, 0.025, 0.05)
    """

    h: float = 1.92e-06
    beta1s: tuple = (0.0, 0.025, 0.05)


def run(options=None):
    """Draw Figure S15 and verify its panels (module docstring).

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
    run_gallery(ctx, options, "adam_fixed_h1p92_beta1_0_0p025_0p05_attractors.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_sym_spec(model), model))
