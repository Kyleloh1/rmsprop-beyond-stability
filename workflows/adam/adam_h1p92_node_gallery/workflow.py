"""Supplementary Figure SM11: autonomous-Adam orbit clouds at h = 1.92e-6.

Paper
-----
Supplement Figure SM11 of the submitted manuscript (Figure S7 of the
2026-09-30 version), label ``fig:adam_fixed_h1p92_beta1_node_gallery``, asset ``Adam/adam_fixed_h1p92_beta1_node_gallery.pdf``.
Caption: Spatial projections of autonomous-Adam trajectories at h = 1.92e-6 and
beta1 in {0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}.
Trajectory lengths (Table SM10): 100,000 discarded G steps, then 240,000 computed;
two consecutive states of every four from the final 50,000 are plotted
(supplement Section SM8.2).

Computation
-----------
A thin call of ``plotting.adam.run_gallery`` (see its docstring): the h = 1.92e-6
orbits of ``workflows/adam/adam_gallery`` (autonomous Adam G_{beta1}, A = A_sym,
beta2 = 0.98, eps = 1e-7), drawn as X1-X2 clouds of the final 50,000 G steps with
the states at G steps 0, 1, 4, 5, 8, 9, ... (every fourth G step of each
parity class) in one colour, in the legacy layout or, with ``PAPER_OPTIONS``,
in the layout of the submitted figure (below).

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

Submitted figure
----------------
``PAPER_OPTIONS`` draw the submitted asset: fp_contract='legacy_clang' (the
published orbits), STIX text printing at 9 pt at the design width 444.6 pt (0.95 x 468 pt),
an 8.2 in wide figure with 2.257 in per row (1.22 x 1.85), subplot spacing
left .095, right .99, bottom .14, top .90, wspace .42, hspace .58, and
math-text tick labels. These are the steps of the 2026-10-08 restyle
(a_current_draft_paper/reports/supplement_tone_typography_2026-10-08/replot.py
in the private project).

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
figures/adam_fixed_h1p92_beta1_node_gallery.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py, gallery(g, 1.92e-6, [0,.01,.02,.05,.10,.15,.20,.25,.30], 'adam_fixed_h1p92_beta1_node_gallery_A_sym.pdf').

Evidence: REPRODUCIBLE_FLOATING_POINT (floating-point orbits; post-transient
orbit clouds, not validated attractors).
"""

from dataclasses import dataclass

from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "adam_h1p92_node_gallery"
TITLE = "Figure SM11: Adam orbit clouds at h = 1.92e-6, beta1 = 0 ... 0.3"
REQUIRES = ("adam_gallery",)
PAPER_FIGURES = {"adam_fixed_h1p92_beta1_node_gallery.pdf": "Adam/adam_fixed_h1p92_beta1_node_gallery.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=444.6, fp_contract="legacy_clang", companion_figure=False,
                     width=8.2, row_height=2.257, margins=(.095, .99, .14, .90, .42, .58), math_text=True)
CAPTION = "manuscript supplement.tex, caption of Figure SM11 (fig:adam_fixed_h1p92_beta1_node_gallery)"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure SM11 workflow (all other fields: plotting.adam.GalleryFigureOptions).

    Fields
    ------
    h       learning rate of the panels (1.92e-6)
    beta1s  momenta in reading order (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
    """

    h: float = 1.92e-06
    beta1s: tuple = (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)


def run(options=None):
    """Draw Figure SM11 and verify its panels (module docstring).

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
    run_gallery(ctx, options, "adam_fixed_h1p92_beta1_node_gallery.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_sym_spec(model), model))
