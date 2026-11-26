"""Supplementary Figure SM12: autonomous-Adam orbit clouds at h = 1.92e-6.

Paper
-----
Supplement Figure SM12 of the submitted manuscript (Figure S8 of the
2026-09-30 version), label ``fig:adam_fixed_h1p92_beta1_high_gallery``, asset ``Adam/adam_fixed_h1p92_beta1_high_gallery.pdf``.
Caption: Spatial projections of autonomous-Adam trajectories at h = 1.92e-6 and
beta1 in {0.4, 0.5, 0.6, 0.7, 0.8, 0.9}. "We observe chaotic motion at
beta1 = 0.8 and convergence to the origin at beta1 = 0.9. The origin marker
is enlarged for visibility."
Trajectory lengths (Table SM10): 100,000 discarded G steps, then 240,000 computed;
two consecutive states of every four from the final 50,000 are plotted
(supplement Section SM8.2).

Computation
-----------
A thin call of ``plotting.adam.run_gallery`` (see its docstring): the h = 1.92e-6
orbits of ``scripts/adam/compute_adam_gallery`` (autonomous Adam G_{beta1}, A = A_sym,
beta2 = 0.98, eps = 1e-7), drawn as X1-X2 clouds of the final 50,000 G steps with
the states at G steps 0, 1, 4, 5, 8, 9, ... (every fourth G step of each
parity class) in one colour, by default in the layout of the submitted figure
(below).

Verification
------------
config: h, the beta1 list and the plotted stride against the caption values
in reference/printed_values/figSM12_adam_h1p92_high_gallery.json; (full runs) the upstream burn / measure / kept.
The plotted orbits themselves are checked bit for bit in ``compute_adam_gallery``.
statistical (caption claim): every orbit with beta1 <= 0.8 is not at a point
(std of X1 or X2 above 1e-3). The caption calls the beta1 = 0.8 motion chaotic;
its exponent is not computed here.
bound (caption claim): the beta1 = 0.9 orbit is at the origin (max |X| < 1e-12;
contraction, FMA-insensitive).
bound (full runs, ``plotting.adam.marker_checks``): the panel with the
enlarged origin marker (beta1 = 0.9) has max |X| <= 1e-12.

Submitted figure
----------------
The default options draw the submitted asset: fp_contract='legacy_clang' (the
published orbits), STIX text printing at 9 pt at the design width 444.6 pt (0.95 x 468 pt),
an 8.2 in wide figure with 2.257 in per row (1.22 x 1.85), subplot spacing
left .095, right .99, bottom .14, top .90, wspace .42, hspace .58, and
math-text tick labels. These are the steps of the 2026-10-08 restyle
(a_current_draft_paper/reports/supplement_tone_typography_2026-10-08/replot.py
in the private project);
``origin_panels=(0.9,)`` and ``origin_label_pt=9`` draw the enlarged origin marker
(radius 2.3 pt, RGB (0, 0.32, 0.55)) and the label "origin" at 9 pt on the
page, which a_current_draft_paper/reports/figure_audit_doubling_2026-10-19/revise_figures.py
had added to the PDF with reportlab (the label therefore prints smaller than
the other text, as in the submitted file).

Arithmetic
----------
fp_contract='legacy_clang' (default) plots the orbits recomputed with the
fused multiply-adds of the legacy clang build, which regenerates the published
panels exactly and exists only for that purpose; fp_contract='off' plots the
FMA-free reference arithmetic.

Inputs
------
outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz (fp_contract='legacy_clang', default)
or adam_gallery.npz (fp_contract='off').

Outputs
-------
figures/adam_fixed_h1p92_beta1_high_gallery.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py, gallery(g, 1.92e-6, [.4,.5,.6,.7,.8,.9], 'adam_fixed_h1p92_beta1_high_gallery_A_sym.pdf').

Evidence: REPRODUCIBLE_FLOATING_POINT (floating-point orbits; post-transient
orbit clouds, not validated attractors).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.verification import check_bound
from rmsprop_dynamics.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "figSM12_adam_h1p92_high_gallery"
TITLE = "Figure SM12: Adam orbit clouds at h = 1.92e-6, beta1 = 0.4 ... 0.9"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz",
)
OUTPUTS = (
    "outputs/figSM12_adam_h1p92_high_gallery/figures/adam_fixed_h1p92_beta1_high_gallery.pdf",
)
PAPER_FIGURES = {"adam_fixed_h1p92_beta1_high_gallery.pdf": "Adam/adam_fixed_h1p92_beta1_high_gallery.pdf"}
CAPTION = "manuscript supplement.tex, caption of Figure SM12 (fig:adam_fixed_h1p92_beta1_high_gallery)"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure SM12 workflow (all other fields: plotting.adam.GalleryFigureOptions).

    Fields
    ------
    h       learning rate of the panels (1.92e-6)
    beta1s  momenta in reading order (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    nontrivial_beta1  largest momentum the caption calls nontrivial (0.8)
    nontrivial_bound  std of X1 or X2 above which a cloud is not at a point (1e-3)
    origin_beta1   momentum whose orbit the caption says reaches the origin (0.9)
    origin_bound   max |X| of that orbit accepted as "at the origin" (1e-12)

    The other fields set here are the submitted figure's layout (module docstring): style='paper',
    design_width_pt=444.6, fp_contract='legacy_clang', width=8.2, row_height=2.257,
    margins=(.095, .99, .14, .90, .42, .58), math_text=True,
    origin_panels=(0.9,), origin_label_pt=9.0.
    """
    style: str = "paper"
    design_width_pt: float = 444.6
    width: float = 8.2
    row_height: float = 2.257
    fp_contract: str = "legacy_clang"
    margins: tuple = (.095, .99, .14, .90, .42, .58)
    math_text: bool = True
    origin_panels: tuple = (0.9,)
    origin_label_pt: float = 9.0

    h: float = 1.92e-06
    beta1s: tuple = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    nontrivial_beta1: float = 0.8
    nontrivial_bound: float = 1e-3
    origin_beta1: float = 0.9
    origin_bound: float = 1e-12

    def __post_init__(self):
        super().__post_init__()
        require(self.nontrivial_bound > 0 and self.nontrivial_beta1 in self.beta1s and self.origin_bound > 0 and self.origin_beta1 in self.beta1s,
                "rmsprop_dynamics:adam_gallery_figure:BadClaim", "caption-claim momenta must be panels; bounds > 0")


def run(options=None):
    """Draw Figure SM12 and verify its panels (module docstring).

    Inputs
    ------
    options : Options (default Options())

    Outputs
    -------
    workflow.WorkflowResult.
    """
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    gallery = run_gallery(ctx, options, "adam_fixed_h1p92_beta1_high_gallery.pdf", ctx.reference(), CAPTION)
    if not options.quick:
        smallest = min(float(np.max(np.std(gallery.panel(options.h, b), axis=0)))
                       for b in options.beta1s if b <= options.nontrivial_beta1)
        ctx.check(check_bound("smallest cloud std for beta1 <= nontrivial_beta1", smallest, CAPTION,
                              lower=options.nontrivial_bound, mode="statistical",
                              note="the clouds are chaotic or quasi-periodic; not at a point"))
        at_origin = float(np.max(np.abs(gallery.panel(options.h, options.origin_beta1))))
        ctx.check(check_bound(f"beta1={options.origin_beta1:g} orbit at the origin (max |X|)", at_origin, CAPTION,
                              upper=options.origin_bound, mode="bound",
                              note="contraction to the origin; FMA-insensitive"))
    return ctx.finish(model_binding(adam_sym_spec(model), model))
