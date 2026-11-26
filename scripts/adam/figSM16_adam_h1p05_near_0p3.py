"""Supplementary Figure SM16: autonomous-Adam orbit clouds at h = 1.05e-6.

Paper
-----
Supplement Figure SM16 of the submitted manuscript (Figure S13 of the
2026-09-30 version), label ``fig:supp-adam_fixed_h1p05_beta1_near_0p3_attractors``, asset ``Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf``.
Caption: Spatial projections of autonomous-Adam trajectories at h = 1.05e-6 and
beta1 in {0.270, 0.272, 0.274, 0.276, 0.278, 0.280}.
Trajectory lengths (Table SM10): 100,000 discarded G steps, then 50,000 computed;
two consecutive states of every four from the final 50,000 are plotted
(supplement Section SM8.2).

Computation
-----------
A thin call of ``plotting.adam.run_gallery`` (see its docstring): the h = 1.05e-6
orbits of ``scripts/adam/compute_adam_gallery`` (autonomous Adam G_{beta1}, A = A_sym,
beta2 = 0.98, eps = 1e-7), drawn as X1-X2 clouds of the final 50,000 G steps with
the states at G steps 0, 1, 4, 5, 8, 9, ... (every fourth G step of each
parity class) in one colour, by default in the layout of the submitted figure
(below).

Verification
------------
config: h, the beta1 list and the plotted stride against the caption values
in reference/printed_values/figSM16_adam_h1p05_near_0p3.json; (full runs) the upstream burn / measure / kept.
The plotted orbits themselves are checked bit for bit in ``compute_adam_gallery``.

Submitted figure
----------------
The default options draw the submitted asset: fp_contract='legacy_clang' (the
published orbits), STIX text printing at 9 pt at the design width 468 pt,
an 8.2 in wide figure with 2.257 in per row (1.22 x 1.85), subplot spacing
left .095, right .99, bottom .14, top .90, wspace .42, hspace .58, and
math-text tick labels. These are the steps of the 2026-10-08 restyle
(a_current_draft_paper/reports/supplement_tone_typography_2026-10-08/replot.py
in the private project).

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
figures/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf
figures/adam_fixed_h1p05_beta1_near_0p3_attractors_legacy_clang.pdf   companion (only with fp_contract='off', companion_figure=True)

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py, gallery(g, 1.05e-6, [.270,.272,.274,.276,.278,.280], 'adam_fixed_h1p05_beta1_near_0p3_attractors_A_sym.pdf').

Evidence: REPRODUCIBLE_FLOATING_POINT (floating-point orbits; post-transient
orbit clouds, not validated attractors).
"""

from dataclasses import dataclass

from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "figSM16_adam_h1p05_near_0p3"
TITLE = "Figure SM16: Adam orbit clouds at h = 1.05e-6, beta1 = 0.27 ... 0.28"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz",
)
OUTPUTS = (
    "outputs/figSM16_adam_h1p05_near_0p3/figures/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf",
)
PAPER_FIGURES = {"adam_fixed_h1p05_beta1_near_0p3_attractors.pdf": "Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf",
                 "adam_fixed_h1p05_beta1_near_0p3_attractors_legacy_clang.pdf": "Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf"}
CAPTION = "manuscript supplement.tex, caption of Figure SM16 (fig:supp-adam_fixed_h1p05_beta1_near_0p3_attractors)"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure SM16 workflow (all other fields: plotting.adam.GalleryFigureOptions).

    Fields
    ------
    h       learning rate of the panels (1.05e-6)
    beta1s  momenta in reading order (0.27, 0.272, 0.274, 0.276, 0.278, 0.28)
    companion_figure  also draw the legacy_clang companion figure (False)

    The other fields set here are the submitted figure's layout (module docstring): style='paper',
    design_width_pt=468.0, fp_contract='legacy_clang', width=8.2, row_height=2.257,
    margins=(.095, .99, .14, .90, .42, .58), math_text=True.
    """
    style: str = "paper"
    design_width_pt: float = 468.0
    width: float = 8.2
    row_height: float = 2.257
    fp_contract: str = "legacy_clang"
    margins: tuple = (.095, .99, .14, .90, .42, .58)
    math_text: bool = True

    h: float = 1.05e-06
    beta1s: tuple = (0.27, 0.272, 0.274, 0.276, 0.278, 0.28)
    companion_figure: bool = False


def run(options=None):
    """Draw Figure SM16 and verify its panels (module docstring).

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
    run_gallery(ctx, options, "adam_fixed_h1p05_beta1_near_0p3_attractors.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_sym_spec(model), model))
