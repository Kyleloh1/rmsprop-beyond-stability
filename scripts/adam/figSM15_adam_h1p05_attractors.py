"""Figure SM15: autonomous-Adam orbit clouds at h = 1.05e-6 for beta1 from 0 to 0.73.

Draws the h = 1.05e-6 orbits of compute_adam_gallery (G_beta1 with A = A_sym, beta2 = 0.98, eps = 1e-7) as
X1-X2 clouds of the 50,000 G steps after 100,000 discarded ones, plotting two consecutive states of every four.
The default fp_contract='legacy_clang' plots the orbits of the legacy clang build, which regenerate the
published panels exactly; fp_contract='off' plots the FMA-free ones. The beta1 = 0.72 panel is drawn in units
of 1e-4, and enlarged markers show the period-two orbit at beta1 = 0.72 and the origin at beta1 = 0.73.
"""

from dataclasses import dataclass

from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "figSM15_adam_h1p05_attractors"
TITLE = "Figure SM15: Adam orbit clouds at h = 1.05e-6, beta1 = 0 ... 0.73"
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz",
)
OUTPUTS = (
    "outputs/figSM15_adam_h1p05_attractors/figures/adam_fixed_h1p05_beta1_attractors.pdf",
)
PAPER_FIGURES = {"adam_fixed_h1p05_beta1_attractors.pdf": "Adam/adam_fixed_h1p05_beta1_attractors.pdf",
                 "adam_fixed_h1p05_beta1_attractors_legacy_clang.pdf": "Adam/adam_fixed_h1p05_beta1_attractors.pdf"}
CAPTION = "manuscript supplement.tex, caption of Figure SM15 (fig:supp-adam_fixed_h1p05_beta1_attractors)"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure SM15 workflow; the defaults draw the submitted figure.

    The other fields are those of plotting.adam.GalleryFigureOptions.
    """
    style: str = "paper"  # STIX text printing at 9 pt at the design width
    design_width_pt: float = 420.73  # 0.95 x 6.151 in
    width: float = 8.2907  # inches (the page is 596.93 x 422.82 pt)
    row_height: float = 1.95748  # inches per row
    fp_contract: str = "legacy_clang"  # 'legacy_clang' plots the published orbits, 'off' the FMA-free ones
    margins: tuple = (.100074, .972661, .098560, .948914, .401888, .694870)  # subplot grid fitted to the asset
    title_format: str = ".2f"  # beta1 in the titles with two decimals
    math_text: bool = True  # math-text tick labels
    origin_panels: tuple = (0.73,)  # panels with the enlarged origin marker
    period_two_panels: tuple = (0.72,)  # panels with enlarged markers at the first two stored states
    scaled_panels: tuple = ((0.72, 1e-4),)  # (beta1, unit) of panels drawn in a smaller unit
    # (beta1, x ticks, y ticks) of panels with fixed ticks.
    panel_ticks: tuple = ((0.1, (), (-0.4, 0.0, 0.4)), (0.72, (-1.0, 0.0, 1.0), (-5.0, 0.0, 5.0)))
    page_frame_in: float = 0.1  # inset of the page frame in inches, so the figure is the whole page

    h: float = 1.05e-06  # learning rate of the panels
    beta1s: tuple = (0.0, 0.02, 0.1, 0.3, 0.5, 0.65, 0.7, 0.72, 0.73)  # momenta in reading order
    companion_figure: bool = False  # with fp_contract='off', also draw the legacy_clang figure


def run(options=None):
    """Draw Figure SM15 and check its panels."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    run_gallery(ctx, options, "adam_fixed_h1p05_beta1_attractors.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_sym_spec(model), model))
