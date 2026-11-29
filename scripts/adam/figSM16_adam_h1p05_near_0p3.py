"""Figure SM16: autonomous-Adam orbit clouds at h = 1.05e-6 for beta1 = 0.270, 0.272, ..., 0.280.

Draws the h = 1.05e-6 orbits of compute_adam_gallery (G_beta1 with A = A_sym, beta2 = 0.98, eps = 1e-7) as
X1-X2 clouds of the 50,000 G steps after 100,000 discarded ones, plotting two consecutive states of every four.
The default fp_contract='legacy_clang' plots the orbits of the legacy clang build, which regenerate the
published panels exactly; fp_contract='off' plots the FMA-free ones.
"""

from dataclasses import dataclass

from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "figSM16_adam_h1p05_near_0p3"
TITLE = "Figure SM16: Adam orbit clouds at h = 1.05e-6, beta1 = 0.27 ... 0.28"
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
    """Options of the Figure SM16 workflow; the defaults draw the submitted figure.

    The other fields are those of plotting.adam.GalleryFigureOptions.
    """
    style: str = "paper"  # STIX text at 9 pt at the design width
    design_width_pt: float = 468.0  # printed width in points
    width: float = 8.2  # inches
    row_height: float = 2.257  # inches per row (1.22 x 1.85)
    fp_contract: str = "legacy_clang"  # 'legacy_clang' plots the published orbits, 'off' the FMA-free ones
    margins: tuple = (.095, .99, .14, .90, .42, .58)  # subplot left, right, bottom, top, wspace, hspace
    math_text: bool = True  # math-text tick labels

    h: float = 1.05e-06  # learning rate of the panels
    beta1s: tuple = (0.27, 0.272, 0.274, 0.276, 0.278, 0.28)  # momenta in reading order
    companion_figure: bool = False  # with fp_contract='off', also draw the legacy_clang figure


def run(options=None):
    """Draw Figure SM16 and check its panels."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    run_gallery(ctx, options, "adam_fixed_h1p05_beta1_near_0p3_attractors.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_sym_spec(model), model))
