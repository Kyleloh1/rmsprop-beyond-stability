"""Figure SM16: autonomous-Adam orbit clouds at h = 1.05e-6 for beta1 = 0.270, 0.272, ..., 0.280.

Draws the h = 1.05e-6 orbits of compute_adam_gallery (G_beta1 with the matrix A, beta2 = 0.98, eps = 1e-7) as
X1-X2 clouds of the 50,000 G steps after 100,000 discarded ones, plotting two consecutive states of every four.
The default fp_contract='fma' plots the orbits computed with fused multiply-adds, the arithmetic of the
paper's panels, which it regenerates exactly; fp_contract='off' plots the FMA-free ones.
"""

from dataclasses import dataclass

from rmsprop_dynamics.model.adam import adam_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.context import ScriptContext, model_binding

SCRIPT_ID = "figSM16_adam_h1p05_near_0p3"
TITLE = "Figure SM16: Adam orbit clouds at h = 1.05e-6, beta1 = 0.27 ... 0.28"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_adam_gallery/data/adam_gallery_fma.npz",
)
OUTPUTS = (
    "outputs/figSM16_adam_h1p05_near_0p3/figures/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf",
)
PAPER_FIGURES = {"adam_fixed_h1p05_beta1_near_0p3_attractors.pdf": "Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf",
                 "adam_fixed_h1p05_beta1_near_0p3_attractors_fma.pdf": "Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf"}
CAPTION = "Figure SM16 caption"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Settings of Figure SM16; the defaults draw the figure as printed.

    The other fields are those of plotting.adam.GalleryFigureOptions.
    """
    style: str = "paper"  # STIX text at 9 pt at the design width
    design_width_pt: float = 468.0  # printed width in points
    width: float = 8.2  # inches
    row_height: float = 2.257  # inches per row (1.22 x 1.85)
    fp_contract: str = "fma"  # 'fma' plots the orbits of the paper's figure, 'off' the FMA-free ones
    margins: tuple = (.095, .99, .14, .90, .42, .58)  # subplot left, right, bottom, top, wspace, hspace
    math_text: bool = True  # math-text tick labels

    h: float = 1.05e-06  # learning rate of the panels
    beta1s: tuple = (0.27, 0.272, 0.274, 0.276, 0.278, 0.28)  # momenta in reading order


def run(options=None):
    """Draw the six orbit panels of Figure SM16 (h = 1.05e-6, beta1 = 0.27 to 0.28) and check their settings."""
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    run_gallery(ctx, options, "adam_fixed_h1p05_beta1_near_0p3_attractors.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_spec(model), model))
