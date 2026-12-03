"""Figure SM11: autonomous-Adam orbit clouds at h = 1.92e-6 for beta1 = 0, 0.01, 0.02, 0.05, 0.10, ..., 0.30.

Draws the h = 1.92e-6 orbits of compute_adam_gallery (G_beta1 with the matrix A, beta2 = 0.98, eps = 1e-7) as
X1-X2 clouds of the final 50,000 of 240,000 G steps after 100,000 discarded ones, plotting two consecutive
states of every four (G steps 0, 1, 4, 5, 8, 9, ...). The default fp_contract='fma' plots the orbits
computed with fused multiply-adds, the arithmetic of the paper's panels, which it regenerates exactly;
fp_contract='off' plots the FMA-free orbits.
"""

from dataclasses import dataclass

from rmsprop_dynamics.model.adam import adam_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.context import ScriptContext, model_binding

SCRIPT_ID = "figSM11_adam_h1p92_node_gallery"
TITLE = "Figure SM11: Adam orbit clouds at h = 1.92e-6, beta1 = 0 ... 0.3"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_adam_gallery/data/adam_gallery.npz",
    "outputs/compute_adam_gallery/data/adam_gallery_fma.npz",
)
OUTPUTS = (
    "outputs/figSM11_adam_h1p92_node_gallery/figures/adam_fixed_h1p92_beta1_node_gallery.pdf",
)
PAPER_FIGURES = {"adam_fixed_h1p92_beta1_node_gallery.pdf": "Adam/adam_fixed_h1p92_beta1_node_gallery.pdf"}
CAPTION = "Figure SM11 caption"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Settings of Figure SM11; the defaults draw the figure as printed.

    The other fields are those of plotting.adam.GalleryFigureOptions.
    """
    style: str = "paper"  # STIX text at 9 pt at the design width
    design_width_pt: float = 444.6  # design width in pt (the text is 9 pt at this width)
    width: float = 8.2  # inches
    row_height: float = 2.257  # inches per row (1.22 x 1.85)
    fp_contract: str = "fma"  # 'fma' plots the orbits of the paper's figure, 'off' the FMA-free ones
    margins: tuple = (.095, .99, .14, .90, .42, .58)  # subplot left, right, bottom, top, wspace, hspace
    math_text: bool = True  # math-text tick labels

    h: float = 1.92e-06  # learning rate of the panels
    beta1s: tuple = (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)  # momenta in reading order


def run(options=None):
    """Draw the nine orbit panels of Figure SM11 (h = 1.92e-6, beta1 <= 0.3) and check their settings."""
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    run_gallery(ctx, options, "adam_fixed_h1p92_beta1_node_gallery.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_spec(model), model))
