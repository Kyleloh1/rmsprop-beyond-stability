"""Figure SM12: autonomous-Adam orbit clouds at h = 1.92e-6 for beta1 = 0.4, 0.5, ..., 0.9.

Draws the h = 1.92e-6 orbits of compute_adam_gallery (G_beta1 with the matrix A, beta2 = 0.98, eps = 1e-7) as in
Figure SM11, two consecutive states of every four from the final 50,000 of 240,000 G steps, by default
the orbits computed with fused multiply-adds (fp_contract='fma'), the arithmetic of the paper's panels.
The origin marker of the beta1 = 0.9 panel is enlarged (radius 2.3 pt) and labelled "origin" at 9 pt on
the page, smaller than the other text, as in the paper's figure.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.verification import check_bound
from rmsprop_dynamics.context import ScriptContext, model_binding

SCRIPT_ID = "figSM12_adam_h1p92_high_gallery"
TITLE = "Figure SM12: Adam orbit clouds at h = 1.92e-6, beta1 = 0.4 ... 0.9"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_adam_gallery/data/adam_gallery.npz",
    "outputs/compute_adam_gallery/data/adam_gallery_fma.npz",
)
OUTPUTS = (
    "outputs/figSM12_adam_h1p92_high_gallery/figures/adam_fixed_h1p92_beta1_high_gallery.pdf",
)
PAPER_FIGURES = {"adam_fixed_h1p92_beta1_high_gallery.pdf": "Adam/adam_fixed_h1p92_beta1_high_gallery.pdf"}
CAPTION = "Figure SM12 caption"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Settings of Figure SM12 and of the checks of its caption; the defaults draw the figure as printed.

    The other fields are those of plotting.adam.GalleryFigureOptions.
    """
    style: str = "paper"  # STIX text at 9 pt at the design width
    design_width_pt: float = 444.6  # design width in pt (the text is 9 pt at this width)
    width: float = 8.2  # inches
    row_height: float = 2.257  # inches per row (1.22 x 1.85)
    fp_contract: str = "fma"  # 'fma' plots the orbits of the paper's figure, 'off' the FMA-free ones
    margins: tuple = (.095, .99, .14, .90, .42, .58)  # subplot left, right, bottom, top, wspace, hspace
    math_text: bool = True  # math-text tick labels
    origin_panels: tuple = (0.9,)  # panels with the enlarged origin marker
    origin_label_pt: float = 9.0  # size of the "origin" label on the page

    h: float = 1.92e-06  # learning rate of the panels
    beta1s: tuple = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # momenta in reading order
    nontrivial_beta1: float = 0.8  # clouds with beta1 up to this are checked not to be at a point
    nontrivial_bound: float = 1e-3  # std of X1 or X2 above which a cloud is not at a point
    origin_beta1: float = 0.9  # momentum whose orbit the caption says reaches the origin
    origin_bound: float = 1e-12  # max |X| accepted as at the origin

    def __post_init__(self):
        """Check that the momenta named in the caption checks are panels and the bounds are positive."""
        super().__post_init__()
        require(self.nontrivial_bound > 0 and self.nontrivial_beta1 in self.beta1s and self.origin_bound > 0 and self.origin_beta1 in self.beta1s,
                "rmsprop_dynamics:adam_gallery_figure:BadClaim", "caption-claim momenta must be panels; bounds > 0")


def run(options=None):
    """Draw the six orbit panels of Figure SM12 (h = 1.92e-6, beta1 >= 0.4) and check its settings and caption.

    In a full run the orbits with beta1 <= 0.8 must not be at a point (standard deviation of X1 or
    X2 above a bound), and the orbit at beta1 = 0.9 must be at the origin.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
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
    return ctx.finish(model_binding(adam_spec(model), model))
