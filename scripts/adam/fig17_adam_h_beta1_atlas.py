"""Figure 17: the autonomous-Adam class map in the (h, beta1) plane, with orbit panels A-F.

The class map is the survey of compute_adam_atlas, h across and beta1 up. The dashed curve is the linear
stability boundary of the origin (model.adam.origin_threshold_h) with 2 eps = 2e-7 and lambda_max = 1.18,
the largest eigenvalue of A to about 1e-16. Panels A-F are X1-X2 projections of orbits recomputed at
(h/1e-6, beta1) = (1.05, 0), (1.92, 0), (1.92, 0.02), (3.00, 0.30), (2.40, 0.75), (3.00, 0.40) from
X = (0.3, 0.4, -0.3), M = W = 0 with the windows of Table SM10, by default with fp_contract='fma'.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START
from rmsprop_dynamics.diagnostics.paper_survey import mark_atlas_samples
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import FP_CONTRACT_MODES, AdamGalleryOptions, adam_gallery
from rmsprop_dynamics.model.adam import adam_spec, origin_threshold_h
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import CLOUD_COLORINGS, atlas_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig17_adam_h_beta1_atlas"
TITLE = "Figure 17: autonomous-Adam (h, beta1) atlas with portraits A-F"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_adam_atlas/data/paper_survey.npz",
)
OUTPUTS = (
    "outputs/fig17_adam_h_beta1_atlas/figures/h_beta1_atlas.pdf",
)
PAPER_FIGURES = {"h_beta1_atlas.pdf": "Adam/h_beta1_atlas.pdf"}
# (h, beta1 list) groups of the six panel orbits.
PANEL_GROUPS = ((1.05e-6, (0.,)), (1.92e-6, (0., .02)), (2.4e-6, (.75,)), (3e-6, (.30, .40)))


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Figure 17: the panel orbits A-F, the stability curve, the arithmetic and the layout."""
    style: str = "paper"  # 'paper' draws the figure as printed (other font setups: plotting.style)
    design_width_pt: float = 421.2  # design width in pt (the text is 9 pt at this width)

    # (label, h, beta1) of panels A-F.
    portraits: tuple = (("A", 1.05e-6, 0.0), ("B", 1.92e-6, 0.0), ("C", 1.92e-6, 0.02),
                        ("D", 3e-6, 0.30), ("E", 2.4e-6, 0.75), ("F", 3e-6, 0.40))
    sample_offsets: tuple = ((6, 6), (-7, 6), (7, 6), (-8, 1), (8, 0), (-8, 1))  # letter offsets in points
    threshold_two_epsilon: float = 2e-7  # 2 eps of the dashed curve
    threshold_lambda_max: float = 1.18  # lambda_max of the dashed curve
    width: float = 6.8  # inches
    height: float = 5.6  # inches
    dpi: int = 320  # raster resolution
    # Arithmetic of the panel orbits: 'fma' (with fused multiply-adds, as in the paper's figure) or 'off'.
    fp_contract: str = "fma"
    coloring: str = "uniform"  # panel orbits in one colour ('uniform') or alternating blue/orange ('parity')

    def __post_init__(self):
        """Check that there are six panels and letter offsets and that the remaining choices are valid."""
        super().__post_init__()
        require(self.coloring in CLOUD_COLORINGS, "rmsprop_dynamics:fig17:BadColoring", f"coloring={self.coloring!r}")
        require(len(self.portraits) == 6 and all(len(p) == 3 and p[1] > 0 and 0 <= p[2] < 1 for p in self.portraits)
                and len(self.sample_offsets) == 6,
                "rmsprop_dynamics:fig17:BadPortraits", "six (label, h, beta1) portraits and six letter offsets")
        require(self.threshold_two_epsilon > 0 and self.threshold_lambda_max > 0 and self.width > 0 and self.height > 0
                and self.dpi > 0, "rmsprop_dynamics:fig17:BadLayout", "threshold constants and layout must be positive")
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:fig17:BadContract",
                f"fp_contract={self.fp_contract!r}")


def run(options=None):
    """Draw Figure 17: the class map of the saved Adam survey with the stability curve, and the panel orbits A-F.

    The six orbits are computed here; the classes come from compute_adam_atlas. One check compares
    the grid dimensions with the paper.
    """
    from matplotlib.ticker import MaxNLocator

    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model)
    gallery = adam_gallery(model.a, AdamGalleryOptions(groups=PANEL_GROUPS, start=PAPER_ADAM_START,
                                                       fp_contract=options.fp_contract), threads=options.workers)
    with np.load(ctx.input("outputs/compute_adam_atlas/data/paper_survey.npz")) as survey:
        data = dict(survey)
    kind = data["selected_kind"]
    h, beta1 = np.unique(data["h"]), np.unique(data["beta1"])
    order = np.lexsort((data["h"], data["beta1"]))
    reference = ctx.reference()
    ctx.check(check_equal("Manuscript grid dimensions", [h.size, beta1.size], reference["grid"],
                          reference["grid_source"]))
    threshold = origin_threshold_h(beta1, options.threshold_lambda_max, options.threshold_two_epsilon / 2)
    apply_style("serif_dejavu_8", options.style)
    fig = atlas_figure(h, beta1, kind[order].reshape(beta1.size, h.size), threshold, gallery,
                       options.portraits, options.width, options.height, coloring=options.coloring)
    fig.subplots_adjust(left=.12, right=.98, top=.88, bottom=.10, hspace=.76)
    for panel in fig.axes[1:]:
        panel.xaxis.set_major_locator(MaxNLocator(3))
        panel.yaxis.set_major_locator(MaxNLocator(3))
    mark_atlas_samples(fig.axes[0], options.portraits, list(options.sample_offsets))
    ctx.save_figure(fig, "h_beta1_atlas.pdf", dpi=options.dpi)
    return ctx.finish(model_binding(spec, model))
