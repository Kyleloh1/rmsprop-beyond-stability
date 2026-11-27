"""Figure 17: autonomous Adam in the (h, beta1) plane (Section 9).

Paper
-----
main.tex, Section 9, label ``fig:adam-h-beta1-diagram``, asset
``Adam/h_beta1_atlas.pdf``. The text classifies the 195 x 181 grid of
Table SM2 (193 uniformly sampled learning rates in [0.10, 3.20]e-6 plus
h = 1.92, 3.00e-6, and 181 values of beta1 in [0, 0.90]) with
eq:survey-classification after 100,000 discarded and 10^7 measured iterates
of G_beta1, and prints 6,868 / 1,999 / 8,422 / 18,006 samples as origin,
period two, torus and chaotic. The dashed curve is the linear stability
boundary of the origin, h = 2 eps (1+beta1)/((1-beta1) lambda_max), derived
in Section SM9.6. Bock and Weiss (Cor. III.5) prove local exponential
convergence below it for 0 < beta1 < 1. Panels A-F show X1-X2 projections at
(h/1e-6, beta1) = (1.05, 0), (1.92, 0), (1.92, 0.02), (3.00, 0.30),
(2.40, 0.75), (3.00, 0.40), with the trajectory lengths of Table SM10.

Computation
-----------
Class map: the survey of ``compute_adam_atlas`` (data/paper_survey.npz), arranged
with h across and beta1 up.
Dashed curve: ``model.adam.origin_threshold_h`` with the constants
2 eps = 2e-7 and lambda_max = 1.18 (A_sym's largest eigenvalue equals 1.18
to about 1e-16).
Panels A-F: the six orbits recomputed by ``kernels.adam.adam_gallery`` from
X = (0.3, 0.4, -0.3), M = W = 0, with 100,000 discarded iterates and
240,000 more (50,000 at h = 1.05e-6), in the arithmetic ``fp_contract``
('legacy_clang' by default: the fused multiply-adds of the legacy clang
build). Labelled dots mark the six samples on the class map.

Verification
------------
config: the class map has 195 x 181 grid points. The survey itself is
checked in ``compute_adam_atlas``.

Inputs
------
outputs/compute_adam_atlas/data/paper_survey.npz;
inputs/frozen/model/exact_model.json.

Outputs
-------
figures/h_beta1_atlas.pdf

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-time classification; no proof
of chaos, tori or attraction).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START
from rmsprop_dynamics.diagnostics.paper_survey import mark_atlas_samples
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import FP_CONTRACT_MODES, AdamGalleryOptions, adam_gallery
from rmsprop_dynamics.model.adam import adam_sym_spec, origin_threshold_h
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import CLOUD_COLORINGS, atlas_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig17_adam_h_beta1_atlas"
TITLE = "Figure 17: autonomous-Adam (h, beta1) atlas with portraits A-F"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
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
    """Options of the Figure 17 workflow.

    Fields
    ------
    style, design_width_pt 'paper' at 421.2 pt, the figure as printed ('as_published' draws the
                           figure's own font setup)
    portraits              ((label, h, beta1), ...) of panels A-F
    sample_offsets         point offsets of the letters A-F from their samples
    threshold_two_epsilon  2 eps of the dashed curve (2e-7)
    threshold_lambda_max   lambda_max of the dashed curve (1.18)
    width, height          figure size in inches (6.8, 5.6)
    dpi                    raster resolution (320)
    fp_contract            arithmetic of the panel orbits: 'legacy_clang' (default, the legacy
                           clang build's fused multiply-adds) or 'off' (FMA-free)
    coloring               orbit panels: 'uniform' (default, one colour) or 'parity'
                           (alternating blue/orange colouring)
    """
    style: str = "paper"
    design_width_pt: float = 421.2

    portraits: tuple = (("A", 1.05e-6, 0.0), ("B", 1.92e-6, 0.0), ("C", 1.92e-6, 0.02),
                        ("D", 3e-6, 0.30), ("E", 2.4e-6, 0.75), ("F", 3e-6, 0.40))
    sample_offsets: tuple = ((6, 6), (-7, 6), (7, 6), (-8, 1), (8, 0), (-8, 1))
    threshold_two_epsilon: float = 2e-7
    threshold_lambda_max: float = 1.18
    width: float = 6.8
    height: float = 5.6
    dpi: int = 320
    fp_contract: str = "legacy_clang"
    coloring: str = "uniform"

    def __post_init__(self):
        super().__post_init__()
        require(self.coloring in CLOUD_COLORINGS, "rmsprop_dynamics:fig18:BadColoring", f"coloring={self.coloring!r}")
        require(len(self.portraits) == 6 and all(len(p) == 3 and p[1] > 0 and 0 <= p[2] < 1 for p in self.portraits)
                and len(self.sample_offsets) == 6,
                "rmsprop_dynamics:fig18:BadPortraits", "six (label, h, beta1) portraits and six letter offsets")
        require(self.threshold_two_epsilon > 0 and self.threshold_lambda_max > 0 and self.width > 0 and self.height > 0
                and self.dpi > 0, "rmsprop_dynamics:fig18:BadLayout", "threshold constants and layout must be positive")
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:fig18:BadContract",
                f"fp_contract={self.fp_contract!r}")


def run(options=None):
    """Draw Figure 17 and verify it (module docstring)."""
    from matplotlib.ticker import MaxNLocator

    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    gallery = adam_gallery(model.a, AdamGalleryOptions(groups=PANEL_GROUPS, start=PAPER_ADAM_START,
                                                       fp_contract=options.fp_contract), threads=options.workers)
    with np.load(ctx.input("outputs/compute_adam_atlas/data/paper_survey.npz")) as archive:
        data = dict(archive)
    kind = data["selected_kind"]
    h, beta1 = np.unique(data["h"]), np.unique(data["beta1"])
    order = np.lexsort((data["h"], data["beta1"]))
    ctx.check(check_equal("Manuscript grid dimensions", [h.size, beta1.size], [195, 181], "Figure 17"))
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
