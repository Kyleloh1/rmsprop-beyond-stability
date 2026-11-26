"""Figure SM3, enlarged sections of the attractor followed from C2 across the onset.

Draws four enlarged views of the section X1 = 0.18905212 (X1 increasing) of
the attractor carried along the C2 branch, in the (W1, W3) plane, at two
learning rates below and two above the onset near h = 1.05309e-6.

Conventions
-----------
State order (X1, X2, X3, W1, W2, W3); columns 3 and 5 of a section point are
W1 and W3, column 0 is X1 and column 6 is the return time stored by the
carried kernel. One update is G and the section is taken along the orbit of
G after the measured window of 10^7 P = G o G returns of chain S4 of the
saved runs of 2026-11-24 (3,000,000 P discarded, 10,000 P QR warm-up). Up to 1000 section points are
stored per learning rate. Learning-rate titles are 10^6 h printed with seven
decimals and trailing zeros removed.

Arithmetic
----------
No map evaluation. The saved float32 section points of
``routes_to_chaos/c2_onset_sections_S4.npz`` (extracted unchanged from rows
0, 64, 90 and 200 of saved ``carry_S4.npz``) are filtered to the plotted
window and drawn, as in the saved drawing script ``round51_draw_c2.py``.

Not claimed
-----------
Floating-point orbits only (REPRODUCIBLE_FLOATING_POINT); no interval
enclosure. That the points form separated groups below the onset and fill
curve segments above it is a visual OBSERVATION; no circle, torus or chaotic
attractor is validated.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.plotting.paper import PAPER_RCPARAMS, SIAM_TEXT_WIDTH_PT
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bitwise, check_bound, check_equal, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext

WORKFLOW_ID = "figSM03_c2_onset_sections"
TITLE = "Figure SM3: C2-cascade attractor sections across the onset"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/routes_to_chaos/c2_onset_sections_S4.npz",
)
OUTPUTS = (
    "outputs/figSM03_c2_onset_sections/data/c2_onset_sections.npz",
    "outputs/figSM03_c2_onset_sections/figures/c2_onset_sections.pdf",
)
PAPER_FIGURES = {"c2_onset_sections.pdf": "Bif-Analysis-Images/c2_onset_sections.pdf"}
FROZEN = "routes_to_chaos/c2_onset_sections_S4.npz"
EXTRACTED_ROWS = (0, 64, 90, 200)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure SM3 workflow (defaults = the manuscript figure, drawn as round51_draw_c2.py).

    Fields
    ------
    style, design_width_pt  'paper', 0.85 x 6.151 in = 376.44 pt (the printed width; see plotting.paper)
    picks       rows of chain S4 drawn, reading order (0, 64, 90, 200), i.e.
                h = 1.05306, 1.053092 (below) and 1.053105, 1.05316 (above) x 1e-6;
                only the extracted rows EXTRACTED_ROWS are available
    w1_window   plotted W1 range ((0.28095, 0.28170)); points strictly inside are drawn
    w3_window   plotted W3 range ((0.288845, 0.289255))
    w1_ticks    (0.2810, 0.2813, 0.2816)
    w3_ticks    (0.2889, 0.2891)
    figsize     (5.4, 3.9) inches, 2 x 2 panels with shared axes
    marker_size 2.2 (Matplotlib '.' marker, black, no edge)
    """
    style: str = "paper"
    design_width_pt: float = 0.85 * SIAM_TEXT_WIDTH_PT

    picks: tuple = (0, 64, 90, 200)
    w1_window: tuple = (0.28095, 0.28170)
    w3_window: tuple = (0.288845, 0.289255)
    w1_ticks: tuple = (0.2810, 0.2813, 0.2816)
    w3_ticks: tuple = (0.2889, 0.2891)
    figsize: tuple = (5.4, 3.9)
    marker_size: float = 2.2

    def __post_init__(self):
        super().__post_init__()
        require(len(self.picks) == 4 and all(p in EXTRACTED_ROWS for p in self.picks),
                "rmsprop_dynamics:workflow:BadPicks",
                f"picks={self.picks!r} must be four of the extracted S4 rows {EXTRACTED_ROWS}")
        for name in ("w1_window", "w3_window"):
            lo, hi = getattr(self, name)
            require(lo < hi, "rmsprop_dynamics:workflow:BadWindow", f"{name}={getattr(self, name)!r}")
        require(self.marker_size > 0 and len(self.figsize) == 2 and min(self.figsize) > 0,
                "rmsprop_dynamics:workflow:BadFigure", f"figsize={self.figsize!r}, marker_size={self.marker_size!r}")


def title_h(h):
    """Panel title value of a learning rate.

    Inputs
    ------
    h : float, learning rate

    Outputs
    -------
    str, 10^6 h with seven decimals and trailing zeros removed (as in Figure SM3).
    """
    return f"{h * 1e6:.7f}".rstrip("0")


def run(options=None):
    """Check the frozen section extract and draw Figure SM3.

    Inputs
    ------
    options : Options (default Options())

    Outputs
    -------
    WorkflowResult with figures/c2_onset_sections.pdf and
    data/c2_onset_sections.npz (h of the four panels and the plotted W1, W3
    points of each panel, keys W1_<k>, W3_<k>).
    """
    import matplotlib.pyplot as plt

    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    options = ctx.options
    ref = ctx.reference()
    with np.load(ctx.frozen(FROZEN)) as data:
        h, picks, secs, counts = data["h"], data["picks"], data["C2_secs"], data["C2_seccnt"]
    source = "Saved carry_S4.npz extract"
    finite_x1 = secs[..., 0][np.isfinite(secs[..., 0])].astype(float)
    ctx.check(check_equal("Extracted rows", picks.tolist(), list(EXTRACTED_ROWS), source),
              check_equal("Panel learning rates (10^6 h)", [title_h(h[j]) for j in options.picks], ref["titles"],
                          "Figure SM3 panel titles"),
              check_true("Two panels below and two above the onset",
                         bool(np.all(h[list(options.picks[:2])] * 1e6 < float(ref["onset_first_exceedance"]))
                              and np.all(h[list(options.picks[2:])] * 1e6 > float(ref["onset_first_exceedance"]))),
                         "Figure SM3 caption"),
              check_bound("Largest |X1 - 0.18905212| over the stored points",
                          float(np.abs(finite_x1 - ref["section_x1"]).max()), "Figure SM3 caption",
                          upper=ref["section_x1_atol"]),
              check_equal("Section content SHA-256 (float32 bytes)", sha256_array(secs), ref["secs_content_sha256"],
                          "Saved extract provenance"),
              info("Stored section points per panel", counts.tolist()))

    apply_style("stix", options.style, **PAPER_RCPARAMS)
    fig, axes = plt.subplots(2, 2, figsize=options.figsize, sharex=True, sharey=True)
    (w1_lo, w1_hi), (w3_lo, w3_hi) = options.w1_window, options.w3_window
    plotted, shown = {}, []
    for k, (ax, j) in enumerate(zip(axes.flat, options.picks)):
        s = secs[picks.tolist().index(j)]
        s = s[np.isfinite(s).all(axis=1)]
        m = (s[:, 3] > w1_lo) & (s[:, 3] < w1_hi) & (s[:, 5] > w3_lo) & (s[:, 5] < w3_hi)
        ax.plot(s[m, 3], s[m, 5], ".", color="k", ms=options.marker_size, mew=0)
        ax.set_title(r"$h=%s\times10^{-6}$" % title_h(h[j]))
        ax.set_xlim(w1_lo, w1_hi)
        ax.set_ylim(w3_lo, w3_hi)
        ax.set_xticks(list(options.w1_ticks))
        ax.set_yticks(list(options.w3_ticks))
        ax.ticklabel_format(useOffset=False)
        plotted[f"W1_{k}"], plotted[f"W3_{k}"] = s[m, 3], s[m, 5]
        shown.append(int(m.sum()))
    for ax in axes[1]:
        ax.set_xlabel(r"$W_1$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$W_3$")
    fig.tight_layout()
    ctx.check(check_equal("Points drawn per panel", shown, ref["points_per_panel"], "round51_draw_c2.py rendering"))
    ctx.save_npz("c2_onset_sections.npz", h=h[list(options.picks)], **plotted)
    path = ctx.save_figure(fig, "c2_onset_sections.pdf")
    if options.style == "paper":
        from rmsprop_dynamics.io.manifest import sha256_file
        ctx.check(check_bitwise("Figure PDF bytes equal the journal asset", sha256_file(path), ref["journal_pdf_sha256"],
                                "journal figures/Bif-Analysis-Images/c2_onset_sections.pdf", decisive=False,
                                note="PDF bytes depend on the Matplotlib and font versions; "
                                     "reproduce.py figures-compare decides visually"))
    return ctx.finish()
