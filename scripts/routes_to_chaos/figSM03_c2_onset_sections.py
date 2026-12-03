"""Figure SM3: enlarged sections of the attractor followed from C2 across the onset near h = 1.05309e-6.

Draws the section X1 = 0.18905212 (X1 increasing) in the (W1, W3) plane at two learning rates below and two
above the onset. No map is evaluated: the saved float32 section points of the scan S4 (the saved scan in h
over [1.05306, 1.05316] x 1e-6 that carries the attractor from C2; rows 0, 64, 90, 200, taken along the G
orbit after 10^7 measured P returns) are filtered to the plotted window and drawn. Column 0 of a section point
is X1, columns 3 and 5 are W1 and W3, column 6 the return time.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.plotting.paper import PAPER_RCPARAMS, SIAM_TEXT_WIDTH_PT
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bitwise, check_bound, check_equal, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext

SCRIPT_ID = "figSM03_c2_onset_sections"
TITLE = "Figure SM3: C2-cascade attractor sections across the onset"
INPUTS = (
    "inputs/saved/routes_to_chaos/c2_onset_sections_S4.npz",
)
OUTPUTS = (
    "outputs/figSM03_c2_onset_sections/data/c2_onset_sections.npz",
    "outputs/figSM03_c2_onset_sections/figures/c2_onset_sections.pdf",
)
PAPER_FIGURES = {"c2_onset_sections.pdf": "Bif-Analysis-Images/c2_onset_sections.pdf"}
SAVED = "routes_to_chaos/c2_onset_sections_S4.npz"
EXTRACTED_ROWS = (0, 64, 90, 200)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Figure SM3: the four saved rows, the plotted (W1, W3) window and the layout.

    The defaults draw the paper's figure.
    """
    style: str = "paper"
    design_width_pt: float = 0.85 * SIAM_TEXT_WIDTH_PT

    # rows of chain S4 in reading order (h = 1.05306, 1.053092, 1.053105, 1.05316 x 1e-6)
    picks: tuple = (0, 64, 90, 200)
    w1_window: tuple = (0.28095, 0.28170)  # plotted W1 range; points strictly inside are drawn
    w3_window: tuple = (0.288845, 0.289255)  # plotted W3 range
    w1_ticks: tuple = (0.2810, 0.2813, 0.2816)
    w3_ticks: tuple = (0.2889, 0.2891)
    figsize: tuple = (5.4, 3.9)  # 2 x 2 panels with shared axes
    marker_size: float = 2.2  # Matplotlib '.' marker, black, no edge

    def __post_init__(self):
        """Check that the four rows are saved ones and that the windows and sizes are valid."""
        super().__post_init__()
        require(len(self.picks) == 4 and all(p in EXTRACTED_ROWS for p in self.picks),
                "rmsprop_dynamics:script:BadPicks",
                f"picks={self.picks!r} must be four of the extracted S4 rows {EXTRACTED_ROWS}")
        for name in ("w1_window", "w3_window"):
            lo, hi = getattr(self, name)
            require(lo < hi, "rmsprop_dynamics:script:BadWindow", f"{name}={getattr(self, name)!r}")
        require(self.marker_size > 0 and len(self.figsize) == 2 and min(self.figsize) > 0,
                "rmsprop_dynamics:script:BadFigure", f"figsize={self.figsize!r}, marker_size={self.marker_size!r}")


def title_h(h):
    """Return the panel title of a learning rate: 10^6 h with seven decimals and trailing zeros removed."""
    return f"{h * 1e6:.7f}".rstrip("0")


def run(options=None):
    """Check the saved section points of the four learning rates and draw Figure SM3.

    The checks compare the learning rates, the section value of X1, the hash of the points and the
    number drawn per panel with the paper. Saves the plotted (W1, W3) points. The hash of the PDF is
    compared only as a warning.
    """
    import matplotlib.pyplot as plt

    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    options = ctx.options
    ref = ctx.reference()
    with np.load(ctx.saved(SAVED)) as data:
        h, picks, secs, counts = data["h"], data["picks"], data["C2_secs"], data["C2_seccnt"]
    source = "inputs/saved/" + SAVED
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
                          source),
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
    paper_figure = "reference/paper_figures/" + PAPER_FIGURES["c2_onset_sections.pdf"]
    ctx.check(check_equal("Points drawn per panel", shown, ref["points_per_panel"],
                          f"Figure SM3 (markers per panel of {paper_figure})"))
    ctx.save_npz("c2_onset_sections.npz", h=h[list(options.picks)], **plotted)
    path = ctx.save_figure(fig, "c2_onset_sections.pdf")
    if options.style == "paper":
        from rmsprop_dynamics.io.manifest import sha256_file
        ctx.check(check_bitwise("Figure PDF bytes equal the paper's figure", sha256_file(path), ref["paper_pdf_sha256"],
                                paper_figure, decisive=False,
                                note="PDF bytes depend on the Matplotlib and font versions; "
                                     "reproduce.py figures-compare decides visually"))
    return ctx.finish()
