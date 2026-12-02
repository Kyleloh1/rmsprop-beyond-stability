"""Layout of the six-projection Figures SM4 and SM5 as printed, for ``style='paper'``.

``fix_page_box`` adds an invisible frame so that the tight bounding box saved with
``pad_inches=0`` is a given rectangle. This reproduces figures whose page was not the tight box
of their content, here SM4 and SM5, whose page was cropped by 38 pt at the top.
``SixProjectionPaperLayout`` holds the rest of their geometry, and the constants ``SM4_SM5_*`` its values.
Lengths are in figure inches unless a name ends in ``_pt`` (PDF points, 72 per inch); page extents
are (left, bottom, right, top) from the lower-left corner of the figure.
"""

from dataclasses import dataclass

from ..errors import require

# Figure size, legend drop, page box and ticks of the printed SM4 and SM5. The page is the
# tight box with 38 pt cropped at the top.
SM4_SM5_FIGSIZE = (8.0, 4.25)
SM4_SM5_LEGEND_DROP_PT = 38.0
SM4_SM5_PAGE_EXTENTS_IN = (0.07760416666666667, -0.000624999999999501, 8.04728274282065, 3.894166666666666)
SM4_SM5_TICKS = (
    ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
    ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
    ((-0.5, 0.0, 0.5), (-0.5, 0.0, 0.5)),
    ((0.25, 0.30000000000000004, 0.35000000000000003), (0.5, 0.55, 0.6000000000000001)),
    ((0.25, 0.30000000000000004, 0.35000000000000003), (0.25, 0.30000000000000004)),
    ((0.5, 0.55, 0.6000000000000001), (0.25, 0.30000000000000004)),
)


@dataclass(frozen=True)
class SixProjectionPaperLayout:
    """Sizes, margins, page box and ticks of the six-panel Figures SM4 and SM5 as printed."""

    figsize: tuple = SM4_SM5_FIGSIZE  # inches
    adjust: tuple = (.10, .985, .13, .80, .40, .52)  # subplots_adjust (left, right, bottom, top, wspace, hspace)
    # upper-center legend anchor, lowered by 38 pt
    legend_anchor: tuple = (.5, 1.03 - SM4_SM5_LEGEND_DROP_PT / 72.0 / SM4_SM5_FIGSIZE[1])
    page_extents_in: tuple = SM4_SM5_PAGE_EXTENTS_IN  # PDF page in figure inches, 573.817 x 280.425 pt
    ticks: tuple = SM4_SM5_TICKS  # (x ticks, y ticks) of the six panels
    math_text_ticks: bool = True  # ScalarFormatter(useMathText=True) tick labels
    panel_letters: bool = False  # the printed figures have no "(a)"-"(f)"

    def __post_init__(self):
        """Check the number of entries in each layout field."""
        require(len(self.figsize) == 2 and min(self.figsize) > 0, "rmsprop_dynamics:plotting:BadFigsize",
                f"figsize={self.figsize!r}")
        require(len(self.adjust) == 6, "rmsprop_dynamics:plotting:BadAdjust", "adjust has six entries")
        require(len(self.page_extents_in) == 4, "rmsprop_dynamics:plotting:BadPage", "page has four extents")
        require(len(self.ticks) == 6 and all(len(t) == 2 for t in self.ticks), "rmsprop_dynamics:plotting:BadTicks",
                "ticks: (x ticks, y ticks) for each of the six panels")


def fix_page_box(fig, extents_in=None):
    """Add an invisible frame to ``fig`` that makes its tight bounding box equal ``extents_in``; return the frame.

    ``extents_in`` is (left, bottom, right, top) in figure inches, None for the whole figure. A save
    with ``bbox_inches='tight', pad_inches=0`` then has exactly this page as long as every drawn
    artist lies inside it; pass ``paper_typography=dict(pad_inches=0)`` to ``ScriptContext.save_figure``.
    """
    from matplotlib.patches import Rectangle
    width, height = fig.get_size_inches()
    left, bottom, right, top = extents_in if extents_in is not None else (0.0, 0.0, width, height)
    require(right > left and top > bottom, "rmsprop_dynamics:plotting:BadPage",
            f"page extents {extents_in!r} are empty")
    frame = Rectangle((left, bottom), right - left, top - bottom, transform=fig.dpi_scale_trans, fill=False,
                      edgecolor="none", linewidth=0, zorder=-1)
    frame.set_gid("page_box")
    fig.add_artist(frame)
    return frame


def page_text_pt(design_width_pt, page_width_in, text_pt=9.0):
    """Return the text size that prints at ``text_pt`` when a page is scaled to the width ``design_width_pt``.

    ``page_width_in`` is the unscaled page width in inches. Set the size before creating artists whose
    spacing scales with the font, such as legends; with a fixed page box
    ``plotting.paper.paper_pdf_bytes`` converges to it in one step.
    """
    require(design_width_pt > 0 and page_width_in > 0, "rmsprop_dynamics:plotting:BadDesignWidth",
            f"design_width_pt={design_width_pt!r}, page_width_in={page_width_in!r}")
    return text_pt * page_width_in * 72.0 / design_width_pt


def apply_six_projection_ticks(axes, layout):
    """Set the tick positions ``layout.ticks`` and the tick-label format on the six panels ``axes``."""
    from matplotlib.ticker import FixedLocator, ScalarFormatter
    flat = list(axes)
    require(len(flat) == 6, "rmsprop_dynamics:plotting:TooFewAxes", f"{len(flat)} axes, six expected")
    for ax, (xticks, yticks) in zip(flat, layout.ticks):
        ax.xaxis.set_major_locator(FixedLocator(list(xticks)))
        ax.yaxis.set_major_locator(FixedLocator(list(yticks)))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(ScalarFormatter(useMathText=layout.math_text_ticks))
