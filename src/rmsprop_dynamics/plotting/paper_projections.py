"""Layout helpers for the projection figures as printed in the submitted manuscript.

Two pieces of layout are shared by the six-projection figures, supplement
Figures SM4 and SM5, when they run with ``style='paper'``. These were SM3
and SM4 in the numbering of 2026-11-18, which the constant names keep:

* a fixed PDF page box. ``plotting.paper.paper_pdf_bytes`` saves with a tight
  bounding box. ``fix_page_box`` adds an invisible frame artist so that the
  tight box (saved with ``pad_inches=0``) is exactly a given rectangle of the
  figure. This reproduces figures whose submitted page was not the tight box
  of their content (the MATLAB renderings, and SM4/SM5, whose page was cropped
  by 38 pt);
* the six-projection layout of SM4 and SM5 (``SixProjectionPaperLayout``),
  taken from ``reports/figure_fixes_2026-11-18/sm3_sm4/replot_sm3_sm4.py`` and
  ``replot_sm3_sm4_v2.py`` in the private project.

Conventions
-----------
Lengths are in inches of the matplotlib figure unless a name ends in ``_pt``
(PDF points, 72 per inch). Page extents are (left, bottom, right, top) in
figure inches, origin at the lower-left corner of the figure.

Not claimed
-----------
Drawing only; nothing here changes plotted data.

References
----------
J. D. Hunter, 2007, "Matplotlib: A 2D graphics environment", Computing in
Science & Engineering 9(3), 90-95, doi:10.1109/MCSE.2007.55.
"""

from dataclasses import dataclass

from ..errors import require

# Page box and geometry of the submitted SM4 and SM5 (replot_sm3_sm4.py): the
# 2026-10-08 figure size and subplot geometry, the shared legend lowered by
# 38 pt, and the 2026-10-08 tight box with 38 pt cropped at the top.
SM3_SM4_FIGSIZE = (8.0, 4.25)
SM3_SM4_LEGEND_DROP_PT = 38.0
SM3_SM4_PAGE_EXTENTS_IN = (0.07760416666666667, -0.000624999999999501, 8.04728274282065, 3.894166666666666)
SM3_SM4_TICKS = (
    ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
    ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
    ((-0.5, 0.0, 0.5), (-0.5, 0.0, 0.5)),
    ((0.25, 0.30000000000000004, 0.35000000000000003), (0.5, 0.55, 0.6000000000000001)),
    ((0.25, 0.30000000000000004, 0.35000000000000003), (0.25, 0.30000000000000004)),
    ((0.5, 0.55, 0.6000000000000001), (0.25, 0.30000000000000004)),
)


@dataclass(frozen=True)
class SixProjectionPaperLayout:
    """Geometry of the six-projection figures SM4 and SM5 as submitted.

    Fields
    ------
    figsize          figure size in inches ((8.0, 4.25))
    adjust           subplots_adjust (left, right, bottom, top, wspace, hspace)
                     ((0.10, 0.985, 0.13, 0.80, 0.40, 0.52))
    legend_anchor    bbox_to_anchor of the shared legend, loc 'upper center'
                     ((0.5, 1.03 - 38/72/4.25): the 2026-10-08 anchor lowered by 38 pt)
    page_extents_in  PDF page (left, bottom, right, top) in figure inches
                     (SM3_SM4_PAGE_EXTENTS_IN, 573.817 x 280.425 pt)
    ticks            fixed (x ticks, y ticks) of the six panels (SM3_SM4_TICKS)
    math_text_ticks  tick labels from ScalarFormatter(useMathText=True) (True)
    panel_letters    draw "(a)"-"(f)" (False: the submitted figures have none)
    """

    figsize: tuple = SM3_SM4_FIGSIZE
    adjust: tuple = (.10, .985, .13, .80, .40, .52)
    legend_anchor: tuple = (.5, 1.03 - SM3_SM4_LEGEND_DROP_PT / 72.0 / SM3_SM4_FIGSIZE[1])
    page_extents_in: tuple = SM3_SM4_PAGE_EXTENTS_IN
    ticks: tuple = SM3_SM4_TICKS
    math_text_ticks: bool = True
    panel_letters: bool = False

    def __post_init__(self):
        require(len(self.figsize) == 2 and min(self.figsize) > 0, "rmsprop_dynamics:plotting:BadFigsize",
                f"figsize={self.figsize!r}")
        require(len(self.adjust) == 6, "rmsprop_dynamics:plotting:BadAdjust", "adjust has six entries")
        require(len(self.page_extents_in) == 4, "rmsprop_dynamics:plotting:BadPage", "page has four extents")
        require(len(self.ticks) == 6 and all(len(t) == 2 for t in self.ticks), "rmsprop_dynamics:plotting:BadTicks",
                "ticks: (x ticks, y ticks) for each of the six panels")


def fix_page_box(fig, extents_in=None):
    """Make the tight bounding box of ``fig`` equal to a fixed rectangle.

    Inputs
    ------
    fig        : matplotlib Figure
    extents_in : (left, bottom, right, top) in figure inches, or None for the
                 whole figure

    Outputs
    -------
    The invisible frame artist (a Rectangle without fill or edge). It counts
    in ``Figure.get_tightbbox``, so a figure saved with
    ``bbox_inches='tight', pad_inches=0`` has exactly this page box as long
    as every drawn artist lies inside it. Pass
    ``paper_typography=dict(pad_inches=0)`` to ``WorkflowContext.save_figure``.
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
    """Source text size that prints at ``text_pt`` when a fixed page is scaled to ``design_width_pt``.

    Inputs
    ------
    design_width_pt : printed width of the figure (pt)
    page_width_in   : width of the fixed PDF page (inches)
    text_pt         : printed text size (pt), 9 in the submitted manuscript

    Outputs
    -------
    float, the text size in pt to set before artists whose spacing scales
    with the font (legends) are created. With a fixed page box this is the
    size ``plotting.paper.paper_pdf_bytes`` converges to in one step.
    """
    require(design_width_pt > 0 and page_width_in > 0, "rmsprop_dynamics:plotting:BadDesignWidth",
            f"design_width_pt={design_width_pt!r}, page_width_in={page_width_in!r}")
    return text_pt * page_width_in * 72.0 / design_width_pt


def apply_six_projection_ticks(axes, layout):
    """Fix the ticks and tick formatters of the six SM4/SM5 panels.

    Inputs
    ------
    axes   : the six panel axes in row-major order
    layout : SixProjectionPaperLayout

    Outputs
    -------
    None. Each axis gets a FixedLocator at ``layout.ticks`` and a
    ScalarFormatter (with mathtext labels when ``layout.math_text_ticks``).
    """
    from matplotlib.ticker import FixedLocator, ScalarFormatter
    flat = list(axes)
    require(len(flat) == 6, "rmsprop_dynamics:plotting:TooFewAxes", f"{len(flat)} axes, six expected")
    for ax, (xticks, yticks) in zip(flat, layout.ticks):
        ax.xaxis.set_major_locator(FixedLocator(list(xticks)))
        ax.yaxis.set_major_locator(FixedLocator(list(yticks)))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(ScalarFormatter(useMathText=layout.math_text_ticks))
