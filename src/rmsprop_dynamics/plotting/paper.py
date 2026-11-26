"""Typography of the figures as printed in the submitted manuscript.

Every figure of the submitted manuscript sets all of its text in STIX at one
size, chosen so that the text prints at 9 pt when LaTeX scales the PDF to its
design width. This module implements that rule once. It is used by
``WorkflowContext.save_figure`` when a workflow runs with ``style='paper'``.

The design width is the printed width the figure was laid out for. For the
figures restyled for the arXiv layout it is a fraction of 468 pt; for the
figures redrawn for the SIAM layout it is a fraction of the SIAM text width
6.151 in = 442.87 pt. The value of each figure is the default of
``design_width_pt`` in its workflow's ``Options``. The figure is drawn at its own size, the text size is
iterated until ``size * design_width / pdf_width = 9``, and the PDF is saved
with a tight bounding box, so the PDF width depends on the text size.

Not claimed: typography only; nothing here changes plotted data.
"""

import re
from io import BytesIO

from ..errors import require

PAPER_TEXT_PT = 9.0
SIAM_TEXT_WIDTH_PT = 6.151 * 72.0
ARXIV_TEXT_WIDTH_PT = 468.0
PAPER_RCPARAMS = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.titleweight": "normal",
    "axes.labelweight": "normal",
}


def set_uniform_text(fig, size):
    """Set every text object of ``fig`` to STIX at ``size`` points.

    Inputs
    ------
    fig  : matplotlib Figure
    size : float, font size in PDF points

    Outputs
    -------
    None. The rcParams defaults are updated as well, because tick labels can
    be created lazily when the figure is drawn.
    """
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    plt.rcParams.update({**PAPER_RCPARAMS, "font.size": size, "axes.labelsize": size,
                         "axes.titlesize": size, "xtick.labelsize": size, "ytick.labelsize": size,
                         "legend.fontsize": size})
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", labelsize=size)
    fig.canvas.draw()
    for text in fig.findobj(Text):
        text.set_fontfamily("STIXGeneral")
        text.set_math_fontfamily("stix")
        text.set_fontsize(size)
        text.set_fontweight("normal")
        text.set_fontstyle("normal")


def _pdf(fig, pad_inches, dpi):
    buffer = BytesIO()
    fig.savefig(buffer, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches,
                metadata={"CreationDate": None, "ModDate": None})
    content = buffer.getvalue()
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", content)
    require(match is not None, "rmsprop_dynamics:plotting:NoMediaBox", "PDF MediaBox not found")
    return content, float(match[1]), float(match[2])


def paper_pdf_bytes(fig, design_width_pt, text_pt=PAPER_TEXT_PT, pad_inches=0.10, dpi=320,
                    uniform_text=True, max_iterations=12):
    """PDF bytes of ``fig`` with text that prints at ``text_pt`` at ``design_width_pt``.

    Inputs
    ------
    fig             : matplotlib Figure, fully drawn by the workflow
    design_width_pt : float > 0, printed width of the figure in the manuscript (pt)
    text_pt         : printed text size (pt), 9 in the submitted manuscript
    pad_inches      : padding of the tight bounding box
    dpi             : resolution of rasterized artists
    uniform_text    : True sets every text object to the same size; False keeps
                      the workflow's sizes and scales only the rcParams default
    max_iterations  : bound on the fixed-point iteration

    Outputs
    -------
    (content, record) where ``content`` is the PDF as bytes and ``record`` is a
    dict with the source size, printed size, PDF width and height, and the
    iteration history.

    Equations
    ---------
    With source size s and PDF width w(s) of the tight bounding box, the
    printed size is s * design_width / w(s). The iteration
    s <- text_pt * w(s) / design_width stops when the printed size is within
    1e-3 pt of ``text_pt``.
    """
    require(design_width_pt > 0, "rmsprop_dynamics:plotting:BadDesignWidth",
            f"design_width_pt={design_width_pt!r}")
    size = text_pt * fig.get_size_inches()[0] * 72.0 / design_width_pt
    history = []
    for _ in range(max_iterations):
        if uniform_text:
            set_uniform_text(fig, size)
        else:
            import matplotlib.pyplot as plt
            plt.rcParams.update({**PAPER_RCPARAMS, "font.size": size})
        content, width, height = _pdf(fig, pad_inches, dpi)
        printed = size * design_width_pt / width
        history.append(dict(source_pt=size, pdf_width_pt=width, printed_pt=printed))
        if abs(printed - text_pt) < 1e-3:
            break
        size = text_pt * width / design_width_pt
    else:
        require(False, "rmsprop_dynamics:plotting:TypographyDiverged",
                f"text size did not converge in {max_iterations} iterations: {history[-3:]}")
    record = dict(family="STIX", text_pt=text_pt, design_width_pt=design_width_pt, source_pt=size,
                  printed_pt=printed, pdf_width_pt=width, pdf_height_pt=height, iterations=len(history))
    return content, record
