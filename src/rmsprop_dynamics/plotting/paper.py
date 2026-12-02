"""Typography of the printed figures: all text in STIX at a size that prints at 9 pt.

``ScriptContext.save_figure`` uses this when a script runs with ``style='paper'``. The
design width is the printed width the figure was laid out for, a fraction of 468 pt for the
figures laid out for the arXiv version and of the SIAM text width 6.151 in = 442.87 pt for the
figures redrawn for the SIAM layout; each script's ``Options.design_width_pt`` holds it.
The figure keeps its own size, the text size is iterated until
size * design_width / pdf_width = 9, and the PDF is saved with a tight bounding box, so its
width depends on the text size. Nothing here changes plotted data.
"""

import re
from io import BytesIO

from ..errors import require

PAPER_TEXT_PT = 9.0
SIAM_TEXT_WIDTH_PT = 6.151 * 72.0
PAPER_RCPARAMS = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.titleweight": "normal",
    "axes.labelweight": "normal",
}


def set_uniform_text(fig, size):
    """Set every text object of ``fig`` to STIX at ``size`` points.

    The rcParams defaults are updated too, because matplotlib creates some tick labels only when
    the figure is drawn.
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
    """Save ``fig`` as a tightly cropped PDF in memory; return (bytes, page width, page height), sizes in points."""
    buffer = BytesIO()
    fig.savefig(buffer, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches,
                metadata={"CreationDate": None, "ModDate": None})
    content = buffer.getvalue()
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", content)
    require(match is not None, "rmsprop_dynamics:plotting:NoMediaBox", "PDF MediaBox not found")
    return content, float(match[1]), float(match[2])


def paper_pdf_bytes(fig, design_width_pt, text_pt=PAPER_TEXT_PT, pad_inches=0.10, dpi=320,
                    uniform_text=True, max_iterations=12):
    """Return the PDF of ``fig`` with its text at ``text_pt`` points when the page is scaled to ``design_width_pt``.

    The result is (content, record), where record holds the text size in the file and in print, the
    PDF width and height and the iteration count. If the file has text size s and cropped page width
    w(s), the printed size is s * design_width/w(s); the iteration s <- text_pt * w(s)/design_width
    stops within 1e-3 pt. ``uniform_text=False`` keeps the script's text sizes and sets only the
    default font size of matplotlib.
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
