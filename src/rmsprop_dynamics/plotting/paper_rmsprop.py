"""Layout helpers for the printed RMSProp figures.

Most figures are saved with a tight bounding box (``plotting.paper``), and the
supplementary figures typeset linear tick labels as math text (``use_math_text``). Figures 8
and SM7 were instead drawn at their printed size, 0.95 x 6.151 in wide with 9 pt text, and saved
uncropped. ``pin_page`` gives that page through ``ScriptContext.save_figure``: an invisible
artist covering the canvas makes the tight box equal the canvas, and with ``design_width_pt``
equal to the canvas width the text-size iteration keeps the drawn size.

A tight save passes the canvas size through PDF points and back, (size * 72) * (1/72), and sizes
the raster canvas of rasterized artists by int(size * dpi). When the round trip loses an ulp
(3.27 in becomes 3.2699999999999996 in, 1961.9999... pixels at 600 dpi) the rasterized clouds
move by one raster pixel, so ``pin_page`` raises the canvas size by the few ulp needed to keep
the pixel grid. Sizes are in PDF points (1/72 in) unless stated.
"""

PAGE_FRAME_GID = "rmsprop_page_frame"


def pin_page(fig, dpi=None):
    """Make the saved page of ``fig`` equal its canvas, with no crop and no padding.

    Returns the ``paper_typography`` keyword arguments for ``ScriptContext.save_figure``:
    ``pad_inches=0`` and, if given, ``dpi``. The figure gains a transparent rectangle of zero line
    width covering the canvas (gid ``PAGE_FRAME_GID``), and its size may grow by a few ulp. An artist
    beyond the canvas still enlarges the page, so ``pdf_page_pt`` of the saved file shows whether
    everything lies on the canvas.
    """
    from matplotlib.patches import Rectangle

    from .paper import paper_pdf_bytes
    raster_dpi = dpi if dpi is not None else paper_pdf_bytes.__defaults__[2]
    fig.set_size_inches(*(_keep_pixel_grid(size, raster_dpi) for size in fig.get_size_inches()))
    frame = Rectangle((0.0, 0.0), 1.0, 1.0, transform=fig.transFigure, fill=False, linewidth=0.0,
                      alpha=0.0, zorder=-10)
    frame.set_gid(PAGE_FRAME_GID)
    fig.add_artist(frame)
    kwargs = dict(pad_inches=0.0)
    if dpi is not None:
        kwargs["dpi"] = dpi
    return kwargs


def use_math_text(fig):
    """Set the tick labels of every linear axis of ``fig`` in math text; return the number of axes (x or y) changed."""
    from matplotlib.ticker import ScalarFormatter
    changed = 0
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            formatter = axis.get_major_formatter()
            if isinstance(formatter, ScalarFormatter):
                formatter.set_useMathText(True)
                changed += 1
    return changed


def _keep_pixel_grid(size, dpi, max_ulp=16):
    """Return the smallest size >= ``size`` (inches) for which a tight save has int(size * dpi) pixels.

    A tight save multiplies the size by 72 and by 1/72 first. At most ``max_ulp`` neighbouring
    doubles are tried; if none works, ``size`` is returned.
    """
    import numpy as np
    target, value = int(size * dpi), float(size)
    for _ in range(max_ulp):
        if int(((value * 72.0) * (1.0 / 72.0)) * dpi) == target:
            return value
        value = float(np.nextafter(value, np.inf))
    return float(size)


def pdf_page_pt(path):
    """Return the (width, height) in points of the first page box (MediaBox) of a PDF file."""
    import re
    from pathlib import Path
    from ..errors import require
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", Path(path).read_bytes())
    require(match is not None, "rmsprop_dynamics:plotting:NoMediaBox", f"PDF MediaBox not found in {path}")
    return float(match[1]), float(match[2])
