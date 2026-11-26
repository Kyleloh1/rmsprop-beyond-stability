"""Layout helpers for the RMSProp figures of the submitted manuscript.

Most submitted figures were saved with a tight bounding box (see
``plotting.paper``). The supplementary figures restyled on 2026-10-08
also typeset their linear tick labels as math text (``use_math_text``). Figure 8 and Figure SM7 were instead drawn at their
printed size, 0.95 x 6.151 in wide with 9 pt text, and saved on the full
canvas without cropping. ``pin_page`` gives the same page through
``WorkflowContext.save_figure``: it adds an invisible artist that covers the
canvas, so the tight bounding box is the canvas, and returns the
``paper_typography`` arguments that turn off the padding. With
``design_width_pt`` equal to the canvas width, the text-size iteration of
``plotting.paper`` then keeps the text at the size it was drawn with.

A tight PDF save passes the canvas size through PDF points and back,
(size * 72) * (1/72), and sizes the raster canvas of rasterized artists
with int(size * dpi). When the round trip loses an ulp (3.27 in becomes
3.2699999999999996 in, 1961.9999... pixels at 600 dpi), the rasterized
clouds move by one raster pixel against an uncropped save. ``pin_page``
therefore raises the canvas width and height by the few ulp (about 1e-15 in)
needed to keep the pixel grid.

Conventions: sizes in PDF points (1/72 in) unless stated.

Not claimed: layout only; nothing here changes plotted data.

References: none (Matplotlib layout code).
"""

PAGE_FRAME_GID = "rmsprop_supp_page_frame"


def pin_page(fig, dpi=None):
    """Make the saved page of ``fig`` equal its canvas (no crop, no padding).

    Inputs
    ------
    fig : matplotlib Figure, fully drawn
    dpi : resolution of rasterized artists, or None for the ``plotting.paper`` default

    Outputs
    -------
    dict of keyword arguments for ``WorkflowContext.save_figure(...,
    paper_typography=...)``: ``pad_inches=0`` and, if given, ``dpi``. The
    figure gains one transparent, zero-width rectangle covering the canvas
    (gid ``PAGE_FRAME_GID``), and its size may grow by a few ulp (module
    docstring). An artist that extends beyond the canvas still
    enlarges the page, so the saved page size (``pdf_page_pt``) shows whether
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
    """Typeset the labels of every linear (ScalarFormatter) axis of ``fig`` as math text.

    Inputs
    ------
    fig : matplotlib Figure

    Outputs
    -------
    int, the number of axes (x or y) changed. The tick labels are then drawn
    as ``$\\mathdefault{...}$``, as in the 2026-10-08 supplementary restyle.
    """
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
    """Smallest size >= ``size`` whose tight-save round trip keeps int(size * dpi)."""
    import numpy as np
    target, value = int(size * dpi), float(size)
    for _ in range(max_ulp):
        if int(((value * 72.0) * (1.0 / 72.0)) * dpi) == target:
            return value
        value = float(np.nextafter(value, np.inf))
    return float(size)


def pdf_page_pt(path):
    """Width and height of the first MediaBox of a PDF file, in points.

    Inputs
    ------
    path : path of a PDF written by Matplotlib

    Outputs
    -------
    (width, height) as floats.
    """
    import re
    from pathlib import Path
    from ..errors import require
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", Path(path).read_bytes())
    require(match is not None, "rmsprop_dynamics:plotting:NoMediaBox", f"PDF MediaBox not found in {path}")
    return float(match[1]), float(match[2])
