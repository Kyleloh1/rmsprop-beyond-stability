"""plotting.paper_rmsprop: uncropped paper pages and math-text tick labels."""

import numpy as np

from rmsprop_dynamics.plotting.paper import paper_pdf_bytes
from rmsprop_dynamics.plotting.paper_rmsprop import _keep_pixel_grid, pin_page, use_math_text


def _figure(height_in):
    """Return a scatter plot with a rasterized layer, 5.84345 in wide and ``height_in`` in high."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.84345, height_in))
    rng = np.random.default_rng(0)
    ax.scatter(rng.random(200), rng.random(200), s=0.5, rasterized=True)
    ax.set_xlabel("$X_1$")
    fig.subplots_adjust(left=0.2, right=0.95, bottom=0.2, top=0.9)
    return fig


def _image_placement(content):
    """Return the placement matrices of the raster image in the PDF page stream of ``content``."""
    import re
    import zlib
    cid = int(re.search(rb"/Contents (\d+) 0 R", content)[1])
    match = re.search(rb"\n%d 0 obj\s*<<(.*?)>>\s*stream\r?\n" % cid, content, re.S)
    stream = zlib.decompress(content[match.end():content.index(b"endstream", match.end())]).decode("latin1")
    return re.findall(r"q ([\d. ]+) cm /I1 Do Q", stream)


def test_pin_page_keeps_canvas_and_raster_grid():
    """A pinned page has the size of the canvas and places its raster image as plain ``savefig`` does."""
    import matplotlib.pyplot as plt
    from io import BytesIO
    for height in (3.27, 3.55):
        reference = _figure(height)
        buffer = BytesIO()
        reference.savefig(buffer, format="pdf", dpi=600)
        plt.close(reference)
        fig = _figure(height)
        width_pt = fig.get_size_inches()[0] * 72.0
        content, record = paper_pdf_bytes(fig, width_pt, **pin_page(fig, dpi=600))
        plt.close(fig)
        assert abs(record["pdf_width_pt"] - width_pt) < 1e-6
        assert abs(record["pdf_height_pt"] - height * 72.0) < 1e-6
        assert record["iterations"] == 1
        assert _image_placement(content) == _image_placement(buffer.getvalue())


def test_keep_pixel_grid_moves_by_ulps_only():
    """The height is raised by less than 1e-14 in, until its pixel count survives rounding, or not at all."""
    value = _keep_pixel_grid(3.27, 600)
    assert value >= 3.27 and value - 3.27 < 1e-14
    assert int(((value * 72.0) * (1.0 / 72.0)) * 600) == int(3.27 * 600)
    assert _keep_pixel_grid(3.55, 500) == 3.55


def test_use_math_text_counts_linear_axes():
    """``use_math_text`` changes the linear axes only and returns their number."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2)
    axes[1].set_xscale("log")
    assert use_math_text(fig) == 3
    plt.close(fig)
