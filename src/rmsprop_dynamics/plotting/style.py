"""Matplotlib style presets shared by the figure workflows.

The legacy figures used three different font setups; ``as_published``
reproduces each figure's own setup (the workflow passes the preset name),
``stix_uniform`` applies STIX fonts everywhere (the 2026-09-11 font policy).
"""

from types import MappingProxyType

# Okabe-Ito and the house colours used across the paper.
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
YELLOW = "#E69F00"
PINK = "#CC79A7"
PURPLE = "#7E62A3"
DARK_BLUE = "#145a87"

PRESETS = MappingProxyType({
    # DejaVu Serif 8.5 pt, TrueType fonts in PDF (most SR figures)
    "serif_dejavu_8p5": {"font.family": "DejaVu Serif", "font.size": 8.5, "pdf.fonttype": 42},
    "serif_dejavu_8": {"font.family": "DejaVu Serif", "font.size": 8, "pdf.fonttype": 42},
    # generic serif 9 pt (h = 1.0514e-6 multistability figures)
    "serif_9": {"font.family": "serif", "font.size": 9, "pdf.fonttype": 42},
    # DejaVu Sans 10.5 pt (Fig. 7)
    "sans_10p5": {"font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42},
    # STIX (Figs. 2, 9, 11 and the stix_uniform option)
    "stix": {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42},
})


def apply_style(preset, style="as_published", **overrides):
    """Reset rcParams and apply a preset.

    Inputs
    ------
    preset : key of PRESETS used by the published figure
    style  : 'as_published' (use ``preset``), 'stix_uniform' (STIX fonts,
             keeping the preset's font size) or 'paper' (as 'stix_uniform';
             the final text size is set when the figure is saved, see
             plotting.paper)
    overrides : extra rcParams

    Outputs
    -------
    dict of the rcParams applied. Selects the non-interactive Agg backend
    (done here, not at import, so importing this module has no side effects).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..errors import require
    require(preset in PRESETS, "rmsprop_dynamics:plotting:UnknownPreset",
            f"unknown style preset {preset!r}; known: {sorted(PRESETS)}")
    require(style in ("as_published", "stix_uniform", "paper"), "rmsprop_dynamics:plotting:UnknownStyle",
            f"unknown style {style!r}")
    plt.rcdefaults()
    params = dict(PRESETS[preset])
    if style in ("stix_uniform", "paper"):
        size = params.get("font.size")
        params = dict(PRESETS["stix"])
        if size is not None:
            params["font.size"] = size
    params.update(overrides)
    plt.rcParams.update(params)
    return params
