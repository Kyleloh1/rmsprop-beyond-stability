"""Matplotlib style presets of the figure scripts.

Each figure has a preset font setup. The style 'preset' uses it as it is, 'stix_uniform' uses STIX
fonts at the preset's size, and 'paper' is 'stix_uniform' with the text size set when the figure
is saved.
"""

from types import MappingProxyType

# Okabe-Ito and the house colours used across the paper.
BLUE = "#0072B2"
ORANGE = "#D55E00"
DARK_BLUE = "#145a87"

# The fonts of a preset are used with style='preset'; with style='paper' every figure is set in STIX.
PRESETS = MappingProxyType({
    # DejaVu Serif 8.5 pt, TrueType fonts in PDF (Figures 1 and 13-16)
    "serif_dejavu_8p5": {"font.family": "DejaVu Serif", "font.size": 8.5, "pdf.fonttype": 42},
    # DejaVu Serif 8 pt (Figures 3, 4, 10, 12, 17, SM4, SM7-SM9 and SM11-SM17)
    "serif_dejavu_8": {"font.family": "DejaVu Serif", "font.size": 8, "pdf.fonttype": 42},
    # generic serif 9 pt (Figures 5, 6, 8, SM1, SM5 and SM6)
    "serif_9": {"font.family": "serif", "font.size": 9, "pdf.fonttype": 42},
    # DejaVu Sans 10.5 pt (Figure 7)
    "sans_10p5": {"font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42},
    # STIX (Figures 2, 9, 11, SM2, SM3 and SM10, and the styles 'stix_uniform' and 'paper')
    "stix": {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42},
})


def apply_style(preset, style="preset", **overrides):
    """Reset matplotlib's rcParams, apply the font preset and ``overrides``, and return the rcParams applied.

    ``preset`` is a key of PRESETS. ``style`` is 'preset', 'stix_uniform' (STIX at the preset's font
    size) or 'paper' (as 'stix_uniform'; the final text size is set when the figure is saved, see
    plotting.paper). The Agg backend is selected here rather than at import, so importing the module
    has no side effects.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..errors import require
    require(preset in PRESETS, "rmsprop_dynamics:plotting:UnknownPreset",
            f"unknown style preset {preset!r}; known: {sorted(PRESETS)}")
    require(style in ("preset", "stix_uniform", "paper"), "rmsprop_dynamics:plotting:UnknownStyle",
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
