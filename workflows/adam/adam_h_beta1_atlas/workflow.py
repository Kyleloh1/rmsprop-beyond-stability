"""Figure 17: autonomous Adam in the (h, beta1) plane (Section 9).

Paper
-----
main.tex, Section 9, label ``fig:adam-h-beta1-diagram``, asset
``Adam/h_beta1_atlas.pdf``. The current text classifies the 195 x 181 grid of
Table SM2 (193 uniformly sampled learning rates in [0.10, 3.20]e-6 plus
h = 1.92, 3.00e-6, and 181 values of beta1 in [0, 0.90]) with
eq:survey-classification after 100,000 discarded and 10^7 measured iterates
of G_beta1, and prints 6,868 / 1,999 / 8,422 / 18,006 samples as origin,
period two, torus and chaotic. The dashed curve is the linear stability
boundary of the origin, h = 2 eps (1+beta1)/((1-beta1) lambda_max), derived
in Section SM9.6. Bock and Weiss (Cor. III.5) prove local exponential
convergence below it for 0 < beta1 < 1. Panels A-F show X1-X2 projections at
(h/1e-6, beta1) = (1.05, 0), (1.92, 0), (1.92, 0.02), (3.00, 0.30),
(2.40, 0.75), (3.00, 0.40), with the trajectory lengths of Table SM10. With
output version ``paper`` the workflow draws this figure from the
``adam_atlas`` paper survey and recomputes the six orbits from
X = (0.3, 0.4, -0.3), M = W = 0.

The default (v1) options reproduce Figure 18 of the 2026-09-30 manuscript.
Its caption gave the same grid, the start X = (0.3, 0.4, -0.3), M = 0,
W = (0.2, 0.2, 0.2), 12,000 discarded Adam steps and 8,000 further steps for
the exponent and final-128-state recurrence tests, and panels A-E at
(h/1e-6, beta1) = (1.05, 0), (1.92, 0), (1.92, 0.02), (3.00, 0.30),
(3.00, 0.90). That text printed the class counts 6,867 / 1,975 / 7,074 /
19,348 / 31.

Computation
-----------
Class map: ``adam_atlas`` (columns sorted by h, as the legacy plot).
Dashed curve: ``model.adam.origin_threshold_h`` with the legacy constants
2 eps = 2e-7 and lambda_max = 1.18 (the rounded eigenvalue used by the legacy
plot; A_sym's largest eigenvalue equals it to about 1e-16, checked).
v1 panels A-E: the corresponding ``adam_gallery`` orbits (both parity classes,
every fourth G step of each).

Verification
------------
config: grid, extra learning rates and portraits against the caption values in
reference_values.json; the threshold eigenvalue against A_sym (tolerance 1e-14).
statistical: class counts within per-class bands max(1% of the printed
count, 3 cells) (reference_values.json count_bands; the printed counts come
from an FMA-contracted build, see workflows/adam/adam_atlas); portrait cloud
statistics within 2% of the legacy scale and occupied-cell counts (200 x 200
grid over the legacy box) within a factor 1.33 of the legacy counts.
bitwise, non-decisive: counts equal the FMA-free rebuild counts (libm log).

Arithmetic (``fp_contract``)
----------------------------
'off' (default) draws the FMA-free reference arithmetic; panel A then shows a
different coexisting attractor than the paper (rounding-sensitive
multistability at h = 1.05e-6, beta1 = 0), so its occupancy check is a warn.
'legacy_clang' draws the atlas and orbits recomputed with the fused
multiply-adds of the legacy clang build, which regenerates the published
figure exactly: counts equal the printed ones (exact) and every portrait
equals the legacy orbit (bitwise). With 'off' the companion figure
h_beta1_atlas_legacy_clang.pdf and its checks are produced as well.

Inputs
------
outputs/adam_atlas/<version>/data/adam_atlas.npz, adam_atlas_legacy_clang.npz;
outputs/adam_gallery/<version>/data/adam_gallery.npz, adam_gallery_legacy_clang.npz.

Outputs
-------
figures/h_beta1_atlas.pdf
figures/h_beta1_atlas_legacy_clang.pdf   companion (fp_contract='legacy_clang')

Legacy source
-------------
plot_asym_adam_atlas_gallery.py ``atlas`` (h_beta1_atlas_A_sym.pdf).

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-time classification; no proof
of chaos, tori or attraction).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START
from rmsprop_dynamics.diagnostics.clouds import gallery_panel_checks
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import FP_CONTRACT_MODES, KIND_LABELS, data_file, load_gallery
from rmsprop_dynamics.model.adam import adam_sym_spec, origin_threshold_h
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import CLOUD_COLORINGS, atlas_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.diagnostics.paper_survey import mark_atlas_samples
from rmsprop_dynamics.verification import check_band, check_bitwise, check_close, check_equal
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "adam_h_beta1_atlas"
TITLE = "Figure 17: autonomous-Adam (h, beta1) atlas with portraits A-F"
REQUIRES = ("adam_atlas", "adam_gallery")
PAPER_FIGURES = {"h_beta1_atlas.pdf": "Adam/h_beta1_atlas.pdf",
                 "h_beta1_atlas_legacy_clang.pdf": "Adam/h_beta1_atlas.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=421.2, fp_contract="legacy_clang", companion_figure=False)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 17 workflow.

    Fields
    ------
    portraits              ((label, h, beta1), ...) of the v1 panels A-E (2026-09-30 caption, 'paper' draws A-F)
    threshold_two_epsilon  2 eps of the dashed curve (legacy literal 2e-7)
    threshold_lambda_max   lambda_max of the dashed curve (legacy literal 1.18)
    width, height          figure size in inches (6.8, 4.1)
    dpi                    raster resolution (320)
    cloud_band             band of the portrait cloud statistics (0.02 of the legacy scale)
    occupancy_band         band [1/band, band] of the portrait occupied-cell ratio (1.33)
    fp_contract            arithmetic of the class map and portraits: 'off' (default, FMA-free
                           reference) or 'legacy_clang' (regenerates the published figure exactly)
    companion_figure       with fp_contract='off', also draw h_beta1_atlas_legacy_clang.pdf (True)
    coloring               orbit panels: 'uniform' (default, one colour) or 'parity'
                           (the published alternating blue/orange colouring)
    """

    portraits: tuple = (("A", 1.05e-6, 0.0), ("B", 1.92e-6, 0.0), ("C", 1.92e-6, 0.02), ("D", 3e-6, 0.3),
                        ("E", 3e-6, 0.9))
    threshold_two_epsilon: float = 2e-7
    threshold_lambda_max: float = 1.18
    width: float = 6.8
    height: float = 4.1
    dpi: int = 320
    cloud_band: float = 0.02
    occupancy_band: float = 1.33
    fp_contract: str = "off"
    companion_figure: bool = True
    coloring: str = "uniform"

    def __post_init__(self):
        super().__post_init__()
        require(self.coloring in CLOUD_COLORINGS, "rmsprop_dynamics:fig18:BadColoring", f"coloring={self.coloring!r}")
        require(len(self.portraits) == 5 and all(len(p) == 3 and p[1] > 0 and 0 <= p[2] < 1 for p in self.portraits),
                "rmsprop_dynamics:fig18:BadPortraits", "five (label, h, beta1) portraits")
        require(self.threshold_two_epsilon > 0 and self.threshold_lambda_max > 0 and self.width > 0 and self.height > 0
                and self.dpi > 0, "rmsprop_dynamics:fig18:BadLayout", "threshold constants and layout must be positive")
        require(self.cloud_band > 0 and self.occupancy_band > 1, "rmsprop_dynamics:fig18:BadBand", "bands")
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:fig18:BadContract",
                f"fp_contract={self.fp_contract!r}")


def run(options=None):
    """Draw Figure 17 and verify it (module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    reference = ctx.reference()
    if options.version == "paper":
        from rmsprop_dynamics.kernels.adam import AdamGalleryOptions, adam_gallery

        portraits = (("A", 1.05e-6, 0.0), ("B", 1.92e-6, 0.0), ("C", 1.92e-6, 0.02),
                     ("D", 3e-6, 0.30), ("E", 2.4e-6, 0.75), ("F", 3e-6, 0.40))
        gallery = adam_gallery(model.a, AdamGalleryOptions(
            groups=((1.05e-6, (0.,)), (1.92e-6, (0., .02)), (2.4e-6, (.75,)), (3e-6, (.30, .40))),
            start=PAPER_ADAM_START, fp_contract=options.fp_contract), threads=options.workers)
        with np.load(ctx.upstream("adam_atlas") / "data/paper_survey.npz") as archive:
            data = dict(archive)
        kind = data["selected_kind"]
        h, beta1 = np.unique(data["h"]), np.unique(data["beta1"])
        order = np.lexsort((data["h"], data["beta1"]))
        ctx.check(check_equal("Manuscript grid dimensions", [h.size, beta1.size], [195, 181], "Figure 17"))
        threshold = origin_threshold_h(beta1, options.threshold_lambda_max, options.threshold_two_epsilon / 2)
        apply_style("serif_dejavu_8", options.style)
        fig = atlas_figure(h, beta1, kind[order].reshape(beta1.size, h.size), threshold, gallery,
                           portraits, options.width, 5.6, coloring=options.coloring)
        from matplotlib.ticker import MaxNLocator

        fig.subplots_adjust(left=.12, right=.98, top=.88, bottom=.10, hspace=.76)
        for panel in fig.axes[1:]:
            panel.xaxis.set_major_locator(MaxNLocator(3))
            panel.yaxis.set_major_locator(MaxNLocator(3))
        mark_atlas_samples(fig.axes[0], portraits, [(6, 6), (-7, 6), (7, 6), (-8, 1), (8, 0), (-8, 1)])
        ctx.save_figure(fig, "h_beta1_atlas.pdf", dpi=options.dpi)
        return ctx.finish(model_binding(spec, model))

    atlases = ctx.upstream("adam_atlas") / "data"
    galleries = ctx.upstream("adam_gallery") / "data"
    h_grid, beta1_grid, kind = _load_atlas(atlases / data_file("adam_atlas", options.fp_contract))
    gallery = load_gallery(galleries / data_file("adam_gallery", options.fp_contract))
    _draw(ctx, options, h_grid, beta1_grid, kind, gallery, "h_beta1_atlas.pdf")

    expected = reference["caption"]
    caption = expected["source"]
    ctx.check(check_equal("portraits A-E", [list(p) for p in options.portraits], expected["portraits"], caption),
              check_close("threshold lambda_max vs A_sym", options.threshold_lambda_max,
                          float(np.linalg.eigvalsh(model.a).max()), "inputs/frozen/model/exact_model.json",
                          atol=1e-14, note="legacy plot used the literal 1.18"),
              check_equal("threshold 2 eps", options.threshold_two_epsilon, 2 * model.epsilon, caption))
    if not options.quick:
        uniform = expected["uniform_h_count"]
        ctx.check(check_equal("grid (n_h, n_beta1, beta1 max)", [h_grid.shape[0], beta1_grid.shape[0],
                                                               float(beta1_grid[-1])], expected["grid"], caption),
                  check_close("h range of the uniform grid", [float(h_grid[0]), float(h_grid[uniform - 1])],
                              expected["uniform_h_range"], caption, rtol=1e-12, mode="config"),
                  check_equal("extra learning rates", [float(v) for v in h_grid[uniform:]], expected["h_extra"],
                              caption))
        counts = _count_checks(ctx, options, reference, kind, options.fp_contract, "")
        checks, _ = gallery_panel_checks(gallery, reference["panels"], reference["panels_source"], options.fp_contract,
                                         options.cloud_band, options.occupancy_band, label="portrait ")
        ctx.check(*checks)
        ctx.note(counts={KIND_LABELS[k]: counts[k] for k in range(5)})
    if options.companion_figure and options.fp_contract == "off":
        h_legacy, beta1_legacy, kind_legacy = _load_atlas(atlases / data_file("adam_atlas", "legacy_clang"))
        legacy = load_gallery(galleries / data_file("adam_gallery", "legacy_clang"))
        _draw(ctx, options, h_legacy, beta1_legacy, kind_legacy, legacy, "h_beta1_atlas_legacy_clang.pdf")
        if not options.quick:
            legacy_counts = _count_checks(ctx, options, reference, kind_legacy, "legacy_clang", "companion ")
            checks, _ = gallery_panel_checks(legacy, reference["panels"], reference["panels_source"], "legacy_clang",
                                             label="companion portrait ")
            ctx.check(*checks)
            ctx.note(legacy_clang_counts={KIND_LABELS[k]: legacy_counts[k] for k in range(5)})
    ctx.note(fp_contract=options.fp_contract)
    return ctx.finish(model_binding(spec, model))


def _load_atlas(path):
    with np.load(path) as data:
        return data["h_grid"].copy(), data["beta1_grid"].copy(), data["kind"].copy()


def _draw(ctx, options, h_grid, beta1_grid, kind, gallery, name):
    order = np.argsort(h_grid)
    kind_map = kind.reshape(beta1_grid.shape[0], h_grid.shape[0])[:, order]
    threshold = origin_threshold_h(beta1_grid, options.threshold_lambda_max, options.threshold_two_epsilon / 2.0)
    apply_style("serif_dejavu_8", options.style)
    fig = atlas_figure(h_grid[order], beta1_grid, kind_map, threshold, gallery, options.portraits,
                       options.width, options.height, coloring=options.coloring)
    ctx.save_figure(fig, name, dpi=options.dpi)


def _count_checks(ctx, options, reference, kind, fp_contract, label):
    """Class counts vs the printed counts: statistical band ('off') or exact equality ('legacy_clang')."""
    counts = {k: int(np.count_nonzero(kind == k)) for k in range(5)}
    printed = [reference["printed_counts"][str(k)] for k in range(5)]
    if fp_contract == "legacy_clang":
        ctx.check(check_equal(f"{label}legacy_clang class counts equal the printed counts",
                              [counts[k] for k in range(5)], printed, reference["printed_source"], mode="exact"))
        return counts
    bands = reference["count_bands"]
    for k in range(5):
        band = max(bands["relative"] * printed[k], bands["minimum_cells"])
        ctx.check(check_band(f"{label}count {KIND_LABELS[k]}", counts[k], printed[k], reference["printed_source"],
                             abs_band=band, note=f"difference {counts[k] - printed[k]:+d}; band {band:g} cells "
                                                 "(reference count_bands)"))
    fma_free = [reference["fma_free_counts"][str(k)] for k in range(5)]
    ctx.check(check_bitwise(f"{label}counts equal the FMA-free rebuild counts", str([counts[k] for k in range(5)]),
                            str(fma_free), reference["fma_free_source"], decisive=False,
                            note="platform-dependent (libm log); decided by the statistical count checks"))
    return counts
