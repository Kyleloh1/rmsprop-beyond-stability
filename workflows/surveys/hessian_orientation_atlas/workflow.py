"""Figure 9: Hessian-orientation (Euler-angle) atlas at h = 3e-6 (Section 8.1).

Paper
-----
main.tex, Section 8.1, label ``fig:euler-sweep-classification``, asset
``Parameter-Survey/hessian_orientation_atlas.pdf``. Section 8.1 classifies
the 111,600 triples with eq:survey-classification after 100,000 discarded
and 10^7 measured iterates of G from zero memory (Section SM3.4, Table SM2;
m = 1,024) and prints the counts 103,244 period two / 6,121 torus / 2,235
chaotic. With output version ``paper`` the workflow recomputes this survey
(``diagnostics.paper_survey``, which checks the counts).

The default (v1) computation below reproduces Figure 9 of the 2026-09-30
manuscript, whose Section 7.1 printed the counts 103,248 (period two) /
6,043 (near-zero FTLE) / 2,309 (positive FTLE) of 111,600 and the
long-transient statement '15 of a random subset of 231 positive-FTLE samples
move to the near-zero-FTLE class'.

Computation
-----------
For every integer ZYX Euler triple of the six-degree grid (theta_x, theta_z in
-180..174, theta_y in -90..90; 111,600 triples) the Hessian is
A = Q diag(0.5, 0.8, 1.18) Q^T (``model.matrices.euler_orientation_matrix``;
this family is *not* A_sym). From X = (0.3,0.4,-0.3), W = (0.2,0.2,0.2) the
one-step map G with beta = 0.98, eps = 1e-7, h = 3e-6 is run for 50,000
discarded and 50,000 measured steps with one normalized tangent vector
(``kernels.orientation.euler_sweep``). The final 1,024 states give e_1, e_2
(main.tex eq:recurrence-error, max-norm scale), and the 2026-09-30 rule
eq:euler-classification (tau = 2e-4, delta = 1e-7) assigns the class.

Transient check (option ``transient``): the positive-FTLE samples are
subsampled exactly as atlas_check.py (numpy default_rng([20260926, 12]),
per-class max(ceil(10%), min(size, 100)) draws in sorted legacy class-name
order), and the 231 drawn positive-FTLE samples are rerun with 5,000,000
discarded and 2^20 measured steps, the tangent propagated through the burn-in
(``kernels.orientation.long_window_check``), and reclassified.

Inputs
------
None (the Euler family is generated; A_sym is not used).

Outputs
-------
data/euler_sweep.npz            index, angles, lle, e1, e2, spread, scale_max, scale_median,
                                median_d1, median_d2, kernel_code, status, class_code
data/euler_summary.json         counts and settings
data/transient_check.npz/.json  indices, long-window lle/e1/e2/blocks/end states, classes
figures/hessian_orientation_atlas.pdf

Legacy source
-------------
a_current_draft_paper/reports/euler_norm_2026-09-11/euler_sweep.cpp and audit.py
(reproduced bit for bit); plot from reports/figure_review_2026-09-09/figures.py
followed by additional-figures/uniform-fonts/normalize.py (STIX text), here
drawn natively in STIX; transient check from
investigations/atlas_transients_2026-09-26/code/atlas_check.py + atlas_long.cpp.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.diagnostics.survey import (EULER_LABELS, EULER_LEGACY_STRATUM_NAMES, SURVEY_LABELS, counts, euler_codes,
                                             stratified_draw)
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.orientation import (KERNEL_CLASS_NAMES, STATUS_FINITE, EulerSweepOptions,
                                              LongWindowOptions, euler_sweep, long_window_check)
from rmsprop_dynamics.model.matrices import EULER_SPECTRUM, EulerGrid, euler_grid_matrices
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.diagnostics.paper_survey import paper_survey
from rmsprop_dynamics.verification import check_bitwise, check_equal, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext

WORKFLOW_ID = "hessian_orientation_atlas"
TITLE = "Figure 9: Hessian-orientation (Euler-angle) atlas at h = 3e-6"
REQUIRES = ()
PAPER_FIGURES = {"hessian_orientation_atlas.pdf": "Parameter-Survey/hessian_orientation_atlas.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=458.64, sweep=EulerSweepOptions(z0=PAPER_START_Z0))
COLUMNS = ("lle", "e1", "e2", "spread", "scale_max", "scale_median", "median_d1", "median_d2")


@dataclass(frozen=True)
class PlotLayout:
    """Plot geometry of Figure 9 (defaults = reports/figure_review_2026-09-09/figures.py).

    Fields
    ------
    figsize            (6.8, 3.8) inches
    font_size          9 (titles, labels; 'font.size', 'axes.titlesize', 'axes.labelsize')
    tick_label_size    8
    legend_font_size   9
    ticks              (-150, 0, 150) on both axes
    tick_pad           1
    cell_edge_width    0.3 (pcolormesh cell edges drawn in the face colour)
    adjust             subplots_adjust (left, bottom, top, right, wspace, hspace) =
                       (0.10, 0.13, 0.94, 0.99, 0.10, 0.26)
    suplabel_offset    supxlabel y and supylabel x (0.01)
    pad_inches         tight bounding-box padding (0.06)
    colors             class -> colour; published blue, orange, red (grey and pink are
                       used only if fixed-point or unresolved samples occur)
    """

    figsize: tuple = (6.8, 3.8)
    font_size: float = 9
    tick_label_size: float = 8
    legend_font_size: float = 9
    ticks: tuple = (-150, 0, 150)
    tick_pad: float = 1
    cell_edge_width: float = 0.3
    adjust: tuple = (0.10, 0.13, 0.94, 0.99, 0.10, 0.26)
    suplabel_offset: float = 0.01
    pad_inches: float = 0.06
    colors: tuple = (("fixed point", "#999999"), ("period two", "#2668C7"), ("near-zero FTLE", "#F2A01B"),
                     ("positive FTLE", "#D62728"), ("unresolved", "#CC79A7"))

    def __post_init__(self):
        require(dict(self.colors).keys() == set(EULER_LABELS), "rmsprop_dynamics:fig09:BadColors",
                "colors must name every Euler class")
        require(len(self.adjust) == 6, "rmsprop_dynamics:fig09:BadLayout", "adjust has six entries")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 9 workflow (defaults = legacy values).

    Fields
    ------
    grid               EulerGrid (six-degree ZYX grid, 111,600 triples)
    spectrum           eigenvalues (0.5, 0.8, 1.18)
    sweep              EulerSweepOptions (h 3e-6, beta 0.98, 1-beta = 1-0.98 at run time,
                       eps 1e-7, 50,000 + 50,000 G steps, tail m = 1,024, max-norm scale)
    tau, delta         2026-09-30 eq:euler-classification thresholds (2e-4, 1e-7)
    slices_y           theta_y values drawn (-90, -60, ..., 90)
    transient          run the long-window check of the positive-FTLE subsample (True)
    transient_seed     entropy of numpy.random.default_rng ([20260926, 12])
    transient_fraction, transient_minimum
                       per-class sample size max(ceil(fraction n), min(n, minimum)) (0.10, 100)
    transient_window   LongWindowOptions (5,000,000 + 2^20 steps, m = 1,024, 8 blocks,
                       tangent through the burn-in)
    quick_first        quick mode: samples 0..quick_first-1 run with the full protocol
                       and compared bit for bit (60; must equal the reference subset)
    quick_burn, quick_measure
                       quick mode: shortened sweep of the drawn slices (2,000 + 2,000)
    quick_transient_samples, quick_transient_burn, quick_transient_measure
                       quick mode: long-window smoke test on the first legacy
                       moved samples (4; 100,000; 2^16)
    layout             PlotLayout (published geometry)
    """

    grid: EulerGrid = EulerGrid()
    spectrum: tuple = EULER_SPECTRUM
    sweep: EulerSweepOptions = EulerSweepOptions()
    tau: float = 2e-4
    delta: float = 1e-7
    slices_y: tuple = (-90, -60, -30, 0, 30, 60, 90)
    transient: bool = True
    transient_seed: tuple = (20260926, 12)
    transient_fraction: float = 0.10
    transient_minimum: int = 100
    transient_window: LongWindowOptions = LongWindowOptions()
    quick_first: int = 60
    quick_burn: int = 2000
    quick_measure: int = 2000
    quick_transient_samples: int = 4
    quick_transient_burn: int = 100_000
    quick_transient_measure: int = 2 ** 16
    layout: PlotLayout = PlotLayout()

    def __post_init__(self):
        super().__post_init__()
        require(len(self.slices_y) <= 7, "rmsprop_dynamics:fig09:TooManySlices", "the layout has seven panels")
        require(self.quick_first >= 1 and self.quick_transient_samples >= 1, "rmsprop_dynamics:fig09:BadQuick",
                "quick sizes must be positive")
        require(self.quick_transient_measure % self.transient_window.blocks == 0, "rmsprop_dynamics:fig09:BadQuick",
                "quick_transient_measure must be a multiple of the block count")


def run(options=None):
    """Run the sweep, the transient check, draw Figure 9 and verify (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    reference = ctx.reference()
    printed = reference["printed"]
    legacy = reference["legacy_sweep"]
    grid = options.grid
    angles = grid.all_angles()
    ctx.check(check_equal("h", options.sweep.h, printed["h"], printed["source"]),
              check_equal("grid size", grid.size, printed["total"], printed["source"]),
              check_equal("grid step (degrees)", grid.step_deg, printed["grid_step_deg"], printed["source"]),
              check_equal("spectrum", list(options.spectrum), printed["spectrum"], printed["source"]),
              check_equal("burn / measure (G steps)", [options.sweep.burn, options.sweep.measure],
                          [printed["burn_G"], printed["measure_G"]], printed["source"]),
              check_equal("recurrence tail m", options.sweep.tail, printed["tail_m"], printed["source"]),
              check_equal("thresholds (tau, delta)", [options.tau, options.delta], [printed["tau"], printed["delta"]],
                          printed["source"]),
              check_equal("start state", list(options.sweep.z0),
                          list(PAPER_START_Z0) if options.version == "paper" else printed["start"],
                          "Section 6.1" if options.version == "paper" else printed["source"]),
              check_equal("plotted theta_y slices", list(options.slices_y), printed["slices_y"], printed["source"]))

    if options.version == "paper":
        codes, data = paper_survey(ctx, "E", None)
        _plot(ctx, options, data["angles"].astype(int), codes)
        return ctx.finish(dict(family="Euler orientation family A(theta)",
                               h=options.sweep.h, spectrum=options.spectrum))

    if options.quick:
        # Bit-for-bit check of the full protocol on the first samples, then a
        # shortened sweep of the plotted slices only.
        quick_ref = reference["quick_first"]
        ctx.check(check_equal("quick subset size", options.quick_first, quick_ref["rows"], quick_ref["source"]))
        first = euler_sweep(euler_grid_matrices(angles[:options.quick_first], options.spectrum), options.sweep,
                            options.workers)
        for name in COLUMNS:
            ctx.check(check_bitwise(f"first {options.quick_first} samples, {name} (content sha256)",
                                    sha256_array(getattr(first, name)), quick_ref["column_sha256"][name],
                                    quick_ref["source"]))
        selected = np.flatnonzero(np.isin(angles[:, 1], options.slices_y))
        sweep_options = replace(options.sweep, burn=options.quick_burn, measure=options.quick_measure)
    else:
        selected = np.arange(angles.shape[0])
        sweep_options = options.sweep
    result = euler_sweep(euler_grid_matrices(angles[selected], options.spectrum), sweep_options, options.workers)
    codes = euler_codes(result.lle, result.e1, result.e2, options.tau, options.delta)
    nonfinite = int(np.count_nonzero(result.status != STATUS_FINITE))
    ctx.save_npz("euler_sweep.npz", index=selected, angles=angles[selected], lle=result.lle, e1=result.e1,
                 e2=result.e2, spread=result.spread, scale_max=result.scale_max, scale_median=result.scale_median,
                 median_d1=result.median_d1, median_d2=result.median_d2, kernel_code=result.kernel_code,
                 status=result.status, class_code=codes)
    class_counts = counts(codes, EULER_LABELS)
    ctx.save_json("euler_summary.json", dict(
        evidence="REPRODUCIBLE_FLOATING_POINT", samples=int(selected.size), counts=class_counts,
        nonfinite_samples=nonfinite, labels=list(EULER_LABELS), time_unit="G step", h=sweep_options.h,
        burn_G=sweep_options.burn, measure_G=sweep_options.measure, tail_m=sweep_options.tail,
        thresholds=dict(tau=options.tau, delta=options.delta), recurrence_scale=sweep_options.recurrence_scale,
        matrix_family="A(theta) = Q diag(0.5,0.8,1.18) Q^T, Q = Rz Ry Rx (not A_sym)"))
    ctx.check(check_equal("non-finite samples", nonfinite, 0, "kernel status column (must be finite)", mode="exact"))
    ctx.note(counts=class_counts, samples=int(selected.size), nonfinite_samples=nonfinite)
    if not options.quick:
        _full_checks(ctx, printed, legacy, reference["legacy_audit"], angles, result, codes, class_counts)
    if options.transient:
        _transient_check(ctx, options, reference, grid, None if options.quick else codes)
    _plot(ctx, options, angles[selected], codes)
    return ctx.finish(dict(family="Euler-angle orientation family A(theta) = Q diag(0.5,0.8,1.18) Q^T (not A_sym)",
                           grid=dict(step_deg=grid.step_deg, size=grid.size),
                           h_hex=float(options.sweep.h).hex(), beta_hex=float(options.sweep.beta).hex(),
                           one_minus_beta_hex=float(options.sweep.one_minus_beta).hex(),
                           epsilon_hex=float(options.sweep.epsilon).hex()))


def _full_checks(ctx, printed, legacy, audit, angles, result, codes, class_counts):
    """Bitwise and count checks of the full grid."""
    source = legacy["source"]
    ratio = result.scale_max / result.scale_median
    ctx.check(check_equal("samples whose recurrence denominator changed (max vs median scale)",
                          int(np.count_nonzero(ratio > 1)), audit["denominator_changed_count"], audit["source"],
                          mode="exact"),
              check_equal("largest denominator ratio max/median", float(ratio.max()), audit["maximum_denominator_ratio"],
                          audit["source"], mode="exact"))
    ctx.check(check_bitwise("angle grid (content sha256)", sha256_array(angles), legacy["angles_sha256"], source))
    for name in COLUMNS:
        ctx.check(check_bitwise(f"{name} (content sha256)", sha256_array(getattr(result, name)),
                                legacy["column_sha256"][name], source))
    kernel_counts = {name: int(np.count_nonzero(result.kernel_code == i)) for i, name in enumerate(KERNEL_CLASS_NAMES)
                     if np.any(result.kernel_code == i)}
    ctx.check(check_bitwise("legacy kernel class codes (content sha256)", sha256_array(result.kernel_code),
                            legacy["kernel_code_sha256"], source),
              check_equal("legacy kernel class counts", kernel_counts, legacy["kernel_class_counts"], source,
                          mode="exact"),
              check_bitwise("eq:euler-classification codes (content sha256)", sha256_array(codes),
                            legacy["eq_code_sha256"], legacy["eq_code_source"]))
    for label, count in printed["counts"].items():
        ctx.check(check_equal(f"count {label}", class_counts[label], count, printed["source"], mode="exact"))
    ctx.check(check_equal("unresolved samples", class_counts["unresolved"], printed["unresolved"], printed["source"],
                          mode="exact"),
              check_equal("samples in the printed classes", sum(class_counts[k] for k in printed["counts"]),
                          printed["total"], printed["source"], mode="exact"))


def _transient_check(ctx, options, reference, grid, codes):
    """Long-window rerun of the drawn positive-FTLE samples ('15 of 231')."""
    ref = reference["transient"]
    window = options.transient_window
    positive = EULER_LABELS.index("positive FTLE")
    near_zero = EULER_LABELS.index("near-zero FTLE")
    if codes is None:
        # quick: a short smoke test on the first legacy moved samples
        indices = np.array(ref["legacy_moved_indices"][:options.quick_transient_samples], dtype=np.int64)
        window = replace(window, burn=options.quick_transient_burn, measure=options.quick_transient_measure)
    else:
        labels = [EULER_LEGACY_STRATUM_NAMES[EULER_LABELS[c]] for c in codes]
        draw = stratified_draw(labels, list(options.transient_seed), options.transient_fraction,
                               options.transient_minimum)
        indices = np.array(draw[EULER_LEGACY_STRATUM_NAMES["positive FTLE"]], dtype=np.int64)
    matrices = euler_grid_matrices(np.array([grid.angles(i) for i in indices]), options.spectrum)
    result = long_window_check(matrices, window, options.workers)
    new = euler_codes(result.lle, result.e1, result.e2, options.tau, options.delta)
    new[result.status != STATUS_FINITE] = EULER_LABELS.index("unresolved")
    moved = indices[new != positive]
    ctx.save_npz("transient_check.npz", index=indices, lle=result.lle, e1=result.e1, e2=result.e2,
                 scale=result.scale, block_ftle=result.block_ftle, end_state=result.end_state, status=result.status,
                 class_code=new)
    summary = dict(evidence="REPRODUCIBLE_FLOATING_POINT", sampled=int(indices.size),
                   new_class_counts=counts(new, EULER_LABELS), moved_indices=moved.tolist(),
                   burn_G=window.burn, measure_G=window.measure, tail_m=window.tail, blocks=window.blocks,
                   tangent_through_burn=window.tangent_through_burn, seed=list(options.transient_seed))
    ctx.save_json("transient_check.json", summary)
    ctx.note(transient=dict(sampled=int(indices.size), moved=int(moved.size),
                            new_class_counts=summary["new_class_counts"]))
    if codes is None:
        ctx.check(info("quick transient smoke test (shortened window, not compared)", summary["new_class_counts"]))
        return
    src = ref["legacy_source"]
    first = ref["first_record"]
    k = int(np.flatnonzero(indices == first["index"])[0])
    ctx.check(check_equal("transient seed, fraction, minimum",
                          [list(options.transient_seed), options.transient_fraction, options.transient_minimum],
                          [ref["seed"], ref["fraction"], ref["minimum"]], src),
              check_equal("transient protocol (burn, measure)", [window.burn, window.measure],
                          [ref["printed"]["burn_G"], ref["printed"]["measure_G"]], ref["printed_source"]),
              check_equal("transient protocol (m, tangent through burn-in)",
                          [window.tail, int(window.tangent_through_burn)],
                          [ref["protocol"]["recurrence_m"], ref["protocol"]["tangent_through_burn"]], src),
              check_equal("transient sample indices", indices.tolist(), ref["legacy_indices"], src, mode="exact"),
              check_equal("transient sample size", int(indices.size), ref["printed"]["sampled"], ref["printed_source"],
                          mode="exact"),
              check_equal("samples moved to near-zero FTLE", int(np.count_nonzero(new == near_zero)),
                          ref["printed"]["moved_to_near_zero"], ref["printed_source"], mode="exact"),
              check_equal("new class counts", {"positive FTLE": int(np.count_nonzero(new == positive)),
                                               "near-zero FTLE": int(np.count_nonzero(new == near_zero))},
                          ref["legacy_new_class_counts"], src, mode="exact"),
              check_equal("moved sample indices", moved.tolist(), ref["legacy_moved_indices"], src, mode="exact"),
              check_equal(f"first record (index {first['index']}) lle, e1, e2 (hex)",
                          [result.lle[k].hex(), result.e1[k].hex(), result.e2[k].hex()],
                          [first["lle_hex"], first["e1_hex"], first["e2_hex"]], src, mode="bitwise"))
    columns = dict(lle=result.lle, e1=result.e1, e2=result.e2,
                   block_min=np.ascontiguousarray(result.block_ftle.min(axis=1)),
                   block_max=np.ascontiguousarray(result.block_ftle.max(axis=1)), end_state=result.end_state)
    for name, values in columns.items():
        ctx.check(check_bitwise(f"long-window {name} (content sha256)", sha256_array(values),
                                ref["column_sha256"][name], src))
    ctx.check(check_true("all long-window orbits finite", bool(np.all(result.status == STATUS_FINITE)),
                         "kernel status column"))


def _plot(ctx, options, angles, codes):
    """Draw the published layout: seven theta_y slices (theta_x across, theta_z up) and a legend panel."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    layout = options.layout
    apply_style("stix", options.style, **{"font.size": layout.font_size, "axes.titlesize": layout.font_size,
                                          "axes.labelsize": layout.font_size,
                                          "xtick.labelsize": layout.tick_label_size,
                                          "ytick.labelsize": layout.tick_label_size})
    grid = options.grid
    if options.version == "paper":
        labels = SURVEY_LABELS
        palette = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")
    else:
        labels = EULER_LABELS
        palette = tuple(dict(layout.colors)[name] for name in labels)
    cmap = ListedColormap(palette)
    edges_x = np.linspace(grid.x_start - grid.step_deg / 2, grid.x_start + grid.step_deg * (grid.nx - 0.5), grid.nx + 1)
    edges_z = np.linspace(grid.z_start - grid.step_deg / 2, grid.z_start + grid.step_deg * (grid.nz - 0.5), grid.nz + 1)
    fig, axes = plt.subplots(2, 4, figsize=layout.figsize)
    present = set()
    for i, (ax, y) in enumerate(zip(axes.flat, options.slices_y)):
        panel = np.full((grid.nz, grid.nx), np.nan)
        mask = angles[:, 1] == y
        kx = (angles[mask, 0] - grid.x_start) // grid.step_deg
        kz = (angles[mask, 2] - grid.z_start) // grid.step_deg
        panel[kz, kx] = codes[mask]
        present.update(int(c) for c in codes[mask])
        ax.pcolormesh(edges_x, edges_z, np.ma.masked_invalid(panel), cmap=cmap, vmin=-0.5,
                      vmax=len(EULER_LABELS) - 0.5, shading="flat", edgecolors="face",
                      linewidth=layout.cell_edge_width, antialiased=False)
        ax.set_aspect("equal")
        ax.set_title(rf"$\vartheta_y={y}^\circ$")
        ax.set_xticks(list(layout.ticks))
        ax.set_yticks(list(layout.ticks))
        ax.tick_params(labelleft=i % 4 == 0, labelbottom=i >= 4 or i == 3, pad=layout.tick_pad)
    legend_axis = axes.flat[7]
    legend_axis.axis("off")
    handles = [Patch(color=palette[c], label=labels[c]) for c in sorted(present)]
    legend_axis.legend(handles=handles, loc="center", frameon=False, fontsize=layout.legend_font_size)
    fig.supxlabel(r"$\vartheta_x$ (degrees)", y=layout.suplabel_offset)
    fig.supylabel(r"$\vartheta_z$ (degrees)", x=layout.suplabel_offset)
    left, bottom, top, right, wspace, hspace = layout.adjust
    fig.subplots_adjust(left=left, bottom=bottom, top=top, right=right, wspace=wspace, hspace=hspace)
    ctx.save_figure(fig, "hessian_orientation_atlas.pdf", bbox_inches="tight", pad_inches=layout.pad_inches)
