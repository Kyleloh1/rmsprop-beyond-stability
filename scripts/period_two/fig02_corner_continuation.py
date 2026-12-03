"""Figure 2: period-two branches of RMSProp continued from the asymptotic corners (Section 6.4.2).

We continue the symmetric period-two orbits z_even = (X, |AX|), z_odd = (-X, |AX|) of G with the matrix A,
beta = 0.98 (1-beta evaluated at run time) and eps = 1e-7 in rho = h/h_*, h_* = 2 eps/lambda_max(A). For each
corner class s1 = (+++), s2 = (++-), s3 = (+-+), s4 = (+--) the seed s/2 - c s/|A s| (c = eps/h) is corrected
at 1/rho = 4e-4, 2e-4, 1e-4 and continued toward smaller h by pseudo-arclength continuation. The step ds shrinks
by 0.65 whenever the unit tangent t turns by more than 10 ds, |t_new - t|/ds > 10, but not below
curvature_ds_floor = 1e-3; without this floor ds falls to ds_min = 2e-6 after the s1 fold and the traversal
stalls. The floor changes no node of s2, s3 or s4 and no node of s1 up to the first node past its fold; a full
run checks the latter.
"""

import csv
import io
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.period_two.continuation import PalcOptions, continue_seed
from rmsprop_dynamics.period_two.corners import (CornerContinuationOptions, align_representatives,
                                             continue_from_corners, status_runs)
from rmsprop_dynamics.period_two.symmetric import PeriodTwoProblem
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig02_corner_continuation"
TITLE = "Figure 2: period-two branches continued from the asymptotic corners"
INPUTS = (
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig02_corner_continuation/data/corner_path_points.csv",
    "outputs/fig02_corner_continuation/data/corner_paths.npz",
    "outputs/fig02_corner_continuation/data/corner_summary.json",
    "outputs/fig02_corner_continuation/figures/corner_seeded_continuation.pdf",
)
PAPER_FIGURES = {"corner_seeded_continuation.pdf": "Per-2-Images/corner_seeded_continuation.pdf"}

TEXT = "Section 6.4.2"
CAPTION = "Figure 2 caption"
MARKER_STYLE = MappingProxyType({"full_corner": "d", "fold": "o", "threshold": "s", "unresolved": "x",
                                 "support_boundary": "^"})


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the continuation and of the layout of Figure 2; the defaults give the paper's branches and figure.

    Fields ending in _pt are in PDF points.
    """
    style: str = "paper"  # 'paper' draws the figure as printed
    design_width_pt: float = 444.6  # design width in pt (the text is 9 pt at this width)

    one_minus_beta: str = "runtime"  # 1-beta computed as 1.0-0.98 at run time ('runtime') or 'literal'
    # Seeds at kappa = 4e-4, 2e-4, 1e-4 and the step control ds0 0.012, ds_max 0.035, ds_min 2e-6,
    # max_steps 5000, kappa_min 1e-4, with curvature_ds_floor = 1e-3 (0 for no floor).
    continuation: CornerContinuationOptions = CornerContinuationOptions(palc=PalcOptions(curvature_ds_floor=1.0e-3))
    floor_check: bool = True  # full mode: rerun s1 with curvature_ds_floor = 0 and compare through its fold
    page_pt: tuple = (508.0, 367.0)  # page size
    panel_left_pt: tuple = (35.25, 197.75, 360.0)  # left edges of the three columns
    panel_bottom_pt: tuple = (192.5, 37.5)  # bottom edges of the X and W rows
    panel_size_pt: tuple = (121.0, 121.0)
    rho_limits: tuple = (1.0, 1.0e4)  # log axis
    x_limits: tuple = (-0.52, 0.52)
    w_upper: tuple = (0.05, 1.04)  # W axes top = max(w_upper[0], w_upper[1] max W)
    w_tick_step: tuple = (0.1, 0.2, 0.1)  # y-tick spacing of the W1, W2, W3 panels
    colors: tuple = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")  # one per corner
    line_width: float = 1.25
    dash_pt: tuple = (9.9, 6.0)  # on/off lengths of unstable runs
    dot_pt: tuple = (1.25, 3.0)  # on/off lengths of undefined runs
    marker_size: float = 5.0
    marker_edge_width: float = 0.9
    title: str = "Continuation from large learning rates"
    inset_frame_pt: tuple = (251.0, 236.0, 61.2, 45.36)  # inset frame (x, y, w, h)
    inset_margin: float = 0.04  # axes margin inside the inset frame
    inset_rho_max: float = 2.5  # nodes of s1 with rho below this are drawn in the inset
    inset_xlim: tuple = (2.18, 2.32)
    inset_ylim: tuple = (0.275, 0.295)
    inset_label_pt: tuple = (272.0, 271.0)  # baseline of the s_1 label
    arrow_tail_pt: tuple = (249.0, 257.0)
    arrow_shorten: float = 0.15  # the arrow tip stops 15% short of its target
    arrow_head: tuple = (5.2, 28.0)  # head line length (pt) and half-angle (degrees)
    font_sizes: tuple = (8.5, 10.0, 9.0, 9.0)  # ticks, panel labels, rho label, title and s_1 label
    column_centre_pt: tuple = (96.0, 258.0, 421.0)  # x centres of the panel titles and rho labels
    ylabel_x_pt: tuple = (12.0, 175.0, 337.0)  # x centres of the rotated y labels
    title_row_y_pt: tuple = (46.0, 201.5)  # y centres, from the top, of the X_j and W_j panel titles
    ylabel_y_pt: tuple = (114.0, 269.0)  # y centres of the X_j and W_j y labels
    xlabel_y_pt: float = 353.0
    title_baseline_pt: float = 12.0  # from the top
    tick_length_pt: tuple = (2.2, 1.2)  # major, minor
    grid_alpha: tuple = (0.16, 0.10)  # major, minor
    inset_style: tuple = (1.0, 3.6, 0.65, 0.75)  # line width, dot size, frame width, arrow width
    # Axes and tick line width, tick label pad, grid line width and grid colour.
    axes_style: tuple = (0.7, 3.0, 0.5, "#262626")
    x_ticks: tuple = ((-0.5, 0.0, 0.5), 0.1)  # y ticks of the X panels and their minor-grid spacing
    # Draw fold, threshold and inset dots at contrast_filled and unresolved crosses at contrast_cross;
    # full-corner diamonds and support-boundary triangles keep marker_size.
    marker_contrast: bool = True
    contrast_filled: tuple = (5.5, 1.0)  # size and edge width of the filled 'o' and 's' markers
    contrast_cross: tuple = (3.5, 0.7, "black")  # size, edge width and colour of the 'x' markers
    unicode_minus: bool = True  # y tick labels use the minus sign U+2212
    # Centred four-column figure legend: line width, handle length, handle-text pad and column spacing
    # (font-size units), centre below the top (pt).
    figure_legend_style: tuple = (1.7, 2.0, 0.8, 1.6, 25.0)

    def __post_init__(self):
        """Check 1-beta, the types of the continuation options, and the lengths and signs of the layout fields."""
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig02:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(len(self.colors) == 4, "rmsprop_dynamics:fig02:BadColors", "one colour per corner")
        require(len(self.contrast_filled) == 2 and len(self.contrast_cross) == 3
                and len(self.figure_legend_style) == 5, "rmsprop_dynamics:fig02:BadLayout",
                "contrast_filled, contrast_cross or figure_legend_style has the wrong length")
        require(0 <= self.arrow_shorten < 1, "rmsprop_dynamics:fig02:BadArrow", f"arrow_shorten={self.arrow_shorten}")
        require(isinstance(self.continuation, CornerContinuationOptions), "rmsprop_dynamics:fig02:BadContinuation",
                "continuation must be CornerContinuationOptions")
        require(isinstance(self.floor_check, bool), "rmsprop_dynamics:fig02:BadOptions",
                "floor_check must be bool")
        require(len(self.page_pt) == 2 and len(self.panel_left_pt) == 3 and len(self.panel_bottom_pt) == 2
                and len(self.panel_size_pt) == 2 and len(self.w_tick_step) == 3 and len(self.font_sizes) == 4
                and len(self.dash_pt) == 2 and len(self.dot_pt) == 2 and len(self.inset_style) == 4
                and len(self.axes_style) == 4,
                "rmsprop_dynamics:fig02:BadLayout", "layout tuples have the wrong lengths")
        require(self.rho_limits[0] > 0 and self.rho_limits[0] < self.rho_limits[1] and self.line_width > 0
                and self.marker_size > 0, "rmsprop_dynamics:fig02:BadLayout", "limits and sizes must be positive")


def run(options=None):
    """Continue the four corner branches, save them, draw Figure 2 and check the printed values.

    The checks cover h_*, the corner classes and seed errors, the folds, the endpoints, the residuals
    of the reduced and full equations, the stability along each branch and the unit-circle crossing of s4.
    Returns the ``ScriptResult``; a quick run skips the rerun without the floor and the crossing refinement.
    """
    options = options or Options()
    if options.quick:
        # Quick mode runs the same continuation but skips the rerun without the floor and the crossing refinement.
        options = replace(options, floor_check=False,
                          continuation=replace(options.continuation, refine_crossings=False))
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    problem = PeriodTwoProblem(spec)
    reference = ctx.reference()

    result = continue_from_corners(problem, options.continuation)
    summary = _summarize(problem, result)
    _save(ctx, problem, result, summary)
    _plot(ctx, options, problem, result)

    # h_*.
    ctx.check(check_rounds_to("h_* = 2 eps / lambda_max", problem.h_star, reference["printed_h_star"]["value"],
                              reference["printed_h_star"]["source"]))
    # Corner classes and seeds.
    ctx.check(
        check_equal("corner classes", [c.sign_text for c in result.classes],
                    reference["printed_corner_classes"]["value"], reference["printed_corner_classes"]["source"],
                    mode="exact"),
        check_true("all four corners admissible", len(result.classes) == 4 and all(c.status == "admissible" for c in result.classes), TEXT),
    )
    band = reference["check_tolerances"]["seed_error_ratio"]
    for label, path in result.paths.items():
        errors = np.asarray(path.seeds.asymptotic_error)
        ratios = errors[:-1] / errors[1:]
        ctx.check(check_bound(f"{label} min seed error ratio when kappa halves", float(np.min(ratios)),
                              band["why"], lower=band["lower"], upper=band["upper"]),
                  check_bound(f"{label} max seed error ratio when kappa halves", float(np.max(ratios)),
                              band["why"], lower=band["lower"], upper=band["upper"]))

    # Folds and endpoints.
    for label in ("s1", "s2", "s3"):
        path = result.paths[label]
        folds = path.analysis.accepted_folds
        ctx.check(check_equal(f"{label} accepted folds", len(folds), 1, TEXT, mode="exact"))
        if folds:
            ctx.check(check_rounds_to(f"{label} fold rho", folds[0].rho, reference["printed_fold_rho"][label], TEXT))
        ctx.check(check_equal(f"{label} continuation ends at the kappa_min landing", list(path.path.reasons),
                              ["kappa_min", "kappa_min"], CAPTION + " (x markers: numerical endpoints)", mode="exact"))
    s4 = result.paths["s4"]
    ctx.check(check_equal("s4 accepted folds", len(s4.analysis.accepted_folds), 0, TEXT, mode="exact"),
              check_equal("s4 continuation ends at the origin threshold", list(s4.path.reasons),
                          ["kappa_min", "origin_threshold"], TEXT, mode="exact"))
    fallbacks = {label: len(path.path.near_unit_fallbacks) for label, path in result.paths.items()}
    ctx.check(info("step-control multiplier evaluations that raised (near-unit fallback), per corner", fallbacks,
                   "nodes are listed in PalcPath.near_unit_fallbacks"))

    # Residuals along the branches.
    for label, path in result.paths.items():
        gates = path.analysis.gates
        ctx.check(
            check_bound(f"{label} max reduced residual", gates["max_reduced_residual"],
                        "continuation option reduced_gate", upper=options.continuation.reduced_gate),
            check_bound(f"{label} max one-step full-map residual", gates["max_one_step_residual"],
                        "continuation option full_gate (G(z_even)=z_odd, G(z_odd)=z_even)",
                        upper=options.continuation.full_gate),
            info(f"{label} max two-step residual", gates["max_two_step_residual"],
                 "||G^2(z)-z||; amplified by ||DG|| near kappa_min and not gated"))

    # Stability along the branches.
    for label in ("s1", "s2", "s3"):
        status = result.paths[label].status
        ctx.check(check_equal(f"{label} attracting nodes", status.count("attracting"), 0,
                              CAPTION + " (dashed: unstable)", mode="exact"))
    crossing = summary["s4"]["unit_circle_crossing"]
    if crossing is not None:
        status, rho, rho_ns = np.array(s4.status), s4.rho, crossing["rho"]
        above = status[rho > rho_ns]
        below = status[(rho < rho_ns) & (rho > 1.0)]
        h_c = reference["printed_h_c"]
        ctx.check(
            check_true("s4 unstable above the unit-circle crossing (except tolerance-sensitive nodes)",
                       bool(np.all(above[above != "undefined"] == "unstable")), CAPTION,
                       note=f"undefined nodes above the crossing: {int(np.sum(above == 'undefined'))}"),
            check_true("s4 attracting below the crossing (except undefined threshold nodes)",
                       bool(np.all(below[below != "undefined"] == "attracting")), CAPTION),
            info("s4 crossing: type of the multiplier nearest the unit circle", crossing["kind"],
                 "Section 7.1: a conjugate pair of Floquet multipliers crosses the unit circle"),
            check_rounds_to("s4 crossing h", crossing["h"], h_c["value"], h_c["source"]))
    elif not options.quick:
        ctx.check(check_true("s4 unit-circle crossing refined", False, CAPTION,
                             note="; ".join(c["reason"] for c in summary["s4"]["stability_changes"])))

    if options.floor_check:
        ctx.check(_curvature_floor_check(problem, result, options))

    ctx.note(folds={k: v["fold"] for k, v in summary.items() if k.startswith("s")},
             nodes={k: v["nodes"] for k, v in summary.items() if k.startswith("s")},
             s4_unit_circle_crossing=summary["s4"]["unit_circle_crossing"],
             lambda_max=problem.lambda_max, h_star=problem.h_star)
    return ctx.finish(dict(model_binding(spec, model), period_two=problem.describe()))


def _curvature_floor_check(problem, result, options):
    """Return a ``Check`` that the curvature floor leaves the s1 branch unchanged through its fold.

    s1 is continued again with curvature_ds_floor = 0, and the first node at which the two branches differ
    must lie past the bracket of the accepted fold.
    """
    no_floor = replace(options.continuation.palc, curvature_ds_floor=0.0)
    s1 = result.paths["s1"]
    rerun = continue_seed(problem, np.array(s1.seeds.x[-1]), float(options.continuation.seed_kappas[-1]), no_floor)
    same = min(rerun.size, s1.path.size)
    differs = np.flatnonzero(np.any(rerun.y[:same] != s1.path.y[:same], axis=1))
    first_diff = int(differs[0]) if differs.size else same
    fold_index = s1.analysis.accepted_folds[0].bracket[1] if s1.analysis.accepted_folds else 0
    return check_true("curvature floor leaves s1 unchanged through its fold", first_diff > fold_index,
                      "curvature_ds_floor only acts after the fold", note=f"first differing node {first_diff} "
                      f"(of {same} compared), fold bracket ends at node {fold_index}")


def _summarize(problem, result):
    """Return a dict for JSON with the numbers describing each corner branch, keyed by its label.

    Each entry holds the seeds and their asymptotic errors, node counts, stop reasons and endpoint, the
    accepted and rejected folds, the refined unit-circle crossing, every stability change, counts of the
    unstable types and statuses, the residual gates and the maximum of W. The key 'problem' describes the model.
    """
    summary = dict(problem=problem.describe())
    for label, path in result.paths.items():
        an = path.analysis
        fold = path.fold
        refined = [c for c in an.stability_changes if c.refined]
        crossing = None
        if refined:
            change = refined[0]
            crossing = dict(rho=change.rho, h=change.h, kind=change.kind, bracket=list(change.rho_bracket),
                            dimension=list(change.dimension), x=list(change.x),
                            critical=[[float(v.real), float(v.imag)] for v in change.critical])
        types = list(an.unstable_type)
        summary[label] = dict(
            sign=path.corner.sign_text, margins=list(path.corner.margins), status=path.corner.status,
            seed_kappas=list(path.seeds.kappas), seed_x=np.asarray(path.seeds.x).tolist(),
            seed_asymptotic_error=list(path.seeds.asymptotic_error),
            nodes=int(len(path.order)), sheet_nodes=[int(np.sum(path.sheet == 1)), int(np.sum(path.sheet == 2))],
            stop_reasons=list(path.path.reasons), endpoint=path.endpoint,
            end_rho=float(path.rho[-1]), end_x=list(path.x[-1]),
            near_unit_fallbacks=list(path.path.near_unit_fallbacks),
            fold=None if fold is None else dict(rho=fold.rho, kappa=fold.kappa, h=fold.h, x=list(fold.x),
                                                defect=fold.defect, node_rho=float(path.rho[path.fold_index]),
                                                node_index=path.fold_index),
            rejected_folds=[dict(rho=f.rho, defect=f.defect) for f in an.folds if not f.converged],
            unit_circle_crossing=crossing,
            stability_changes=[dict(rho_bracket=list(c.rho_bracket), dimension=list(c.dimension),
                                    types=list(c.types), across_fold=c.across_fold, refined=c.refined,
                                    reason=c.reason, kind=c.kind, rho=c.rho) for c in an.stability_changes],
            unstable_types={k: types.count(k) for k in sorted(set(types))},
            status_counts={k: an.status.count(k) for k in sorted(set(an.status))},
            gates=dict(an.gates), max_w=list(np.max(path.w, axis=0)))
    return summary


def _save(ctx, problem, result, summary):
    """Write the branch nodes as corner_paths.npz and corner_path_points.csv, and ``summary`` as corner_summary.json.

    The NPZ holds arrays per branch (status code 0 attracting, 1 unstable, 2 undefined); the CSV has one row
    per node with its coordinates, residuals, unstable dimensions and endpoint marker.
    """
    arrays, rows = {}, []
    for label, path in result.paths.items():
        an, order = path.analysis, path.order
        codes = np.array([{"attracting": 0, "unstable": 1, "undefined": 2}[s] for s in path.status])
        arrays.update({
            f"{label}_rho": path.rho, f"{label}_kappa": np.asarray(an.kappa)[order],
            f"{label}_h": np.asarray(an.h)[order], f"{label}_X": path.x,
            f"{label}_X_plot": align_representatives(path.x), f"{label}_W": path.w,
            f"{label}_multipliers": np.asarray(an.multipliers)[order],
            f"{label}_unstable_strict": np.asarray(an.unstable_strict)[order],
            f"{label}_unstable_loose": np.asarray(an.unstable_loose)[order],
            f"{label}_status_code": codes, f"{label}_sheet": np.asarray(path.sheet),
            f"{label}_reduced_residual": np.asarray(an.reduced_residual)[order],
            f"{label}_one_step_residual": np.asarray(an.one_step_residual)[order],
            f"{label}_two_step_residual": np.asarray(an.two_step_residual)[order],
            f"{label}_dkappa_ds": np.asarray(an.dkappa_ds)[order],
            f"{label}_marker_index": np.array([m[0] for m in path.markers])})
        marks = dict(path.markers)
        for k, i in enumerate(order):
            x, w = an.x[i], an.w[i]
            strict = an.unstable_strict[i]
            rows.append(dict(corner_id=label, corner_sign=path.corner.sign_text, path_order=k + 1,
                             sheet_id=int(path.sheet[k]), rho=repr(float(an.rho[i])), kappa=repr(float(an.kappa[i])),
                             h=repr(float(an.h[i])), c=repr(float(an.c[i])),
                             X1=repr(float(x[0])), X2=repr(float(x[1])), X3=repr(float(x[2])),
                             W1=repr(float(w[0])), W2=repr(float(w[1])), W3=repr(float(w[2])),
                             unstable_dimension="" if np.isnan(strict) else int(strict),
                             unstable_dimension_loose="" if np.isnan(an.unstable_loose[i]) else int(an.unstable_loose[i]),
                             tolerance_sensitive=bool(an.tolerance_sensitive[i]),
                             unstable_type=an.unstable_type[i], status=an.status[i],
                             spectral_radius=repr(float(an.spectral_radius[i])),
                             reduced_residual=repr(float(an.reduced_residual[i])),
                             one_step_residual=repr(float(an.one_step_residual[i])),
                             two_step_residual=repr(float(an.two_step_residual[i])),
                             dkappa_ds=repr(float(an.dkappa_ds[i])), endpoint_marker=marks.get(k, "")))
    ctx.save_npz("corner_paths.npz", **arrays)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    ctx.save_text("corner_path_points.csv", buffer.getvalue())
    ctx.save_json("corner_summary.json", summary)


def _plot(ctx, options, problem, result):
    """Draw Figure 2 and save the PDF.

    The six panels show X_1..X_3 and W_1..W_3 against rho on a log axis for the four branches: solid when
    attracting, dashed when unstable, dotted when undefined, with markers at the corner, fold and endpoint
    of each branch. X is shown up to sign, and all labels and the legend are placed in PDF points.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    tick_font, label_font, rho_font, title_font = options.font_sizes
    apply_style("stix", options.style, **{"font.size": tick_font, "axes.linewidth": options.axes_style[0],
                                         "lines.dash_capstyle": "butt",
                                         "lines.scale_dashes": False})
    page_w, page_h = options.page_pt
    fig = plt.figure(figsize=(page_w / 72.0, page_h / 72.0))

    def frac(x_pt, y_pt_from_top):
        """Convert a point given in PDF points from the top left of the page to figure fractions."""
        return x_pt / page_w, 1.0 - y_pt_from_top / page_h

    paths = [result.paths[label] for label in ("s1", "s2", "s3", "s4")]
    w_max = np.max([np.max(p.w, axis=0) for p in paths], axis=0)
    size_w, size_h = options.panel_size_pt
    axes = []
    for panel in range(6):
        row, col = divmod(panel, 3)
        ax = fig.add_axes([options.panel_left_pt[col] / page_w, options.panel_bottom_pt[row] / page_h,
                           size_w / page_w, size_h / page_h])
        axes.append(ax)
        for k, path in enumerate(paths):
            color = options.colors[k]
            values = align_representatives(path.x) if row == 0 else path.w
            v = values[:, col]
            rho = path.rho
            status = path.status
            for sheet in (1, 2):
                idx = np.flatnonzero(path.sheet == sheet)
                if not len(idx):
                    continue
                for kind, a, b in status_runs([status[i] for i in idx]):
                    ids = idx[a:b + 1]
                    ax.plot(rho[ids], v[ids], color=color, lw=options.line_width,
                            ls={"attracting": "-", "unstable": (0, options.dash_pt),
                                "undefined": (0, options.dot_pt)}[kind])
            for index, label in path.markers:
                r, value = rho[index], v[index]
                if label == "fold" and path.fold is not None:
                    fx = np.asarray(path.fold.x)
                    if row == 0:
                        fx = fx if np.dot(fx, values[index]) >= 0 else -fx
                        value = fx[col]
                    else:
                        value = np.abs(problem.a @ fx)[col]
                    r = path.fold.rho
                marker = MARKER_STYLE[label]
                size, edge, edge_colour, z = options.marker_size, options.marker_edge_width, color, 4
                if options.marker_contrast and marker in ("o", "s"):
                    (size, edge), z = options.contrast_filled, 5
                elif options.marker_contrast and marker == "x":
                    (size, edge, edge_colour), z = options.contrast_cross, 6
                ax.plot([r], [value], marker=marker, ls="none", color=color, ms=size, mew=edge, mec=edge_colour,
                        mfc="none" if marker == "x" else color, zorder=z, clip_on=False)
        _format_axes(ax, options, row, col, w_max, FixedLocator, FuncFormatter, LogLocator, NullFormatter)

    # Labels at fixed positions (label centres in PDF points from the top).
    for col, (cx, ycx) in enumerate(zip(options.column_centre_pt, options.ylabel_x_pt)):
        for cy, name in zip(options.title_row_y_pt, ("X", "W")):
            fig.text(*frac(cx, cy), rf"${name}_{col + 1}$", ha="center", va="center", fontsize=label_font)
        for cy, name in zip(options.ylabel_y_pt, ("X", "W")):
            fig.text(*frac(ycx, cy), rf"${name}_{col + 1}$", ha="center", va="center", fontsize=label_font,
                     rotation=90)
        fig.text(*frac(cx, options.xlabel_y_pt), r"$\rho=h/h_*$", ha="center", va="center", fontsize=rho_font)
    # Legend, then the title.
    labels = [rf"$s_{k + 1}=({sign})$" for k, sign in enumerate(("+++", "++-", "+-+", "+--"))]
    line_w, handle, text_pad, column, centre_pt = options.figure_legend_style
    fig.legend([Line2D([], [], color=c, lw=line_w) for c in options.colors], labels, ncol=4, loc="center",
               bbox_to_anchor=(0.5, frac(0, centre_pt)[1]), frameon=False, handlelength=handle,
               handletextpad=text_pad, columnspacing=column, borderaxespad=0)
    fig.text(0.5, 1.0 - options.title_baseline_pt / page_h, options.title, ha="center", va="baseline",
             fontsize=title_font)

    _inset(fig, axes[1], options, problem, result.paths["s1"], page_w, page_h, Rectangle, Line2D)
    ctx.save_figure(fig, "corner_seeded_continuation.pdf")


def _format_axes(ax, options, row, col, w_max, FixedLocator, FuncFormatter, LogLocator, NullFormatter):
    """Set the scales, limits, ticks, labels and grid of one panel of Figure 2.

    Row 0 holds the X panels and row 1 the W panels, whose upper limit follows ``w_max``, the largest W of
    the branches. Matplotlib's locator and formatter classes are passed in as arguments.
    """
    ax.set_xscale("log")
    ax.set_xlim(*options.rho_limits)
    ax.xaxis.set_major_locator(FixedLocator([1.0, 1.0e2, 1.0e4]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$10^{{{int(round(np.log10(v)))}}}$"))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=20))
    ax.xaxis.set_minor_formatter(NullFormatter())
    if row == 0:
        ax.set_ylim(*options.x_limits)
        ticks, minor = list(options.x_ticks[0]), options.x_ticks[1]
        ax.yaxis.set_minor_locator(FixedLocator(np.arange(ticks[0], ticks[-1] + minor / 2, minor)))
    else:
        top = max(options.w_upper[0], options.w_upper[1] * w_max[col])
        ax.set_ylim(0.0, top)
        step = options.w_tick_step[col]
        ticks = list(np.arange(0.0, top + step / 2, step))
        ticks = [t for t in ticks if t <= top]
        ax.yaxis.set_minor_locator(FixedLocator(np.arange(0.0, top, step / 2.0)))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    width, pad, grid_width, grid_color = options.axes_style
    minus = "\u2212" if options.unicode_minus else "-"
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}".replace("-", minus)))
    ax.tick_params(which="both", direction="out", top=True, right=True, labelsize=options.font_sizes[0], width=width)
    ax.tick_params(which="major", length=options.tick_length_pt[0], pad=pad)
    ax.tick_params(which="minor", length=options.tick_length_pt[1])
    ax.tick_params(axis="y", which="minor", length=0.0)
    ax.grid(True, which="major", color=grid_color, alpha=options.grid_alpha[0], lw=grid_width)
    ax.grid(True, which="minor", color=grid_color, alpha=options.grid_alpha[1], lw=grid_width, ls=":")
    ax.set_axisbelow(True)


def _inset(fig, host, options, problem, s1, page_w, page_h, Rectangle, Line2D):
    """Draw the inset of the X2 branch of s1 near its fold, with its frame, label and arrow to the refined fold.

    The inset shows the nodes with rho < inset_rho_max, and ``host`` is the X2 panel the arrow points into.
    The rectangle and line classes of Matplotlib are passed in; the arrow is omitted when s1 has no fold.
    """
    fx, fy, fw, fh = options.inset_frame_pt
    line_w, dot_size, frame_w, arrow_w = options.inset_style
    fig.add_artist(Rectangle((fx / page_w, fy / page_h), fw / page_w, fh / page_h, transform=fig.transFigure,
                             facecolor="white", edgecolor="black", lw=frame_w, zorder=5))
    m = options.inset_margin
    inset = fig.add_axes([(fx + m * fw) / page_w, (fy + m * fh) / page_h, (1 - 2 * m) * fw / page_w,
                          (1 - 2 * m) * fh / page_h], zorder=6)
    inset.set_axis_off()
    inset.patch.set_alpha(0.0)
    x_plot = align_representatives(s1.x)
    # Solid where attracting, dashed where unstable and dotted where undefined, as in the panels.
    for sheet in (1, 2):
        idx = np.flatnonzero((s1.sheet == sheet) & (s1.rho < options.inset_rho_max))
        for kind, a, b in status_runs([s1.status[i] for i in idx]):
            ids = idx[a:b + 1]
            inset.plot(s1.rho[ids], x_plot[ids, 1], color=options.colors[0], lw=line_w,
                       ls={"attracting": "-", "unstable": (0, options.dash_pt),
                           "undefined": (0, options.dot_pt)}[kind])
    fold = s1.fold
    if fold is not None:
        # The refined fold is flipped to the sign of the plotted representative.
        fr, fv = fold.rho, fold.x[1] if np.dot(fold.x, x_plot[s1.fold_index]) >= 0 else -fold.x[1]
        size, edge, z = (*options.contrast_filled, 5) if options.marker_contrast else (dot_size, 0.0, 2)
        inset.plot([fr], [fv], marker="o", ls="none", color=options.colors[0], ms=size, mew=edge, zorder=z)
    inset.set_xlim(*options.inset_xlim)
    inset.set_ylim(*options.inset_ylim)
    lx, ly = options.inset_label_pt
    fig.text(lx / page_w, ly / page_h, r"$s_1$", fontsize=options.font_sizes[3], ha="left", va="baseline", zorder=7)
    if fold is None:
        return
    # Arrow: fixed tail at the inset edge, tip 15% short of the refined s1 fold in the X2 panel.
    target_value = fold.x[1] if np.dot(fold.x, x_plot[s1.fold_index]) >= 0 else -fold.x[1]
    fig.canvas.draw()
    display = host.transData.transform((fold.rho, target_value))
    tx, ty = fig.transFigure.inverted().transform(display)
    tx, ty = tx * page_w, ty * page_h
    ax0, ay0 = options.arrow_tail_pt
    tipx = ax0 + (1.0 - options.arrow_shorten) * (tx - ax0)
    tipy = ay0 + (1.0 - options.arrow_shorten) * (ty - ay0)
    length, angle = options.arrow_head
    back = np.arctan2(ay0 - tipy, ax0 - tipx)
    segments = [((ax0, ay0), (tipx, tipy))]
    for sign in (-1.0, 1.0):
        a = back + sign * np.deg2rad(angle)
        segments.append(((tipx, tipy), (tipx + length * np.cos(a), tipy + length * np.sin(a))))
    for (x0, y0), (x1, y1) in segments:
        fig.add_artist(Line2D([x0 / page_w, x1 / page_w], [y0 / page_h, y1 / page_h], color="black", lw=arrow_w,
                              transform=fig.transFigure, zorder=7, solid_capstyle="butt"))
