"""Figure 2: period-two branches continued from the asymptotic corners (Section 6.4.2).

Paper
-----
main.tex, label ``fig:period_two_case_A_corner_paths``, asset
``Per-2-Images/corner_seeded_continuation.pdf``. The text states that s4
connects directly to the origin and that s1, s2, s3 encounter folds at
rho ~ 2.18839, 13.35115, 4.41042, and that h_* ~ 1.6949e-7.

Computation
-----------
Symmetric period-two orbits z_even = (X,|AX|), z_odd = (-X,|AX|) of G with
A = A_sym, beta = 0.98 (1-beta evaluated at run time), eps = 1e-7:

    A X = 2 c X / (1 - 2|X|),   c = eps/h,   rho = h/h_*,   h_* = 2 eps/lambda_max(A).

For each corner class s1=(+++), s2=(++-), s3=(+-+), s4=(+--) the analytic
seed s/2 - c s/|A s| is corrected at kappa = 1/rho = 4e-4, 2e-4, 1e-4 and the
kappa = 1e-4 seed (rho = 1e4) is continued toward smaller h by
pseudo-arclength continuation with the legacy step control
(``rmsprop_dynamics.period_two.corners.continue_from_corners``). Floquet
multipliers are eig(DG(z_odd) DG(z_even)) per P = G o G return; a node is
attracting when no |mu| > 1 + 1e-6, undefined when the Jacobian is undefined
or the strict (1e-6) and loose (1e-4) unstable counts differ. Folds are
refined by Levenberg-Marquardt on [r ; det D_X r] = 0; the unit-circle
crossing on s4 is refined by brentq on max|mu| - 1.

One documented departure from the legacy step control: after the s1 fold the
legacy curvature rule (shrink ds by 0.65 whenever |dt|/ds > 10) drives ds to
ds_min = 2e-6 and the corner traversal stalls (legacy arc A-B01: 5002 nodes,
'max_steps'); the published s1 arc came from another legacy seed. Here the
curvature shrink stops at ``curvature_ds_floor = 1e-3``. This changes no
node of s2, s3, s4 (their steps never fall below 4e-3) and no node of s1
through the first node past its fold; the full run also reruns s1 with the
floor disabled and checks that it reproduces the legacy stall.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym). No A_old input. Reference values
and check tolerances: reference/printed_values/fig02_corner_continuation.json, built by
build_reference_values_period_two.py (a maintainer script, not distributed).

Outputs
-------
data/corner_paths.npz        per corner: rho, kappa, h, X (canonical), X_plot,
                             W, multipliers, counts, status, sheet, residuals
data/corner_path_points.csv  one row per node (legacy corner_path_points layout)
data/corner_summary.json     seeds, folds, crossings, endpoints, gates, legacy comparison
data/requalification.json    legacy receipt numbers of the A_sym requalification of the
                             legacy table, or the recomputed values when the environment
                             variable RMSPROP_LEGACY_ROOT is set (the only legacy read)
figures/corner_seeded_continuation.pdf

Legacy source
-------------
paper_empirical_bifurcation/scripts/experiments/period_two/{period_two_core.py,
period_two_synthesis.py, focused_revision.py}; MATLAB plot
scripts/plotting/period_two/plot_focused_period_two_revision.m and the PDF
edits compose.py (inset), uniform-fonts/normalize.py (STIX),
corners_circle_notation_2026-09-12/figure_labels.py (title),
figure2_uniform_branch_colors_2026-09-12/recolor.py (colours),
upper_fold_legend_2026-09-11 period2-methods/generate.py (black arrow, 15%
shorter) and pdf_comments_2026-09-15/remove_hidden_label.py (no hidden text).

Evidence: REPRODUCIBLE_FLOATING_POINT.
"""

import csv
import io
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.period_two.continuation import PalcOptions, continue_seed
from rmsprop_dynamics.period_two.corners import (CornerContinuationOptions, align_representatives,
                                             continue_from_corners, status_runs)
from rmsprop_dynamics.period_two.requalify import requalify_branch_table
from rmsprop_dynamics.period_two.symmetric import PeriodTwoProblem
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import (check_bound, check_close, check_equal, check_rounds_to, check_true,
                                       info)
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig02_corner_continuation"
TITLE = "Figure 2: period-two branches continued from the asymptotic corners"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig02_corner_continuation/data/corner_path_points.csv",
    "outputs/fig02_corner_continuation/data/corner_paths.npz",
    "outputs/fig02_corner_continuation/data/corner_summary.json",
    "outputs/fig02_corner_continuation/data/requalification.json",
    "outputs/fig02_corner_continuation/figures/corner_seeded_continuation.pdf",
)
PAPER_FIGURES = {"corner_seeded_continuation.pdf": "Per-2-Images/corner_seeded_continuation.pdf"}

TEXT = "main.tex Section 6.4.2 (sec:period_two_corner_experiment)"
CAPTION = "caption fig:period_two_case_A_corner_paths"
MARKER_STYLE = MappingProxyType({"full_corner": "d", "fold": "o", "threshold": "s", "unresolved": "x",
                                 "support_boundary": "^"})


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 2 workflow.

    Computation (defaults = legacy values unless stated)
    -----------
    one_minus_beta      'runtime' (1.0-0.98, legacy period_two_core.map_step)
    continuation        CornerContinuationOptions; seeds at kappa 4e-4, 2e-4, 1e-4;
                        PALC ds0 0.012, ds_max 0.035, ds_min 2e-6, max_steps 5000,
                        kappa_min 1e-4, all legacy step-control constants, and the
                        non-legacy curvature_ds_floor = 1e-3 (see module docstring;
                        0 restores the legacy rule)
    legacy_stall_check  full mode: rerun s1 with curvature_ds_floor = 0 and compare
                        with the legacy corner traversal A-B01
    legacy_branch_table_relpath  path of the legacy all_branch_points.csv relative to
                        RMSPROP_LEGACY_ROOT. When that environment variable is set the
                        A_sym requalification is recomputed and compared with the legacy
                        receipt; otherwise the receipt numbers are reported as info

    Figure (defaults = the submitted figure; positions in PDF points, measured on the published PDF)
    ------
    fold_marker     'refined' (fold symbol at the refined fold) or 'as_published' (at the
                    continuation node nearest the refined fold, as in the published PDF)
    page_pt         (508, 367) page size
    panel_left_pt   left edges of the three columns (35.25, 197.75, 360.0)
    panel_bottom_pt bottom edges of the X and W rows (192.5, 37.5)
    panel_size_pt   (121.0, 121.0)
    rho_limits      (1, 1e4) log axis;  x_limits (-0.52, 0.52)
    w_upper         W axes top = max(w_upper[0], w_upper[1] max W) = max(0.05, 1.04 max W)
    w_tick_step     (0.1, 0.2, 0.1) y-tick spacing of the W1, W2, W3 panels
    colors          one colour per corner (MATLAB style rows 1-4 after recolor.py)
    line_width      1.25;  marker_size 5.0;  marker_edge_width 0.9
    dash_pt, dot_pt on/off lengths (pt) of unstable (9.9, 6.0) and undefined (1.25, 3.0)
                    runs, measured from the MATLAB vector output
    title           'Continuation from large learning rates' (the SIADS title;
                    figure_labels.py had 'Continuation from asymptotic corners')
    inset_frame_pt  (251, 236, 61.2, 45.36) inset frame (x, y, w, h)
    inset_margin    0.04 axes margin inside the frame (subplots_adjust .04/.96)
    inset_rho_max   2.5 (nodes of s1 with rho < 2.5 are drawn in the inset)
    inset_xlim      (2.18, 2.32);  inset_ylim (0.275, 0.295)
    inset_label_pt  (272, 271) baseline of the '$s_1$' label
    arrow_tail_pt   (249, 257);  arrow_shorten 0.15 (tip 15% short of the target)
    arrow_head      (5.2, 28.0) head line length (pt) and half-angle (deg)
    font_sizes      (ticks 8.5, panel labels 10, rho label 9, legend 8, title 9) pt;
                    MATLAB 8.5 pt axes font and the normalize.py mathlabel sizes
    column_centre_pt  x centres of the panel titles and rho labels (96, 258, 421)
    ylabel_x_pt     x centres of the rotated y labels (12, 175, 337)
    title_row_y_pt  y centres (from the top) of the X_j and W_j panel titles (46, 201.5)
    ylabel_y_pt     y centres of the X_j and W_j y labels (114, 269);  xlabel_y_pt 353
    legend_line_pt  (first x 94, spacing 84, length 30, y 25.4 from the top, width 1.7)
    legend_label_pt label centres (149, 232, 316, 401) and y 25 (from the top)
    title_baseline_pt 12 (from the top; figure_labels.py)
    tick_length_pt  (major 2.2, minor 1.2);  grid_alpha (major 0.16, minor 0.10)
    inset_style     (line width 1.0, dot size 3.6, frame width 0.65, arrow width 0.75)
    axes_style      (axes and tick line width 0.7 = MATLAB formatAxes LineWidth, tick label
                    pad 3.0 (2.0 in the published PDF), grid line width 0.5, grid colour
                    '#262626' = MATLAB GridColor)
    x_ticks         y ticks of the X panels (-0.5, 0, 0.5) and their minor-grid spacing 0.1

    Submitted-manuscript layout (all on by default, together with the 3.0 pt tick label pad
    axes_style[1]; figure_repairs and figure_followup of 2026-09-30)
    marker_contrast   draw the fold, threshold and inset dots filled at contrast_filled and the
                      unresolved crosses at contrast_cross (True); full-corner diamonds and
                      support-boundary triangles keep marker_size
    contrast_filled   (size, edge width) of the filled 'o' and 's' markers (5.5, 1.0), zorder 5
    contrast_cross    (size, edge width, colour) of the 'x' markers (3.5, 0.7, 'black'), zorder 6
    unicode_minus     y tick labels use the minus sign U+2212 instead of a hyphen (True)
    legend_layout     'figure_legend' (one Matplotlib figure legend in four columns, centred,
                      using figure_legend_style) or 'as_published' (line samples and labels at
                      legend_line_pt and legend_label_pt)
    figure_legend_style (line width 1.7, handle length 2.0, handle-text pad 0.8, column spacing
                      1.6, centre 25 pt below the top of the page); lengths in font-size units
    """
    style: str = "paper"
    design_width_pt: float = 444.6

    one_minus_beta: str = "runtime"
    continuation: CornerContinuationOptions = CornerContinuationOptions(palc=PalcOptions(curvature_ds_floor=1.0e-3))
    legacy_stall_check: bool = True
    legacy_branch_table_relpath: str = ("paper_empirical_bifurcation/derived_data/period_two_synthesis/"
                                        "all_branch_points.csv")
    fold_marker: str = "refined"
    page_pt: tuple = (508.0, 367.0)
    panel_left_pt: tuple = (35.25, 197.75, 360.0)
    panel_bottom_pt: tuple = (192.5, 37.5)
    panel_size_pt: tuple = (121.0, 121.0)
    rho_limits: tuple = (1.0, 1.0e4)
    x_limits: tuple = (-0.52, 0.52)
    w_upper: tuple = (0.05, 1.04)
    w_tick_step: tuple = (0.1, 0.2, 0.1)
    colors: tuple = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    line_width: float = 1.25
    dash_pt: tuple = (9.9, 6.0)
    dot_pt: tuple = (1.25, 3.0)
    marker_size: float = 5.0
    marker_edge_width: float = 0.9
    title: str = "Continuation from large learning rates"
    inset_frame_pt: tuple = (251.0, 236.0, 61.2, 45.36)
    inset_margin: float = 0.04
    inset_rho_max: float = 2.5
    inset_xlim: tuple = (2.18, 2.32)
    inset_ylim: tuple = (0.275, 0.295)
    inset_label_pt: tuple = (272.0, 271.0)
    arrow_tail_pt: tuple = (249.0, 257.0)
    arrow_shorten: float = 0.15
    arrow_head: tuple = (5.2, 28.0)
    font_sizes: tuple = (8.5, 10.0, 9.0, 8.0, 9.0)
    column_centre_pt: tuple = (96.0, 258.0, 421.0)
    ylabel_x_pt: tuple = (12.0, 175.0, 337.0)
    title_row_y_pt: tuple = (46.0, 201.5)
    ylabel_y_pt: tuple = (114.0, 269.0)
    xlabel_y_pt: float = 353.0
    legend_line_pt: tuple = (94.0, 84.0, 30.0, 25.4, 1.7)
    legend_label_pt: tuple = (149.0, 232.0, 316.0, 401.0, 25.0)
    title_baseline_pt: float = 12.0
    tick_length_pt: tuple = (2.2, 1.2)
    grid_alpha: tuple = (0.16, 0.10)
    inset_style: tuple = (1.0, 3.6, 0.65, 0.75)
    axes_style: tuple = (0.7, 3.0, 0.5, "#262626")
    x_ticks: tuple = ((-0.5, 0.0, 0.5), 0.1)
    marker_contrast: bool = True
    contrast_filled: tuple = (5.5, 1.0)
    contrast_cross: tuple = (3.5, 0.7, "black")
    unicode_minus: bool = True
    legend_layout: str = "figure_legend"
    figure_legend_style: tuple = (1.7, 2.0, 0.8, 1.6, 25.0)

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig02:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.fold_marker in ("as_published", "refined"), "rmsprop_dynamics:fig02:BadFoldMarker",
                f"fold_marker={self.fold_marker!r}")
        require(len(self.colors) == 4, "rmsprop_dynamics:fig02:BadColors", "one colour per corner")
        require(self.legend_layout in ("as_published", "figure_legend"), "rmsprop_dynamics:fig02:BadLegend",
                f"legend_layout={self.legend_layout!r}")
        require(len(self.contrast_filled) == 2 and len(self.contrast_cross) == 3
                and len(self.figure_legend_style) == 5, "rmsprop_dynamics:fig02:BadLayout",
                "contrast_filled, contrast_cross or figure_legend_style has the wrong length")
        require(0 <= self.arrow_shorten < 1, "rmsprop_dynamics:fig02:BadArrow", f"arrow_shorten={self.arrow_shorten}")
        require(isinstance(self.continuation, CornerContinuationOptions), "rmsprop_dynamics:fig02:BadContinuation",
                "continuation must be CornerContinuationOptions")
        require(isinstance(self.legacy_stall_check, bool) and isinstance(self.legacy_branch_table_relpath, str),
                "rmsprop_dynamics:fig02:BadOptions", "legacy_stall_check must be bool and the relpath a string")
        require(len(self.page_pt) == 2 and len(self.panel_left_pt) == 3 and len(self.panel_bottom_pt) == 2
                and len(self.panel_size_pt) == 2 and len(self.w_tick_step) == 3 and len(self.font_sizes) == 5
                and len(self.dash_pt) == 2 and len(self.dot_pt) == 2 and len(self.inset_style) == 4
                and len(self.axes_style) == 4 and len(self.legend_line_pt) == 5 and len(self.legend_label_pt) == 5,
                "rmsprop_dynamics:fig02:BadLayout", "layout tuples have the wrong lengths")
        require(self.rho_limits[0] > 0 and self.rho_limits[0] < self.rho_limits[1] and self.line_width > 0
                and self.marker_size > 0, "rmsprop_dynamics:fig02:BadLayout", "limits and sizes must be positive")


def run(options=None):
    """Continue the four corner branches, draw Figure 2 and verify the printed values.

    Inputs
    ------
    options : Options or None (defaults)

    Outputs
    -------
    WorkflowResult (outputs listed in the module docstring).
    """
    options = options or Options()
    if options.quick:
        # Quick mode: identical continuation (about a second); skip the legacy
        # stall rerun and the crossing refinement.
        options = replace(options, legacy_stall_check=False,
                          continuation=replace(options.continuation, refine_crossings=False))
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    problem = PeriodTwoProblem(spec)
    reference = ctx.reference()
    legacy = reference["legacy_A_old"]
    tol = {k: v.get("value", v) for k, v in reference["check_tolerances"].items()}

    result = continue_from_corners(problem, options.continuation)
    summary = _summarize(problem, result)
    _save(ctx, problem, result, summary)
    _plot(ctx, options, problem, result)

    # ----- configuration ---------------------------------------------------
    palc, settings = options.continuation.palc, reference["legacy_settings"]
    ctx.check(
        check_equal("corner seed kappas", list(options.continuation.seed_kappas), settings["seed_kappas"],
                    settings["source"]),
        check_equal("PALC ds0, ds_max, ds_min, max_steps, kappa_min",
                    [palc.ds0, palc.ds_max, palc.ds_min, palc.max_steps, palc.kappa_min],
                    [settings[k] for k in ("ds0", "ds_max", "ds_min", "max_steps", "kappa_min")],
                    settings["source"]),
        check_rounds_to("h_* = 2 eps / lambda_max", problem.h_star, reference["printed_h_star"]["value"],
                        reference["printed_h_star"]["source"]),
    )
    # ----- corners and seeds --------------------------------------------------
    ctx.check(
        check_equal("corner classes", [c.sign_text for c in result.classes],
                    reference["printed_corner_classes"]["value"], reference["printed_corner_classes"]["source"],
                    mode="exact"),
        check_true("all four corners admissible", all(c.status == "admissible" for c in result.classes), TEXT),
    )
    for cls in result.classes:
        ctx.check(check_close(f"{cls.label} admissibility margin min s*(As)", float(np.min(cls.margins)),
                              legacy["admissibility_min_margin"][cls.label], "legacy corner_admissibility.csv (A_old)",
                              rtol=tol["margin_rtol"], note="A_old reference; |A_sym - A_old| <= 2.8e-17"))
    band = reference["check_tolerances"]["seed_error_ratio"]
    for label, path in result.paths.items():
        errors = np.asarray(path.seeds.asymptotic_error)
        ratios = errors[:-1] / errors[1:]
        ctx.check(check_bound(f"{label} min seed error ratio when kappa halves", float(np.min(ratios)),
                              band["why"], lower=band["lower"], upper=band["upper"]),
                  check_bound(f"{label} max seed error ratio when kappa halves", float(np.max(ratios)),
                              band["why"], lower=band["lower"], upper=band["upper"]),
                  check_close(f"{label} seed error at kappa = 4e-4 vs legacy A_old", float(errors[0]),
                              legacy["seed_asymptotic_error_kappa_4e_4"][label],
                              "legacy corner_admissibility.csv asymptotic_error_k4e4", rtol=tol["seed_error_rtol"]))

    # ----- folds and endpoints ---------------------------------------------
    for label in ("s1", "s2", "s3"):
        path = result.paths[label]
        folds = path.analysis.accepted_folds
        ctx.check(check_equal(f"{label} accepted folds", len(folds), 1, TEXT, mode="exact"))
        if folds:
            ctx.check(
                check_rounds_to(f"{label} fold rho", folds[0].rho, reference["printed_fold_rho"][label], TEXT),
                check_close(f"{label} fold rho vs legacy A_old refined fold", folds[0].rho,
                            legacy["refined_fold"][label]["rho"], "legacy event_table.csv (A_old)",
                            rtol=tol["fold_rho_rtol"], note="agreement expected: the matrices differ by <= 2.8e-17"),
                check_close(f"{label} fold X vs legacy A_old", list(folds[0].x), legacy["refined_fold"][label]["x"],
                            "legacy event_table.csv (A_old)", atol=tol["fold_x_atol"]))
        ctx.check(check_equal(f"{label} continuation ends at the kappa_min landing", list(path.path.reasons),
                              ["kappa_min", "kappa_min"], CAPTION + " (x markers: numerical endpoints)", mode="exact"))
    s4 = result.paths["s4"]
    ctx.check(check_equal("s4 accepted folds", len(s4.analysis.accepted_folds), 0, TEXT, mode="exact"),
              check_equal("s4 continuation ends at the origin threshold", list(s4.path.reasons),
                          ["kappa_min", "origin_threshold"], TEXT, mode="exact"))
    fallbacks = {label: len(path.path.near_unit_fallbacks) for label, path in result.paths.items()}
    ctx.check(info("step-control multiplier evaluations that raised (near-unit fallback), per corner", fallbacks,
                   "nodes are listed in PalcPath.near_unit_fallbacks"))

    # ----- residual gates ---------------------------------------------------
    for label, path in result.paths.items():
        gates = path.analysis.gates
        ctx.check(
            check_bound(f"{label} max reduced residual", gates["max_reduced_residual"],
                        "legacy REDUCED_GATE (residual_gate)", upper=options.continuation.reduced_gate),
            check_bound(f"{label} max one-step full-map residual", gates["max_one_step_residual"],
                        "legacy FULL_GATE (full_map_gate: G(z_even)=z_odd, G(z_odd)=z_even)",
                        upper=options.continuation.full_gate),
            info(f"{label} max two-step residual", gates["max_two_step_residual"],
                 "||G^2(z)-z||; amplified by ||DG|| near kappa_min; the legacy published arcs reach 1.5e-9 "
                 "(reference legacy_two_step_residual_max) and the legacy gated only the one-step residual"))

    # ----- stability ----------------------------------------------------------
    for label in ("s1", "s2", "s3"):
        status = result.paths[label].status
        ctx.check(check_equal(f"{label} attracting nodes", status.count("attracting"), 0,
                              CAPTION + " (dashed: unstable)", mode="exact"))
    crossing = summary["s4"]["unit_circle_crossing"]
    if crossing is not None:
        status, rho, rho_ns = np.array(s4.status), s4.rho, crossing["rho"]
        above = status[rho > rho_ns]
        below = status[(rho < rho_ns) & (rho > 1.0)]
        pc = reference["primary_crossing_h_c"]
        ctx.check(
            check_true("s4 unstable above the unit-circle crossing (except tolerance-sensitive nodes)",
                       bool(np.all(above[above != "undefined"] == "unstable")), CAPTION,
                       note=f"undefined nodes above the crossing: {int(np.sum(above == 'undefined'))}"),
            check_true("s4 attracting below the crossing (except undefined threshold nodes)",
                       bool(np.all(below[below != "undefined"] == "attracting")), CAPTION),
            info("s4 crossing: type of the multiplier nearest the unit circle", crossing["kind"],
                 "legacy corner_stability_transitions.csv: 'complex conjugate pair crosses the unit circle'"),
            check_close("s4 crossing h = rho h_* vs primary crossing h_c", crossing["h"], pc["value"], pc["source"],
                        rtol=tol["h_c_rtol"]),
            check_rounds_to("s4 crossing h", crossing["h"], pc["printed"], "main.tex Section 7.1 (h_c)"),
            check_close("s4 crossing rho vs legacy interpolated A_old estimate", rho_ns,
                        legacy["published_paths"]["s4"]["unit_circle_crossing_rho"],
                        "legacy corner_stability_transitions.csv (interpolated)", atol=tol["legacy_crossing_atol"]))
    elif not options.quick:
        ctx.check(check_true("s4 unit-circle crossing refined", False, CAPTION,
                             note="; ".join(c["reason"] for c in summary["s4"]["stability_changes"])))

    # ----- legacy comparison (A_old published arcs) ------------------------------
    for label, path in result.paths.items():
        pub = legacy["published_paths"][label]
        types = {k: path.analysis.unstable_type.count(k) for k in sorted(set(path.analysis.unstable_type))}
        ctx.check(info(f"{label} nodes (legacy {pub['branch']}: {pub['nodes']})", int(len(path.order)),
                       f"A_sym corner traversal; legacy published arc from a {pub['seed_type']} seed"),
                  info(f"{label} unstable types (legacy {pub['unstable_types']})", types),
                  check_close(f"{label} end X vs legacy published arc", list(path.x[-1]), pub["end_x"],
                              f"legacy corner_path_points.csv {pub['branch']} (A_old)", atol=tol["end_x_atol"]),
                  check_equal(f"{label} has attracting nodes (as the legacy arc)",
                              path.status.count("attracting") > 0, pub["attracting_nodes"] > 0,
                              f"legacy corner_path_points.csv {pub['branch']} (A_old)", mode="exact"))
        if path.fold is not None:
            ctx.check(info(f"{label} fold-marker node rho (legacy {pub['fold_node_rho']})",
                           float(path.rho[path.fold_index]), "nearest continuation node to the refined fold"))
    w_max = np.max([np.max(p.w, axis=0) for p in result.paths.values()], axis=0)
    w_legacy = legacy["published_paths"]["w_max"]
    ctx.check(check_close("max W over the four paths (sets the W axes)", list(w_max),
                          [w_legacy["W1"], w_legacy["W2"], w_legacy["W3"]], "legacy corner_path_points.csv (A_old)",
                          atol=tol["w_max_atol"]))
    if options.legacy_stall_check:
        ctx.check(*_legacy_stall_check(problem, result, options, legacy["corner_traversal_s1"],
                                       tol["legacy_stall_rho_rtol"]))

    # ----- requalification of the legacy A_old table --------------------------------
    ctx.check(*_requalification(ctx, spec, options, reference["requalification"], tol["requalification_rtol"]))

    ctx.note(folds={k: v["fold"] for k, v in summary.items() if k.startswith("s")},
             nodes={k: v["nodes"] for k, v in summary.items() if k.startswith("s")},
             s4_unit_circle_crossing=summary["s4"]["unit_circle_crossing"],
             lambda_max=problem.lambda_max, h_star=problem.h_star)
    return ctx.finish(dict(model_binding(spec, model), period_two=problem.describe()))


# ---------------------------------------------------------------------------
def _requalification(ctx, spec, options, stored, rtol):
    """Checks of the A_sym requalification of the legacy A_old branch table.

    Recomputed only when RMSPROP_LEGACY_ROOT is set (``ctx.paths.legacy_root``);
    otherwise the legacy receipt numbers are recorded as info. The sign-flip
    counts are this port's own output (not independent) and are info only.
    """
    legacy_root = ctx.paths.legacy_root
    if legacy_root is None:
        payload = dict(recomputed=False, **{k: v for k, v in stored.items()})
        ctx.save_json("requalification.json", payload)
        return [info("requalification (legacy receipt): rows, max and p99 gradient residual, p99 radius change",
                     [stored["case_A_rows"], stored["max_reduced_residual"], stored["p99_reduced_residual"],
                      stored["p99_spectral_radius_change"]],
                     "set RMSPROP_LEGACY_ROOT to recompute from the legacy CSV")]
    req = requalify_branch_table(legacy_root / options.legacy_branch_table_relpath, spec)
    payload = dict(recomputed=True, rows=req.rows, max_gradient_residual=req.max_gradient_residual,
                   p99_gradient_residual=req.p99_gradient_residual,
                   max_spectral_radius_change=req.max_spectral_radius_change,
                   p99_spectral_radius_change=req.p99_spectral_radius_change, undefined_rows=req.undefined_rows,
                   sign_flips={k: list(v) for k, v in req.sign_flips.items()}, source_sha256=req.source_sha256)
    ctx.save_json("requalification.json", payload)
    return [
        check_equal("requalification source sha256", req.source_sha256, stored["source_sha256"], stored["note"],
                    mode="exact"),
        check_equal("requalification rows", req.rows, stored["case_A_rows"], stored["note"], mode="exact"),
        check_close("requalification max gradient residual", req.max_gradient_residual,
                    stored["max_reduced_residual"], stored["note"], rtol=rtol),
        check_close("requalification p99 gradient residual", req.p99_gradient_residual,
                    stored["p99_reduced_residual"], stored["note"], rtol=rtol),
        check_close("requalification max spectral-radius change", req.max_spectral_radius_change,
                    stored["max_spectral_radius_change"], stored["note"], rtol=rtol),
        check_close("requalification p99 spectral-radius change", req.p99_spectral_radius_change,
                    stored["p99_spectral_radius_change"], stored["note"], rtol=rtol),
        info("requalification stability sign flips (tolerance: flips, rows compared)",
             {k: list(v) for k, v in req.sign_flips.items()}, stored["sign_flips_note"]),
    ]


def _legacy_stall_check(problem, result, options, traversal, rtol):
    """Rerun s1 with the legacy curvature rule and compare with legacy arc A-B01."""
    legacy_palc = replace(options.continuation.palc, curvature_ds_floor=0.0)
    s1 = result.paths["s1"]
    stalled = continue_seed(problem, np.array(s1.seeds.x[-1]), float(options.continuation.seed_kappas[-1]),
                            legacy_palc)
    same = min(stalled.size, s1.path.size)
    differs = np.flatnonzero(np.any(stalled.y[:same] != s1.path.y[:same], axis=1))
    first_diff = int(differs[0]) if differs.size else same
    fold_index = s1.analysis.accepted_folds[0].bracket[1] if s1.analysis.accepted_folds else 0
    return [
        check_equal("legacy step control: s1 nodes", stalled.size, traversal["nodes"], traversal["source"],
                    mode="exact"),
        check_equal("legacy step control: s1 stop reasons", list(stalled.reasons), traversal["stop_reasons"],
                    traversal["source"], mode="exact"),
        check_close("legacy step control: s1 min rho", float(np.min(1.0 / stalled.kappa)), traversal["rho_min"],
                    traversal["source"], rtol=rtol),
        check_true("curvature floor leaves s1 unchanged through its fold", first_diff > fold_index,
                   "curvature_ds_floor only acts after the fold", note=f"first differing node {first_diff} "
                   f"(of {same} compared), fold bracket ends at node {fold_index}"),
    ]


def _summarize(problem, result):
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
            rows.append(dict(case="A_sym", corner_id=label, corner_sign=path.corner.sign_text, path_order=k + 1,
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


# ---------------------------------------------------------------------------
def _plot(ctx, options, problem, result):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    tick_font, label_font, rho_font, legend_font, title_font = options.font_sizes
    apply_style("stix", options.style, **{"font.size": tick_font, "axes.linewidth": options.axes_style[0],
                                         "lines.dash_capstyle": "butt",
                                         "lines.scale_dashes": False})
    page_w, page_h = options.page_pt
    fig = plt.figure(figsize=(page_w / 72.0, page_h / 72.0))

    def frac(x_pt, y_pt_from_top):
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
                if label == "fold" and options.fold_marker == "refined" and path.fold is not None:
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

    # Labels drawn at the published positions (normalize.py mathlabel centres, PDF points from the top).
    for col, (cx, ycx) in enumerate(zip(options.column_centre_pt, options.ylabel_x_pt)):
        for cy, name in zip(options.title_row_y_pt, ("X", "W")):
            fig.text(*frac(cx, cy), rf"${name}_{col + 1}$", ha="center", va="center", fontsize=label_font)
        for cy, name in zip(options.ylabel_y_pt, ("X", "W")):
            fig.text(*frac(ycx, cy), rf"${name}_{col + 1}$", ha="center", va="center", fontsize=label_font,
                     rotation=90)
        fig.text(*frac(cx, options.xlabel_y_pt), r"$\rho=h/h_*$", ha="center", va="center", fontsize=rho_font)
    # Legend: line samples and labels at the published positions, title above.
    labels = [rf"$s_{k + 1}=({sign})$" for k, sign in enumerate(("+++", "++-", "+-+", "+--"))]
    if options.legend_layout == "figure_legend":
        line_w, handle, text_pad, column, centre_pt = options.figure_legend_style
        fig.legend([Line2D([], [], color=c, lw=line_w) for c in options.colors], labels, ncol=4, loc="center",
                   bbox_to_anchor=(0.5, frac(0, centre_pt)[1]), frameon=False, handlelength=handle,
                   handletextpad=text_pad, columnspacing=column, borderaxespad=0)
    else:
        first, spacing, length, line_y, line_w = options.legend_line_pt
        *label_x, label_y = options.legend_label_pt
        for k, (label, cx) in enumerate(zip(labels, label_x)):
            x0 = first + spacing * k
            fig.add_artist(Line2D([x0 / page_w, (x0 + length) / page_w], [frac(0, line_y)[1]] * 2,
                                  color=options.colors[k], lw=line_w, transform=fig.transFigure))
            fig.text(*frac(cx, label_y), label, ha="center", va="center", fontsize=legend_font)
    fig.text(0.5, 1.0 - options.title_baseline_pt / page_h, options.title, ha="center", va="baseline",
             fontsize=title_font)

    _inset(fig, axes[1], options, problem, result.paths["s1"], page_w, page_h, Rectangle, Line2D)
    ctx.save_figure(fig, "corner_seeded_continuation.pdf")


def _format_axes(ax, options, row, col, w_max, FixedLocator, FuncFormatter, LogLocator, NullFormatter):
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
    """Inset of s1 X2 near its fold, framed, labelled, with an arrow to the refined fold."""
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
    keep = s1.rho < options.inset_rho_max
    inset.plot(s1.rho[keep], x_plot[keep, 1], color=options.colors[0], lw=line_w)
    fold = s1.fold
    if fold is not None:
        if options.fold_marker == "refined":
            fr, fv = fold.rho, fold.x[1] if np.dot(fold.x, x_plot[s1.fold_index]) >= 0 else -fold.x[1]
        else:
            fr, fv = s1.rho[s1.fold_index], x_plot[s1.fold_index, 1]
        size, edge, z = (*options.contrast_filled, 5) if options.marker_contrast else (dot_size, 0.0, 2)
        inset.plot([fr], [fv], marker="o", ls="none", color=options.colors[0], ms=size, mew=edge, zorder=z)
    inset.set_xlim(*options.inset_xlim)
    inset.set_ylim(*options.inset_ylim)
    lx, ly = options.inset_label_pt
    fig.text(lx / page_w, ly / page_h, r"$s_1$", fontsize=options.font_sizes[4], ha="left", va="baseline", zorder=7)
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
