"""Figure 4: birth of the primary invariant circle C_NS from the period-two orbit (Section 7.1).

Paper
-----
main.tex, label ``fig:primary-crossing-composite``, asset
``Bif-Analysis-Images/primary_circle_birth.pdf``. Section 7.1 states
h_c = 5.5222246e-7 and Table SM7 gives h_c = 0.55222246 (units 1e-6). The
2026-09-30 text (Section 6.1 and the caption), which this workflow also
checks, stated the leading multiplier moduli 0.9991767 at h = 5.4946135e-7
and 1.0016684 at h = 5.5792602e-7, the panel h values 5.4946, 5.5793,
6.0431 (x 1e-7) and off-grid exchange defects below 5e-14.

Computation
-----------
Map G with A = A_sym, beta = 0.98 (1-beta at run time), eps = 1e-7.

1. Period-two nodes at the three panel values of h: X solves
   A X = 2 c X/(1 - 2|X|), c = eps/h (scipy root, hybr, tol 1e-12), the first
   solve from X0 = (0.2756, -0.3633, -0.2570) and each later one from the
   previous solution; z = (X,|AX|), p = (-X,|AX|). Leading modulus
   max|eig(DG(p) DG(z))| per P = G o G return
   (``rmsprop_dynamics.period_two.crossing.primary_orbits``).
2. h_c: brentq(z -> mu_max(z 1e-7) - 1, 5.494, 5.58, xtol 1e-13), with every
   orbit solve restarted from X0 (``primary_crossing``; the saved form of the
   unsaved legacy heredoc). Every solve must converge (``crossing.converged``).
   The reference h_c = 5.52222459685552e-7 is the value PRINTED in the legacy
   audit MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md line 21, independent of this
   code (the heredoc's own printed output is not in the transcript).
3. The circle pairs D-0003 (h = 5.579260172307548e-7) and A-0009
   (h = 6.043069398690025e-7) solved under A_sym by scripts/circles_and_tori/compute_primary_circles are
   drawn from their 64-node grids by trigonometric interpolation on 2048
   phases; their off-grid exchange defect
   max |G(K1(t)) - K2(t+omega)|, |G(K2(t)) - K1(t+omega)| at
   t = 2 pi (j + 0.213)/512 is checked against the caption bound.

Inputs
------
inputs/frozen/model/exact_model.json; upstream outputs/compute_primary_circles/data/{D_0003,A_0009}.npz.

Outputs
-------
data/primary_orbits.npz     h, X, z, p, multipliers, leading modulus (three panels)
data/primary_crossing.json  h_c, bracket moduli, critical pair, evaluations
data/circle_checks.json     exchange defects and omega of the two circles
figures/primary_circle_birth.pdf

Legacy source
-------------
investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_primary_birth.py
(receipt data/A_sym_primary_birth_figure.json) and the h_c heredoc in
.specstory/history/2026-09-28_02-27-26Z-can-you-conduct-a.md (about line 6480).
The legacy figure evaluated A_old PALC records under A_sym; here the circles
are the A_sym-corrected pairs of scripts/circles_and_tori/compute_primary_circles.

Evidence: REPRODUCIBLE_FLOATING_POINT. The crossing is a numerical
complex-multiplier crossing, not a validated Neimark-Sacker bifurcation.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles.fourier import evaluate_grid
from rmsprop_dynamics.circles.quality import exchange_defect_at_phases
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.period_two.crossing import (PrimaryCrossingOptions, PrimaryOrbitOptions, primary_crossing,
                                              primary_orbits)
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import (check_bound, check_close, check_equal, check_rounds_to, check_true,
                                       info)
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig04_primary_circle_birth"
TITLE = "Figure 4: primary circle birth from the period-two orbit"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_primary_circles/data/A_0009.npz",
    "outputs/compute_primary_circles/data/D_0003.npz",
)
OUTPUTS = (
    "outputs/fig04_primary_circle_birth/data/circle_checks.json",
    "outputs/fig04_primary_circle_birth/data/primary_crossing.json",
    "outputs/fig04_primary_circle_birth/data/primary_orbits.npz",
    "outputs/fig04_primary_circle_birth/figures/primary_circle_birth.pdf",
)
PAPER_FIGURES = {"primary_circle_birth.pdf": "Bif-Analysis-Images/primary_circle_birth.pdf"}

SECTION = "main.tex Section 7.1"
CAPTION = "caption fig:primary-crossing-composite"


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 4 workflow (defaults = the paper's settings: style='paper' at the
    design width 468 pt; the fields below keep the legacy values).

    Fields
    ------
    one_minus_beta   1-beta convention of the map spec: 'runtime' (1.0-0.98, legacy
                     model.py and kernel.cpp; default) or 'literal' (0.02)
    panel_h          (5.4946134739e-7, 5.579260172307548e-7, 6.043069398690025e-7)
    circles          upstream compute_primary_circles files of panels (b) and (c): ('D_0003', 'A_0009')
    orbit            PrimaryOrbitOptions (x0 (0.2756,-0.3633,-0.2570), tol 1e-12, sequential)
    crossing         PrimaryCrossingOptions (bracket (5.494, 5.58) x 1e-7, xtol 1e-13, restart from x0)
    defect_phases    512 off-grid phases 2 pi (j + defect_offset)/512;  defect_offset 0.213
    curve_phases     2048 plotted phases
    figsize          (6.9, 2.5) inches;  margins (left .09, right .99, top .88, bottom .2, wspace .08)
    cross_size       27 (scatter s);  colors K1 '#0072B2', K2 '#D55E00', nodes '#222222'
    line_widths      (circle curves 1.0, cross strokes 1.0, grid 0.4);  grid_alpha 0.2
    font             ('DejaVu Serif', 8) via the serif_dejavu_8 preset, axes labels 8 pt
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    one_minus_beta: str = "runtime"
    panel_h: tuple = (5.4946134739e-7, 5.579260172307548e-7, 6.043069398690025e-7)
    circles: tuple = ("D_0003", "A_0009")
    orbit: PrimaryOrbitOptions = PrimaryOrbitOptions()
    crossing: PrimaryCrossingOptions = PrimaryCrossingOptions()
    defect_phases: int = 512
    defect_offset: float = 0.213
    curve_phases: int = 2048
    figsize: tuple = (6.9, 2.5)
    margins: tuple = (0.09, 0.99, 0.88, 0.2, 0.08)
    cross_size: float = 27.0
    colors: tuple = ("#0072B2", "#D55E00", "#222222")
    line_widths: tuple = (1.0, 1.0, 0.4)
    grid_alpha: float = 0.2
    label_size: float = 8.0

    def __post_init__(self):
        super().__post_init__()
        require(len(self.panel_h) == 3 and len(self.circles) == 2, "rmsprop_dynamics:fig04:BadPanels",
                "three panel h values and two circles are required")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig04:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(all(h > 0 for h in self.panel_h) and self.defect_phases > 0 and self.curve_phases > 0,
                "rmsprop_dynamics:fig04:BadOptions", "panel h and phase counts must be positive")
        require(isinstance(self.orbit, PrimaryOrbitOptions) and isinstance(self.crossing, PrimaryCrossingOptions),
                "rmsprop_dynamics:fig04:BadOptions", "orbit and crossing options have the wrong types")
        require(len(self.margins) == 5 and len(self.figsize) == 2 and len(self.colors) == 3,
                "rmsprop_dynamics:fig04:BadOptions", "margins (5), figsize (2) and colors (3)")


def run(options=None):
    """Solve the period-two orbits and h_c, load the two circles, draw Figure 4 and verify.

    Inputs
    ------
    options : Options or None (defaults)

    Outputs
    -------
    WorkflowResult (outputs listed in the module docstring).
    """
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    tol = {k: v["value"] for k, v in reference["check_tolerances"].items()}

    orbits = primary_orbits(options.panel_h, spec, options.orbit)
    crossing = primary_crossing(spec, options.crossing)
    circles = [load_circle_pair(ctx.input(f"outputs/compute_primary_circles/data/{name}.npz"), label=name.replace("_", "-"))
               for name in options.circles]
    defects = [_exchange_defect(pair, spec, options) for pair in circles]

    ctx.save_npz("primary_orbits.npz", h=np.asarray(orbits.h), x=np.asarray(orbits.x),
                 z=np.asarray(orbits.z_even), p=np.asarray(orbits.z_odd), multipliers=np.asarray(orbits.multipliers),
                 leading_modulus=np.asarray(orbits.leading_modulus))
    ctx.save_json("primary_crossing.json", dict(
        h_c=crossing.h_c, z_c=crossing.z_c, modulus_at_root=crossing.modulus_at_root,
        bracket=list(crossing_bracket(options)), bracket_moduli=list(crossing.bracket_moduli),
        evaluations=crossing.evaluations, failed_evaluations=crossing.failed_evaluations,
        converged=crossing.converged, x=list(crossing.x),
        critical=[[float(v.real), float(v.imag)] for v in crossing.critical],
        history=crossing.history.as_list()))
    ctx.save_json("circle_checks.json", {pair.label: dict(h=pair.h, omega=pair.omega, nodes=pair.nodes,
                                                          exchange_defect=d, source_sha256=pair.source_sha256)
                                         for pair, d in zip(circles, defects)})
    _plot(ctx, options, orbits, circles)

    # ----- configuration -----------------------------------------------------------
    panel = reference["panel_h"]
    ctx.check(check_equal("panel h", list(options.panel_h), panel["values"], panel["source"]),
              check_equal("orbit initial guess", list(options.orbit.x0), reference["orbit_x0"]["value"],
                          reference["orbit_x0"]["source"]))
    for h, printed in zip(options.panel_h, panel["caption"]):
        ctx.check(check_rounds_to(f"caption h = {printed}e-7", h * 1e7, printed, CAPTION))
    for h, printed in zip(options.panel_h[:2], panel["text"]):
        ctx.check(check_rounds_to(f"text h = {printed}", h, printed, SECTION))

    # ----- period-two nodes and multipliers --------------------------------------------
    gates = reference["orbit_gates"]
    moduli = np.asarray(orbits.leading_modulus)
    lead = reference["leading_modulus"]
    ctx.check(
        check_true("orbit solves converged", orbits.converged, "scipy root (hybr) success",
                   note=f"per h: {list(orbits.solve_converged)}"),
        check_bound("max gradient residual |AX - 2cX/(1-2|X|)|", float(np.max(orbits.gradient_residual)),
                    gates["source"], upper=gates["gradient_residual"]),
        check_bound("max exchange residual |G(z)-p|, |G(p)-z|", float(np.max(orbits.exchange_residual)),
                    gates["source"], upper=gates["exchange_residual"]),
        check_true("modulus below 1 at panel (a) and above 1 at panel (b)", moduli[0] < 1.0 < moduli[1],
                   "legacy assert moduli[0] < 1 < moduli[1]"),
        check_rounds_to("leading modulus at h = 5.4946135e-7", moduli[0], lead["printed"][0], SECTION),
        check_rounds_to("leading modulus at h = 5.5792602e-7", moduli[1], lead["printed"][1], SECTION),
        check_close("leading moduli vs legacy receipt", list(moduli), lead["legacy_receipt"], lead["source"],
                    rtol=tol["moduli_rtol"]))

    # ----- crossing ------------------------------------------------------------------
    pc = reference["primary_crossing"]
    ctx.check(
        check_rounds_to("h_c", crossing.h_c, pc["printed_section_6_1"], SECTION),
        check_rounds_to("h_c (units 1e-6)", crossing.h_c * 1e6, pc["printed_appendix_units_1e-6"],
                        "supplement Table SM7"),
        check_true("every crossing evaluation converged", crossing.converged,
                   "hybr success and finite multipliers at every mu_max evaluation",
                   note=f"{crossing.failed_evaluations} failed of {crossing.evaluations + 3}"),
        check_close("h_c vs legacy audit value", crossing.h_c, pc["h_c"], pc["provenance"], rtol=tol["h_c_rtol"]),
        check_bound("|mu_max(h_c) - 1|", abs(crossing.modulus_at_root - 1.0), "brentq xtol 1e-13",
                    upper=tol["modulus_at_root_max"]),
        check_true("bracket moduli straddle 1", crossing.bracket_moduli[0] < 1.0 < crossing.bracket_moduli[1],
                   "brentq bracket"),
        check_true("critical multipliers form a complex-conjugate pair",
                   bool(abs(crossing.critical[0].imag) > tol["complex_imag_min"]
                        and abs(crossing.critical[0] - np.conj(crossing.critical[1])) < tol["conjugate_pair_atol"]),
                   SECTION + " ('leading conjugate multiplier pair')"))

    # ----- circles -------------------------------------------------------------------
    cref = reference["circles"]
    for pair, defect, h in zip(circles, defects, options.panel_h[1:]):
        legacy = cref["legacy_receipt"][pair.label]
        ctx.check(
            check_equal(f"{pair.label} h equals panel h", pair.h, h, CAPTION, mode="exact"),
            check_bound(f"{pair.label} off-grid exchange defect", defect, cref["caption_source"],
                        upper=cref["caption_exchange_defect_bound"]),
            check_bound(f"{pair.label} exchange defect (legacy gate)", defect, "legacy assert err < 1e-11",
                        upper=cref["legacy_gate"]),
            check_close(f"{pair.label} omega vs legacy A_old record", pair.omega, legacy["omega"],
                        "legacy receipt A_sym_primary_birth_figure.json", atol=tol["omega_atol"],
                        note="A_sym-corrected circle vs the uncorrected A_old record"),
            info(f"{pair.label} legacy exchange defect of the uncorrected A_old record",
                 legacy["A_sym_offgrid_exchange_defect"]))

    ctx.note(h_c=crossing.h_c, leading_modulus=list(moduli),
             exchange_defects={p.label: d for p, d in zip(circles, defects)})
    return ctx.finish(model_binding(spec, model))


def crossing_bracket(options):
    """Bracket of the h_c root in units of h.

    Inputs
    ------
    options : Options (crossing.bracket in units of crossing.scale)

    Outputs
    -------
    (h_low, h_high) floats.
    """
    return tuple(z * options.crossing.scale for z in options.crossing.bracket)


def _exchange_defect(pair, spec, options):
    """Caption defect at t_j = 2 pi (j + offset)/n (``circles.quality.exchange_defect_at_phases``)."""
    theta = 2 * np.pi * (np.arange(options.defect_phases) + options.defect_offset) / options.defect_phases
    return exchange_defect_at_phases(np.asarray(pair.k1), np.asarray(pair.k2), pair.omega, pair.h, spec, theta)


def _plot(ctx, options, orbits, circles):
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8", options.style, **{"axes.labelsize": options.label_size})
    curve_w, cross_w, grid_w = options.line_widths
    left, right, top, bottom, wspace = options.margins
    fig, axes = plt.subplots(1, 3, figsize=options.figsize, sharex=True, sharey=True)
    theta = 2 * np.pi * np.arange(options.curve_phases) / options.curve_phases
    for j, ax in enumerate(axes):
        z, p = orbits.z_even[j], orbits.z_odd[j]
        ax.scatter([z[0], p[0]], [z[2], p[2]], marker="x", s=options.cross_size, c=options.colors[2],
                   linewidth=cross_w, zorder=5)
        if j:
            pair = circles[j - 1]
            u1, u2 = evaluate_grid(np.asarray(pair.k1), theta), evaluate_grid(np.asarray(pair.k2), theta)
            ax.plot(u1[:, 0], u1[:, 2], color=options.colors[0], lw=curve_w)
            ax.plot(u2[:, 0], u2[:, 2], color=options.colors[1], lw=curve_w)
        ax.set_title(f"({chr(97 + j)}) $h={options.panel_h[j] * 1e7:.4f}\\times10^{{-7}}$", loc="left")
        ax.set_xlabel("$X_1$")
        ax.grid(alpha=options.grid_alpha, lw=grid_w)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("$X_3$")
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace)
    ctx.save_figure(fig, "primary_circle_birth.pdf", dpi=300)
