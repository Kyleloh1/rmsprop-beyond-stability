"""Figure 4: birth of the primary invariant circle C_NS from the period-two orbit (Section 7.1).

Solves the period-two orbit of G (A = A_sym, beta = 0.98, eps = 1e-7) at the three panel values of h and
the crossing h_c, where the leading modulus of DG(p) DG(z) per P return crosses 1, by Brent's method on
(5.494, 5.58) x 1e-7 with every orbit solve restarted from the same start. The circles D-0003 and A-0009 of
panels (b, c) come from compute_primary_circles; their off-grid exchange defect at t = 2 pi (j + 0.213)/512
is checked against the caption bound 5e-14.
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
    """Options of the Figure 4 workflow; the defaults draw the published figure (style='paper', width 468 pt)."""
    style: str = "paper"
    design_width_pt: float = 468.0

    one_minus_beta: str = "runtime"  # 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    # learning rates of panels (a), (b), (c)
    panel_h: tuple = (5.4946134739e-7, 5.579260172307548e-7, 6.043069398690025e-7)
    circles: tuple = ("D_0003", "A_0009")  # compute_primary_circles files of panels (b) and (c)
    # start (0.2756, -0.3633, -0.2570), tol 1e-12, each solve from the previous one
    orbit: PrimaryOrbitOptions = PrimaryOrbitOptions()
    # bracket (5.494, 5.58) x 1e-7, xtol 1e-13, every solve from the start
    crossing: PrimaryCrossingOptions = PrimaryCrossingOptions()
    defect_phases: int = 512  # caption defect at the phases 2 pi (j + defect_offset)/defect_phases
    defect_offset: float = 0.213
    curve_phases: int = 2048  # plotted phases per circle
    figsize: tuple = (6.9, 2.5)
    margins: tuple = (0.09, 0.99, 0.88, 0.2, 0.08)  # subplots_adjust left, right, top, bottom, wspace
    cross_size: float = 27.0  # scatter size of the period-two node crosses
    colors: tuple = ("#0072B2", "#D55E00", "#222222")  # K1, K2, period-two nodes
    line_widths: tuple = (1.0, 1.0, 0.4)  # circle curves, cross strokes, grid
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
    """Solve the period-two orbits and h_c, load the two circles, draw Figure 4 and run the checks."""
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

    panel = reference["panel_h"]
    ctx.check(check_equal("panel h", list(options.panel_h), panel["values"], panel["source"]),
              check_equal("orbit initial guess", list(options.orbit.x0), reference["orbit_x0"]["value"],
                          reference["orbit_x0"]["source"]))
    for h, printed in zip(options.panel_h, panel["caption"]):
        ctx.check(check_rounds_to(f"caption h = {printed}e-7", h * 1e7, printed, CAPTION))
    for h, printed in zip(options.panel_h[:2], panel["text"]):
        ctx.check(check_rounds_to(f"text h = {printed}", h, printed, SECTION))

    # Period-two nodes and their multipliers at the panel values of h.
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

    # The crossing h_c.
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

    # The circles of panels (b) and (c).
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
    """Bracket (h_low, h_high) of the h_c root, in units of h."""
    return tuple(z * options.crossing.scale for z in options.crossing.bracket)


def _exchange_defect(pair, spec, options):
    """Caption defect at t_j = 2 pi (j + offset)/n."""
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
