"""Table SM6: five higher-period orbits refined by multiple shooting (Section SM3.7).

Two RMSProp orbits at the samples marked by magenta rings in Figure 10 (periods 108 and 1,814), a third RMSProp orbit (4,706)
and two Adam orbits (6,455 and 7,077), all with the matrix A and eps = 1e-7. Each seed is taken from 12,256
consecutive states of G (1-beta at run time) or G_beta1 (beta2 = 0.98) after `burn` steps from
X = (0.3, 0.4, -0.3), M = W = 0. The smallest return lag (max-norm, tolerance 1e-6 max(1, max |z|)) must equal
the period p, and the final p states are refined by Newton on the cyclic multiple-shooting equations. The
neighbouring cell R-29375 of the period-108 row is not a table row; a full run checks that its orbit has no
return lag up to 12,000 after 10^7 steps.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.shooting import ShootingOptions, forward_seed, refine_cycle
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import AdamAtlasOptions
from rmsprop_dynamics.kernels.atlases import h_beta_grid
from rmsprop_dynamics.model.adam import adam_spec
from rmsprop_dynamics.model.spec import RMSPropMapSpec, model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "tabSM06_periodic_orbits"
TITLE = "Table SM6: higher-period orbits refined by multiple shooting"
INPUTS = (
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/tabSM06_periodic_orbits/data/periodic_orbits.npz",
    "outputs/tabSM06_periodic_orbits/data/shooting_summary.json",
    "outputs/tabSM06_periodic_orbits/data/table_sm6.csv",
    "outputs/tabSM06_periodic_orbits/data/table_sm6.tex",
)
PAPER_FIGURES = {}

# Survey cells (id, map, h, beta or beta1, period, burn), in table order with R-29375 second. h and the
# parameter are the binary64 values of the grid cells, and burn is the number of steps discarded before
# the seed. Period None marks a cell that is not a table row; it is followed for 10^7 steps and checked to
# have no return lag.
ORBITS = (
    ("R-29376", "rmsprop", 2.652604166666667e-6, 0.93031875, 108, 400_000),
    ("R-29375", "rmsprop", 2.6375e-6, 0.93031875, None, 10_000_000),
    ("R-29346", "rmsprop", 2.199479166666667e-6, 0.93031875, 1814, 400_000),
    ("R-29523", "rmsprop", 1.92e-6, 0.9365625000000001, 4706, 10_000_000),
    ("A-17042", "adam", 1.3432291666666668e-6, 0.435, 6455, 10_000_000),
    ("A-25672", "adam", 2.150520833333333e-6, 0.655, 7077, 10_000_000),
)
SEED_STATES = 12_256


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Table SM6: the orbits, the Newton iteration, and the number of rows in a quick run."""

    orbits: tuple = ORBITS  # survey cells, as in ORBITS
    shooting: ShootingOptions = ShootingOptions()  # at least one Newton correction, at most 6, stop at 2e-15
    quick_rows: int = 2  # table rows in quick mode (periods 108 and 1,814)

    def __post_init__(self):
        """Check the form of every orbit entry and that the number of quick rows is in range."""
        super().__post_init__()
        require(len(self.orbits) >= 1 and all(len(o) == 6 and o[1] in ("rmsprop", "adam") and o[2] > 0
                                              and 0 <= o[3] < 1 and (o[4] is None or o[4] >= 1) and o[5] >= 0
                                              for o in self.orbits),
                "rmsprop_dynamics:tabSM6:BadOrbits",
                "orbits must be (id, 'rmsprop'|'adam', h, parameter, period or None, burn)")
        require(1 <= self.quick_rows <= sum(o[4] is not None for o in self.orbits), "rmsprop_dynamics:tabSM6:BadQuick",
                "quick_rows")


def format_error(value):
    """LaTeX scientific notation with two decimals as in Table SM6, such as '$6.66\\times10^{-16}$'."""
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def run(options=None):
    """Find, refine and check the five periodic orbits of Table SM6 and write the table.

    For each orbit the return lag of the computed tail must equal the printed period p; the last p
    states are then refined by Newton's method on the multiple-shooting equations. The residual, the
    distance of the orbit from shorter periods (smallest separation over the proper divisors of p)
    and the Newton correction are checked. A full run also checks the cell R-29375, which has no
    return lag up to 12,000.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    reference = ctx.reference()
    printed = {row["id"]: row for row in reference["printed"]["rows"]}
    source = reference["printed"]["source"]
    model = load_exact_model(ctx.exact_model_path())
    adam_map_spec = adam_spec(model)
    _cell_checks(ctx, options, reference)
    rows = tuple(row for row in options.orbits if row[4] is not None)
    if options.quick:
        rows = rows[:options.quick_rows]
    arrays, table, summary = {}, [], {}
    for name, kind, h, parameter, period, burn in rows:
        row = printed[name]
        spec = RMSPropMapSpec(a=model.a, beta=parameter, epsilon=model.epsilon, label="A") \
            if kind == "rmsprop" else adam_map_spec
        tail = forward_seed(model.a, h, parameter, SEED_STATES, burn, kind, epsilon=model.epsilon,
                            start=_start(kind))
        first_lag = _return_lag(tail)
        ctx.check(check_equal(f"{name}: first return lag in the tail from the zero-memory start", first_lag, period, "Table SM6"))
        seed = tail[-period:]
        result = refine_cycle(seed, h, spec, None if kind == "rmsprop" else parameter, options.shooting)
        arrays[name] = result.states
        arrays[name + "_seed"] = seed
        smallest = min(result.separations)
        table.append(dict(id=name, map=row["map"], h=h, parameter=parameter, period=period, burn=burn,
                          residual=result.residual, seed_closure=result.history[0],
                          max_correction=result.max_correction, min_divisor_separation=smallest,
                          argmin_divisor=result.divisors[int(np.argmin(result.separations))]))
        summary[name] = dict(history=list(result.history), divisors=list(result.divisors),
                             separations=list(result.separations), w_mean=result.states[:, -3:].mean(0).tolist(),
                             x_absmax=np.abs(result.states[:, :3]).max(0).tolist())
        ctx.check(
            check_equal(f"{name}: map and period", [row["map"], result.period], [row["map"], row["period"]], source),
            check_rounds_to(f"{name}: h/1e-6", h * 1e6, row["h_1e6"], source),
            check_rounds_to(f"{name}: beta or beta1", parameter, row["parameter"], source),
            check_bound(f"{name}: ||R_p||_inf after refinement", result.residual,
                        source + "; bound: " + reference["residual_bound"]["source"],
                        upper=reference["residual_bound"]["value"], mode="tolerance",
                        note=f"printed {row['error']}; computed {result.residual:.3g}"),
            check_bound(f"{name}: smallest separation over the proper divisors of p", smallest,
                        reference["divisor_separation_lower"]["source"],
                        lower=reference["divisor_separation_lower"]["value"], mode="tolerance",
                        note=f"{len(result.divisors)} divisors; smallest at d = {table[-1]['argmin_divisor']}"),
            check_bound(f"{name}: Newton correction from the forward seed", result.max_correction,
                        reference["seed_correction_bound"]["source"],
                        upper=reference["seed_correction_bound"]["value"], mode="tolerance"),
            info(f"{name}: residual history (seed closure, then after each correction)",
                 [float(f"{v:.3g}") for v in result.history]))
    if not options.quick:
        for name, kind, h, parameter, period, burn in options.orbits:
            if period is None:
                tail = forward_seed(model.a, h, parameter, SEED_STATES, burn, kind, epsilon=model.epsilon,
                                    start=_start(kind))
                ctx.check(check_true(f"{name}: no return lag up to 12000", _return_lag(tail) is None,
                                     "Section SM3.7 (return-lag test up to 12,000)"))
    ctx.save_npz("periodic_orbits.npz", **arrays)
    _write_table(ctx, table)
    ctx.save_json("shooting_summary.json", dict(rows=table,
                                                details=summary, time_unit="G step (G_beta1 step for Adam)",
                                                residual="||R_p||_inf, supplement equation (SM5)"))
    ctx.note(residuals={r["id"]: r["residual"] for r in table},
             min_divisor_separation={r["id"]: r["min_divisor_separation"] for r in table})
    return ctx.finish(model_binding(model_spec(model, "runtime"), model))


def _start(kind):
    """Return the start state with zero memory for ``kind`` 'rmsprop' (6 entries) or 'adam' (9 entries)."""
    return PAPER_START_Z0 if kind == "rmsprop" else PAPER_ADAM_START


def _return_lag(tail):
    """Return the smallest lag (in steps of the map) at which the orbit recurs, or None if there is none up to 12,000.

    ``tail`` (n, d) holds consecutive states. A lag counts when the last state and the last 256
    states all agree with those ``lag`` steps earlier to 1e-6 times max(1, max |z|) in the max-norm.
    """
    scale = max(1., np.max(np.abs(tail)))
    candidates = np.flatnonzero(np.max(np.abs(tail[-1] - tail[-12001:-1][::-1]), axis=1) < 1e-6 * scale) + 1
    for lag in candidates:
        if np.max(np.abs(tail[-256:] - tail[-256-lag:-lag])) < 1e-6 * scale:
            return int(lag)
    return None


def _cell_checks(ctx, options, reference):
    """Check that h and the parameter of every row equal those of the survey grid cell named by its identifier."""
    _, _, cells = h_beta_grid()
    adam = AdamAtlasOptions()
    hs, betas = adam.h_grid(), adam.beta1_grid()
    source = reference["survey_cells"]["source"]
    for name, kind, h, parameter, _, _ in options.orbits:
        index = reference["survey_cells"][name]
        if kind == "rmsprop":
            expected = [float(cells[index, 0]), float(cells[index, 1])]
        else:
            expected = [float(hs[index % hs.size]), float(betas[index // hs.size])]
        ctx.check(check_equal(f"{name}: (h, parameter) equal the survey grid cell {index}", [h, parameter], expected,
                              source, mode="exact"))


def _write_table(ctx, table):
    """Write the rows ``table`` as table_sm6.csv (all quantities) and table_sm6.tex (the printed columns)."""
    lines = ["id,map,h,parameter,period,burn,residual,seed_closure,max_correction,min_divisor_separation,argmin_divisor"]
    tex = []
    for r in table:
        lines.append(",".join(str(r[k]) for k in ("id", "map", "h", "parameter", "period", "burn", "residual",
                                                   "seed_closure", "max_correction", "min_divisor_separation",
                                                   "argmin_divisor")))
        tex.append(f"{r['map']} & {r['h'] * 1e6:.9f} & {r['parameter']:.8f} & {r['period']:,} & "
                   f"{format_error(r['residual'])}\\\\")
    ctx.save_text("table_sm6.csv", "\n".join(lines) + "\n")
    ctx.save_text("table_sm6.tex", "\n".join(tex) + "\n")
