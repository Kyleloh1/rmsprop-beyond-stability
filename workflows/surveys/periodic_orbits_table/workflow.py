"""Supplement Table SM6: higher-period orbits refined by multiple shooting (Section SM3.7).

Paper
-----
supplement.tex, Section SM3.7 (``sec:higher-period-motion``), Table SM6
(``tab:survey-periodic-shooting``): six periodic orbits, three of RMSProp at
the magenta samples of Figure 10 (periods 108, 214, 1,814), one more of
RMSProp (4,706) and two of Adam (6,455 and 7,077), each with the residual
norm ||R_p||_inf of eq:multiple-shooting-residual after refinement.

Computation
-----------
For each row (``Options.orbits``: survey grid cell, map, h, beta or beta1,
period p, burn):

1. Seed (``diagnostics.shooting.forward_seed``): the p consecutive states after
   ``burn`` steps of G (RMSProp, A_sym, eps = 1e-7, 1-beta at run time) or
   G_{beta1} (Adam, beta2 = 0.98) from the survey start
   X = (0.3, 0.4, -0.3), W = (0.2, 0.2, 0.2), M = 0, FMA-free kernels.
2. Newton refinement of all p states on the cyclic multiple-shooting
   equations (``diagnostics.shooting.refine_cycle``), at least one correction.
3. Residual ||R_p||_inf of the refined cycle, and the lag-d separations S_d of
   the refined cycle for every proper divisor d of p.
4. Identity with the private refined cycles: cycle means of W and maxima of
   |X| (invariant under phase shifts and under (X, M, W) -> (-X, -M, W)).

The 7,077-cycle reached from the survey start is the mirror image
(X, M) -> (-X, -M) of the private one; both are cycles of the same map by its
odd symmetry, and the compared statistics are symmetric.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/periodic_orbits.npz   refined states '<id>' (p, 6) or (p, 9), seeds '<id>_seed'
data/table_sm6.csv         id, map, h, parameter, period, burn, residual, seed closure,
                           largest correction, smallest divisor separation
data/table_sm6.tex         the table body in the layout of supplement Table SM6
data/shooting_summary.json residual histories and divisor separations

Legacy source
-------------
a_current_draft_paper/reports/atlas_sync_2026-10-13_1858_EDT/check_multiple_shooting.py
(seeds from decimal cycles that are no longer in the project tree; recomputed here).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.shooting import ShootingOptions, forward_seed, refine_cycle
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import AdamAtlasOptions
from rmsprop_dynamics.kernels.atlases import h_beta_grid
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import RMSPropMapSpec, a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "periodic_orbits_table"
TITLE = "Table SM6: higher-period orbits refined by multiple shooting"
REQUIRES = ()
PAPER_FIGURES = {}
# Options of the submitted manuscript's version (``reproduce.py run``).
PAPER_OPTIONS = {}

ORBITS = (
    ("R-29376", "rmsprop", 2.652604166666667e-6, 0.93031875, 108, 400_000),
    ("R-29375", "rmsprop", 2.6375e-6, 0.93031875, 214, 400_000),
    ("R-29346", "rmsprop", 2.199479166666667e-6, 0.93031875, 1814, 400_000),
    ("R-29523", "rmsprop", 1.92e-6, 0.9365625000000001, 4706, 10_000_000),
    ("A-17042", "adam", 1.3432291666666668e-6, 0.435, 6455, 10_000_000),
    ("A-25672", "adam", 2.150520833333333e-6, 0.655, 7077, 10_000_000),
)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Table SM6 workflow.

    Fields
    ------
    orbits     ((id, map, h, parameter, period, burn), ...): the six rows; h and the
               parameter are the binary64 values of the survey grid cells; burn is the
               number of discarded G steps before the seed (400,000 for the three
               survey samples, 10,000,000 for the others, whose transients are longer)
    shooting   ShootingOptions (at least one Newton correction, at most 6, stop at 2e-15)
    quick_rows number of rows in quick mode (2: periods 108 and 214)
    """

    orbits: tuple = ORBITS
    shooting: ShootingOptions = ShootingOptions()
    quick_rows: int = 2

    def __post_init__(self):
        super().__post_init__()
        require(len(self.orbits) >= 1 and all(len(o) == 6 and o[1] in ("rmsprop", "adam") and o[2] > 0
                                              and 0 <= o[3] < 1 and o[4] >= 1 and o[5] >= 0 for o in self.orbits),
                "rmsprop_dynamics:tabSM6:BadOrbits", "orbits must be (id, 'rmsprop'|'adam', h, parameter, period, burn)")
        require(1 <= self.quick_rows <= len(self.orbits), "rmsprop_dynamics:tabSM6:BadQuick", "quick_rows")


def format_error(value):
    """LaTeX scientific notation with two decimals, as in Table SM6.

    Inputs: value (float).
    Outputs: str such as '$6.66\\times10^{-16}$'.
    """
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def run(options=None):
    """Seed, refine and check the six higher-period orbits; write Table SM6."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    reference = ctx.reference()
    printed = {row["id"]: row for row in reference["printed"]["rows"]}
    source = reference["printed"]["source"]
    model = load_exact_model(ctx.exact_model_path())
    adam_spec = adam_sym_spec(model)
    _cell_checks(ctx, options, reference)
    paper = options.version == "paper"
    rows = tuple(row for row in options.orbits if not paper or row[0] != "R-29375")
    if options.quick:
        rows = rows[:options.quick_rows]
    arrays, table, summary = {}, [], {}
    for name, kind, h, parameter, period, burn in rows:
        row = printed[name]
        printed_error = ({"R-29376": "5.55e-16", "A-17042": "8.88e-16"}.get(name, row["error"])
                         if paper else row["error"])
        spec = RMSPropMapSpec(a=model.a, beta=parameter, epsilon=model.epsilon, label="A_sym") \
            if kind == "rmsprop" else adam_spec
        if paper:
            start = PAPER_START_Z0 if kind == "rmsprop" else PAPER_ADAM_START
            tail = forward_seed(model.a, h, parameter, 12_256, burn, kind, epsilon=model.epsilon, start=start)
            first_lag = _return_lag(tail)
            ctx.check(check_equal(f"{name}: first return lag in the zero-memory tail", first_lag, period, "Table SM6"))
            seed = tail[-period:]
        else:
            seed = forward_seed(model.a, h, parameter, period, burn, kind, epsilon=model.epsilon)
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
                        note=f"printed {printed_error}; computed {result.residual:.3g}"),
            check_bound(f"{name}: smallest separation over the proper divisors of p", smallest,
                        reference["divisor_separation_lower"]["source"],
                        lower=reference["divisor_separation_lower"]["value"], mode="tolerance",
                        note=f"{len(result.divisors)} divisors; smallest at d = {table[-1]['argmin_divisor']}"),
            check_bound(f"{name}: Newton correction from the forward seed", result.max_correction,
                        reference["seed_correction_bound"]["source"],
                        upper=reference["seed_correction_bound"]["value"], mode="tolerance"),
            info(f"{name}: residual history (seed closure, then after each correction)",
                 [float(f"{v:.3g}") for v in result.history]))
        private = reference["private_orbits"][name]
        tolerance = reference["private_orbits"]["tolerance"]
        ctx.check(check_close(f"{name}: cycle mean of W vs the private refined cycle", summary[name]["w_mean"],
                              private["w_mean"], reference["private_orbits"]["source"], atol=tolerance,
                              mode="tolerance"),
                  check_close(f"{name}: max |X_i| vs the private refined cycle", summary[name]["x_absmax"],
                              private["x_absmax"], reference["private_orbits"]["source"], atol=tolerance,
                              mode="tolerance"))
    if paper and not options.quick:
        name, kind, h, parameter, _, _ = next(row for row in ORBITS if row[0] == "R-29375")
        tail = forward_seed(model.a, h, parameter, 12_256, 10_000_000, kind,
                            epsilon=model.epsilon, start=PAPER_START_Z0)
        ctx.check(check_true("Former period-214 cell has no lag match through 12000", _return_lag(tail) is None,
                             "Zero-memory follow-up"))
    ctx.save_npz("periodic_orbits.npz", **arrays)
    _write_table(ctx, table)
    ctx.save_json("shooting_summary.json", dict(evidence="REPRODUCIBLE_FLOATING_POINT", rows=table,
                                                details=summary, time_unit="G step (G_beta1 step for Adam)",
                                                residual="||R_p||_inf, supplement eq:multiple-shooting-residual"))
    ctx.note(residuals={r["id"]: r["residual"] for r in table},
             min_divisor_separation={r["id"]: r["min_divisor_separation"] for r in table})
    return ctx.finish(model_binding(a_sym_spec(model, "runtime"), model))


def _return_lag(tail):
    """Smallest lag matching the last 256 states of the survey follow-up."""
    scale = max(1., np.max(np.abs(tail)))
    candidates = np.flatnonzero(np.max(np.abs(tail[-1] - tail[-12001:-1][::-1]), axis=1) < 1e-6 * scale) + 1
    for lag in candidates:
        if np.max(np.abs(tail[-256:] - tail[-256-lag:-lag])) < 1e-6 * scale:
            return int(lag)
    return None


def _cell_checks(ctx, options, reference):
    """The (h, parameter) of every row equal the survey grid cell named by its identifier."""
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
