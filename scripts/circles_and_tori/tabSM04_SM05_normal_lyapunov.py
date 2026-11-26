"""Tables SM4 and SM5, normal Lyapunov exponent checks.

Reports the interpolation and QR windows and derives the ranges of leading weighted and ordinary estimates from the regenerated common-parameter trials, per P = G².

The upstream trials discard 100,000 P returns and measure 10^6 and 10^7 returns (the default Options of
compute_circles_h1p0514 and compute_tori_h1p0514, checked bit for bit against the saved 10^7-iteration runs there). The printed range
endpoints of Table SM5 are rounded to nearest, so they are compared with round-half-even rounding
(reference/printed_values/tabSM04_SM05_normal_lyapunov.json ``paper``).
Evidence: REPRODUCIBLE_FLOATING_POINT finite-horizon estimates; signs are numerical diagnostics.
"""

from decimal import Decimal, ROUND_HALF_EVEN
import json

from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_equal
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'tabSM04_SM05_normal_lyapunov'
TITLE = 'Tables SM4 and SM5, normal Lyapunov exponent checks'
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/normal_rates.json",
    "outputs/compute_tori_h1p0514/data/normal_rates.json",
)
OUTPUTS = (
    "outputs/tabSM04_SM05_normal_lyapunov/data/normal_lyapunov_ranges.json",
)
PAPER_FIGURES = {}
Options = BaseOptions

def run(options=None):
    """Aggregate two QR columns for C0 and one for each phase-zero torus."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    circles = json.loads(ctx.input("outputs/compute_circles_h1p0514/data/normal_rates.json").read_text())
    tori = json.loads(ctx.input("outputs/compute_tori_h1p0514/data/normal_rates.json").read_text())
    circle = next(row for row in circles["rows"] if row["label"] == "C0")
    trials = {"C0": circle["trials"], **{key: value["base"]["rows"] for key, value in tori.items()}}
    grids = {"C0": [circle["trials"][0]["cocycle_grid"]],
             **{key: value["base"]["grid"] for key, value in tori.items()}}
    rows = {}
    for name, values in trials.items():
        rank = 2 if name == "C0" else 1
        weighted = [rate for row in values for rate in row["weighted"][:rank]]
        ordinary = [rate for row in values for rate in row["ordinary"][:rank]]
        row = {"grid": grids[name], "discarded": values[0]["pull"],
               "measured": sorted({item["horizon"] for item in values}),
               "weighted": [min(weighted), max(weighted)], "ordinary": [min(ordinary), max(ordinary)]}
        rows[name] = row
        if ctx.options.quick:
            continue
        ref = ctx.reference()["paper"][name]
        for field in ("grid", "discarded", "measured"):
            ctx.check(check_equal(f"{name}: {field}", row[field], ref[field], "Table SM4"))
        for field in ("weighted", "ordinary"):
            for endpoint, actual, expected in zip(("min", "max"), row[field], ref[field], strict=True):
                decimal = Decimal(expected)
                rounded = Decimal(str(actual * 1e6)).quantize(decimal, rounding=ROUND_HALF_EVEN)
                ctx.check(check_equal(f"{name}: {field} {endpoint} (10^-6 per P)",
                                      str(rounded), expected, "Table SM5"))
    ctx.save_json("normal_lyapunov_ranges.json", rows)
    return ctx.finish(model_binding(a_sym_spec(model), model))
