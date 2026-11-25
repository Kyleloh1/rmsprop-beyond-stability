"""Tables SM4 and SM5, normal Lyapunov exponent checks.

Reports the interpolation and QR windows and derives the ranges of leading weighted and ordinary estimates from the regenerated common-parameter trials, per P = G².
"""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json

import numpy as np

from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'normal_lyapunov_table'
TITLE = 'Tables SM4 and SM5, normal Lyapunov exponent checks'
REQUIRES = ('circles_h10514', 'tori_h10514')
PAPER_FIGURES = {}
PAPER_OPTIONS = {}
Options = BaseOptions
FROZEN = "paper_2026_11/"

def run(options=None):
    """Aggregate two QR columns for C0 and one for each phase-zero torus."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options())
    model = load_exact_model(ctx.exact_model_path())
    circles = json.loads((ctx.upstream("circles_h10514") / "data/normal_rates.json").read_text())
    tori = json.loads((ctx.upstream("tori_h10514") / "data/normal_rates.json").read_text())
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
        ref = ctx.reference()[name]
        for field in ("grid", "discarded", "measured"):
            ctx.check(check_equal(f"{name}: {field}", row[field], ref[field], "Table SM4"))
        for field in ("weighted", "ordinary"):
            for endpoint, actual, expected, rounding in zip(
                    ("min", "max"), row[field], ref[field], (ROUND_FLOOR, ROUND_CEILING), strict=True):
                decimal = Decimal(expected)
                rounded = Decimal(str(actual * 1e6)).quantize(decimal, rounding=rounding)
                ctx.check(check_equal(f"{name}: {field} {endpoint} (10^-6 per P)",
                                      str(rounded), expected, "Table SM5"))
    ctx.save_json("normal_lyapunov_ranges.json", rows)
    return ctx.finish(model_binding(a_sym_spec(model), model))
