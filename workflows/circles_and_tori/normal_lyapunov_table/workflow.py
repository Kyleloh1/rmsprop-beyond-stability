"""Tables SM4 and SM5, normal Lyapunov exponent checks.

Reports the interpolation and QR windows and derives the ranges of leading weighted and ordinary estimates from the regenerated common-parameter trials, per P = G².

Manuscript version (``paper``, SIADS revision of 2026-11-24): the upstream trials discard 100,000 P returns and
measure 10^6 and 10^7 returns (circles_h1p0514 and tori_h1p0514 PAPER_OPTIONS, checked bit for bit against the saved 10^7-iteration runs
there). The printed range endpoints of Table SM5 are rounded to nearest, so they are compared with round-half-even
rounding (reference_values.json ``paper``); other versions keep the outward rounding of the earlier tables.
Evidence: REPRODUCIBLE_FLOATING_POINT finite-horizon estimates; signs are numerical diagnostics.
"""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
import json

import numpy as np

from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'normal_lyapunov_table'
TITLE = 'Tables SM4 and SM5, normal Lyapunov exponent checks'
REQUIRES = ('circles_h1p0514', 'tori_h1p0514')
PAPER_FIGURES = {}
PAPER_OPTIONS = {}
Options = BaseOptions

def run(options=None):
    """Aggregate two QR columns for C0 and one for each phase-zero torus."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options())
    model = load_exact_model(ctx.exact_model_path())
    circles = json.loads((ctx.upstream("circles_h1p0514") / "data/normal_rates.json").read_text())
    tori = json.loads((ctx.upstream("tori_h1p0514") / "data/normal_rates.json").read_text())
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
        paper = ctx.options.version == "paper"
        ref = ctx.reference()["paper"][name] if paper else ctx.reference()[name]
        roundings = (ROUND_HALF_EVEN, ROUND_HALF_EVEN) if paper else (ROUND_FLOOR, ROUND_CEILING)
        for field in ("grid", "discarded", "measured"):
            ctx.check(check_equal(f"{name}: {field}", row[field], ref[field], "Table SM4"))
        for field in ("weighted", "ordinary"):
            for endpoint, actual, expected, rounding in zip(
                    ("min", "max"), row[field], ref[field], roundings, strict=True):
                decimal = Decimal(expected)
                rounded = Decimal(str(actual * 1e6)).quantize(decimal, rounding=rounding)
                ctx.check(check_equal(f"{name}: {field} {endpoint} (10^-6 per P)",
                                      str(rounded), expected, "Table SM5"))
    ctx.save_json("normal_lyapunov_ranges.json", rows)
    return ctx.finish(model_binding(a_sym_spec(model), model))
