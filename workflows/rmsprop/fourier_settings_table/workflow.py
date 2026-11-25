"""Table SM1, Fourier grids and invariance errors.

Assembles grid sizes and fresh one-step invariance checks from the shared circle and torus solvers. The residuals are compared at the order and scale of the published values because the fresh Newton centers and floating-point rounding can change the maximum at the last digits.
"""

import json

import numpy as np

from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'fourier_settings_table'
TITLE = 'Table SM1, Fourier grids and invariance errors'
REQUIRES = ('circles_h10514', 'tori_h10514')
PAPER_FIGURES = {}
PAPER_OPTIONS = {}
Options = BaseOptions
FROZEN = "paper_2026_11/"

def run(options=None):
    """Record the grids and off-grid defects and compare them with Table SM1."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options())
    model = load_exact_model(ctx.exact_model_path())
    source = "Table SM1"
    circles = ctx.upstream("circles_h10514")
    tori = ctx.upstream("tori_h10514")
    inv = json.loads((circles / "data/invariance.json").read_text())
    quality = json.loads((tori / "data/quality.json").read_text())
    rows = {row["label"]: {"grid": [row["nodes"]], "error": row["on_grid_quality"]["offgrid"]}
            for row in inv["rows"]}
    rows.update({name: {"grid": rec["corrected"]["shape"], "error": rec["corrected"]["offgrid"]}
                 for name, rec in quality.items()})
    for name, reference in ctx.reference().items():
        row = rows[name]
        row["newton_tolerance"] = (inv["newton_tolerance"] if name in {r["label"] for r in inv["rows"]}
                                   else quality[name]["newton_tolerance"])
        ctx.check(check_equal(f"{name}: Newton tolerance", row["newton_tolerance"],
                              2e-11 if len(reference["grid"]) == 1 else 1e-12, source))
        if not ctx.options.quick:
            ctx.check(check_equal(f"{name}: grid", row["grid"], reference["grid"], source),
                      check_bound(f"{name}: reconstructed off-grid defect", row["error"], source,
                                  upper=2 * reference["error"],
                                  note="Fresh center; compare residual scale at numerical precision."))
    ctx.save_json("fourier_settings.json", rows)
    return ctx.finish(model_binding(a_sym_spec(model), model))
