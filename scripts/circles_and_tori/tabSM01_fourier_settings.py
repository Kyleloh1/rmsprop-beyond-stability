"""Table SM1, Fourier grids and invariance errors.

Assembles grid sizes and fresh one-step invariance checks from the shared circle and torus solvers. The residuals are compared at the order and scale of the published values because the fresh Newton centers and floating-point rounding can change the maximum at the last digits.
"""

import json

import numpy as np

from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'tabSM01_fourier_settings'
TITLE = 'Table SM1, Fourier grids and invariance errors'
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/invariance.json",
    "outputs/compute_tori_h1p0514/data/quality.json",
)
OUTPUTS = (
    "outputs/tabSM01_fourier_settings/data/fourier_settings.json",
)
PAPER_FIGURES = {}
Options = BaseOptions

def run(options=None):
    """Record the grids and off-grid defects and compare them with Table SM1."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    source = "Table SM1"
    inv = json.loads(ctx.input("outputs/compute_circles_h1p0514/data/invariance.json").read_text())
    quality = json.loads(ctx.input("outputs/compute_tori_h1p0514/data/quality.json").read_text())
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
