"""Table SM1: Fourier grids and invariance errors of the shared circles and tori.

Records the grid sizes and the off-grid invariance errors from the circle and torus solvers. Each error is
compared with its printed value at that value's scale (below twice the printed value), since rounding in
the Newton solution changes the maximum in its last digits.
"""

import json


from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = 'tabSM01_fourier_settings'
TITLE = 'Table SM1, Fourier grids and invariance errors'
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/invariance.json",
    "outputs/compute_tori_h1p0514/data/quality.json",
)
OUTPUTS = (
    "outputs/tabSM01_fourier_settings/data/fourier_settings.json",
)
PAPER_FIGURES = {}
Options = BaseOptions

def run(options=None):
    """Collect the grids, Newton tolerances and off-grid defects of the circles and tori and check Table SM1.

    Writes fourier_settings.json and returns the ``ScriptResult``. A quick run compares only the tolerances.
    """
    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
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
                                  note="compared at the scale of the printed value"))
    ctx.save_json("fourier_settings.json", rows)
    return ctx.finish(model_binding(model_spec(model), model))
