"""Table SM9: the last computed circles on the two saved autonomous-Adam continuation paths.

Reads the last pseudo-arclength sample of each path in inputs/saved/adam/adam_continuation.npz and
recomputes its spatial amplitude and its off-grid residual under P = G_beta1^2 with the matrix A. The
saved residuals are those of inputs/saved/adam/adam_terminations.json.
"""

import json

import numpy as np

from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.verification import check_bound, check_rounds_to
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = 'tabSM09_adam_last_circles'
TITLE = 'Table SM9, last computed Adam circle centers'
INPUTS = (
    "inputs/saved/adam/adam_continuation.npz",
    "inputs/saved/adam/adam_terminations.json",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/tabSM09_adam_last_circles/data/adam_last_circles.json",
)
PAPER_FIGURES = {}
Options = BaseOptions

def run(options=None):
    """Recompute the numbers of Table SM9 for the last circle of each of the two saved continuation paths.

    For each circle the learning rate, beta1, spatial amplitude and saved residual are compared with
    the printed row, and the recomputed residual must be at most twice the saved one. Writes
    adam_last_circles.json.
    """
    from rmsprop_dynamics.circles.adam_circle import offgrid_defect, spatial_amplitude
    from rmsprop_dynamics.model.adam import adam_spec

    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model)
    terminations = json.loads(ctx.saved("adam/adam_terminations.json").read_text())
    rows = []
    with np.load(ctx.saved("adam/adam_continuation.npz")) as data:
        for i, reference in enumerate(ctx.reference()):
            mb, width = terminations[i]["grid"]
            last = data[f"path_{i}"][-1]
            k = last[:-2].reshape(mb, width)
            delta, beta1 = last[-2:]
            h = float(data[f"h_{i}"])
            amplitude = spatial_amplitude(k)
            offgrid = offgrid_defect(k, delta, beta1, h, spec)
            row = dict(h=h, beta1=float(beta1), amplitude=amplitude, offgrid=offgrid,
                       saved_offgrid=terminations[i]["offgrid"])
            rows.append(row)
            ctx.check(check_rounds_to(f"Branch {i + 1}: learning rate", h * 1e7, reference["h"], "Table SM9"),
                      check_rounds_to(f"Branch {i + 1}: beta1", float(beta1), reference["beta1"], "Table SM9"),
                      check_rounds_to(f"Branch {i + 1}: spatial amplitude", amplitude, reference["amplitude"],
                                      "Table SM9"),
                      check_rounds_to(f"Branch {i + 1}: saved residual", terminations[i]["offgrid"],
                                      reference["offgrid"], "Table SM9"),
                      check_bound(f"Branch {i + 1}: recomputed off-grid residual", offgrid, "Table SM9",
                                  upper=2 * terminations[i]["offgrid"], note="at most twice the saved residual"))
    ctx.save_json("adam_last_circles.json", rows)
    return ctx.finish(model_binding(spec, model))
