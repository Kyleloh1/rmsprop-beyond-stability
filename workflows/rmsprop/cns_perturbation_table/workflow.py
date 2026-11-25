"""Table SM8, distances from the 32-fold circle.

Replays the printed summaries from the 131,072-node reprojection of the selected starts and the separate normal Lyapunov checks. All iteration counts and normal rates refer to P = G².
"""

import json

import numpy as np

from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'cns_perturbation_table'
TITLE = 'Table SM8, distances from the 32-fold circle'
REQUIRES = ()
PAPER_FIGURES = {}
PAPER_OPTIONS = {}
Options = BaseOptions
FROZEN = "paper_2026_11/"

def run(options=None):
    """Compute the bounds and transient from the archived per-start distances."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options())
    model = load_exact_model(ctx.exact_model_path())
    meta = json.loads(ctx.frozen(FROZEN + "cns_perturbation.json").read_text())
    rows = []
    with np.load(ctx.frozen(FROZEN + "A_sym_CNS_x32_local_visibility_multiphase.npz")) as data:
        for i, side in enumerate(("low", "high")):
            mask = [row["amplitude"] == 1e-7 for row in meta["starts"][i]]
            distance = data[f"{side}_{meta['grid']}_distance"][:, mask]
            ctx.check(check_equal(f"{side}: selected starts", distance.shape[1], 16, "Table SM8"),
                      check_equal(f"{side}: stored checkpoints", distance.shape[0], len(meta["iterations"]),
                                  "Projection record"))
            rows.append({
                "h": meta["h"][i],
                "leading_per_P": meta["rates_per_P"][i][0],
                "checkpoints": [{"iterations_P": n, "min": float(values.min()),
                                 "median": float(np.median(values)), "max": float(values.max())}
                                for n, values in zip(meta["iterations"], distance)],
            })
    low, high = rows
    checks = (
        ("Leading normal estimate, low h", low["leading_per_P"], "-6.95e-4"),
        ("Leading normal estimate, high h", high["leading_per_P"], "+4.98e-4"),
        ("Maximum distance after 4096 P, low h", low["checkpoints"][1]["max"], "4.4e-6"),
        ("Maximum distance after 16384 P, low h", low["checkpoints"][-1]["max"], "5.45e-9"),
        ("Minimum distance after 16384 P, high h", high["checkpoints"][-1]["min"], "3.0e-6"),
        ("Maximum distance after 16384 P, high h", high["checkpoints"][-1]["max"], "4.7e-5"),
    )
    for label, actual, printed in checks:
        ctx.check(check_rounds_to(label, actual, printed, "Table SM8 and its discussion"))
    ctx.save_json("selected_perturbations.json", rows)
    return ctx.finish(model_binding(a_sym_spec(model), model))
