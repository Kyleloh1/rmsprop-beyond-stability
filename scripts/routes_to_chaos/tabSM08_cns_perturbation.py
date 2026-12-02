"""Table SM8: distances of perturbed starts from the 32-fold circle.

Summarizes (min, median, max, rounded to the printed digits) the saved full-state distances of the selected
starts to the 32-fold circle on its 131,072-node reprojection grid, and the leading normal estimates of the
q = 32 trials (100,000 P returns discarded, 10^7 measured). Iteration counts and normal rates are per
P = G^2 return; learning rates are in units of 1e-6.
"""

import json

import numpy as np

from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_equal, check_rounds_to, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = 'tabSM08_cns_perturbation'
TITLE = 'Table SM8, distances from the 32-fold circle'
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "inputs/saved/routes_to_chaos/CNS_x32_local_visibility_multiphase.npz",
    "inputs/saved/routes_to_chaos/cns_brackets_10m.json",
    "inputs/saved/routes_to_chaos/cns_perturbation.json",
)
OUTPUTS = (
    "outputs/tabSM08_cns_perturbation/data/selected_perturbations.json",
)
PAPER_FIGURES = {}


Options = BaseOptions


def run(options=None):
    """Summarize the saved distances of perturbed starts from the 32-fold circle and check them against Table SM8.

    For each of the two learning rates, the starts with amplitude 1e-7 give the minimum, median and
    maximum distance after each number of P returns. Writes selected_perturbations.json.
    """
    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    ref = ctx.reference()
    meta = json.loads(ctx.saved("routes_to_chaos/cns_perturbation.json").read_text())
    leading = _long_window_leading(ctx, ref["long_window"], meta["h"])
    rows = []
    with np.load(ctx.saved("routes_to_chaos/CNS_x32_local_visibility_multiphase.npz")) as data:
        for i, side in enumerate(("low", "high")):
            mask = [row["amplitude"] == 1e-7 for row in meta["starts"][i]]
            distance = data[f"{side}_{meta['grid']}_distance"][:, mask]
            ctx.check(check_equal(f"{side}: selected starts", distance.shape[1], ref["starts"], "Table SM8"),
                      check_equal(f"{side}: stored checkpoints", distance.shape[0], len(meta["iterations"]),
                                  "inputs/saved/routes_to_chaos/cns_perturbation.json"))
            rows.append({
                "h": meta["h"][i],
                "leading_per_P": leading[i][0],
                "leading_per_P_all_trials": list(leading[i]),
                "checkpoints": [{"iterations_P": n, "min": float(values.min()),
                                 "median": float(np.median(values)), "max": float(values.max())}
                                for n, values in zip(meta["iterations"], distance)],
            })
    low, high = rows
    ctx.check(check_equal("Final checkpoint (P)", low["checkpoints"][-1]["iterations_P"], ref["iterations_P"],
                          "Table SM8"))
    for (side, row), printed in zip((("low h", low), ("high h", high)), ref["leading"], strict=True):
        for k, value in enumerate(row["leading_per_P_all_trials"]):
            ctx.check(check_rounds_to(f"Leading normal estimate, {side}, trial {k + 1}", value, printed, "Table SM8"))
    checks = [
        ("Maximum distance after 16384 P, low h", low["checkpoints"][-1]["max"], ref["final_low_max"]),
        ("Minimum distance after 16384 P, high h", high["checkpoints"][-1]["min"], ref["final_high_range"][0]),
        ("Maximum distance after 16384 P, high h", high["checkpoints"][-1]["max"], ref["final_high_range"][1]),
    ]
    ctx.check(info("Maximum distance after 4096 P, low h (not printed)", low["checkpoints"][1]["max"]))
    for label, actual, printed in checks:
        ctx.check(check_rounds_to(label, actual, printed, "Table SM8 and its discussion"))
    ctx.save_json("selected_perturbations.json", rows)
    return ctx.finish(model_binding(model_spec(model), model))


def _long_window_leading(ctx, ref, table_h):
    """Return the saved leading normal rates (per P, 10^7 returns) of the q = 32 circle at the two learning rates.

    The result is a list of two lists, one rate per trial; the number of trials, the learning rates ``table_h``
    and the window lengths are checked first.
    """
    record = json.loads(ctx.saved("routes_to_chaos/cns_brackets_10m.json").read_text())
    leading = []
    for side, h in zip(("low", "high"), table_h, strict=True):
        trials = [row for row in record["rows"] if row["q"] == 32 and row["side"] == side]
        final = [next(r for r in row["rows"] if r["horizon"] == ref["horizon_P"]) for row in trials]
        ctx.check(check_equal(f"q=32, {side}: saved trials", len(trials), ref["trials"],
                              "inputs/saved/routes_to_chaos/cns_brackets_10m.json"),
                  check_equal(f"q=32, {side}: trial learning rates equal the Table SM8 row",
                              sorted({row["h"] for row in trials}), [h], "Table SM8 rows"),
                  check_equal(f"q=32, {side}: discarded and measured P",
                              sorted({(r["pull"], r["horizon"]) for r in final}),
                              [(ref["pull_P"], ref["horizon_P"])], "Table SM8 caption"))
        leading.append([r["weighted"][0] for r in final])
    return leading
