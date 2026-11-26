"""Table SM8, distances from the 32-fold circle.

Replays the printed summaries from the 131,072-node reprojection of the
selected starts and the separate normal Lyapunov checks. All iteration counts
and normal rates refer to P = G².

Conventions
-----------
Learning rates in units of 10^-6; normal Lyapunov estimates per return
P = G o G; distances are full-state distances to the 32-fold circle on its
131,072-node reprojection grid (Section SM2). The distances always come from
``routes_to_chaos/A_sym_CNS_x32_local_visibility_multiphase.npz``. The leading
normal estimates are the trials with 100,000 discarded and 10^7 measured P
(q = 32 rows of ``routes_to_chaos/cns_brackets_10m.json``), as stated in the
Table SM8 caption. The trial layout is read from
``routes_to_chaos/cns_perturbation.json``.

Arithmetic
----------
Replay only: saved binary64 distances and estimates are summarized (min,
median, max) and rounded to the printed digits.

Not claimed
-----------
Floating-point only; no interval enclosure. The sign of a finite-horizon
normal estimate and the observed approach or departure of perturbed starts
are NUMERICAL_DIAGNOSTIC evidence, not a validated stability or bifurcation
statement.
"""

import json

import numpy as np

from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_equal, check_rounds_to, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'tabSM08_cns_perturbation'
TITLE = 'Table SM8, distances from the 32-fold circle'
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "inputs/frozen/routes_to_chaos/A_sym_CNS_x32_local_visibility_multiphase.npz",
    "inputs/frozen/routes_to_chaos/cns_brackets_10m.json",
    "inputs/frozen/routes_to_chaos/cns_perturbation.json",
)
OUTPUTS = (
    "outputs/tabSM08_cns_perturbation/data/selected_perturbations.json",
)
PAPER_FIGURES = {}


Options = BaseOptions


def run(options=None):
    """Compute the bounds and transient from the archived per-start distances.

    Inputs
    ------
    options : Options (default Options())

    Outputs
    -------
    WorkflowResult; data/selected_perturbations.json holds, for each h, the
    leading normal estimates and the distance summaries at each checkpoint.
    """
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    ref = ctx.reference()
    meta = json.loads(ctx.frozen("routes_to_chaos/cns_perturbation.json").read_text())
    leading = _long_window_leading(ctx, ref["long_window"], meta["h"])
    rows = []
    with np.load(ctx.frozen("routes_to_chaos/A_sym_CNS_x32_local_visibility_multiphase.npz")) as data:
        for i, side in enumerate(("low", "high")):
            mask = [row["amplitude"] == 1e-7 for row in meta["starts"][i]]
            distance = data[f"{side}_{meta['grid']}_distance"][:, mask]
            ctx.check(check_equal(f"{side}: selected starts", distance.shape[1], ref["starts"], "Table SM8"),
                      check_equal(f"{side}: stored checkpoints", distance.shape[0], len(meta["iterations"]),
                                  "Projection record"))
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
    return ctx.finish(model_binding(a_sym_spec(model), model))


def _long_window_leading(ctx, ref, table_h):
    record = json.loads(ctx.frozen("routes_to_chaos/cns_brackets_10m.json").read_text())
    leading = []
    for side, h in zip(("low", "high"), table_h, strict=True):
        trials = [row for row in record["rows"] if row["q"] == 32 and row["side"] == side]
        final = [next(r for r in row["rows"] if r["horizon"] == ref["horizon_P"]) for row in trials]
        ctx.check(check_equal(f"q=32, {side}: saved trials", len(trials), ref["trials"], "Saved endpoint trials"),
                  check_equal(f"q=32, {side}: trial learning rates equal the Table SM8 row",
                              sorted({row["h"] for row in trials}), [h], "Table SM8 rows"),
                  check_equal(f"q=32, {side}: discarded and measured P",
                              sorted({(r["pull"], r["horizon"]) for r in final}),
                              [(ref["pull_P"], ref["horizon_P"])], "Table SM8 caption"))
        leading.append([r["weighted"][0] for r in final])
    return leading
