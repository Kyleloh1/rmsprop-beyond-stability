"""Table SM7, C2 doublings.

Replays the local linear fits of the parent and daughter leading normal estimates from the carried C2 sweeps. The late events use the recorded fine-grid estimates.
"""

import json

import numpy as np

from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'c2_doubling_route'
TITLE = 'Table SM7, C2 doublings'
REQUIRES = ()
PAPER_FIGURES = {}
PAPER_OPTIONS = {}
Options = BaseOptions
FROZEN = "paper_2026_11/"

def run(options=None):
    """Recompute the sign-change fits and summarize the observed doubling sequence."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options())
    model = load_exact_model(ctx.exact_model_path())
    events = json.loads(ctx.frozen(FROZEN + "c2_doublings.json").read_text())
    ctx.check(check_equal("Number of candidate doublings", len(events), 7, "Table SM7"))
    rates = []
    for index, event in enumerate(events, 1):
        for branch in ("parent", "daughter"):
            if f"{branch}_zero" not in event:
                continue
            slope, intercept = np.polyfit(event[f"{branch}_h"], event[f"{branch}_l2"], 1)
            ctx.check(check_bound(f"Doubling {index}, {branch} root deviation",
                                  abs(-intercept / slope - event[f"{branch}_zero"]),
                                  "Archived linear regression", upper=3e-8))
        rates.append(event["h_doubling"])
    ctx.check(check_true("Ordered estimates", np.all(np.diff(rates) > 0), "Table SM7"),
              check_rounds_to("Final doubling", rates[-1], "1.0530926", "Table SM7"))
    onset = json.loads(ctx.frozen(FROZEN + "c2_onset.json").read_text())
    bracket = onset["first_bracket_h"]
    normal_rates = onset["first_bracket_rate_per_P"]
    first = float(np.interp(0, normal_rates, bracket))
    passed = np.all(np.asarray(onset["onset_rates_per_P"]) > 2e-5, axis=1)
    first_chaotic = float(np.asarray(onset["onset_h"])[passed].min())
    persistence = np.asarray(onset["persistence_rates_per_P"])
    ctx.check(check_true("Leading normal sign change on the first bracket",
                         normal_rates[0] < 0 < normal_rates[1], "SM4.2"),
              check_rounds_to("First crossing from Newton-circle replay", first, "1.0516963", "Table SM7"),
              check_rounds_to("First qualifying finite-window row (h/10^-6)",
                              first_chaotic * 1e6, "1.0530929", "Table SM7"),
              check_equal("Long runs at nine h with six starts each", persistence.shape[0], 54, "SM4.2"),
              check_equal("Measured P returns per long run", persistence.shape[1] * onset["persistence_window_P"],
                          200000000, "SM4.2"),
              check_true("All long-window leading estimates positive", np.all(persistence > 0), "SM4.2"))
    ctx.note(first_crossing_scaled=first, first_qualifying_h=first_chaotic)
    ctx.save_json("c2_doublings.json", {"unit": "h / 10^-6", "events": events,
                  "successive_spacing_ratios": (np.diff(rates)[:-1] / np.diff(rates)[1:]).tolist()})
    return ctx.finish(model_binding(a_sym_spec(model), model))
