"""Table SM7, primary-circle normal sign brackets and the first sign change.

Checks the sampled normal sign brackets of the second through sixth doubling
candidates of C_NS and the first sign change of
the leading normal Lyapunov exponent of C_NS. Estimates are per P = G².

Conventions
-----------
Learning rates are compared in units of 10^-6 with the strings printed in
Table SM7 and main Section 7. Normal Lyapunov estimates are per return
P = G o G and are the weighted spectra of the normal cocycle on the saved
Fourier circle pairs. The saved runs recompute every published endpoint
trial (same circle, phase, frame seed and cocycle grid) with a 100,000 P
pull and 10^7 measured P (``routes_to_chaos/cns_brackets_10m.json``), and
the first sign change from the stored C_NS circles plus Newton-corrected
secant refinements (``routes_to_chaos/cns_first_crossing_10m.json`` and
``cns_first_sampled_10m.json``).

Arithmetic
----------
Replay only: the saved binary64 estimates are read and compared. The secant
zero of the first sign change is recomputed from the saved bracket in the
operation order of the original script. A full run also projects a fresh
zero-memory trajectory at h = 1.001845e-6 (4096 P returns after the first
10,000,000) onto the saved circle C0 (binary64, FMA-free kernel).

Not claimed
-----------
Floating-point only; no interval enclosure. A sampled sign change of a
finite-horizon normal Lyapunov estimate is a NUMERICAL_DIAGNOSTIC for torus
doubling, not a validated bifurcation.
"""

import json

import numpy as np

from rmsprop_dynamics.circles.project import CircleProjector, ProjectionOptions
from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_close, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'tabSM07_cns_brackets'
TITLE = 'Table SM7, primary-circle normal sign brackets'
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "inputs/frozen/routes_to_chaos/c0_at_h1001845.npz",
    "inputs/frozen/routes_to_chaos/cns_brackets_10m.json",
    "inputs/frozen/routes_to_chaos/cns_first_crossing_10m.json",
    "inputs/frozen/routes_to_chaos/cns_first_sampled_10m.json",
)
OUTPUTS = (
    "outputs/tabSM07_cns_brackets/data/c0_zero_start.npz",
    "outputs/tabSM07_cns_brackets/data/first_sign_change.json",
    "outputs/tabSM07_cns_brackets/data/normal_sign_brackets.json",
)
PAPER_FIGURES = {}


Options = BaseOptions


def run(options=None):
    """Replay the saved sign brackets and, in a full run, the zero-start check.

    Inputs
    ------
    options : Options (default Options())

    Outputs
    -------
    WorkflowResult. data/normal_sign_brackets.json holds the endpoint records;
    data/first_sign_change.json holds the first C_NS
    sign change; a full run adds data/c0_zero_start.npz.
    """
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    ref = ctx.reference()
    _long_window_brackets(ctx, ref["long_window"])
    _long_window_first_sign_change(ctx, ref["long_window"])
    if not ctx.options.quick:
        h = 1.001845e-6
        window = TrajectoryWindowOptions(checkpoints=(10_000_000 + 4096,), window=4096, stride=1)
        samples = trajectory_windows(np.array([PAPER_START_Z0]), np.array([h]), model.a, window,
                                     threads=ctx.options.workers).samples[0, 0]
        with np.load(ctx.frozen("routes_to_chaos/c0_at_h1001845.npz")) as center:
            projector = CircleProjector(center["K1"], center["K2"], ProjectionOptions(grid=32768, newton_steps=8))
        distances = projector.project(samples).distance
        ctx.check(check_rounds_to("Zero-start median distance to C0", float(np.median(distances)),
                                  "5e-15", "Section SM4.2"))
        ctx.save_npz("c0_zero_start.npz", h=h, z0=PAPER_START_Z0, samples=samples, distance=distances)
    return ctx.finish(model_binding(a_sym_spec(model), model))


def _long_window_brackets(ctx, ref):
    record = json.loads(ctx.frozen("routes_to_chaos/cns_brackets_10m.json").read_text())
    horizon, pull = ref["horizon_P"], ref["pull_P"]
    source = "Saved endpoint trials, leading weighted normal estimate per P"
    summary = {}
    for q, printed in ref["brackets"].items():
        endpoints = []
        for side, text in zip(("low", "high"), printed, strict=True):
            trials = [row for row in record["rows"] if str(row["q"]) == q and row["side"] == side]
            ctx.check(check_true(f"q={q}, {side}: at least one saved trial", len(trials) > 0, source))
            if not trials:
                continue
            ctx.check(check_equal(f"q={q}, {side}: one learning rate across trials",
                                  len({row["h"] for row in trials}), 1, source))
            h = trials[0]["h"]
            ctx.check(check_rounds_to(f"q={q}, {side} endpoint (10^6 h)", h * 1e6, text, "Table SM7"))
            final = [next(r for r in row["rows"] if r["horizon"] == horizon) for row in trials]
            ctx.check(check_equal(f"q={q}, {side}: pull and measured P of every trial",
                                  sorted({(r["pull"], r["horizon"]) for r in final}), [(pull, horizon)],
                                  "Saved protocol: 100,000 discarded, 10^7 measured P"))
            endpoints.append(dict(side=side, h=h, leading_per_P=[r["weighted"][0] for r in final],
                                  trials=[dict(phase=row["phase"], frame_seed=row["seed"], grid=row["grid"])
                                          for row in trials]))
        if len(endpoints) == 2:
            low, high = endpoints
            ctx.check(check_true(f"q={q}: opposite signs across all endpoint trials at 10^7 P",
                                 max(low["leading_per_P"]) < 0 < min(high["leading_per_P"]), source))
            if q in ref["main_text_near"]:
                ctx.check(check_rounds_to(f"q={q}: bracket midpoint (10^6 h)", (low["h"] + high["h"]) / 2 * 1e6,
                                          ref["main_text_near"][q], "main Section 7.1"))
        summary[q] = endpoints
    archived = record["published"]
    retained = 0
    for row in archived:
        trials = [t for t in record["rows"]
                  if t["q"] == row["q"] and abs(t["h"] * 1e6 - row["h"]) < 1e-12]
        signs = {float(np.sign(next(r for r in t["rows"] if r["horizon"] == horizon)["weighted"][0]))
                 for t in trials}
        retained += bool(trials) and signs == {float(np.sign(row["rates_per_P"][0]))}
    ctx.check(check_equal("Archived endpoints whose 10^7 P trials keep the archived sign",
                          retained, len(archived), "Archived endpoint trials (cns_crossings.json, embedded)"),
              info("Endpoint trials replayed at 10^7 P", len(record["rows"])))
    ctx.save_json("normal_sign_brackets.json", dict(unit_h="h", unit_rates="per P", horizon_P=horizon,
                                                     pull_P=pull, brackets=summary))


def _long_window_first_sign_change(ctx, ref):
    first = ref["first_sign_change"]
    crossing = json.loads(ctx.frozen("routes_to_chaos/cns_first_crossing_10m.json").read_text())
    sampled = json.loads(ctx.frozen("routes_to_chaos/cns_first_sampled_10m.json").read_text())
    source = "Saved first C_NS sign change, stored circles and secant refinements at 10^7 P"
    ctx.check(check_equal("First sign change: measured and pulled P", [crossing["horizon"], crossing["pull"]],
                          [ref["horizon_P"], ref["pull_P"]], "Saved protocol"),
              check_true("Sampled circles agree with the crossing record", sampled == crossing["samples"], source))
    h = np.array([row["h"] for row in sampled])
    lead = np.array([row["weighted"][0] for row in sampled])
    changes = np.flatnonzero((lead[:-1] < 0) & (lead[1:] > 0))
    ctx.check(check_true("Sampled circles in increasing h", np.all(np.diff(h) > 0), source),
              check_equal("Sign changes among the sampled circles", int(np.count_nonzero(np.diff(np.sign(lead)))),
                          1, source))
    if changes.size:
        i = int(changes[0])
        ctx.check(check_rounds_to("Sampled bracket, lower (10^6 h)", h[i] * 1e6, first["sampled"][0], source),
                  check_rounds_to("Sampled bracket, upper (10^6 h)", h[i + 1] * 1e6, first["sampled"][1], source))
    refined = crossing["refined"]
    ctx.check(check_true("Every secant circle converged", all(row["converged"] for row in refined), source),
              check_true("Every secant circle passes the residual gate",
                         all(row["residual"] <= first["max_residual"] for row in refined),
                         "circles.quality.solve_and_verify default gate"))
    rates = {row["h"]: row["weighted"][0] for row in sampled + refined}
    lo, hi = crossing["bracket"]
    ctx.check(check_true("Refined bracket has opposite signs", rates[lo] < 0 < rates[hi], source))
    zero = lo - rates[lo] * (hi - lo) / (rates[hi] - rates[lo])
    ctx.check(check_close("Secant zero recomputed from the refined bracket", zero, crossing["zero"], source),
              check_rounds_to("First sign change (10^6 h)", zero * 1e6, first["table"], "Table SM7"),
              check_rounds_to("First sign change, main text (10^6 h)", zero * 1e6, first["main_text"],
                              "main Section 7.1"))
    ctx.note(first_sign_change_h=zero, first_bracket_h=[lo, hi])
    ctx.save_json("first_sign_change.json", dict(unit_rates="per P", horizon_P=crossing["horizon"],
                                                  sampled=[dict(h=r["h"], leading_per_P=r["weighted"][0])
                                                           for r in sampled],
                                                  refined_bracket=[lo, hi], zero=zero))
