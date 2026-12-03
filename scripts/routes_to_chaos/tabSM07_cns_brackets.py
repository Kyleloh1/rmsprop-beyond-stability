"""Table SM7: normal sign brackets of the primary circle C_NS and its first sign change.

Reads the saved normal Lyapunov estimates per P = G o G (weighted spectra of the normal cocycle on the saved
circle pairs, 100,000 P returns discarded and 10^7 measured) at the bracket endpoints of the second to sixth
doubling candidates of C_NS, and recomputes the secant zero lo - r(lo) (hi - lo) / (r(hi) - r(lo)) of the
first sign change from the saved bracket. In the saved records, "pull" is the number of P returns
discarded before the averaged window and "horizon" the number measured. A full run also projects a fresh
zero-memory trajectory at h = 1.001845e-6 (4096 P returns after the first 10^7) onto the saved circle C0.
"""

import json
from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles.project import CircleProjector, ProjectionOptions
from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = 'tabSM07_cns_brackets'
TITLE = 'Table SM7, primary-circle normal sign brackets'
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "inputs/saved/routes_to_chaos/c0_at_h1001845.npz",
    "inputs/saved/routes_to_chaos/cns_brackets_10m.json",
    "inputs/saved/routes_to_chaos/cns_first_crossing_10m.json",
    "inputs/saved/routes_to_chaos/cns_first_sampled_10m.json",
)
OUTPUTS = (
    "outputs/tabSM07_cns_brackets/data/c0_zero_start.npz",
    "outputs/tabSM07_cns_brackets/data/first_sign_change.json",
    "outputs/tabSM07_cns_brackets/data/normal_sign_brackets.json",
)
PAPER_FIGURES = {}
SAVED = "inputs/saved/routes_to_chaos/"
PROTOCOL = "Table SM8 caption (100,000 discarded, 10^7 measured P)"


@dataclass(frozen=True)
class Options(BaseOptions):
    """The zero-memory orbit of Section SM4.2 and the bound on its distance to the saved circle C0."""

    zero_start_h: float = 1.001845e-6  # learning rate of the orbit from the initial state (40)
    zero_start_discard: int = 10_000_000  # P returns before the sampled window
    zero_start_window: int = 4096  # sampled P returns
    projection_grid: int = 32768  # phases per component of the projection onto C0
    projection_newton_steps: int = 8  # Newton steps of the projection
    c0_distance_bound: float = 1e-12  # the orbit approaches C0 (Section SM4.2): median distance below this

    def __post_init__(self):
        """Check the learning rate, the window, the projection and the distance bound."""
        super().__post_init__()
        require(self.zero_start_h > 0 and self.zero_start_discard >= 0 and self.zero_start_window >= 1
                and self.projection_grid >= 8 and self.projection_newton_steps >= 0 and self.c0_distance_bound > 0,
                "rmsprop_dynamics:tabSM07_cns_brackets:BadOptions",
                "zero_start_h, the window, the projection grid and c0_distance_bound must be positive")


def run(options=None):
    """Check the Table SM7 rows of the circle C_NS from saved runs and, in a full run, a fresh zero-memory orbit.

    For that orbit, sampled on 4096 P returns after the first 10^7 at h = 1.001845e-6, the median
    distance to the saved circle C0 must lie below ``options.c0_distance_bound``, since the orbit
    approaches C0 (Section SM4.2).
    """
    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    ref = ctx.reference()
    _long_window_brackets(ctx, ref["long_window"])
    _long_window_first_sign_change(ctx, ref["long_window"])
    options = ctx.options
    if not options.quick:
        h = options.zero_start_h
        window = TrajectoryWindowOptions(checkpoints=(options.zero_start_discard + options.zero_start_window,),
                                         window=options.zero_start_window, stride=1)
        samples = trajectory_windows(np.array([PAPER_START_Z0]), np.array([h]), model.a, window,
                                     threads=options.workers).samples[0, 0]
        with np.load(ctx.saved("routes_to_chaos/c0_at_h1001845.npz")) as center:
            projection = ProjectionOptions(grid=options.projection_grid, newton_steps=options.projection_newton_steps)
            projector = CircleProjector(center["K1"], center["K2"], projection)
        distances = projector.project(samples).distance
        ctx.check(check_bound("Zero-start median distance to C0", float(np.median(distances)),
                              "Section SM4.2: the orbit from the initial state (40) approaches C0",
                              upper=options.c0_distance_bound))
        ctx.save_npz("c0_zero_start.npz", h=h, z0=PAPER_START_Z0, samples=samples, distance=distances)
    return ctx.finish(model_binding(model_spec(model), model))


def _long_window_brackets(ctx, ref):
    """Check the learning-rate brackets of the second to sixth doubling candidates of C_NS (Table SM7).

    At the two ends of a bracket the saved leading normal rates (per P, 10^7 returns) of all trials
    must have opposite signs. Writes normal_sign_brackets.json.
    """
    record = json.loads(ctx.saved("routes_to_chaos/cns_brackets_10m.json").read_text())
    horizon, pull = ref["horizon_P"], ref["pull_P"]
    source = SAVED + "cns_brackets_10m.json, leading weighted normal estimate per P"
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
            ctx.check(check_equal(f"q={q}, {side}: discarded and measured P of every trial",
                                  sorted({(r["pull"], r["horizon"]) for r in final}), [(pull, horizon)],
                                  PROTOCOL))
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
    estimates = record["endpoint_estimates"]
    retained = 0
    for row in estimates:
        trials = [t for t in record["rows"]
                  if t["q"] == row["q"] and abs(t["h"] * 1e6 - row["h"]) < 1e-12]
        signs = {float(np.sign(next(r for r in t["rows"] if r["horizon"] == horizon)["weighted"][0]))
                 for t in trials}
        retained += bool(trials) and signs == {float(np.sign(row["rates_per_P"][0]))}
    ctx.check(check_equal("Saved endpoint estimates whose 10^7 P trials have the same sign",
                          retained, len(estimates), SAVED + "cns_brackets_10m.json (endpoint_estimates)"),
              info("Endpoint trials at 10^7 P", len(record["rows"])))
    ctx.save_json("normal_sign_brackets.json", dict(unit_h="h", unit_rates="per P", horizon_P=horizon,
                                                     pull_P=pull, brackets=summary))


def _long_window_first_sign_change(ctx, ref):
    """Recompute and check the first sign change of the leading normal rate of C_NS (Table SM7).

    Uses the saved rates per P at sampled circles and at the secant steps; the zero is the secant of the
    refined bracket. Writes first_sign_change.json.
    """
    first = ref["first_sign_change"]
    crossing = json.loads(ctx.saved("routes_to_chaos/cns_first_crossing_10m.json").read_text())
    sampled = json.loads(ctx.saved("routes_to_chaos/cns_first_sampled_10m.json").read_text())
    source = SAVED + "cns_first_crossing_10m.json and cns_first_sampled_10m.json (circles and secant steps at 10^7 P)"
    ctx.check(check_equal("First sign change: measured and discarded P", [crossing["horizon"], crossing["pull"]],
                          [ref["horizon_P"], ref["pull_P"]], PROTOCOL),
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
    ctx.check(check_true("Every secant circle converged", bool(refined) and all(row["converged"] for row in refined),
                         source),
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
