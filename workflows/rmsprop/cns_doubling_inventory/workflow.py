"""Table SM7, primary-circle normal sign brackets.

Checks the sampled normal sign brackets for the second through sixth doubling candidates. The first crossing is covered by the sm7_saved_evidence workflow. Estimates are per P = G².
"""

import json

import numpy as np

from rmsprop_supp.circles.project import CircleProjector, ProjectionOptions
from rmsprop_supp.constants import PAPER_START_Z0
from rmsprop_supp.diagnostics.paper_zero_memory import PAPER_ZERO_INPUTS
from rmsprop_supp.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'cns_doubling_inventory'
TITLE = 'Table SM7, primary-circle normal sign brackets'
REQUIRES = ()
PAPER_FIGURES = {}
PAPER_OPTIONS = {}
Options = BaseOptions
FROZEN = "paper_2026_11/"

def run(options=None):
    """Assemble the sampled sign brackets from independent archived normal trials."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options())
    model = load_exact_model(ctx.exact_model_path())
    records = json.loads(ctx.frozen(FROZEN + "cns_crossings.json").read_text())
    brackets = {}
    for q, expected in ctx.reference().items():
        rows = sorted((row for row in records if str(row["q"]) == q), key=lambda row: row["h"])
        bracket = [row["h"] for row in rows]
        ctx.check(check_equal(f"q={q}: bracket (h/10^-6)", bracket, expected, "Table SM7"))
        negative, positive = (row["rates_per_P"] for row in rows)
        ctx.check(check_true(f"q={q}: opposite signs across both endpoint trials",
                             max(negative) < 0 < min(positive), "Archived phase and grid replays"))
        brackets[q] = rows
    ctx.save_json("normal_sign_brackets.json", brackets)
    if ctx.options.version == "paper" and not ctx.options.quick:
        h = 1.001845e-6
        window = TrajectoryWindowOptions(checkpoints=(10_000_000 + 4096,), window=4096, stride=1)
        samples = trajectory_windows(np.array([PAPER_START_Z0]), np.array([h]), model.a, window,
                                     threads=ctx.options.workers).samples[0, 0]
        with np.load(ctx.frozen(PAPER_ZERO_INPUTS + "c0_at_h1001845.npz")) as center:
            projector = CircleProjector(center["K1"], center["K2"], ProjectionOptions(grid=32768, newton_steps=8))
        distances = projector.project(samples).distance
        ctx.check(check_rounds_to("Zero-start median distance to C0", float(np.median(distances)),
                                  "5e-15", "Section SM4.2"))
        ctx.save_npz("c0_zero_start.npz", h=h, z0=PAPER_START_Z0, samples=samples, distance=distances)
    return ctx.finish(model_binding(a_sym_spec(model), model))
