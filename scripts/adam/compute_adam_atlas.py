"""Figure 17 data: the autonomous-Adam (h, beta1) classification survey of Section 9.

Classifies the 195 x 181 grid of Table SM2 (193 uniform learning rates from 0.10e-6 to 3.20e-6 plus
h = 1.92e-6 and 3.00e-6, and beta1 = 0.9 k/180) with the survey classification rule. Each point runs
G_beta1 with A = A_sym, beta2 = 0.98, eps = 1e-7 from X = (0.3, 0.4, -0.3), M = W = 0, discards 100,000
iterates and measures the leading FTLE over the next 10^7. The map uses the fused multiply-adds of the
legacy Apple clang build (fp_contract='legacy_clang'), so the saved survey arrays are reproduced bit for bit.
"""

from rmsprop_dynamics.diagnostics.paper_survey import paper_survey
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "compute_adam_atlas"
TITLE = "Autonomous-Adam (h, beta1) atlas (Figure 17 data)"
INPUTS = (
    "inputs/frozen/checksums/survey_array_hashes.json",
    "inputs/frozen/model/exact_model.json",
    "inputs/frozen/surveys/A_standard_grid.npz",
    "inputs/frozen/surveys/survey_prior_discard_kinds.npz",
)
OUTPUTS = (
    "outputs/compute_adam_atlas/data/paper_survey.npz",
)
PAPER_FIGURES = {}
Options = BaseOptions


def run(options=None):
    """Recompute the survey, save it and verify it (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    paper_survey(ctx, "A", model.a)
    return ctx.finish(model_binding(spec, model))
