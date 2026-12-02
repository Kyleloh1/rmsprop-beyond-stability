"""Figure 17 data: the autonomous-Adam (h, beta1) classification survey of Section 9.

Classifies the 195 x 181 grid of Table SM2 (193 uniform learning rates from 0.10e-6 to 3.20e-6 plus
h = 1.92e-6 and 3.00e-6, and beta1 = 0.9 k/180) with the survey classification rule. Each point runs
G_beta1 with the matrix A, beta2 = 0.98, eps = 1e-7 from X = (0.3, 0.4, -0.3), M = W = 0, discards 100,000
iterates and measures the leading FTLE over the next 10^7. The map is evaluated with fused multiply-adds
(fp_contract='fma'), the arithmetic in which the paper's survey arrays were computed, so the arrays of
inputs/saved/checksums/survey_array_hashes.json are reproduced bit for bit.
"""

from rmsprop_dynamics.diagnostics.paper_survey import paper_survey
from rmsprop_dynamics.model.adam import adam_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "compute_adam_atlas"
TITLE = "Autonomous-Adam (h, beta1) atlas (Figure 17 data)"
INPUTS = (
    "inputs/saved/checksums/survey_array_hashes.json",
    "inputs/saved/model/exact_model.json",
    "inputs/saved/surveys/A_grid.npz",
    "inputs/saved/surveys/survey_short_discard_kinds.npz",
)
OUTPUTS = (
    "outputs/compute_adam_atlas/data/paper_survey.npz",
)
PAPER_FIGURES = {}
Options = BaseOptions


def run(options=None):
    """Recompute the Adam survey of Section 9 on its saved (h, beta1) grid, save it, check it and return the result.

    ``paper_survey`` runs every grid point, classifies it, writes paper_survey.npz (coordinates,
    FTLEs per step of G_beta1, return errors, classes, block sums) and, in a full run, compares the
    arrays and the class counts with the saved hashes and the numbers in the paper.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model)
    paper_survey(ctx, "A", model.a)
    return ctx.finish(model_binding(spec, model))
