"""Shared: the autonomous-Adam (h, beta1) classification atlas (Section 9).

Paper
-----
Data of Figure 17 (``fig:adam-h-beta1-diagram``, asset Adam/h_beta1_atlas.pdf).
Section 9 classifies the 195 x 181 grid of Table SM2 with
eq:survey-classification after 100,000 discarded and 10^7 measured
iterates of G_beta1 and prints the counts 6,868 / 1,999 / 8,422 / 18,006
(origin, period two, torus, chaotic).

Computation
-----------
The survey is recomputed by ``diagnostics.paper_survey`` (family A). The
grid is read from inputs/frozen/surveys/A_standard_grid.npz: 193 uniform
learning rates (0.10 + 3.10 i/192) 1e-6 plus h = 1.92e-6, 3.00e-6, and 181
momenta beta1 = 0.9 k/180. Each grid point runs G_beta1 with A = A_sym,
beta2 = 0.98, eps = 1e-7 from X = (0.3, 0.4, -0.3), M = W = 0. It discards
100,000 iterates and measures the leading FTLE over the next 10^7 iterates,
recording the running log sum every 10^6 measured iterates. The map uses
the fused multiply-adds of the legacy Apple clang build
(``fp_contract='legacy_clang'``, kernels/adam.py). The final 128 states give
the return errors, and the classes follow eq:survey-classification.

Verification
------------
Every trajectory must stay finite, and the last recorded log sum divided by
the window must equal the FTLE. A full run also compares the FTLE, return
errors, classes and recorded log sums bit for bit with the saved arrays of
the 10^7-iteration survey and checks the class counts and the block-FTLE
counts of Section SM3.4 (``diagnostics.paper_survey``).

Inputs
------
inputs/frozen/model/exact_model.json (A_sym); inputs/frozen/surveys/A_standard_grid.npz.

Outputs
-------
data/paper_survey.npz   grid, FTLE, return errors, status, class, running log sums, block diagnostics

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-time exponents and recurrence
classes of floating-point orbits; no proof of chaos, tori or attraction).
"""

from rmsprop_dynamics.diagnostics.paper_survey import paper_survey
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "compute_adam_atlas"
TITLE = "Autonomous-Adam (h, beta1) atlas (Figure 17 data)"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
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
