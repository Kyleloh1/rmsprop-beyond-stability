"""Table SM9, last computed Adam circle centers.

Checks the last two archived pseudo-arclength centers using the autonomous Adam map P = G_beta1². Recomputes spatial amplitude and off-grid residual from the circle nodes and fitted rotation. The two archived branch paths are floating-point continuation results.
"""

import json

import numpy as np

from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'tabSM09_adam_last_circles'
TITLE = 'Table SM9, last computed Adam circle centers'
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/adam/adam_continuation.npz",
    "inputs/frozen/adam/adam_terminations.json",
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/tabSM09_adam_last_circles/data/adam_last_circles.json",
)
PAPER_FIGURES = {}
Options = BaseOptions

def run(options=None):
    """Verify the last accepted sample on both saved continuation paths."""
    from rmsprop_dynamics.circles.adam_palc import offgrid_defect, spatial_amplitude
    from rmsprop_dynamics.model.adam import adam_sym_spec

    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    archived = json.loads(ctx.frozen("adam/adam_terminations.json").read_text())
    rows = []
    with np.load(ctx.frozen("adam/adam_continuation.npz")) as data:
        for i, reference in enumerate(ctx.reference()):
            mb, width = archived[i]["grid"]
            last = data[f"path_{i}"][-1]
            k = last[:-2].reshape(mb, width)
            delta, beta1 = last[-2:]
            h = float(data[f"h_{i}"])
            amplitude = spatial_amplitude(k)
            offgrid = offgrid_defect(k, delta, beta1, h, spec)
            row = dict(h=h, beta1=float(beta1), amplitude=amplitude, offgrid=offgrid,
                       archived_offgrid=archived[i]["offgrid"])
            rows.append(row)
            ctx.check(check_rounds_to(f"Branch {i + 1}: learning rate", h * 1e7, reference["h"], "Table SM9"),
                      check_rounds_to(f"Branch {i + 1}: beta1", float(beta1), reference["beta1"], "Table SM9"),
                      check_rounds_to(f"Branch {i + 1}: spatial amplitude", amplitude, reference["amplitude"],
                                      "Table SM9"),
                      check_rounds_to(f"Branch {i + 1}: archived residual", archived[i]["offgrid"],
                                      reference["offgrid"], "Table SM9"),
                      check_bound(f"Branch {i + 1}: replay off-grid residual", offgrid, "Table SM9",
                                  upper=2 * archived[i]["offgrid"], note="Fresh floating-point residual."))
    ctx.save_json("adam_last_circles.json", rows)
    return ctx.finish(model_binding(spec, model))
