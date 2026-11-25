"""Reference checks for the manuscript revision that initializes memory at zero.

Conventions
-----------
Reference names are relative to a workflow's data directory.

Arithmetic
----------
SHA-256 compares the stored content hashes of the binary arrays.

Not claimed
-----------
The checks establish reproduction of the finite computations.
"""

import json

from ..verification import check_bitwise

PAPER_ZERO_INPUTS = "paper_zero_memory/"
REFERENCE_SOURCE = "Independent zero-memory manuscript run, 2026-11-18"


def check_paper_arrays(ctx, *names):
    """Check freshly written arrays against the manuscript run's hashes.

    Inputs
    ------
    ctx : workflow context whose output entries record array content hashes.
    names : names of the NPZ outputs to verify.

    Outputs
    -------
    None. Records checks in the context in full manuscript mode.
    """
    if ctx.options.version != "paper" or ctx.options.quick:
        return
    reference = json.loads(ctx.frozen(PAPER_ZERO_INPUTS + "array_hashes.json").read_text())[ctx.workflow_id]
    outputs = {entry["path"]: entry for entry in ctx.outputs}
    for name in names:
        hashes = outputs[f"data/{name}"]["content_sha256"]
        ctx.check(*(check_bitwise(f"{name}: {key} content", hashes[key]["sha256"], expected, REFERENCE_SOURCE)
                    for key, expected in reference[name].items()))
