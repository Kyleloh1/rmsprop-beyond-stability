"""Hash checks of the paper revision that initializes memory at zero.

In a full run, the arrays of each named NPZ output (relative to the workflow's data directory) are
compared by SHA-256 with the saved manuscript run in checksums/array_hashes_zero_memory.json.
"""

import json

from ..verification import check_bitwise
from ..io.saved_run_names import saved_run_name

REFERENCE_SOURCE = "Independent zero-memory manuscript run, 2026-11-18"


def check_paper_arrays(ctx, *names):
    """In a full run, record one decisive bitwise check per reference key of the named NPZ outputs."""
    if ctx.options.quick:
        return
    reference = json.loads(ctx.frozen("checksums/array_hashes_zero_memory.json").read_text())[saved_run_name(ctx.workflow_id)]
    outputs = {entry["path"]: entry for entry in ctx.outputs}
    for name in names:
        hashes = outputs[f"data/{name}"]["content_sha256"]
        ctx.check(*(check_bitwise(f"{name}: {key} content", hashes[key]["sha256"], expected, REFERENCE_SOURCE)
                    for key, expected in reference[name].items()))
