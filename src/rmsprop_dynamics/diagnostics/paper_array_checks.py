"""Hash checks of arrays against the saved hashes of the arrays behind the paper.

In a full run, the arrays of each named NPZ output (relative to the script's data directory) are
compared by SHA-256 with inputs/saved/checksums/array_hashes_paper_runs.json.
"""

import json

from ..verification import check_bitwise

REFERENCE_SOURCE = "Arrays behind the paper (inputs/saved/checksums/array_hashes_paper_runs.json)"


def check_paper_arrays(ctx, *names):
    """In a full run, compare the saved arrays of the named NPZ outputs with the reference hashes.

    ``names`` are file names below the data directory of the script. One bitwise check that can fail the
    script is recorded for each array listed in the reference; a quick run records none.
    """
    if ctx.options.quick:
        return
    reference = json.loads(ctx.saved("checksums/array_hashes_paper_runs.json").read_text())[ctx.script_id]
    outputs = {entry["path"]: entry for entry in ctx.outputs}
    for name in names:
        hashes = outputs[f"data/{name}"]["content_sha256"]
        ctx.check(*(check_bitwise(f"{name}: {key} content", hashes[key]["sha256"], expected, REFERENCE_SOURCE)
                    for key, expected in reference[name].items()))
