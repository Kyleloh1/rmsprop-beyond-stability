"""Hash checks of the paper's uniform Lyapunov windows.

Every finite-time Lyapunov exponent of the paper outside the three parameter surveys discards
max(100,000, original discard) iterates and then measures exactly 10^7 iterates of the map that
the computation iterates (G for RMSProp in d = 2, 4, 5, G_beta1 for Adam, P = G o G where the
computation iterates P). The normal Lyapunov exponents of the circles and tori discard 100,000
returns of P and are measured over 10^6 and 10^7 returns. In a full (not quick) run this module
compares the SHA-256 of each array (io.manifest.sha256_array; JSON rows as float64 arrays) with the
hashes of the saved manuscript runs in inputs/frozen/checksums/array_hashes_nonsurvey.json.
Reference names are NPZ outputs relative to a workflow's data directory, or a group of values
computed in memory, such as the rows of a normal_rates.json file, keyed with row_key.
"""

import json

import numpy as np

from ..io.manifest import sha256_array
from ..verification import check_bitwise
from ..io.saved_run_names import saved_run_name

LONG_WINDOW_HASHES = "checksums/array_hashes_nonsurvey.json"
LONG_WINDOW_SOURCE = "Arrays of the 10^7-iteration manuscript runs (2026-11-23 and 2026-11-24)"
PAPER_DISCARD_FLOOR = 100_000
PAPER_MEASURE = 10_000_000


def paper_full(options):
    """True for a full (not quick) run."""
    return not options.quick


def paper_discard(original):
    """Discarded iterates of the uniform protocol, max(PAPER_DISCARD_FLOOR, original)."""
    return max(PAPER_DISCARD_FLOOR, int(original))


def row_key(*parts):
    """Key of one hashed value of a group: the parts joined by spaces, e.g. 'C0 0.713 10000000 weighted'."""
    return " ".join(str(part) for part in parts)


def _reference(ctx):
    recorded = any(entry["path"].endswith(LONG_WINDOW_HASHES) for entry in ctx.inputs)
    path = ctx.paths.frozen / LONG_WINDOW_HASHES if recorded else ctx.frozen(LONG_WINDOW_HASHES)
    return json.loads(path.read_text())["workflows"][saved_run_name(ctx.workflow_id)]


def check_long_window_arrays(ctx, *names):
    """In a full run, record one decisive bitwise check per reference key of the named NPZ outputs."""
    if not paper_full(ctx.options):
        return
    reference = _reference(ctx)
    outputs = {entry["path"]: entry for entry in ctx.outputs}
    for name in names:
        hashes = outputs[f"data/{name}"]["content_sha256"]
        ctx.check(*(check_bitwise(f"{name}: {key} content (uniform window)", hashes[key]["sha256"], expected,
                                  LONG_WINDOW_SOURCE) for key, expected in reference[name].items()))


def check_long_window_values(ctx, group, values):
    """In a full run, record one decisive bitwise check per reference key of a group of in-memory values.

    Every key of the reference group must be present in values; float lists are hashed as float64 arrays.
    """
    if not paper_full(ctx.options):
        return
    reference = _reference(ctx)[group]
    for key, expected in reference.items():
        value = values.get(key)
        digest = "missing" if value is None else sha256_array(_as_array(value))
        ctx.check(check_bitwise(f"{group}: {key} (uniform window)", digest, expected, LONG_WINDOW_SOURCE))


def _as_array(value):
    """NumPy arrays keep their dtype; lists and scalars from JSON rows become float64."""
    return value if isinstance(value, np.ndarray) else np.asarray(value, dtype=np.float64)
