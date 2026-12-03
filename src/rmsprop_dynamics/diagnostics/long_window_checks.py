"""Hash checks of the paper's uniform Lyapunov windows.

The long-window finite-time Lyapunov exponents checked here discard max(100,000, d) iterates, d being
the discard stated for the figure, and then measure exactly 10^7 iterates of the map that the
computation iterates (G for RMSProp in d = 2, 4, 5, G_beta1 for Adam, P = G o G where the
computation iterates P). The normal Lyapunov exponents of the circles and tori discard 100,000
returns of P and are measured over 10^6 and 10^7 returns. Other windows of the paper (the short
protocol of Figure SM1, the 2 x 10^8 returns of Table SM7, Figures 13 and 14) are checked by their
scripts. The same hash file also holds orbit, circle and torus arrays of these scripts. In a full
(not quick) run this module compares the SHA-256 of each array (io.manifest.sha256_array; JSON rows
as float64 arrays) with the saved hashes of the arrays behind the paper in
inputs/saved/checksums/array_hashes_nonsurvey.json.
Reference names are NPZ outputs relative to a script's data directory, or a group of values
computed in memory, such as the rows of a normal_rates.json file, keyed with row_key.
"""

import json

import numpy as np

from ..io.manifest import sha256_array
from ..verification import check_bitwise

LONG_WINDOW_HASHES = "checksums/array_hashes_nonsurvey.json"
LONG_WINDOW_SOURCE = "Arrays behind the paper (inputs/saved/checksums/array_hashes_nonsurvey.json)"
PAPER_DISCARD_FLOOR = 100_000
PAPER_MEASURE = 10_000_000


def paper_full(options):
    """Return True for a full (not quick) run."""
    return not options.quick


def paper_discard(stated):
    """Return the number of iterates to discard, max(PAPER_DISCARD_FLOOR, stated).

    ``stated`` is the discard given for the figure, in iterates of the map that the computation iterates.
    """
    return max(PAPER_DISCARD_FLOOR, int(stated))


def row_key(*parts):
    """Return the key of one hashed value of a group: the parts joined by spaces, e.g. 'C0 0.713 10000000 weighted'."""
    return " ".join(str(part) for part in parts)


def _reference(ctx):
    """Return the saved hashes of the script ``ctx`` belongs to, as a dict from array file or group to its hashes.

    The file is opened through ``ctx.saved`` the first time, so that it is recorded as an input once.
    """
    recorded = any(entry["path"].endswith(LONG_WINDOW_HASHES) for entry in ctx.inputs)
    path = ctx.paths.saved / LONG_WINDOW_HASHES if recorded else ctx.saved(LONG_WINDOW_HASHES)
    return json.loads(path.read_text())["scripts"][ctx.script_id]


def check_long_window_arrays(ctx, *names):
    """In a full run, compare the saved arrays of the named NPZ outputs with the reference hashes.

    ``names`` are file names below the data directory of the script. One bitwise check that can fail the
    script is recorded for each array listed in the reference; a quick run records none.
    """
    if not paper_full(ctx.options):
        return
    reference = _reference(ctx)
    outputs = {entry["path"]: entry for entry in ctx.outputs}
    for name in names:
        hashes = outputs[f"data/{name}"]["content_sha256"]
        ctx.check(*(check_bitwise(f"{name}: {key} content (uniform window)", hashes[key]["sha256"], expected,
                                  LONG_WINDOW_SOURCE) for key, expected in reference[name].items()))


def check_long_window_values(ctx, group, values):
    """In a full run, compare a group of values computed in memory with the reference hashes.

    ``values`` maps each key to an array, list or number. One bitwise check that can fail the script is
    recorded for each key of the reference group, and it fails if the key is missing from ``values``.
    Lists and numbers are hashed as float64 arrays.
    """
    if not paper_full(ctx.options):
        return
    reference = _reference(ctx)[group]
    for key, expected in reference.items():
        value = values.get(key)
        digest = "missing" if value is None else sha256_array(_as_array(value))
        ctx.check(check_bitwise(f"{group}: {key} (uniform window)", digest, expected, LONG_WINDOW_SOURCE))


def _as_array(value):
    """Return an array unchanged, and a list or number as a float64 array."""
    return value if isinstance(value, np.ndarray) else np.asarray(value, dtype=np.float64)
