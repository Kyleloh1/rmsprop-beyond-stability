"""Reference checks for the manuscript's uniform Lyapunov windows (SIADS revision, rounds 50 and 51).

Every finite-time Lyapunov exponent of the manuscript outside the three
parameter surveys discards max(100,000, original discard) iterates and then
measures exactly 10^7 iterates of the map that the computation iterates (G for
RMSProp in d = 2, 4, 5, G_beta1 for Adam, P = G o G where the computation
iterates P). The normal Lyapunov exponents of the circles and tori discard
100,000 returns of P and are measured over 10^6 and 10^7 returns. This module
compares the arrays of a manuscript run (version 'paper', full mode) with the
hashes of the runs of 2026-11-23 and 2026-11-24 arrays in
``inputs/frozen/checksums/array_hashes_nonsurvey.json``.

Conventions
-----------
Reference names are relative to a workflow's data directory (NPZ outputs), or
name a group of values computed in memory, such as the rows of a
normal_rates.json file. Keys of such groups are built with ``row_key``.

Arithmetic
----------
SHA-256 of the raw little-endian C-order bytes of each array
(``io.manifest.sha256_array``); JSON rows are hashed as float64 arrays of the
stored lists. Nothing is recomputed here.

Not claimed
-----------
A matching hash shows that the finite binary64 computation is reproduced bit
for bit (REPRODUCIBLE_FLOATING_POINT). Sign and class readings of the
estimates remain numerical diagnostics; nothing here is an interval enclosure.
"""

import json

import numpy as np

from ..io.manifest import sha256_array
from ..verification import check_bitwise

LONG_WINDOW_HASHES = "checksums/array_hashes_nonsurvey.json"
LONG_WINDOW_SOURCE = "Uniform Lyapunov windows, SIADS revision rounds 50 and 51 (2026-11-23 and 2026-11-24)"
PAPER_DISCARD_FLOOR = 100_000
PAPER_MEASURE = 10_000_000


def paper_full(options):
    """True for a full (not quick) run of the manuscript version.

    Inputs
    ------
    options : workflow options (BaseOptions)

    Outputs
    -------
    bool, options.version == 'paper' and not options.quick.
    """
    return options.version == "paper" and not options.quick


def paper_discard(original):
    """Discarded iterates of the manuscript's uniform protocol.

    Inputs
    ------
    original : discard of the computation before the revision (iterates of its map)

    Outputs
    -------
    int, max(PAPER_DISCARD_FLOOR, original).
    """
    return max(PAPER_DISCARD_FLOOR, int(original))


def row_key(*parts):
    """Name of one hashed value of a group (for example 'C0 0.713 10000000 weighted').

    Inputs
    ------
    parts : labels (object name, trial, horizon, field), converted with str

    Outputs
    -------
    str, the parts joined by single spaces.
    """
    return " ".join(str(part) for part in parts)


def _reference(ctx):
    recorded = any(entry["path"].endswith(LONG_WINDOW_HASHES) for entry in ctx.inputs)
    path = ctx.paths.frozen / LONG_WINDOW_HASHES if recorded else ctx.frozen(LONG_WINDOW_HASHES)
    return json.loads(path.read_text())["workflows"][ctx.workflow_id]


def check_long_window_arrays(ctx, *names):
    """Check freshly written NPZ arrays against the saved hashes.

    Inputs
    ------
    ctx   : workflow context whose output entries record array content hashes
    names : NPZ output names (relative to data/) listed for this workflow

    Outputs
    -------
    None. In full manuscript mode one decisive bitwise check per reference
    key is recorded; otherwise nothing is done.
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
    """Check values computed in memory against the saved hashes.

    Inputs
    ------
    ctx    : workflow context
    group  : name of the reference group of this workflow (e.g. 'normal rates')
    values : dict key -> array-like; float lists are hashed as float64 arrays.
             Every key of the reference group must be present.

    Outputs
    -------
    None. In full manuscript mode one decisive bitwise check per reference
    key is recorded; otherwise nothing is done.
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
