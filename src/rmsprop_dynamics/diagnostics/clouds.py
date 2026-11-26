"""Statistics of orbit clouds and the gallery checks built on them (autonomous-Adam galleries).

The Adam gallery figures (Figs. SM11-SM16, the v1 panels of Fig. 17 and the
extras workflows of the 2026-09-30 Figs. 16 and S15) plot
50,000-state X1-X2 orbit clouds. Chaotic clouds cannot be compared bit for
bit with the legacy FMA-contracted orbits, so they are compared through
statistics that are stable under rounding changes but distinguish different
attractors.

Equations
---------
Cloud statistics of xy (n, 2): mean_i and population std_i of X_i (i = 1, 2),
scale = max(std_1, std_2).

Deviation from reference statistics s_ref:

    D = max_{s in (mean_1, mean_2, std_1, std_2)} |s - s_ref| / max(scale_ref, floor)

Occupancy: number of distinct cells of a bins x bins grid over a box
(lo, hi) (normally the legacy cloud's bounding box),

    cell(x) = clip(floor((x - lo)/(hi - lo) bins), 0, bins - 1) per axis

(a degenerate axis, hi = lo, maps to cell 0). The occupancy ratio against the
reference occupancy distinguishes a thin invariant curve from a band or a
cloud in the same region.

Calibration (development time, recorded in scripts/adam/compute_adam_gallery.md):
between the legacy FMA-contracted orbits and an FMA-free rebuild of the
legacy program, D <= 3.4e-3 for all 46 orbits; occupancy ratios lie in
[0.83, 1.19] when both runs settle on the same attractor and are 1.75 and
1.79 at h = 1.05e-6, beta1 = 0 and 0.272, where they settle on different
coexisting attractors (``ROUNDING_SENSITIVE_PANELS``).

Conventions
-----------
xy columns are (X1, X2) of consecutive G steps; boxes are ((lo_x1, lo_x2),
(hi_x1, hi_x2)).

Arithmetic
----------
binary64 NumPy reductions (not bitwise reproducible across NumPy versions;
only used with statistical tolerances).

Not claimed
-----------
Statistical comparisons of floating-point orbit samples; no statement about
attractors, their basins or invariant measures.

Legacy source
-------------
None (new diagnostics for the supplement repository); reference values come
from A_sym_adam_gallery.bin of investigations/symmetric_routes_to_chaos_2026-09-27/data.
"""

from dataclasses import replace

import numpy as np

from ..io.manifest import sha256_array
from ..kernels.adam import gallery_key
from ..verification import check_bitwise, check_bound

ROUNDING_SENSITIVE_PANELS = ((1.05e-6, 0.0), (1.05e-6, 0.272))


def cloud_statistics(xy):
    """Mean and standard deviation of X1 and X2 over an orbit cloud.

    Inputs
    ------
    xy : (n, 2) float64

    Outputs
    -------
    dict mean_x1, mean_x2, std_x1, std_x2 (population std) and scale = max(std_x1, std_x2).
    """
    xy = np.asarray(xy, dtype=np.float64)
    mean = xy.mean(axis=0)
    std = xy.std(axis=0)
    return dict(mean_x1=float(mean[0]), mean_x2=float(mean[1]), std_x1=float(std[0]), std_x2=float(std[1]),
                scale=float(std.max()))


def cloud_deviation(xy, reference, floor=1e-12):
    """Largest deviation D of the cloud statistics from reference statistics (module docstring).

    Inputs
    ------
    xy        : (n, 2) orbit cloud
    reference : dict with mean_x1, mean_x2, std_x1, std_x2 (e.g. of the legacy orbit)
    floor     : lower bound of the scale (clouds at the origin have scale ~ 1e-322)

    Outputs
    -------
    float D (dimensionless).
    """
    stats = cloud_statistics(xy)
    scale = max(reference["std_x1"], reference["std_x2"], floor)
    keys = ("mean_x1", "mean_x2", "std_x1", "std_x2")
    return float(max(abs(stats[k] - reference[k]) for k in keys) / scale)


def cloud_occupancy(xy, box, bins=200):
    """Number of occupied cells of a bins x bins grid over ``box`` in the X1-X2 plane (module docstring).

    Inputs
    ------
    xy   : (n, 2) orbit cloud (both parity classes)
    box  : ((lo_x1, lo_x2), (hi_x1, hi_x2))
    bins : cells per axis (200)

    Outputs
    -------
    int number of distinct occupied cells (points outside the box count in the boundary cells).
    """
    xy = np.asarray(xy, dtype=np.float64)
    lo = np.asarray(box[0], dtype=np.float64)
    hi = np.asarray(box[1], dtype=np.float64)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    cells = np.clip(np.floor((xy - lo) / span * bins).astype(np.int64), 0, bins - 1)
    return int(np.unique(cells[:, 0] * bins + cells[:, 1]).shape[0])


def panel_comparison(xy, reference, bins=200, floor=1e-12, scale_floor=1e-6):
    """Compare an orbit cloud with a reference cloud's statistics.

    Inputs
    ------
    xy          : (n, 2) orbit cloud
    reference   : dict with mean_x1, mean_x2, std_x1, std_x2, box, occupancy
    bins, floor : see ``cloud_occupancy`` and ``cloud_deviation``
    scale_floor : reference clouds whose scale is below this are at a point
                  (the origin); their occupancy ratio is not meaningful

    Outputs
    -------
    dict deviation (``cloud_deviation``), occupancy (cells of ``xy`` in the
    reference box), occupancy_reference and ratio = occupancy /
    occupancy_reference (None for point-like reference clouds).
    """
    occupancy = cloud_occupancy(xy, reference["box"], bins)
    scale = max(reference["std_x1"], reference["std_x2"])
    ratio = occupancy / reference["occupancy"] if scale >= scale_floor else None
    return dict(deviation=cloud_deviation(xy, reference, floor), occupancy=occupancy,
                occupancy_reference=int(reference["occupancy"]), ratio=ratio)


def gallery_panel_checks(gallery, panels, source, fp_contract="off", cloud_band=0.02, occupancy_band=1.33,
                         rounding_sensitive=ROUNDING_SENSITIVE_PANELS, label=""):
    """Verification checks of gallery orbits against legacy panel references.

    Inputs
    ------
    gallery      : kernels.adam.AdamGalleryResult computed with ``fp_contract``
    panels       : list of reference dicts (h, beta1, mean/std, box, occupancy, content_sha256)
    source       : reference source string recorded in each check
    fp_contract  : arithmetic of ``gallery`` ('off' or 'legacy_clang')
    cloud_band, occupancy_band : statistical bands ('off' only)
    rounding_sensitive : (h, beta1) pairs where the FMA-free orbit selects a different
                   coexisting attractor than the legacy build; their occupancy check is
                   non-decisive ('warn' instead of 'fail'; decided by the legacy_clang
                   bitwise check of the same orbit)
    label        : prefix of the check keys

    Outputs
    -------
    (checks, records). 'legacy_clang': one decisive bitwise check per panel
    (content SHA-256 of the (kept, 2) array equals the legacy orbit's).
    'off': a statistical deviation check (D <= cloud_band) and, for clouds not
    at a point, an occupancy-ratio check in [1/occupancy_band, occupancy_band].
    """
    checks, records = [], []
    sensitive = {gallery_key(h, b) for h, b in rounding_sensitive}
    for panel in panels:
        xy = gallery.panel(panel["h"], panel["beta1"])
        name = f"{label}h={panel['h']:g} beta1={panel['beta1']:g}"
        if fp_contract == "legacy_clang":
            digest = sha256_array(np.ascontiguousarray(xy))
            checks.append(check_bitwise(f"{name} legacy_clang orbit (content sha256)", digest,
                                        panel["content_sha256"], source, decisive=True,
                                        note="fp_contract='legacy_clang' reproduces the published orbit"))
            records.append(dict(h=panel["h"], beta1=panel["beta1"], content_sha256=digest))
            continue
        comparison = panel_comparison(xy, panel)
        records.append(dict(h=panel["h"], beta1=panel["beta1"], **comparison))
        checks.append(check_bound(f"{name} cloud statistics", comparison["deviation"], source, upper=cloud_band,
                                  mode="statistical", note="max |mean/std - legacy| / legacy scale"))
        if comparison["ratio"] is None:
            continue
        check = check_bound(f"{name} cloud occupancy ratio", comparison["ratio"], source, lower=1.0 / occupancy_band,
                            upper=occupancy_band, mode="statistical",
                            note=f"{comparison['occupancy']} vs legacy {comparison['occupancy_reference']} cells "
                                 "(200 x 200 grid over the legacy box)")
        if check.status == "fail" and gallery_key(panel["h"], panel["beta1"]) in sensitive:
            check = replace(check, status="warn", note=check.note + (
                "; non-decisive: the FMA-free arithmetic selects a different coexisting attractor "
                "(rounding-sensitive multistability); fp_contract='legacy_clang' reproduces the published "
                "orbit bit for bit (decisive check in scripts/adam/compute_adam_gallery)"))
        checks.append(check)
    return checks, records
