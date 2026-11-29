"""Statistics of orbit clouds and the Adam gallery checks built on them.

The Adam gallery figures plot 50,000-state X1-X2 clouds. Chaotic clouds cannot be compared bit for
bit with the saved FMA-contracted orbits, so the FMA-free run is compared through statistics that
are stable under rounding but separate different attractors. For a cloud xy of shape (n, 2) the
deviation from reference statistics is
    D = max over s in (mean_1, mean_2, std_1, std_2) of |s - s_ref| / max(scale_ref, floor),
with population std and scale = max(std_1, std_2). The occupancy is the number of distinct cells
of a bins x bins grid over a box (normally the bounding box of the saved cloud), with
cell(x) = clip(floor((x - lo)/(hi - lo) bins), 0, bins - 1) per axis; its ratio to the reference
occupancy separates a thin invariant curve from a band or cloud in the same region.

Between the saved FMA-contracted orbits and an FMA-free recomputation, D <= 3.4e-3 for all 46
orbits, and the occupancy ratios lie in [0.83, 1.19] when both runs settle on the same attractor.
They are 1.75 and 1.79 at h = 1.05e-6, beta1 = 0 and 0.272, where the two runs settle on different
coexisting attractors (ROUNDING_SENSITIVE_PANELS).
"""

from dataclasses import replace

import numpy as np

from ..io.manifest import sha256_array
from ..kernels.adam import gallery_key
from ..verification import check_bitwise, check_bound

ROUNDING_SENSITIVE_PANELS = ((1.05e-6, 0.0), (1.05e-6, 0.272))


def cloud_statistics(xy):
    """Means, population standard deviations and scale = max(std_x1, std_x2) of an (n, 2) cloud."""
    xy = np.asarray(xy, dtype=np.float64)
    mean = xy.mean(axis=0)
    std = xy.std(axis=0)
    return dict(mean_x1=float(mean[0]), mean_x2=float(mean[1]), std_x1=float(std[0]), std_x2=float(std[1]),
                scale=float(std.max()))


def cloud_deviation(xy, reference, floor=1e-12):
    """Largest deviation D of the cloud statistics from reference statistics.

    floor bounds the scale from below, since clouds at the origin have scale near 1e-322.
    """
    stats = cloud_statistics(xy)
    scale = max(reference["std_x1"], reference["std_x2"], floor)
    keys = ("mean_x1", "mean_x2", "std_x1", "std_x2")
    return float(max(abs(stats[k] - reference[k]) for k in keys) / scale)


def cloud_occupancy(xy, box, bins=200):
    """Number of occupied cells of a bins x bins grid over box = ((lo_x1, lo_x2), (hi_x1, hi_x2)).

    Points outside the box count in the boundary cells, and an axis with hi = lo maps to cell 0.
    """
    xy = np.asarray(xy, dtype=np.float64)
    lo = np.asarray(box[0], dtype=np.float64)
    hi = np.asarray(box[1], dtype=np.float64)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    cells = np.clip(np.floor((xy - lo) / span * bins).astype(np.int64), 0, bins - 1)
    return int(np.unique(cells[:, 0] * bins + cells[:, 1]).shape[0])


def panel_comparison(xy, reference, bins=200, floor=1e-12, scale_floor=1e-6):
    """Compare an orbit cloud with a reference cloud's statistics, box and occupancy.

    Returns a dict with deviation, occupancy (cells of xy in the reference box), occupancy_reference
    and ratio, which is None when the reference scale is below scale_floor (a cloud at the origin).
    """
    occupancy = cloud_occupancy(xy, reference["box"], bins)
    scale = max(reference["std_x1"], reference["std_x2"])
    ratio = occupancy / reference["occupancy"] if scale >= scale_floor else None
    return dict(deviation=cloud_deviation(xy, reference, floor), occupancy=occupancy,
                occupancy_reference=int(reference["occupancy"]), ratio=ratio)


def gallery_panel_checks(gallery, panels, source, fp_contract="off", cloud_band=0.02, occupancy_band=1.33,
                         rounding_sensitive=ROUNDING_SENSITIVE_PANELS, label=""):
    """Checks of gallery orbits against saved panel references; returns (checks, records).

    With fp_contract='legacy_clang' each panel gets one decisive bitwise check of the SHA-256 of its
    (kept, 2) array. With 'off' it gets a statistical check D <= cloud_band and, for clouds not at a
    point, an occupancy-ratio check in [1/occupancy_band, occupancy_band]. At the rounding_sensitive
    (h, beta1) pairs the FMA-free orbit selects a different coexisting attractor, so a failed occupancy
    check there becomes a warning; the legacy_clang bitwise check decides those panels.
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
