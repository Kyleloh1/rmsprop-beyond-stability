"""Replay numerical evidence for Table SM7 on the exact symmetric model A_sym.

The workflow checks saved circle centers against the map and evaluates the
published bracket and trajectory diagnostics from archived QR blocks.
"""

import json
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from rmsprop_supp.circles.fourier import evaluate_grid
from rmsprop_supp.circles.quality import direct_point_defects
from rmsprop_supp.model.maps import rmsprop_iterate
from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.verification import check_bound, check_close, check_equal, check_rounds_to, check_true
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "sm7_saved_evidence"
TITLE = "Table SM7, first doubling, eight circles, and saved trajectory spectra"
REQUIRES = ()
PAPER_FIGURES = {}
PAPER_OPTIONS = {}
Options = BaseOptions
FROZEN = "paper_sm7/"
TABLE = "Table SM7"


def run(options=None):
    """Recheck stored circle grids and extract the claims from archived QR blocks."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options())
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, "runtime")
    ref = ctx.reference()
    with np.load(ctx.frozen(FROZEN + "circles.npz")) as circles:
        _check_circles(ctx, circles, spec, ref)
    _check_long_trajectories(ctx, spec, ref)
    _check_carried_scan(ctx, ref)
    return ctx.finish(model_binding(spec, model))


def _check_circles(ctx, circles, spec, ref):
    crossing = json.loads(ctx.frozen(FROZEN + "cns_first_crossing.json").read_text())
    bracket = [float.fromhex(crossing[key]) * 1e6 for key in ("h_lo", "h_hi")]
    for h, side in zip(bracket, ("low", "high"), strict=True):
        ctx.check(check_rounds_to(f"First C_NS crossing, {side} endpoint (10^6 h)",
                                  h, ref["first_crossing"], TABLE))
    ctx.check(check_true("Opposite leading normal rate signs at the first crossing",
                         crossing["rate_lo"] < 0 < crossing["rate_hi"], "Archived BD3 bisection"),
              check_equal("First-crossing sampled line holonomy", crossing["holonomy"]["holonomy"],
                          -1, "Archived BD3 sampled normal line"))

    h = float(circles["h"])
    daughter_h = float(circles["first_daughter_h"])
    labels = sorted(key.removesuffix("_K1") for key in circles.files
                    if key.endswith("_K1") and key != "first_daughter_K1")
    ctx.check(check_rounds_to("Learning rate of eight-circle inventory (10^6 h)", h * 1e6, ref["inventory_h"], TABLE),
              check_rounds_to("Learning rate of first computed 2-fold circle (10^6 h)", daughter_h * 1e6,
                              ref["daughter_h"], TABLE),
              check_equal("Eight saved circle labels", labels, ref["labels"], TABLE))
    phases = 2.0 * np.pi * (np.arange(128) + 0.371) / 128
    for label in [*labels, "first_daughter"]:
        k1, k2, omega = (circles[f"{label}_{key}"] for key in ("K1", "K2", "omega"))
        rate = daughter_h if label == "first_daughter" else h
        for component, pair in enumerate(((k1, k2), (k2, k1)), start=1):
            exchange, returned = direct_point_defects(*pair, float(omega), rate, spec, phases)
            ctx.check(check_bound(f"{label}, component {component}: off-grid exchange defect",
                                  exchange, "Saved circle grid, fresh A_sym replay", upper=1e-8),
                      check_bound(f"{label}, component {component}: off-grid return defect",
                                  returned, "Saved circle grid, fresh A_sym replay", upper=1e-8))

    separation_phases = 2.0 * np.pi * np.arange(4096) / 4096
    clouds = {label: np.vstack([evaluate_grid(circles[f"{label}_K{i}"], separation_phases)
                               for i in (1, 2)]) for label in labels}
    trees = {label: cKDTree(cloud) for label, cloud in clouds.items()}
    distances = {f"{a} / {b}": float(trees[a].query(clouds[b])[0].min())
                 for a, b in combinations(labels, 2)}
    ctx.check(check_equal("Number of sampled circle-pair comparisons", len(distances), 28, TABLE),
              check_bound("Minimum sampled distance across the eight circles",
                          min(distances.values()), "Full-state distance on two 4096-phase component grids", lower=1e-5),
              check_bound("C2 twofold rotation discrepancy",
                          abs(float(2 * circles["C2_x2_omega"] - circles["C2_omega"]) / np.pi),
                          "Saved return rotations", upper=1e-5))
    ctx.save_json("circle_evidence.json", dict(first_crossing=crossing, sampled_pairwise_distances=distances))


def _check_long_trajectories(ctx, spec, ref):
    with np.load(ctx.frozen(FROZEN + "selected_200m.npz")) as data:
        h = np.round(data["h"] * 1e6, 8)
        rates = np.stack([data["rates_100m_per_P"], data["rates_200m_per_P"]], axis=1)
        ctx.check(check_equal("Selected ray learning rates (10^6 h)", h, ref["ray_h"], TABLE),
                  check_equal("Cumulative additional P returns", data["additional_returns"],
                              [200_000_000, 200_000_000], TABLE),
                  check_equal("Saved ray scales", data["ray_scale"], [0.75, 0.75], "A_sym C0-ray receipts"),
                  check_equal("All saved leading QR blocks are positive at 100m and 200m P",
                              (rates > 0).sum(axis=-1), [[4, 4], [4, 4]], "A_sym C0-ray receipts",
                              note="These are the saved checkpoint windows."))
        for rate, tail in zip(data["h"], data["tail"], strict=True):
            replay = rmsprop_iterate(tail[:-1], float(rate), spec, 2 * int(data["sample_stride"]))
            ctx.check(check_close(f"h={rate:.4g}: final two saved orbit links", replay, tail[1:],
                                  "Fresh A_sym map replay from saved samples", atol=2e-11))
        ctx.save_npz("ray_checkpoint_spectra.npz", h=data["h"], rates_per_P=rates)


def _check_carried_scan(ctx, ref):
    summaries = []
    with np.load(ctx.frozen(FROZEN + "later_spectra.npz")) as data:
        for event in ref["later_brackets"]:
            lo, hi = event["bracket"]
            for chain in event["chains"]:
                h = np.round(data[f"{chain}_h"] * 1e6, 9)
                selected = (lo <= h) & (h <= hi)
                h = h[selected]
                rates = data[f"{chain}_blocks"][selected].mean(axis=1) / 2
                counts = data[f"{chain}_nclus"][selected]
                peak = int(rates[:, 1].argmax())
                source = f"Archived carried QR blocks, chain {chain}; rates per iterate of G"
                ctx.check(check_equal(f"{chain}, q={event['q']}: sampled bracket (10^6 h)",
                                      h[[0, -1]], [lo, hi], TABLE),
                          check_bound(f"{chain}, q={event['q']}: absolute second-rate peak",
                                      abs(float(rates[peak, 1])), source, upper=2e-6))
                summaries.append(dict(chain=chain, q=event["q"], h_1e6=h.tolist(),
                                      rates_per_G=rates.tolist(), section_counts=counts.tolist(),
                                      discrete_sections=data[f"{chain}_discrete"][selected].tolist()))
        h = np.round(data["OU_h"] * 1e6, 9)
        first = np.flatnonzero(np.all(data["OU_blocks"][:, :, 0] > 0, axis=1))[0]
        ctx.check(check_rounds_to("Fine scan: first all-positive leading QR blocks (10^6 h)",
                                  h[first], ref["positive_onset"], TABLE),
                  check_rounds_to("Leading mean at first all-positive point, per G",
                                  data["OU_blocks"][first, :, 0].mean() / 2, "1.7e-5", "Archived OU chain"))
    ctx.save_json("carried_spectrum_brackets.json", dict(brackets=summaries, first_all_positive_h_1e6=float(h[first])))
