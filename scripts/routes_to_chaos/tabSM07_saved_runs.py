"""Table SM7: the second torus-doubling sequence, the saved circles and two long orbits, checked by evaluating G.

The saved circles are evaluated with the FMA-free map G. The second sequence is read from the saved runs of
two scans in h, an ascending scan U and a finer scan OU, and of three restarted intervals
(bracket1_R to bracket3_R) that repeat parts of U with a different jitter (10^6, 4 x 10^6 or 7 x 10^6
P returns discarded, 10^7 measured). Strand counts are recomputed from the saved section cluster counts,
and FTLEs are reported per G step (rates per P divided by 2).
"""

import json
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from rmsprop_dynamics.circles.fourier import evaluate_grid
from rmsprop_dynamics.circles.quality import direct_point_defects
from rmsprop_dynamics.model.maps import rmsprop_iterate
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, check_true
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "tabSM07_saved_runs"
TITLE = "Table SM7, first doubling, eight circles, and saved trajectory spectra"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "inputs/saved/routes_to_chaos/cns_first_crossing.json",
    "inputs/saved/routes_to_chaos/cns_sampled_circles.npz",
    "inputs/saved/routes_to_chaos/second_cascade_10m.npz",
    "inputs/saved/routes_to_chaos/second_cascade_summary.json",
    "inputs/saved/routes_to_chaos/selected_200m.npz",
)
OUTPUTS = (
    "outputs/tabSM07_saved_runs/data/circle_evidence.json",
    "outputs/tabSM07_saved_runs/data/ray_checkpoint_spectra.npz",
    "outputs/tabSM07_saved_runs/data/second_cascade_brackets.json",
)
PAPER_FIGURES = {}
TABLE = "Table SM7"
SAVED = "inputs/saved/routes_to_chaos/"


Options = BaseOptions


def run(options=None):
    """Check three groups of rows of Table SM7 against saved runs: the circles, the long orbits and the second sequence.

    Writes the circle comparison, the rates of the long orbits per P, and the doubling brackets.
    """
    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, "runtime")
    ref = ctx.reference()
    with np.load(ctx.saved("routes_to_chaos/cns_sampled_circles.npz")) as circles:
        _check_circles(ctx, circles, spec, ref)
    _check_long_trajectories(ctx, spec, ref)
    _check_second_cascade(ctx, ref["long_window"])
    return ctx.finish(model_binding(spec, model))


def _check_circles(ctx, circles, spec, ref):
    """Check the saved circles of Table SM7 with the map G: first crossing, invariance and separation.

    ``circles`` holds the pairs (K1, K2, omega) of eight circles and of the first daughter circle. Each
    must satisfy the exchange and return equations between the grid points, and any two of the eight
    must be at least 1e-5 apart on the sampled grids. Writes circle_evidence.json.
    """
    crossing = json.loads(ctx.saved("routes_to_chaos/cns_first_crossing.json").read_text())
    bracket = [float.fromhex(crossing[key]) * 1e6 for key in ("h_lo", "h_hi")]
    for h, side in zip(bracket, ("low", "high"), strict=True):
        ctx.check(check_rounds_to(f"First C_NS crossing, {side} endpoint (10^6 h)",
                                  h, ref["first_crossing"], TABLE))
    ctx.check(check_true("Opposite leading normal rate signs at the first crossing",
                         crossing["rate_lo"] < 0 < crossing["rate_hi"], SAVED + "cns_first_crossing.json"),
              check_equal("First-crossing sampled line holonomy", crossing["holonomy"]["holonomy"],
                          -1, SAVED + "cns_first_crossing.json"))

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
                                  exchange, SAVED + "cns_sampled_circles.npz, evaluated with G", upper=1e-8),
                      check_bound(f"{label}, component {component}: off-grid return defect",
                                  returned, SAVED + "cns_sampled_circles.npz, evaluated with G", upper=1e-8))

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
                          SAVED + "cns_sampled_circles.npz (return rotations)", upper=1e-5))
    ctx.save_json("circle_evidence.json", dict(first_crossing=crossing, sampled_pairwise_distances=distances))


def _check_long_trajectories(ctx, spec, ref):
    """Check the saved long orbits of two selected starts, at h = 1.0536e-6 and 1.0539e-6 (``selected_200m.npz``).

    The leading QR rates of all blocks must be positive after 10^8 and 2 x 10^8 returns, and the map G
    must carry each saved tail state to the next one. Saves the rates per P of these two orbits in
    ``ray_checkpoint_spectra.npz``.
    """
    with np.load(ctx.saved("routes_to_chaos/selected_200m.npz")) as data:
        h = np.round(data["h"] * 1e6, 8)
        rates = np.stack([data["rates_100m_per_P"], data["rates_200m_per_P"]], axis=1)
        ctx.check(check_equal("Learning rates of the selected starts (10^6 h)", h, ref["selected_h"], TABLE),
                  check_equal("Cumulative additional P returns", data["additional_returns"],
                              [200_000_000, 200_000_000], TABLE),
                  check_equal("All saved leading QR blocks are positive at 100m and 200m P",
                              (rates > 0).sum(axis=-1), [[4, 4], [4, 4]], TABLE,
                              note="These are the saved checkpoint windows."))
        for rate, tail in zip(data["h"], data["tail"], strict=True):
            iterated = rmsprop_iterate(tail[:-1], float(rate), spec, 2 * int(data["sample_stride"]))
            ctx.check(check_close(f"h={rate:.4g}: final two saved orbit links", iterated, tail[1:],
                                  SAVED + "selected_200m.npz, iterated with G", atol=2e-11))
        ctx.save_npz("ray_checkpoint_spectra.npz", h=data["h"], rates_per_P=rates)


def _strand_counts(chain, base_clusters, base_strands, lead_cut_per_G):
    """Return the number of strands of the attractor at each learning rate of a chain, NaN where it is not resolved.

    ``chain`` holds the saved numbers of clusters of the orbit on three sections. A section gives the
    count base_strands times nclus / base_clusters when it is discrete, and a count is accepted if two
    sections agree and the leading rate is at most ``lead_cut_per_G`` per step of G.
    """
    rates = chain["rates_per_P"] / 2
    estimates = np.where(chain["discrete"], base_strands * chain["nclus"] / base_clusters, np.nan)
    strands = np.full(len(chain["h"]), np.nan)
    for i, (row, leading) in enumerate(zip(estimates, rates[:, 0], strict=True)):
        if leading > lead_cut_per_G:
            continue
        for count in row[np.isfinite(row)]:
            if np.count_nonzero(np.abs(row - count) < 1e-9) >= 2:
                strands[i] = count
                break
    return strands


def _strand_changes(chain, strands):
    """Return the changes of the resolved strand count along a chain, as a list of dicts in scan order.

    Each gives the two counts, the last learning rate with the former and the first with the latter,
    the number of unresolved rows between, and the maximum of the second exponent (per step of G)
    between them with its learning rate.
    """
    second = chain["rates_per_P"][:, 1] / 2
    out, last = [], None
    for i, q in enumerate(strands):
        if np.isnan(q):
            continue
        if last is not None and q != strands[last]:
            j = last + int(np.argmax(second[last:i + 1]))
            out.append(dict(q_from=float(strands[last]), q_to=float(q), h_last_from=float(chain["h"][last]),
                            h_first_to=float(chain["h"][i]), n_unresolved_between=int(i - last - 1),
                            lambda2_max_in_bracket_per_G=float(second[j]), h_lambda2_max=float(chain["h"][j])))
        last = i
    return out


def _check_second_cascade(ctx, ref):
    """Check the second torus-doubling sequence of Table SM7 and its onset against the saved chains.

    Strand counts and their changes are recomputed for the ascending chain U, the restarts R and the
    fine chain OU, and compared with the saved summary and the printed brackets. The onset is the
    first learning rate of OU with a leading FTLE per step of G above the cutoff. Writes
    second_cascade_brackets.json.
    """
    summary = json.loads(ctx.saved("routes_to_chaos/second_cascade_summary.json").read_text())
    with np.load(ctx.saved("routes_to_chaos/second_cascade_10m.npz")) as data:
        arrays = {key: data[key] for key in data.files}
    names = ("U", "bracket1_R", "bracket2_R", "bracket3_R", "OU")
    chains = {name: {key: arrays[f"{name}_{key}"] for key in
                     ("h", "rates_per_P", "lead_blocks_per_P", "meta", "nclus", "discrete")} for name in names}
    source = SAVED + "second_cascade_10m.npz; FTLEs per iteration of G"
    protocol = ref["protocol"]
    meta = np.vstack([chain["meta"] for chain in chains.values()])
    ctx.check(check_equal("Measured P in every row", sorted(set(meta[:, 0].tolist())), [protocol["measured_P"]],
                          "Section SM4.2"),
              check_equal("Discarded P before the 10,000 P QR warm-up",
                          sorted(set((meta[:, 1] - protocol["warm_P"]).tolist())), protocol["discard_P"],
                          "Section SM4.2"),
              check_true("Every row valid", np.all(meta[:, 2] == 1), SAVED + "second_cascade_10m.npz"),
              check_equal("U rows equal the saved summary", len(chains["U"]["h"]), summary["U"]["rows"],
                          SAVED + "second_cascade_summary.json"))
    base_clusters, base_strands = arrays["base_nclus"], int(arrays["q_base"])
    changes = {name: _strand_changes(chain, _strand_counts(chain, base_clusters, base_strands,
                                                           ref["lead_cut_per_G"]))
               for name, chain in chains.items()}
    recorded = dict(U=summary["U"]["strand_changes"], OU=summary["OU"]["strand_changes"],
                    **{r["name"]: r["strand_changes"] for r in summary["coarse_bracket_restarts"]})
    for name in names:
        key = ("q_from", "q_to", "h_last_from", "h_first_to", "n_unresolved_between", "h_lambda2_max",
               "lambda2_max_in_bracket_per_G")
        ctx.check(check_equal(f"{name}: recomputed strand changes equal the saved summary",
                              [[c[k] for k in key] for c in changes[name]],
                              [[c[k] for k in key] for c in recorded[name]], SAVED + "second_cascade_summary.json"))
    principal = changes["U"][:3] + changes["OU"][:1]
    ctx.check(check_equal("Strand counts along the followed attractor",
                          [c["q_from"] for c in principal] + [principal[-1]["q_to"]] if principal else [],
                          ref["strands"], "Table SM7 and Section 7.3"))
    summaries = []
    for index, (change, printed, near) in enumerate(zip(principal, ref["brackets"], ref["main_text_near"],
                                                        strict=True), 1):
        lo, hi = change["h_last_from"] * 1e6, change["h_first_to"] * 1e6
        ctx.check(check_rounds_to(f"Doubling {index}: lower sampled rate (10^6 h)", lo, printed[0], TABLE),
                  check_rounds_to(f"Doubling {index}: upper sampled rate (10^6 h)", hi, printed[1], TABLE),
                  check_rounds_to(f"Doubling {index}: bracket midpoint (10^6 h)", (lo + hi) / 2, near,
                                  "main Section 7.3"),
                  check_bound(f"Doubling {index}: second-FTLE maximum in the bracket, per G",
                              change["lambda2_max_in_bracket_per_G"], source,
                              lower=-ref["second_peak_bound_per_G"], upper=0.0))
        if index <= 3:
            restart = changes[f"bracket{index}_R"]
            inside = bool(restart) and all(lo - 1e-9 <= c["h_last_from"] * 1e6 and c["h_first_to"] * 1e6 <= hi + 1e-9
                                           for c in restart)
            ctx.check(check_true(f"Doubling {index}: alternate-jitter restart changes strands inside the bracket",
                                 inside, SAVED + "second_cascade_10m.npz (R restarts)"))
        summaries.append(dict(change, h_1e6=[lo, hi]))
    onset = ref["onset"]
    fine = chains["OU"]
    h = fine["h"] * 1e6
    leading = fine["rates_per_P"][:, 0] / 2
    above = np.flatnonzero(leading > onset["cutoff_per_G"])
    first_h = float(fine["h"][above[0]]) if above.size else float("nan")
    first = first_h * 1e6
    ctx.check(check_rounds_to("First exceedance of 2e-5 per G (10^6 h)", first, onset["first_exceedance"], TABLE),
              check_rounds_to("First exceedance, main text (10^6 h)", first, onset["main_text"], "main Section 7.3"),
              check_close("First exceedance equals the saved summary", first_h,
                          summary["OU"]["first_above_threshold_h"], SAVED + "second_cascade_summary.json"))
    i = int(np.argmin(np.abs(h - float(onset["positive_blocks_h"]))))
    ctx.check(check_rounds_to("Sampled rate below the exceedance (10^6 h)", h[i], onset["positive_blocks_h"], TABLE),
              check_rounds_to("Leading FTLE there, per G", leading[i], onset["positive_blocks_value_per_G"], TABLE),
              check_true("Leading FTLE positive in every block there", np.all(fine["lead_blocks_per_P"][i] > 0), TABLE))
    ctx.note(second_sequence_brackets_h_1e6=[s["h_1e6"] for s in summaries], second_sequence_first_exceedance=first)
    ctx.save_json("second_cascade_brackets.json", dict(unit="h / 10^-6; FTLE per G", brackets=summaries,
                                                       restarts={n: changes[n] for n in names if "_R" in n},
                                                       first_exceedance_h_1e6=first,
                                                       leading_at_positive_blocks_per_G=float(leading[i])))
