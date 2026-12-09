"""Table SM7: doublings, onset and 40-start census of the attractor followed from C2.

Reads the saved census and the five saved scans in h that carry the attractor from C2, named S1-S4 and S7 in
the saved data (S1-S4 at increasing h, and S7 a finer scan near the onset), with 10^7 measured P returns each.
The local linear fits of the parent and daughter second Lyapunov estimates are refitted with numpy.polyfit and
compared with the saved fit record, the onset is the first exceedance of the cutoff on the fine scan S7, and
the census classes are recomputed from the saved full-window rates. Chain and census rates are stored per P =
G o G return; the fits use the second exponent per G step (rate / 2). Learning rates are compared in units of
1e-6 with the printed strings.
"""

import json
from itertools import product

import numpy as np

from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = 'tabSM07_c2_doublings'
TITLE = 'Table SM7, C2 doublings'
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "inputs/saved/routes_to_chaos/c2_carried_chains_10m.npz",
    "inputs/saved/routes_to_chaos/c2_carried_runs.json",
    "inputs/saved/routes_to_chaos/c2_census_10m.json",
    "inputs/saved/routes_to_chaos/c2_census_10m.npz",
    "inputs/saved/routes_to_chaos/c2_doublings_10m.json",
    "inputs/saved/routes_to_chaos/c2_first_crossing_10m.json",
)
OUTPUTS = (
    "outputs/tabSM07_c2_doublings/data/c2_census.json",
    "outputs/tabSM07_c2_doublings/data/c2_doublings.json",
    "outputs/tabSM07_c2_doublings/data/c2_onset.json",
)
PAPER_FIGURES = {}
SM42 = "Section SM4.2"
SAVED = "inputs/saved/routes_to_chaos/"


Options = BaseOptions


def run(options=None):
    """Check the Table SM7 rows of the attractor followed from C2 against the saved runs, and save what is recomputed.

    Uses the saved chains and census: the doublings are refitted, the onset is located, and the
    census classes are recomputed.
    """
    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    ref = ctx.reference()["long_window"]
    _long_window_cascade(ctx, ref)
    _long_window_census(ctx, ref["census"])
    return ctx.finish(model_binding(model_spec(model), model))


def _fit_events(chains, events):
    """Estimate the doublings of C2 from the saved chain rates; return one record per entry of ``events``.

    Each entry is (chain, guess, width), with h in units of 1e-6. Near the guess, the four parent
    rates just below it and the four daughter rates just above it, at which the second exponent (per
    step of G) is negative, are fitted by lines; the estimate is the mean of their zeros. On chain S7
    it is instead the h of the largest second exponent.
    """
    out = []
    for segment, guess, width in events:
        h = chains[f"{segment}_h"] * 1e6
        l2 = chains[f"{segment}_rates_per_P"][:, 1] / 2
        parent = np.where((h < guess) & (h > guess - width) & (l2 < 0))[0][-4:]
        daughter = np.where((h > guess) & (h < guess + width) & (l2 < 0))[0][:4]
        row = dict(segment=segment, guess=guess, parent_h=h[parent].tolist(), parent_l2=l2[parent].tolist(),
                   daughter_h=h[daughter].tolist(), daughter_l2=l2[daughter].tolist())
        if segment == "S7":
            window = np.where((h > guess - width) & (h < guess + width))[0]
            j = window[np.argmax(l2[window])]
            row.update(h_doubling=float(h[j]), half_spread=5e-8, l2_at_peak=float(l2[j]))
        else:
            sp, ap = np.polyfit(h[parent], l2[parent], 1)
            sd, ad = np.polyfit(h[daughter], l2[daughter], 1)
            zp, zd = -ap / sp, -ad / sd
            row.update(parent_zero=zp, daughter_zero=zd, h_doubling=0.5 * (zp + zd), half_spread=0.5 * abs(zp - zd))
        out.append(row)
    return out


def _long_window_cascade(ctx, ref):
    """Check the doublings, the ratios of successive spacings between them and the onset of the attractor followed from C2 (Table SM7 and Section SM4.2).

    ``ref`` holds the printed values. The first doubling is the sign change of the leading normal rate
    of C2, interpolated between the two saved learning rates; the later ones come from ``_fit_events``. The
    onset is the first learning rate of chain S7 whose leading rate per P exceeds the cutoff. Writes
    c2_doublings.json and c2_onset.json.
    """
    runs = json.loads(ctx.saved("routes_to_chaos/c2_carried_runs.json").read_text())
    record = json.loads(ctx.saved("routes_to_chaos/c2_doublings_10m.json").read_text())
    first_crossing = json.loads(ctx.saved("routes_to_chaos/c2_first_crossing_10m.json").read_text())
    with np.load(ctx.saved("routes_to_chaos/c2_carried_chains_10m.npz")) as data:
        chains = {key: data[key] for key in data.files}
    protocol = ref["protocol"]
    segments = [segment for segment, _, _ in ref["fit_events"]]
    names = sorted(set(segments))
    carried = SAVED + "c2_carried_runs.json"
    ctx.check(check_equal("Carried chains", sorted(runs), names, carried),
              check_equal("Measured P per learning rate", sorted({r["measured_P"] for r in runs.values()}),
                          [protocol["measured_P"]], SM42),
              check_equal("QR warm-up P", sorted({r["warm_P"] for r in runs.values()}), [protocol["warm_P"]], SM42),
              check_equal("Discarded P ('3 or 5 million')", sorted({r["burn_P"] for r in runs.values()}),
                          protocol["burn_P"], SM42),
              check_equal("Rows per chain match the saved record", [len(chains[f"{n}_h"]) for n in names],
                          [runs[n]["n_learning_rates"] for n in names], carried),
              check_true("Every carried row valid", all(chains[f"{n}_ok"].all() for n in names),
                         SAVED + "c2_carried_chains_10m.npz"))

    # First doubling: the leading normal exponent of C2 changes sign on the stored circles.
    rows = first_crossing["rows"]
    final = [next(r for r in row["rows"] if r["horizon"] == protocol["measured_P"]) for row in rows]
    lead = [r["weighted"][0] for r in final]
    first = float(np.interp(0, lead, [row["h"] for row in rows]))
    ctx.check(check_equal("First crossing: pull and measured P", sorted({(r["pull"], r["horizon"]) for r in final}),
                          [(protocol["normal_pull_P"], protocol["measured_P"])], SAVED + "c2_first_crossing_10m.json"),
              check_true("Leading normal sign change of C2 on the stored bracket", lead[0] < 0 < lead[1], SM42),
              check_close("First crossing equals the saved interpolation", first, first_crossing["zero"],
                          SAVED + "c2_first_crossing_10m.json"),
              check_rounds_to("First doubling (10^6 h)", first * 1e6, ref["first_doubling"], "Table SM7 and Section SM4.2"))

    # Later doublings: refit from the chain rates, compare with the saved record and the printed values.
    events = _fit_events(chains, ref["fit_events"])
    saved = record["events"]
    ctx.check(check_equal("Number of carried-chain doublings", len(events), ref["doublings"], "Table SM7"),
              check_equal("Fit points equal the saved record",
                          [(e["parent_h"], e["daughter_h"]) for e in events],
                          [(e["parent_h"], e["daughter_h"]) for e in saved], SAVED + "c2_doublings_10m.json"),
              check_close("Doubling estimates equal the saved record", [e["h_doubling"] for e in events],
                          record["h_doublings"], SAVED + "c2_doublings_10m.json", atol=1e-12))
    hs = np.array([e["h_doubling"] for e in events])
    ctx.check(check_true("Ordered estimates", np.all(np.diff(hs) > 0), "Table SM7"))
    for index, (value, printed) in enumerate(zip(hs[1:], ref["later_doublings"], strict=True), 2):
        ctx.check(check_rounds_to(f"Doubling {index} (10^6 h)", value, printed, SM42))
    ctx.check(check_rounds_to("Last doubling (10^6 h)", hs[-1], ref["last_doubling"], "Table SM7"))
    ratios = np.diff(hs)[:-1] / np.diff(hs)[1:]
    for index, (value, printed) in enumerate(zip(ratios, ref["spacing_ratios"], strict=True), 1):
        ctx.check(check_rounds_to(f"Spacing ratio {index}", value, printed, SM42))
    late = [i for i, e in enumerate(events) if e["segment"] == "S7"][-3:]
    corners = []
    for signs in product((-1, 1), repeat=3):
        d = [hs[i] + s * events[i]["half_spread"] for i, s in zip(late, signs)]
        corners.append((d[1] - d[0]) / (d[2] - d[1]))
    step = float(np.median(np.diff(chains["S7_h"])))
    ctx.check(check_rounds_to("S7 sampling step in h", step, ref["late_step_h"], SM42),
              check_rounds_to("Last ratio, smallest value within one step", min(corners), ref["last_ratio_range"][0],
                              SM42),
              check_rounds_to("Last ratio, largest value within one step", max(corners), ref["last_ratio_range"][1],
                              SM42))

    # Onset on the fine chain S7: full-window leading FTLE per P against the cutoff.
    onset = ref["onset"]
    h, rates, blocks = chains["S7_h"], chains["S7_rates_per_P"], chains["S7_lead_blocks_per_P"]
    above = np.flatnonzero(rates[:, 0] > onset["cutoff_per_P"])
    first_above = float(h[above[0]]) if above.size else float("nan")
    ctx.check(check_rounds_to("First exceedance of the cutoff (10^6 h)", first_above * 1e6, onset["first_exceedance"],
                              "Table SM7 and Section SM4.2"),
              check_rounds_to("First exceedance, main text (10^6 h)", first_above * 1e6, onset["main_text"],
                              "main Section 7.2"),
              check_close("First exceedance equals the saved carried-chain record", first_above,
                          runs["S7"]["first_single_window_h"], carried))
    i = int(np.argmin(np.abs(h * 1e6 - float(onset["positive_quarters_h"]))))
    ctx.check(check_rounds_to("Sampled rate with positive quarters (10^6 h)", h[i] * 1e6, onset["positive_quarters_h"],
                              SM42),
              check_true("Leading FTLE positive in each quarter", np.all(blocks[i] > 0), SM42),
              check_rounds_to("Leading FTLE there, per P", rates[i, 0], onset["positive_quarters_value"], SM42))
    j = int(np.argmin(np.abs(h * 1e6 - float(onset["near_zero_h"]))))
    ctx.check(check_rounds_to("Later sampled rate (10^6 h)", h[j] * 1e6, onset["near_zero_h"], SM42),
              check_bound("Leading FTLE there is close to zero, per P", abs(rates[j, 0]), SM42,
                          upper=onset["near_zero_tolerance_per_P"]))
    ratio_range = [float(min(corners)), float(max(corners))]
    ctx.note(first_crossing_h=first, doublings_h_1e6=hs.tolist(), spacing_ratios=ratios.tolist(),
             last_ratio_range=ratio_range, first_exceedance_h=first_above)
    ctx.save_json("c2_doublings.json", dict(unit="h / 10^-6, second exponent per G", events=events,
                                            successive_spacing_ratios=ratios.tolist(),
                                            last_ratio_range=ratio_range))
    ctx.save_json("c2_onset.json", dict(unit="per P", cutoff_per_P=onset["cutoff_per_P"], h=h.tolist(),
                                        leading_per_P=rates[:, 0].tolist(), quarter_leading_per_P=blocks.tolist(),
                                        first_exceedance_h=first_above))


def _classify(rates, rule):
    """Return the census class of one run from its rates per P: 'chaotic', 'torus', 'circle' or 'other'.

    ``rates`` holds the leading and second rates over the whole window and ``rule`` the cutoffs.
    """
    if rates[0] > rule["chaotic_above"]:
        return "chaotic"
    if abs(rates[0]) < rule["zero_band"] and abs(rates[1]) < rule["zero_band"]:
        return "torus"
    if abs(rates[0]) < rule["zero_band"] and rates[1] < -rule["zero_band"]:
        return "circle"
    return "other"


def _long_window_census(ctx, ref):
    """Recompute and check the census of 40 starts per learning rate near C2 (Table SM7).

    Each saved run is classified by ``_classify``; the classes and class counts must equal the saved ones,
    and the first learning rates with chaotic runs the printed ones. Writes c2_census.json.
    """
    census_record = json.loads(ctx.saved("routes_to_chaos/c2_census_10m.json").read_text())
    with np.load(ctx.saved("routes_to_chaos/c2_census_10m.npz")) as data:
        census = {key: data[key] for key in data.files}
    h, grid, rates, blocks = census["h"], census["h_grid"], census["rates_per_P"], census["lead_blocks_per_P"]
    ctx.check(check_equal("Census protocol (discarded, warm-up, measured P)",
                          [census_record[key] for key in ("burn_P", "warm_P", "total_measured_P")],
                          ref["protocol_P"], SM42),
              check_equal("Starts per learning rate", len(census["labels"]), ref["starts"], "Table SM7"),
              check_equal("Learning rates", len(grid), ref["rates"], "Table SM7"),
              check_rounds_to("Lowest census rate (10^6 h)", grid[0] * 1e6, ref["range"][0], "Table SM7"),
              check_rounds_to("Highest census rate (10^6 h)", grid[-1] * 1e6, ref["range"][1], "Table SM7"),
              check_true("Every census run valid", census["ok"].all(), SAVED + "c2_census_10m.npz"))
    kind = np.array([_classify(r, ref["rule"]) for r in rates])
    ctx.check(check_true("Recomputed classes equal the saved classes", np.array_equal(kind, census["kind"]),
                         SAVED + "c2_census_10m.npz"))
    counts = [{str(c): int(n) for c, n in zip(*np.unique(kind[h == x], return_counts=True), strict=True)}
              for x in grid]
    ctx.check(check_true("Per-rate class counts equal the saved census record",
                         counts == [row["counts"] for row in census_record["rows"]], SAVED + "c2_census_10m.json"),
              check_equal("Class totals (circle, torus, other, chaotic)",
                          [int(np.count_nonzero(kind == c)) for c in ("circle", "torus", "other", "chaotic")],
                          ref["totals"], ref["totals_source"]))
    chaotic = np.array([c.get("chaotic", 0) for c in counts])
    rows_with = np.flatnonzero(chaotic)
    first, second = (int(rows_with[0]), int(rows_with[1])) if rows_with.size > 1 else (0, 0)
    early = (h == grid[first]) & (kind == "chaotic")
    later = (h == grid[second]) & (kind == "chaotic")
    ctx.check(check_rounds_to("First rate with a run above the cutoff (10^6 h)", grid[first] * 1e6, ref["first_h"],
                              "Table SM7 and Section SM4.2"),
              check_equal("Runs above the cutoff there", int(chaotic[first]), ref["first_count"], "Table SM7"),
              check_bound("Their largest final-quarter |leading FTLE|, per P", float(np.abs(blocks[early, -1]).max()),
                          "Table SM7 ('little late growth') and Section SM4.2", upper=ref["near_zero_per_P"]),
              check_rounds_to("Next rate with runs above the cutoff (10^6 h)", grid[second] * 1e6, ref["next_h"],
                              "Table SM7 and Section SM4.2"),
              check_equal("Runs above the cutoff there", int(chaotic[second]), ref["next_count"], "Table SM7"),
              check_true("Each of them above the cutoff in every quarter",
                         np.all(blocks[later] > ref["rule"]["chaotic_above"]), "Table SM7 and Section SM4.2"),
              info("Chaotic runs whose final quarter is within the near-zero band",
                   int(np.count_nonzero(np.abs(blocks[kind == "chaotic", -1]) < ref["near_zero_per_P"]))))
    ctx.save_json("c2_census.json", dict(unit="per P", rule=ref["rule"], h_grid=grid.tolist(), counts=counts))
