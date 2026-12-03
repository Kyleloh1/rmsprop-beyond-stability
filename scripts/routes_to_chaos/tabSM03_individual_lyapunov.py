"""Table SM3: individual Lyapunov estimates per one-step map.

Recomputes the d = 3 and Adam estimates and reads the d = 2 and d = 4, 5 values from fig11_d2_coexistence and
fig12_d4_d5. The windows are: d = 3 discards 250,000 P and measures 10^7 P returns (four starts); d = 2
discards 500,000 and measures 10^7 G steps; d = 4, 5 discard 100,000 and measure 10^7 G steps; the Adam rows
discard 100,000 and measure 10^7 G_beta1 steps from zero memory and momentum.
"""

from dataclasses import replace
import json

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays, paper_discard
from rmsprop_dynamics.ensemble.lyapunov_protocols import QRExponentOptions, qr_exponents
from rmsprop_dynamics.kernels.adam import AdamAtlasOptions
from rmsprop_dynamics.kernels.survey_adam import survey_adam_cell_fused
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = 'tabSM03_individual_lyapunov'
TITLE = 'Table SM3, individual Lyapunov estimates'
INPUTS = (
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
    "inputs/saved/model/exact_model.json",
    "outputs/fig11_d2_coexistence/data/panel_b.json",
    "outputs/fig11_d2_coexistence/data/d2_portrait_long.npz",
    "outputs/fig12_d4_d5/data/d4_bifurcation.npz",
    "outputs/fig12_d4_d5/data/d4_d5_figure.json",
    "outputs/fig12_d4_d5/data/d5_bifurcation.npz",
)
OUTPUTS = (
    "outputs/tabSM03_individual_lyapunov/data/adam_individual.npz",
    "outputs/tabSM03_individual_lyapunov/data/h106_exponents.npz",
    "outputs/tabSM03_individual_lyapunov/data/individual_lyapunov.json",
    "outputs/tabSM03_individual_lyapunov/data/rmsprop_persistence.npz",
)
PAPER_FIGURES = {}
Options = BaseOptions
# Adam rows of the manuscript (Table SM3): 100,000 discarded and 10^7 measured G_beta1 iterates at h = 1.92e-6.
ADAM_H = 1.92e-6
ADAM_BETA1 = (0., .01, .02)
PAPER_ADAM_WINDOW = (paper_discard(100_000), PAPER_MEASURE)
# Table SM7 prints 3.66e-3 per G at h = 1.06e-6 and says the estimate stays positive over 2 x 10^8 P returns; the
# block estimates of that run are checked against a band chosen around the printed value.
LONG_RUN_BAND = "Table SM7 (band [3.59e-3, 3.73e-3] chosen around the printed 3.66e-3)"


def run(options=None):
    """Collect the leading Lyapunov estimates of Table SM3 from this and other scripts and check the printed digits.

    The estimates are per step of G (or G_beta1). A quick run collects the d = 3, d = 2 and Adam
    rows without comparing them.
    """
    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spectra, adam = _paper_run_estimates(ctx, model)
    d2 = json.loads(ctx.input("outputs/fig11_d2_coexistence/data/panel_b.json").read_text())
    rows = {"RMSProp d=3": {"discarded": spectra["discarded_P"], "measured": spectra["measured_P"],
                            "count_unit": "P", "leading": float(np.mean(spectra["leading_per_G"]))},
            "RMSProp d=2": {"discarded": d2["burn_G"], "measured": d2["displayed_consecutive_steps"],
                            "count_unit": "G", "leading": d2["chaos_display_window_FTLE"]}}
    if not ctx.options.quick:
        with np.load(ctx.input("outputs/fig11_d2_coexistence/data/d2_portrait_long.npz")) as long:
            rows["RMSProp d=2"] = {"discarded": int(long["burn_G"]), "measured": int(long["measure_G"]),
                                   "count_unit": "G", "leading": float(long["ftle"])}
    d4d5_window = json.loads(ctx.input("outputs/fig12_d4_d5/data/d4_d5_figure.json").read_text())
    for dimension in (4, 5):
        if not ctx.options.quick:
            with np.load(ctx.input(f"outputs/fig12_d4_d5/data/d{dimension}_bifurcation.npz")) as sweep:
                ftle = float(sweep["leading_ftle_per_G"][sweep["h"] == 1.06e-6].item())
            rows[f"RMSProp d={dimension}"] = dict(discarded=d4d5_window["burn_G"], measured=d4d5_window["measure_G"],
                                                  count_unit="G", leading=ftle)
    for beta1, leading in adam["rows"]:
        rows[f"Adam beta1={beta1:g}"] = dict(discarded=adam["discarded"], measured=adam["measured"],
                                             count_unit="G_beta1", leading=leading)
    if not ctx.options.quick:
        references = ctx.reference()["paper"]
        for name, row in rows.items():
            discarded, measured, printed = references[name]
            ctx.check(check_equal(f"{name}: protocol window", [row["discarded"], row["measured"]],
                                  [discarded, measured], "Table SM3"),
                      check_rounds_to(f"{name}: leading rate", row["leading"], printed, "Table SM3"))
    ctx.save_json("individual_lyapunov.json", rows)
    return ctx.finish(model_binding(model_spec(model), model))


def _paper_run_estimates(ctx, model):
    """Compute and save the d = 3 and the Adam estimates of Table SM3; return (d = 3 record, Adam record).

    d = 3: four nearby starts at h = 1.06e-6, from the QR of the tangent cocycle of P. A full run also
    measures 2 x 10^8 returns at three learning rates, to bound the spread of the block rates.
    Adam: one survey cell at h = 1.92e-6 for each beta1. Rates are per step of G (or G_beta1); the records hold the
    discarded and measured counts and the leading rates.
    """
    start = np.tile(PAPER_START_Z0, (4, 1))
    start[1:, :3] += np.eye(3) * 1e-6
    quick = ctx.options.quick
    options = QRExponentOptions(burn=3_000, warm=1_000, measure=10_000) if quick else QRExponentOptions()
    fit = qr_exponents(start, 1.06e-6, model.a, options, ctx.options.workers)
    ctx.save_npz("h106_exponents.npz", h=fit.h, starts=start, blocks_per_G=fit.block_rates, exponents=fit.exponents)
    spectrum = dict(discarded_P=options.burn, measured_P=options.measure, leading_per_G=fit.exponents[:, 0])
    if not quick:
        ctx.check(check_bound("Four-start spread", float(np.ptp(fit.exponents[:, 0])), "Section SM3.5",
                              upper=1.1e-4),
                  check_true("Positive estimates across the four starts", (fit.block_rates > 0).all(),
                             "Section SM3.5"))
        h = np.array([1.06e-6, 1.0536e-6, 1.0539e-6])
        long = qr_exponents(np.tile(PAPER_START_Z0, (h.size, 1)), h, model.a,
                            replace(options, measure=200_000_000, blocks=20), ctx.options.workers)
        ctx.save_npz("rmsprop_persistence.npz", h=h, start=PAPER_START_Z0, blocks_per_G=long.block_rates)
        blocks = long.block_rates[0, :, 0]
        ctx.check(check_true("Positive estimates in all long-run blocks", (long.block_rates > 0).all(), "Table SM7"),
                  check_bound("Minimum long-run estimate at h=1.06e-6", float(np.min(blocks)), LONG_RUN_BAND,
                              lower=3.59e-3),
                  check_bound("Maximum long-run estimate at h=1.06e-6", float(np.max(blocks)), LONG_RUN_BAND,
                              upper=3.73e-3))
    burn, measure = (3000, 2000) if quick else PAPER_ADAM_WINDOW
    adam = AdamAtlasOptions()
    out = np.empty((len(ADAM_BETA1), 5))
    rows = []
    for i, beta1 in enumerate(ADAM_BETA1):
        survey_adam_cell_fused(np.array(PAPER_ADAM_START), beta1, ADAM_H, model.a, adam.beta2,
                               adam.one_minus_beta2, model.epsilon, adam.w_floor, adam.norm_floor,
                               burn, measure, 128, 2e-4, 1e-6, out[i])
        ctx.check(check_equal(f"Adam beta1={beta1:g}: finite orbit and tangent", int(out[i, 4]), 0, "Table SM3"))
        rows.append((beta1, float(out[i, 0])))
    ctx.save_npz("adam_individual.npz", beta1=np.array(ADAM_BETA1), z0=np.array(PAPER_ADAM_START), data=out,
                 burn=np.int64(burn), measure=np.int64(measure))
    check_long_window_arrays(ctx, "adam_individual.npz")
    return spectrum, dict(discarded=burn, measured=measure, rows=rows)
