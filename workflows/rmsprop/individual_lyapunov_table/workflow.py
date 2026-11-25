"""Table SM3, individual Lyapunov estimates.

Recomputes the d=3 and Adam estimates in paper mode and reads the d=2 and d=4/5 values from the corresponding workflows. Estimates are per one-step map, with window counts in the stated units.
"""

from dataclasses import replace
import json

import numpy as np

from rmsprop_supp.constants import PAPER_ADAM_START, PAPER_START_Z0
from rmsprop_supp.ensemble.lyapunov_protocols import QRExponentOptions, qr_exponents
from rmsprop_supp.kernels.survey_adam import AdamAtlasOptions, survey_adam_cell_clang
from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'individual_lyapunov_table'
TITLE = 'Table SM3, individual Lyapunov estimates'
REQUIRES = ('d2_coexistence', 'd4_d5')
PAPER_FIGURES = {}
PAPER_OPTIONS = {}
Options = BaseOptions
FROZEN = "paper_2026_11/"

def run(options=None):
    """Assemble the seven estimates and check the displayed precision."""
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options())
    model = load_exact_model(ctx.exact_model_path())
    paper = ctx.options.version == "paper"
    if paper:
        spectra, adam = _zero_memory_estimates(ctx, model)
    else:
        spectra = json.loads(ctx.frozen(FROZEN + "h106_lyapunov.json").read_text())
        adam = json.loads(ctx.frozen(FROZEN + "adam_atlas_rates.json").read_text())
    d2_folder = ctx.upstream("d2_coexistence") / "data"
    d4d5_folder = ctx.upstream("d4_d5") / "data"
    d2 = json.loads((d2_folder / "audit.json").read_text())
    rows = {"RMSProp d=3": {"discarded": spectra["discarded_P"], "measured": spectra["measured_P"],
                            "count_unit": "P", "leading": float(np.mean(spectra["leading_per_G"]))},
            "RMSProp d=2": {"discarded": d2["burn_G"], "measured": d2["displayed_consecutive_steps"],
                            "count_unit": "G", "leading": d2["chaos_display_window_FTLE"]}}
    for dimension in (4, 5):
        if not ctx.options.quick:
            source = f"A_sym_d{dimension}_bifurcation.npz" if paper else f"einsum_legacy_d{dimension}.npz"
            with np.load(d4d5_folder / source) as sweep:
                ftle = float(sweep["leading_ftle_per_G"][sweep["h"] == 1.06e-6].item())
            rows[f"RMSProp d={dimension}"] = dict(discarded=55000, measured=20000, count_unit="G", leading=ftle)
    for beta1, leading in adam["rows"]:
        rows[f"Adam beta1={beta1:g}"] = dict(discarded=adam["discarded"], measured=adam["measured"],
                                             count_unit="G_beta1", leading=leading)
    references = ctx.reference()
    if paper:
        references.update({"RMSProp d=3": [250_000, 10_000_000, "3.66e-3"],
                           "RMSProp d=4": [55_000, 20_000, "7.39e-3"],
                           "RMSProp d=5": [55_000, 20_000, "7.11e-3"],
                           "Adam beta1=0": [50_000, 50_000, "2.54e-3"],
                           "Adam beta1=0.01": [50_000, 50_000, "5.91e-3"],
                           "Adam beta1=0.02": [50_000, 50_000, "6.61e-3"]})
    for name, row in rows.items():
        if ctx.options.quick and (paper or name == "RMSProp d=2"):
            continue
        discarded, measured, printed = references[name]
        ctx.check(check_equal(f"{name}: protocol window", [row["discarded"], row["measured"]],
                              [discarded, measured], "Table SM3"),
                  check_rounds_to(f"{name}: leading rate", row["leading"], printed, "Table SM3"))
    ctx.save_json("individual_lyapunov.json", rows)
    return ctx.finish(model_binding(a_sym_spec(model), model))


def _zero_memory_estimates(ctx, model):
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
                  check_bound("Minimum long-run estimate at h=1.06e-6", float(np.min(blocks)), "Table SM7",
                              lower=3.59e-3),
                  check_bound("Maximum long-run estimate at h=1.06e-6", float(np.max(blocks)), "Table SM7",
                              upper=3.73e-3))
    burn, measure = (3000, 2000) if quick else (50_000, 50_000)
    adam = AdamAtlasOptions()
    out = np.empty(5)
    rows = []
    for beta1 in (0., .01, .02):
        survey_adam_cell_clang(np.array(PAPER_ADAM_START), beta1, 1.92e-6, model.a, adam.beta2,
                               adam.one_minus_beta2, model.epsilon, adam.w_floor, adam.norm_floor,
                               burn, measure, 128, 2e-4, 1e-6, out)
        ctx.check(check_equal(f"Adam beta1={beta1:g}: finite orbit and tangent", int(out[4]), 0, "Table SM3"))
        rows.append((beta1, float(out[0])))
    return spectrum, dict(discarded=burn, measured=measure, rows=rows)
