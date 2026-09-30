#!/usr/bin/env python3
"""Build the reference_values.json files of the Section 7 survey workflows (Figures 9-12).

Usage
-----
    RMSPROP_LEGACY_ROOT=/path/to/RMSProp-Dynamics python inputs/reference_builders/build_reference_values_survey.py

What it does
------------
Reads the legacy files named below (read-only) and writes

    sections/s07_parameter_survey/fig09_hessian_orientation_atlas/reference_values.json
    sections/s07_parameter_survey/fig10_h_beta_atlas/reference_values.json
    sections/s07_parameter_survey/fig11_d2_coexistence/reference_values.json
    sections/s07_parameter_survey/fig12_d4_d5/reference_values.json

Independence
------------
Every value is computed here with NumPy, csv, json and hashlib only; the
rmsprop_supp package is not imported, so no reference depends on the code it
verifies. Content hashes are SHA-256 of the raw little-endian C-order bytes of
float64 (or int64) arrays, the definition of rmsprop_supp.io.manifest.sha256_array.
Printed values are typed from main.tex with the line numbers given in each
source field (a_current_draft_paper/overleaf_ready/main.tex as of 2026-09-29).

The statistical count bands of Figure 10 are not extracted from legacy files:
they come from a one-ulp sensitivity experiment described in the
``count_bands`` entry (numbers recorded below).
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from paper_assets_2026_09_30 import paper_asset_entry

ROOT = Path(__file__).resolve().parents[2]
if "RMSPROP_LEGACY_ROOT" not in os.environ:
    raise SystemExit("set RMSPROP_LEGACY_ROOT to the RMSProp-Dynamics project folder")
LEGACY = Path(os.environ["RMSPROP_LEGACY_ROOT"]).resolve()
SURVEY = ROOT / "sections" / "s07_parameter_survey"
MAIN = "a_current_draft_paper/overleaf_ready/main.tex"
EULER = "a_current_draft_paper/reports/euler_norm_2026-09-11"
ADVISOR = "a_current_draft_paper/reports/advisor_revision_2026-09-05"
COEX = "a_current_draft_paper/reports/figure14_coexistence_2026-09-12"
TRANSIENT = "investigations/atlas_transients_2026-09-26/data/check_fig12.json"
SR = "investigations/symmetric_routes_to_chaos_2026-09-27/data"
START = [0.3, 0.4, -0.3, 0.2, 0.2, 0.2]


def file_sha(relative):
    return hashlib.sha256((LEGACY / relative).read_bytes()).hexdigest()


def content_sha(values, dtype="<f8"):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values, dtype=dtype)).tobytes()).hexdigest()


def read_csv(relative):
    with open(LEGACY / relative, newline="") as handle:
        return list(csv.DictReader(handle))


def load_json(relative):
    return json.loads((LEGACY / relative).read_text())


def write(folder, payload):
    path = SURVEY / folder / "reference_values.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", path.relative_to(ROOT))


def legacy(relative):
    return f"RMSProp-Dynamics/{relative}"


# --------------------------------------------------------------- Figure 9
def figure9():
    rows = read_csv(f"{EULER}/euler_max_norm.csv")
    classified = read_csv(f"{EULER}/euler_max_norm_classified.csv")
    old = read_csv(f"{ADVISOR}/euler_50000.csv")
    columns = {"lle": "largest_LE", "e1": "period1_error", "e2": "period2_error", "spread": "tail_spread",
               "scale_max": "scale_max", "scale_median": "scale_median", "median_d1": "median_d1",
               "median_d2": "median_d2"}
    arrays = {k: np.array([float(r[c]) for r in rows]) for k, c in columns.items()}
    angles = np.array([[int(r["theta_x_deg"]), int(r["theta_y_deg"]), int(r["theta_z_deg"])] for r in rows])
    kernel_names = ["", "diverged", "fixed", "period-2", "chaos", "invariant-circle", "other-convergent",
                    "not-classified"]
    kernel = [r["classification"] for r in rows]
    eq_labels = ["fixed point", "period two", "near-zero FTLE", "positive FTLE", "unresolved"]
    eq = [r["classification"] for r in classified]
    check = load_json(TRANSIENT)
    chaotic = [r for r in check["records"] if r["published_class"] == "chaotic"]
    quick = 60
    write("fig09_hessian_orientation_atlas", {
        "_about": ("Reference values of Figure 9 (fig:euler-sweep-classification), built by "
                   "inputs/reference_builders/build_reference_values_survey.py. Content hashes: SHA-256 of raw "
                   "little-endian float64/int64 bytes."),
        "printed": {
            "source": f"{MAIN} lines 1643-1650 (Section 7.1 and caption) and 1405-1414 (eq:euler-classification)",
            "counts": {"period two": 103248, "near-zero FTLE": 6043, "positive FTLE": 2309},
            "total": 111600, "h": 3e-6, "grid_step_deg": 6, "spectrum": [0.5, 0.8, 1.18], "burn_G": 50000,
            "measure_G": 50000, "tail_m": 1024, "tau": 2e-4, "delta": 1e-7, "start": START,
            "slices_y": [-90, -60, -30, 0, 30, 60, 90], "unresolved": 0},
        "legacy_sweep": {
            "source": legacy(f"{EULER}/euler_max_norm.csv") + " (clang++ -O3 -std=c++17 -ffp-contract=off; no FMA)",
            "column_sha256": {k: content_sha(v) for k, v in arrays.items()},
            "angles_sha256": content_sha(angles, "<i8"),
            "kernel_code_sha256": content_sha([kernel_names.index(k) for k in kernel], "<i8"),
            "kernel_class_counts": {n: kernel.count(n) for n in kernel_names if kernel.count(n)},
            "eq_code_source": legacy(f"{EULER}/euler_max_norm_classified.csv") + " (column classification)",
            "eq_code_sha256": content_sha([eq_labels.index(c) for c in eq], "<i8")},
        "quick_first": {
            "source": legacy(f"{EULER}/euler_max_norm.csv") + f", rows 0..{quick - 1}", "rows": quick,
            "column_sha256": {k: content_sha(v[:quick]) for k, v in arrays.items()}},
        "legacy_20260905_first": {
            "source": legacy(f"{ADVISOR}/euler_50000.csv") + f", rows 0..{quick - 1} (median-norm scale; "
                      "clang++ -O3 -std=c++17 -ffp-contract=off)", "rows": quick,
            "column_sha256": {k: content_sha([float(r[c]) for r in old[:quick]]) for k, c in
                              (("lle", "largest_LE"), ("e1", "period1_error"), ("e2", "period2_error"),
                               ("spread", "tail_spread"))}},
        "legacy_audit": {"source": legacy(f"{EULER}/audit.json"), **{k: v for k, v in load_json(
            f"{EULER}/audit.json").items() if k in ("denominator_changed_count", "maximum_denominator_ratio")}},
        "transient": {
            "printed": {"sampled": 231, "moved_to_near_zero": 15, "burn_G": 5_000_000, "measure_G": 2 ** 20},
            "printed_source": f"{MAIN} line 1645 ('With 5x10^6 discarded and 2^20 measured one-step iterates, "
                              "15 of a random subset of 231 positive-FTLE samples move to the near-zero-FTLE class.')",
            "legacy_source": legacy(TRANSIENT) + " (atlas_check.py 'fig12' = Figure 9; atlas_long.cpp built with "
                             "-O3 -fno-fast-math -ffp-contract=off)",
            "seed": [check["seed"], 12], "fraction": 0.10, "minimum": 100,
            "protocol": check["protocol"],
            "legacy_indices": [r["index"] for r in chaotic],
            "legacy_moved_indices": [r["index"] for r in chaotic if r["new_class"] != "chaotic"],
            "legacy_new_class_counts": {"positive FTLE": check["strata"]["chaotic"]["new_class_counts"]["chaotic"],
                                        "near-zero FTLE": check["strata"]["chaotic"]["new_class_counts"][
                                            "quasiperiodic"]},
            "column_sha256": {"lle": content_sha([r["ftle"] for r in chaotic]),
                              "e1": content_sha([r["e1"] for r in chaotic]),
                              "e2": content_sha([r["e2"] for r in chaotic]),
                              "block_min": content_sha([r["block_ftle_min"] for r in chaotic]),
                              "block_max": content_sha([r["block_ftle_max"] for r in chaotic]),
                              "end_state": content_sha([r["end_state"] for r in chaotic])},
            "first_record": {"index": chaotic[0]["index"], "lle_hex": float(chaotic[0]["ftle"]).hex(),
                             "e1_hex": float(chaotic[0]["e1"]).hex(), "e2_hex": float(chaotic[0]["e2"]).hex()}},
    })


# --------------------------------------------------------------- Figure 10
# One-ulp sensitivity experiment (2026-09-29, FMA-free atlas kernel of this
# repository): the start X1, X3 or W1 was multiplied by 1 +- 2^-52 in four
# runs. Largest |change| of the relabelled counts: origin 0, period two 0,
# circles/tori 8, chaotic 8, other 0; underflow cells 0; 18-30 cells changed
# class per run. Bands: 3 x the largest change for the two sensitive classes,
# otherwise +-1 cell or 0.1-0.5 % (whichever is larger), stated per class.
COUNT_BANDS = {"origin": 0.005, "period two": 0.001, "invariant circles / tori": 0.0126,
               "chaotic dynamics": 0.0301, "other samples": 0.5}
RAW_COUNT_BANDS = {"origin": 0.005, "period two": 0.001, "invariant circles / tori": 0.0126,
                   "chaotic dynamics": 0.0301, "other samples": 0.02}
UNDERFLOW_BAND = 0.05


def figure10():
    dtype = np.dtype([("h", "<f8"), ("beta", "<f8"), ("ftle", "<f8"), ("e1", "<f8"), ("e2", "<f8"),
                      ("kind", "<i4"), ("_pad", "V4")])
    raw = np.fromfile(LEGACY / SR / "A_sym_h_beta_atlas_output.bin", dtype=dtype)
    grid = np.load(LEGACY / SR / "A_sym_h_beta_atlas_grid.npz")
    portraits = np.load(LEGACY / SR / "A_sym_h_beta_portraits.npz")
    labels = ["origin", "period two", "invariant circles / tori", "chaotic dynamics", "other samples"]
    kind = raw["kind"].astype(np.int64)
    stopped = (kind == 4) & (raw["ftle"] == 0)
    relabeled = kind.copy()
    relabeled[stopped] = 0
    relabeled[(kind == 4) & (raw["ftle"] != 0) & (raw["e2"] <= 1e-6)] = 1
    receipt = load_json(f"{SR}/A_sym_h_beta_atlas_figure.json")
    write("fig10_h_beta_atlas", {
        "_about": ("Reference values of Figure 10 (fig:rmsprop-h-beta-diagram), built by "
                   "inputs/reference_builders/build_reference_values_survey.py."),
        "printed": {
            "source": f"{MAIN} lines 1656-1676 (Section 7.2 and caption), 1395-1403 "
                      "(eq:two-parameter-classification, m = 128)",
            "counts": {"origin": 800, "period two": 28045, "invariant circles / tori": 1910,
                       "chaotic dynamics": 799, "other samples": 2},
            "h_count": 196, "beta_count": 161, "h_uniform": [0.1e-6, 3e-6, 193], "h_extra": [1e-6, 1.06e-6, 1.92e-6],
            "beta_range": [0.0, 0.999], "burn_G": 12000, "measure_G": 8000, "tail_m": 128, "tau": 1e-3,
            "delta": 1e-6, "start": START},
        "legacy_output": {
            "source": legacy(f"{SR}/A_sym_h_beta_atlas_output.bin") + " (asym_h_beta_atlas.cpp; flags not recorded)",
            "input_source": legacy(f"{SR}/A_sym_h_beta_atlas_input.bin") + " (grid built by an unsaved heredoc)",
            "input_bin_sha256": file_sha(f"{SR}/A_sym_h_beta_atlas_input.bin"),
            "output_bin_sha256": file_sha(f"{SR}/A_sym_h_beta_atlas_output.bin"),
            "grid_h_sha256": content_sha(grid["h"]), "grid_beta_sha256": content_sha(grid["beta"]),
            "column_sha256": {"ftle": content_sha(raw["ftle"]), "e1": content_sha(raw["e1"]),
                              "e2": content_sha(raw["e2"]), "kind": content_sha(kind, "<i8"),
                              "kind_relabeled": content_sha(relabeled, "<i8")},
            "raw_counts": {lab: int((kind == i).sum()) for i, lab in enumerate(labels)},
            "stopped_cells": int(stopped.sum()),
            "stopped_cells_note": "kind 4 with FTLE exactly 0: the legacy 'bad' marker (all are tangent underflow)"},
        "legacy_receipt": {"source": legacy(f"{SR}/A_sym_h_beta_atlas_figure.json"),
                           **{k: receipt[k] for k in ("h_count", "beta_count", "burn_G", "measure_G", "counts",
                                                      "portrait_h_beta", "figure_sha256")}},
        "legacy_portraits": {
            "source": legacy(f"{SR}/A_sym_h_beta_portraits.npz") + " (plot_asym_h_beta_atlas.py:orbit, NumPy A @ x)",
            "sha256": {k: content_sha(portraits[k]) for k in portraits.files},
            "extent": {k: portraits[k].min(axis=0).tolist() + portraits[k].max(axis=0).tolist()
                       for k in portraits.files},
            "extent_order": "min X1, min X2, max X1, max X2"},
        "count_bands": {
            "source": ("one-ulp start-perturbation experiment, 2026-09-29 (see the builder): largest |change| "
                       "origin 0, period two 0, circles/tori 8, chaotic 8, other 0, underflow 0"),
            "relative": COUNT_BANDS, "raw_relative": RAW_COUNT_BANDS, "underflow_relative": UNDERFLOW_BAND},
        "h_star": {"value": 2e-7 / 1.18,
                   "source": "plot_asym_h_beta_atlas.py HSTAR = 2e-7/1.18; main.tex line 1343 h_* ~ 1.69491525423729e-7"},
        "paper_asset_2026_09_30": paper_asset_entry("Parameter-Survey/rmsprop_h_beta_atlas.pdf"),
    })


# --------------------------------------------------------------- Figure 11
def figure11():
    def columns(relative):
        table = np.loadtxt(LEGACY / relative, delimiter=",", skiprows=1)
        return table

    d2 = columns(f"{ADVISOR}/d2_xw.csv")
    d1 = columns(f"{ADVISOR}/d1_xw.csv")
    portrait = columns(f"{ADVISOR}/d2_portrait_xw.csv")
    period2 = columns(f"{COEX}/period2.csv")
    audit = load_json(f"{COEX}/audit.json")

    def sweep(table, relative):
        return {"source": legacy(relative) + " (low_dimensional_xw.cpp, clang++ -O3 -std=c++17 -ffp-contract=off)",
                "rho_sha256": content_sha(table[:, 0]),
                "h_sha256": content_sha(table[:, 1]), "lle_sha256": content_sha(table[:, 2]),
                "cloud_sha256": content_sha(table[:, 3:]), "shape": list(table.shape),
                "lle_max_finite": float(np.nanmax(table[:, 2])),
                "nonfinite_lle": int(np.count_nonzero(~np.isfinite(table[:, 2]))),
                "nonfinite_lle_rho": ([float(table[~np.isfinite(table[:, 2]), 0].min()),
                                       float(table[~np.isfinite(table[:, 2]), 0].max())]
                                      if not np.all(np.isfinite(table[:, 2])) else []),
                "nonfinite_cloud": int(np.count_nonzero(~np.isfinite(table[:, 3:])))}

    write("fig11_d2_coexistence", {
        "_about": ("Reference values of Figure 11 (fig:low-dimensional-bifurcation-clouds), built by "
                   "inputs/reference_builders/build_reference_values_survey.py. CSV values have 17 significant "
                   "digits, so parsing is exact."),
        "printed": {
            "source": f"{MAIN} lines 1689-1729 (Section 7.3.1 and caption)",
            "rho_count": 2259, "rho_range": [0.2, 30.0], "delta_rho": "0.01320", "h_star": 2.5e-7,
            "lambda_max": 0.8, "beta": 0.5, "theta": 0.84975, "cloud_values": 160, "burn_G": 500000,
            "display_G": 20000, "lambda_hat": "0.04824", "rho_panel_b": 15.0, "h_panel_b": 3.75e-6,
            "A2": [["0.669252296871", "-0.148759366311"], ["-0.148759366311", "0.630747703129"]],
            "period2_start": [0.4, -0.4, 0.3, 0.3]},
        "legacy_d2_sweep": sweep(d2, f"{ADVISOR}/d2_xw.csv"),
        "legacy_d1_sweep": sweep(d1, f"{ADVISOR}/d1_xw.csv"),
        "legacy_portrait": {
            "source": legacy(f"{ADVISOR}/d2_portrait_xw.csv") + " (low_dimensional_xw.cpp main)",
            "step_first": int(portrait[0, 0]), "step_last": int(portrait[-1, 0]),
            "states_sha256": content_sha(portrait[:, 1:5]), "log_growth_sha256": content_sha(portrait[:, 5]),
            "display_states_sha256": content_sha(portrait[:20000, 1:5])},
        "legacy_period2": {
            "source": legacy(f"{COEX}/period2.csv") + " (period2.cpp; flags not recorded; the binary contains 11 FMA "
                      "instructions)",
            "states_sha256": content_sha(period2[:, 1:5]),
            "log_growth_sha256": content_sha(period2[:, 5]),
            "last_two_states_hex": [[float(v).hex() for v in row] for row in period2[-2:, 1:5]]},
        "legacy_audit": {"source": legacy(f"{COEX}/audit.json") + " (figure.py; A from NumPy Q diag Q^T)", **audit},
        "tolerances": {
            "period2_nodes_abs": 1e-12, "period2_recurrence_max": 1e-12, "floquet_radius_abs": 1e-12,
            "lambda_hat_abs": 1e-15, "start_abs": 1e-15, "h_star_rel": 1e-12, "lambda_max_rel": 1e-14,
            "rho_range_abs": 1e-12, "rho_panel_rel": 1e-12,
            "source": ("period-two nodes: FMA-free port vs the contracted legacy build of an attracting orbit "
                       "(rounding level); lambda-hat: the legacy audit averaged the same values in another "
                       "summation order; h_star: legacy literal 2.5e-7 vs 2 eps / lambda_max(A_2)")},
    })


# --------------------------------------------------------------- Figure 12
def figure12():
    receipt = load_json(f"{SR}/A_sym_d4_d5_figure.json")
    out = {"_about": ("Reference values of Figure 12 (fig:higher-dimensional-bifurcations), built by "
                      "inputs/reference_builders/build_reference_values_survey.py."),
           "printed": {"source": f"{MAIN} lines 1732-1753 (Section 7.3.2 and caption)",
                       "eta": 0.1, "beta": 0.98, "epsilon": 1e-7, "burn_G": 55000, "measure_G": 20000,
                       "h_ftle": 1.06e-6, "ftle": {"d4": "6.74e-3", "d5": "7.26e-3"},
                       "x_perp": {"d4": [1e-5], "d5": [1e-5, -5e-6]}, "w_perp": 1e-5},
           "legacy_receipt": {"source": legacy(f"{SR}/A_sym_d4_d5_figure.json"),
                              **{k: receipt[k] for k in ("h_count_each", "burn_G", "measure_G", "plot_G_each_h",
                                                         "figure_sha256")},
                              "hstar": {k: v["hstar"] for k, v in receipt["dimensions"].items()},
                              "ftle_h106": {k: v["h_1p06_ftle_per_G"] for k, v in receipt["dimensions"].items()}},
           "legacy_data_source": legacy(f"{SR}/A_sym_d4_bifurcation.npz and A_sym_d5_bifurcation.npz") +
                                 " (plot_asym_d4_d5.py; np.einsum with two-lane NEON fused multiply-add)",
           "chaotic_h_min": 0.9e-6, "ftle_threshold": 1e-3}
    for d in (4, 5):
        data = np.load(LEGACY / SR / f"A_sym_d{d}_bifurcation.npz")
        h, cloud, ftle = data["h"], data["X1"], data["leading_ftle_per_G"]
        mask = h >= out["chaotic_h_min"]
        out[f"legacy_d{d}"] = {
            "A_hex": [[float(v).hex() for v in row] for row in data["A"]],
            "h_sha256": content_sha(h), "X1_sha256": content_sha(cloud), "ftle_sha256": content_sha(ftle),
            "A_sha256": content_sha(data["A"]),
            "chaotic_range_stats": {"mean_ftle": float(ftle[mask].mean()),
                                    "fraction_ftle_above_threshold": float((ftle[mask] > out["ftle_threshold"]).mean()),
                                    "std_X1": float(cloud[mask].std()), "max_abs_X1": float(np.abs(cloud[mask]).max())}}
    write("fig12_d4_d5", out)


if __name__ == "__main__":
    figure9()
    figure10()
    figure11()
    figure12()
