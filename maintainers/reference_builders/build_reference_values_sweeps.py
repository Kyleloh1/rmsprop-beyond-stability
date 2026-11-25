#!/usr/bin/env python3
"""Extract the legacy reference values of the sweep and trajectory workflows.

Writes ``reference_values.json`` for high_h_scaling,
master_bifurcation, chaotic_attractor_h106,
q3_doubling_cascade, high_h_clouds,
epsilon_inside_atlas and strange_attractor_gallery. It is run
once by the maintainers; the workflows only read the JSON files, never the
legacy project.

Usage
-----
    RMSPROP_LEGACY_ROOT=/path/to/RMSProp-Dynamics python maintainers/reference_builders/build_reference_values_sweeps.py

Independence
------------
This script imports nothing from ``rmsprop_supp``. Content hashes and the
quantile envelopes are computed here with plain NumPy, so the stored
references do not depend on the code they check:

* content hash of an array = SHA-256 of its little-endian C-order bytes
  (dtype and shape excluded), the definition used by the workflows;
* envelope bin b pools every recorded X_1 whose learning rate lies in
  [edges[b], edges[b+1]) (the last bin closed) and stores
  np.quantile(pool, (0.01, 0.5, 0.99)).

Constants of the legacy programs (1-beta choices, QR windows, thresholds) are
checked against the legacy source text before they are written.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from paper_assets_2026_09_30 import paper_asset_entry

REPO = Path(__file__).resolve().parents[2]
SR = "investigations/symmetric_routes_to_chaos_2026-09-27"
SRD = f"RMSProp-Dynamics/{SR}/data"
SRC = f"RMSProp-Dynamics/{SR}/code"
KERNEL = "investigations/empirical_stages_A_F_2026-09-05/code/kernel.cpp"
MAIN = "a_current_draft_paper/overleaf_ready/main.tex"
SUPP = "a_current_draft_paper/overleaf_ready/supplemetary.tex"
QUANTILES = (0.01, 0.5, 0.99)
MASTER_EDGES = (0.15e-6, 3e-6, 58)
INSIDE_EDGES = (0.0, 0.006, 61)
MASTER_QUICK_ROWS = 400   # fig03 Options.quick_rows
INSIDE_QUICK_ROWS = 600   # figS05 Options.quick_stop


def legacy_root():
    value = os.environ.get("RMSPROP_LEGACY_ROOT")
    if not value:
        sys.exit("set RMSPROP_LEGACY_ROOT to the RMSProp-Dynamics project root")
    root = Path(value).resolve()
    if not (root / SR).is_dir():
        sys.exit(f"{root} does not contain {SR}")
    return root


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_sha(array):
    array = np.ascontiguousarray(array)
    if array.dtype.byteorder == ">":
        array = array.byteswap().view(array.dtype.newbyteorder("<"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def envelope(h, x1, edges):
    """Quantiles of pooled X_1 values per learning-rate bin (plain NumPy; see module docstring)."""
    out = np.full((len(edges) - 1, len(QUANTILES)), np.nan)
    for b in range(len(edges) - 1):
        upper_ok = h <= edges[b + 1] if b == len(edges) - 2 else h < edges[b + 1]
        pool = x1[(h >= edges[b]) & upper_ok].ravel()
        if pool.size:
            out[b] = np.quantile(pool, QUANTILES)
    return out


def require_text(path, *snippets):
    text = Path(path).read_text()
    for snippet in snippets:
        if snippet not in text:
            sys.exit(f"{path}: expected source text {snippet!r} not found")


def write(folder, payload):
    path = REPO / folder / "reference_values.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", path.relative_to(REPO))


def main():
    root = legacy_root()
    data = root / SR / "data"
    code = root / SR / "code"

    # Legacy constants, checked against their source text.
    require_text(root / KERNEL, "(1.-.98)", "end-12048", "end-10000", "/2000")
    kernel = dict(source=f"RMSProp-Dynamics/{KERNEL}: trajectories() (w uses (1.-.98); QR on the final "
                         "12048 = 2048 + 10000 P returns, rates over the final 10000 in blocks of 2000)",
                  one_minus_beta=1.0 - 0.98, qr_warm=12048 - 10000, qr_measure=10000, qr_blocks=10000 // 2000)
    require_text(code / "plot_asym_high_h_scaling.py", "wn=np.sqrt(.98*w*w+.02*g*g)")
    require_text(code / "plot_asym_supplement_nonadam.py", "wn=np.sqrt(.98*w*w+.02*g*g)",
                 "HSTAR_I=2*np.sqrt(1e-7)/1.18")
    require_text(code / "asym_master_sweep.cpp", "0.02*g0*g0")
    require_text(code / "asym_inside_sweep.cpp", "(1-b2)*g[j]*g[j]")
    require_text(code / "asym_adam_atlas.cpp", "constexpr double b2=.98,eps=1e-7;")
    require_text(code / "plot_asym_master.py", "HSTAR=2e-7/1.18")
    require_text(root / "comparison-experiments/run_comparison.py", "(1.0 - BETA) * g * g")

    # ---------------- Figure 1
    d = np.load(data / "A_sym_high_h_scaling.npz")
    rec = json.loads((data / "A_sym_high_h_scaling_figure.json").read_text())
    radius_keys = ("normalized_X_radius", "normalized_W_radius", "physical_x_radius", "physical_v_radius")
    write("workflows/rmsprop/high_h_scaling", {
        "paper_caption": {"source": "Current SIADS journal main.tex, caption of fig:high-h-scaling",
                          "burn_G": 100000, "observations": 10000, "observation_stride_G": 1, "quantile": 0.95},
        "caption": {"source": f"{MAIN} lines 952-957 (caption of fig:high-h-scaling)",
                    "h_count": 47, "h_min": 1e-6, "h_max": 1.0, "burn_G": 100000, "measure_G": 50000,
                    "observation_stride_G": 5, "observations": 10000, "quantile": 0.95,
                    "range_threshold_h": 1e-4, "printed_X_range": "1.41%", "printed_W_range": "2.23%",
                    "states_reference_lines": "reference lines indicate slopes one and two"},
        "published_figure": {"source": ("paper asset high-h/normalized_radius_scaling.pdf before 2026-09-30 = legacy "
                                        f"{SRC}/plot_asym_high_h_scaling.py output (draws no reference lines)"),
                             "reference_lines": False},
        "legacy_kernel": kernel,
        "legacy_script": {"source": f"{SRC}/plot_asym_high_h_scaling.py (odd parity: .02 literal)",
                          "odd_one_minus_beta": 0.02},
        "legacy_receipt": {"source": f"{SRD}/A_sym_high_h_scaling_figure.json",
                           "h_ge_1e-4_X_relative_range": rec["h_ge_1e-4_X_relative_range"],
                           "h_ge_1e-4_W_relative_range": rec["h_ge_1e-4_W_relative_range"],
                           "h_count": rec["h_count"], "burn_G": rec["burn_G"], "measure_G": rec["measure_G"],
                           "stride_G": rec["stride_G"]},
        "legacy_arrays": {"source": f"{SRD}/A_sym_high_h_scaling.npz (content sha256 of each array)",
                          **{k: content_sha(d[k]) for k in d.files}},
        "legacy_values": {"source": f"{SRD}/A_sym_high_h_scaling.npz (array values)",
                          **{k: d[k].tolist() for k in radius_keys}},
        "legacy_figure_sha256": {"source": "SR/figures/normalized_radius_scaling_A_sym.pdf = paper asset before 2026-09-30",
                                 "sha256": rec["figure_sha256"]},
        "paper_asset_2026_09_30": paper_asset_entry("high-h/normalized_radius_scaling.pdf"),
    })

    # ---------------- Figure 3
    h = np.load(REPO / "inputs/frozen/master_sweep/master_sweep_h.npy")
    x1 = np.fromfile(data / "A_sym_master_sweep_x1.bin", dtype="<f8").reshape(9000, 150)
    table = np.fromfile(data / "A_sym_master_sweep_input.bin", dtype="<f8").reshape(-1, 4)
    if not np.array_equal(table[:, 0], h):
        sys.exit("frozen master_sweep_h.npy differs from column 0 of the legacy input file")
    ft = np.load(data / "A_sym_master_ftle.npz")
    rec = json.loads((data / "A_sym_master_figure.json").read_text())
    edges = np.linspace(*MASTER_EDGES[:2], MASTER_EDGES[2])
    write("workflows/rmsprop/master_bifurcation", {
        "caption": {"source": f"{MAIN} lines 1475-1486 (caption of fig:rmsprop-master-bifurcation-diagram)",
                    "h_count": 9000, "burn_G": 50000, "record_G": 150, "ftle_burn_G": 50000,
                    "ftle_measure_G": 20000, "zoom_windows_1e-6": [[0.9, 1.4], [1.8, 2.0]], "dashed_line": "h_*"},
        "legacy_script": {"sweep_source": f"{SRC}/asym_master_sweep.cpp (0.02*g*g literal)",
                          "sweep_one_minus_beta": 0.02,
                          "ftle_source": "RMSProp-Dynamics/comparison-experiments/run_comparison.py run_batch "
                                         "((1.0 - BETA) at run time)",
                          "ftle_one_minus_beta": 1.0 - 0.98,
                          "plot_source": f"{SRC}/plot_asym_master.py (HSTAR=2e-7/1.18)", "h_star": 2e-7 / 1.18},
        "legacy_receipt": {"source": f"{SRD}/A_sym_master_figure.json",
                           **{k: v for k, v in rec.items()
                              if k in ("h_count", "burn_G_per_h", "plot_G_per_h", "ftle_h_count", "ftle_burn_G",
                                       "ftle_measure_G", "sweep_input_sha256", "sweep_x1_sha256", "ftle_sha256",
                                       "figure_sha256")}},
        "frozen_h_grid_sha256": {"source": "inputs/frozen/MANIFEST.sha256",
                                 "sha256": file_sha(REPO / "inputs/frozen/master_sweep/master_sweep_h.npy")},
        "legacy_input_table_sha256": {"source": f"{SRD}/A_sym_master_sweep_input.bin (file sha256)",
                                      "sha256": file_sha(data / "A_sym_master_sweep_input.bin")},
        "legacy_x1_sha256": {"source": f"{SRD}/A_sym_master_sweep_x1.bin (file sha256)",
                             "sha256": file_sha(data / "A_sym_master_sweep_x1.bin")},
        "legacy_x1_prefix": {"source": (f"{SRD}/A_sym_master_sweep_x1.bin, sha256 of the first "
                                        f"{MASTER_QUICK_ROWS} rows (quick mode)"),
                             "rows": MASTER_QUICK_ROWS,
                             "sha256": hashlib.sha256(x1[:MASTER_QUICK_ROWS].astype("<f8").tobytes()).hexdigest()},
        "legacy_envelope": {"source": (f"{SRD}/A_sym_master_sweep_x1.bin pooled per h bin, edges "
                                       f"linspace{MASTER_EDGES}, np.quantile {QUANTILES} "
                                       "(maintainers/reference_builders/build_reference_values_sweeps.py)"),
                            "edges": edges.tolist(), "quantiles": list(QUANTILES),
                            "values": envelope(h, x1, edges).tolist()},
        "legacy_ftle": {"source": f"{SRD}/A_sym_master_ftle.npz (content sha256 and values)",
                        "h_sha256": content_sha(ft["h"]), "largest_sha256": content_sha(ft["largest_ftle_per_G"]),
                        "block_min_sha256": content_sha(ft["block_min_per_G"]),
                        "largest_ftle_per_G": ft["largest_ftle_per_G"].tolist(),
                        "block_min_per_G": ft["block_min_per_G"].tolist(),
                        "classification": [str(c) for c in ft["classification"]]},
    })

    # ---------------- Figure 8
    d = np.load(data / "A_sym_h106_chaotic_orbit.npz")
    rec = json.loads((data / "A_sym_h106_chaotic_figure.json").read_text())
    write("workflows/rmsprop/chaotic_attractor_h106", {
        "text": {"source": f"{MAIN} lines 1594-1601 and Table line 1927 (text of 2026-09-30; D1 resolved)",
                 "h": 1.06e-6, "start": [0.3, 0.4, -0.3, 0.2, 0.2, 0.2], "printed_leading_exponent_per_G": "4.39e-3",
                 "stated_measurement_window_P": 10000},
        "caption": {"source": f"{MAIN} lines 1605-1613 (caption of fig:chaotic-attractor-1.06)",
                    "first_P_return": 250000, "last_P_return": 300000},
        "legacy_kernel": kernel,
        "legacy_receipt": {"source": f"{SRD}/A_sym_h106_chaotic_figure.json",
                           "leading_block_rates_per_P": rec["leading_block_rates_per_P"],
                           "leading_mean_per_G": rec["leading_mean_per_G"], "h_hex": rec["h_hex"],
                           "first_P_return": rec["first_P_return"], "last_P_return": rec["last_P_return"]},
        "legacy_arrays": {"source": f"{SRD}/A_sym_h106_chaotic_orbit.npz (content sha256)",
                          **{k: content_sha(d[k]) for k in ("states", "rates_per_P", "terminal_state", "P_return")}},
    })

    # ---------------- Figure S3
    d = np.load(data / "A_sym_q3_doubling_orbits.npz")
    rec = json.loads((data / "A_sym_q3_doubling_figure.json").read_text())
    write("workflows/rmsprop/q3_doubling_cascade", {
        "caption": {"source": f"{SUPP} lines 91-100 (caption of fig:supp-second-locking-cascade)",
                    "h": [1.950e-6, 1.953e-6, 1.960e-6, 1.96150e-6], "q": [3, 6, 12, 24],
                    "burn_P": 500000, "plotted_P": 262144},
        "legacy_kernel": kernel,
        "legacy_receipt": {"source": f"{SRD}/A_sym_q3_doubling_figure.json", "h_hex": rec["h_hex"],
                           "burn_P_returns": rec["burn_P_returns"], "plotted_P_returns": rec["plotted_P_returns"]},
        "legacy_arrays": {"source": f"{SRD}/A_sym_q3_doubling_orbits.npz (content sha256)",
                          **{k: content_sha(d[k]) for k in ("points", "terminal_states", "h", "starts")}},
    })

    # ---------------- Figures S4, S5, S6 (one legacy receipt)
    rec = json.loads((data / "A_sym_supplement_nonadam_figure.json").read_text())
    write("workflows/rmsprop/high_h_clouds", {
        "caption": {"source": f"{SUPP} lines 102-107 (caption of fig:high-h-clouds)",
                    "h": [2.4e-6, 6.654e-6, 1e-5, 1e-4, 1e-2, 1.0], "plotted_last_G": 20000, "plot_stride_G": 4,
                    "measure_G": 50000, "burn_G": 100000},
        "legacy_kernel": kernel,
        "legacy_receipt": {"source": f"{SRD}/A_sym_supplement_nonadam_figure.json",
                           "high_h_burn_G": rec["high_h_burn_G"], "high_h_measure_G": rec["high_h_measure_G"],
                           "figure_sha256": rec["figure_hashes"]["high_h_normalized_clouds_A_sym.pdf"]},
        "note": "The legacy script saved no orbit arrays for this figure, so no bitwise array check is possible.",
    })

    raw = np.fromfile(data / "A_sym_inside_sweep.bin", dtype="<f8").reshape(9999, 150, 2)
    edges = np.linspace(*INSIDE_EDGES[:2], INSIDE_EDGES[2])
    write("workflows/rmsprop/epsilon_inside_atlas", {
        "caption": {"source": f"{SUPP} lines 112-117 (caption of fig:epsilon-inside-bifurcation-atlas)",
                    "text_source": f"{SUPP} line 111 (circles near rho_I = 2, chaos near rho_I = 4)",
                    "count": 9999, "jitter_amplitude": 1e-8, "burn_G": 50000, "record_G": 150, "h_axis_start": 0.0,
                    "h_star_inside": "2 sqrt(eps)/lambda_max", "text_circle_rho": 2, "text_chaos_rho": 4},
        "legacy_script": {"plot_source": f"{SRC}/plot_asym_supplement_nonadam.py (HSTAR_I=2*np.sqrt(1e-7)/1.18)",
                          "h_star_inside": float(2 * np.sqrt(1e-7) / 1.18),
                          "sweep_source": f"{SRC}/asym_inside_sweep.cpp ((1-b2) with constexpr b2=.98)",
                          "sweep_one_minus_beta": 1.0 - 0.98,
                          "ftle_source": "RMSProp-Dynamics/comparison-experiments/run_comparison.py run_batch "
                                         "((1.0 - BETA) at run time)",
                          "ftle_one_minus_beta": 1.0 - 0.98},
        "legacy_receipt": {"source": f"{SRD}/A_sym_supplement_nonadam_figure.json",
                           "inside_sweep_h_count": rec["inside_sweep_h_count"], "inside_burn_G": rec["inside_burn_G"],
                           "inside_plot_G": rec["inside_plot_G"],
                           "figure_sha256": rec["figure_hashes"]["epsilon_inside_bifurcation_atlas_A_sym.pdf"]},
        "legacy_sweep_sha256": {"source": f"{SRD}/A_sym_inside_sweep.bin (file sha256)",
                                "sha256": file_sha(data / "A_sym_inside_sweep.bin")},
        "legacy_sweep_prefix": {"source": (f"{SRD}/A_sym_inside_sweep.bin, sha256 of the first "
                                           f"{INSIDE_QUICK_ROWS} rows (quick mode)"),
                                "rows": INSIDE_QUICK_ROWS,
                                "sha256": hashlib.sha256(raw[:INSIDE_QUICK_ROWS].astype("<f8").tobytes()).hexdigest()},
        "legacy_envelope": {"source": (f"{SRD}/A_sym_inside_sweep.bin pooled per h bin, edges "
                                       f"linspace{INSIDE_EDGES}, np.quantile {QUANTILES} "
                                       "(maintainers/reference_builders/build_reference_values_sweeps.py)"),
                            "edges": edges.tolist(), "quantiles": list(QUANTILES),
                            "values": envelope(raw[:, 0, 0], raw[:, :, 1], edges).tolist()},
    })

    d = np.load(data / "A_sym_chaotic_gallery_orbits.npz")
    write("workflows/rmsprop/strange_attractor_gallery", {
        "caption": {"source": f"{SUPP} lines 121-126 (caption of fig:strange-gallery)",
                    "h": [1.06e-6, 1.1e-6, 1.93e-6, 2.4e-6, 3.0e-6, 6.654e-6],
                    "start": [0.3, 0.4, -0.3, 0.2, 0.2, 0.2], "burn_G": 750000, "shown_G": 50000},
        "printed_panel_rates": {"source": ("panel titles of the published asset "
                                           "Bif-Analysis-Images/strange_attractor_gallery.pdf (lambda-hat per G, "
                                           "4 decimals)"),
                                "values": ["0.0045", "0.0056", "0.0022", "0.0064", "0.0043", "0.0050"]},
        "legacy_kernel": kernel,
        "legacy_script": {"source": f"{SRC}/plot_asym_supplement_nonadam.py chaos_gallery (odd parity: .02 literal)",
                          "odd_one_minus_beta": 0.02},
        "legacy_receipt": {"source": f"{SRD}/A_sym_supplement_nonadam_figure.json",
                           "chaos_gallery_rates_per_G": rec["chaos_gallery_rates_per_G"],
                           "chaos_gallery_burn_G": rec["chaos_gallery_burn_G"],
                           "chaos_gallery_measure_G": rec["chaos_gallery_measure_G"],
                           "figure_sha256": rec["figure_hashes"]["strange_attractor_gallery_A_sym.pdf"]},
        "legacy_arrays": {"source": f"{SRD}/A_sym_chaotic_gallery_orbits.npz (content sha256)",
                          **{k: content_sha(d[k]) for k in ("states", "block_rates_per_P", "h")}},
        "paper_asset_2026_09_30": paper_asset_entry("Bif-Analysis-Images/strange_attractor_gallery.pdf"),
    })


if __name__ == "__main__":
    main()
