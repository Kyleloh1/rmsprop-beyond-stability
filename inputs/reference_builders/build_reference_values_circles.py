#!/usr/bin/env python3
"""Build the reference_values.json files of the invariant-circle workflows from the legacy project.

Workflows
---------
shared/circles_h10514, shared/cns_primary,
sections/s06_numerical_bifurcation/tab01_common_circles_h10514,
sections/s06_numerical_bifurcation/fig05_four_circles_h10514,
sections/s06_numerical_bifurcation/txt_c0_secondary_normal_bracket,
supplement/figS01_four_circle_projections.

Usage
-----
    export RMSPROP_LEGACY_ROOT=/path/to/RMSProp-Dynamics
    python inputs/reference_builders/build_reference_values_circles.py [--check]

The repository root is found from this file (two levels up); the legacy root
must be given by the environment variable RMSPROP_LEGACY_ROOT. The script
reads the legacy project only (never writes to it) and

* copies legacy receipt values (normal rates, basin distances, bracket rates,
  defects) and fingerprints of the legacy A_sym circle checkpoints (16 nodes,
  omega, content hashes);
* locates every printed paper string in main.tex / supplemetary.tex and the
  audit table MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md (it fails if a string
  is not found) and records file and line;
* checks that each legacy figure hash equals the paper asset under
  reference/paper_figures;
* writes the six reference_values.json files, or with ``--check`` compares
  them with the existing files and exits non-zero on a difference.

The workflows never read the legacy project at run time; they read only the
JSON files written here.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from rmsprop_supp.io.manifest import sha256_array  # noqa: E402

SR = "investigations/symmetric_routes_to_chaos_2026-09-27"
MAIN = "a_current_draft_paper/overleaf_ready/main.tex"
SUPP = "a_current_draft_paper/overleaf_ready/supplemetary.tex"
AUDIT = f"{SR}/MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md"
CIRCLES = ("C_NS", "C0", "C1", "C2")


def legacy_root():
    root = os.environ.get("RMSPROP_LEGACY_ROOT")
    if not root:
        raise SystemExit("set RMSPROP_LEGACY_ROOT to the RMSProp-Dynamics project root")
    root = Path(root).resolve()
    if not (root / MAIN).is_file():
        raise SystemExit(f"{root} does not contain {MAIN}")
    return root


def fsha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    """Legacy path as recorded in reference files: RMSProp-Dynamics/<relative path>."""
    return f"RMSProp-Dynamics/{path}"


class Locator:
    """Find printed strings in a text file and report 'file line N'."""

    def __init__(self, root, relative):
        self.relative = relative
        self.lines = (root / relative).read_text().splitlines()

    def line(self, text):
        hits = [i + 1 for i, line in enumerate(self.lines) if text in line]
        if not hits:
            raise SystemExit(f"'{text}' not found in {self.relative}")
        return hits[0]

    def source(self, text, what=""):
        return f"{self.relative} line {self.line(text)}" + (f" ({what})" if what else "")


def circles_h10514(root, main, audit):
    data = root / SR / "data"
    inv = json.loads((data / "A_sym_h10514_three_circle_invariance.json").read_text())
    fig = json.loads((data / "A_sym_h10514_four_circle_figure.json").read_text())
    rates = json.loads((data / "A_sym_h10514_three_circle_normal_rates.json").read_text())
    basin = json.loads((data / "A_sym_h10514_three_circle_basin_screen.json").read_text())
    circles = {}
    for name in CIRCLES:
        path = data / f"A_sym_{name}_h10514.npz"
        with np.load(path) as z:
            k1, k2, omega, h = z["K1"], z["K2"], float(z["omega"]), float(z["h"])
        idx = list(range(0, len(k1), len(k1) // 16))
        rec = dict(source=rel(f"{SR}/data/A_sym_{name}_h10514.npz"), file_sha256=fsha(path), nodes=len(k1),
                   omega=omega, h_hex=h.hex(), K1_content_sha256=sha256_array(k1), K2_content_sha256=sha256_array(k2),
                   fingerprint_nodes=idx, fingerprint_K1=k1[idx].tolist(), fingerprint_K2=k2[idx].tolist())
        if name == "C_NS":
            rec.update(corrector_iterations=fig["C_NS_corrector_iterations"], nodal_residual=fig["C_NS_nodal_residual"],
                       on_grid_quality=fig["C_NS_quality"], independent_offgrid=fig["C_NS_independent_offgrid"],
                       receipt=rel(f"{SR}/data/A_sym_h10514_four_circle_figure.json"))
        else:
            row = [r for r in inv["rows"] if r["label_from_old_seed"] == name][0]
            rec.update(corrector_iterations=row["corrector_iterations"], nodal_residual=row["nodal_residual"],
                       on_grid_quality=row["on_grid_quality"], independent_offgrid=row["independent_offgrid"],
                       receipt=rel(f"{SR}/data/A_sym_h10514_three_circle_invariance.json"))
        circles[name] = rec
    table = main.source("label{tab:asym-common-circles}", "Table 1")
    return {
        "_comment": ("Reference values for shared/circles_h10514, written by "
                     "inputs/reference_builders/build_reference_values_circles.py. The workflow never reads the "
                     "legacy project (the optional full node comparison runs only when RMSPROP_LEGACY_ROOT is set)."),
        "legacy_circles": circles,
        "legacy_normal_rates": {
            "source": rel(f"{SR}/data/A_sym_h10514_three_circle_normal_rates.json"),
            "sign_threshold_per_P": 1e-7,
            "trials": {r["label_from_old_seed"]: [dict(horizon=t["horizon"], phase=t["phase"], weighted=t["weighted"],
                                                       rank2_mean=t["rank2_mean"]) for t in r["trials"]]
                       for r in rates["rows"]}},
        "legacy_basin_screen": {
            "source": rel(f"{SR}/data/A_sym_h10514_three_circle_basin_screen.json"),
            "starts": basin["starts"],
            "rows": [dict(start_index=r["start_index"], source_circle=r["source_circle"], phase_node=r["phase_node"],
                          checks=[dict(returns_per_P=c["returns_per_P"], nearest_circle=c["nearest_circle"],
                                       own_distance_maximum=c["distances"][r["source_circle"]]["maximum"],
                                       own_distance_median=c["distances"][r["source_circle"]]["median"])
                                  for c in r["checks"]]) for r in basin["rows"]]},
        "paper": {
            "h": {"value": "1.0514e-6", "hex": "0x1.1a3ba86837a39p-20", "source": table},
            "independent_offgrid_bound": {
                "value": 3e-14, "source": main.source(r"independent off-grid defects below $3\times10^{-14}$",
                                                      "Section 6, numerical continuation")},
            "offgrid_P_defect_bound": {
                "value": 3e-14, "source": main.source(r"off-grid $P$ defects below $3\times10^{-14}$", "Section 6.2")},
            "rho_P": {"C_NS": "0.03369894", "C0": "-0.01226718", "C1": "0.00244958", "C2": "0.00275643",
                      "source": table},
            "leading_normal_rate": {"C_NS": "+6.086e-2", "C0": "-1.224e-6", "C1": "-2.698e-5", "C2": "-4.071e-4",
                                    "source": f"{table}; per P return"},
            "expected_sign_counts": {"C_NS": {"positive": 1, "negative": 4}, "C0": {"positive": 0, "negative": 5},
                                     "C1": {"positive": 0, "negative": 5}, "C2": {"positive": 0, "negative": 5},
                                     "source": (main.source("has one", "Figure 5 caption: C_NS one unstable normal "
                                                            "direction, C0-C2 attracting") + "; "
                                                + audit.source("1471-1477", "C_NS one positive normal rate"))},
            "basin_returns": {"value": 5000000, "source": main.source("five million $P$", "Section 6.2")}},
        "C_NS_rate_provenance": ("The C_NS rate +6.086e-2 was computed in the legacy project by an unsaved heredoc "
                                 "AF.normal_rates(K1,K2,omega,h,horizons=(65536,131072)) with phase 0, frame seed 2, "
                                 "grid 16384; only the printed Table 1 value (and the audit row "
                                 + audit.source("1479-1505") + ") is available as a reference."),
    }


def cns_primary(root, main, audit):
    legacy = json.loads((root / SR / "data/A_sym_primary_birth_figure.json").read_text())
    return {
        "_comment": ("Reference values for shared/cns_primary, written by "
                     "inputs/reference_builders/build_reference_values_circles.py. The workflow never reads the "
                     "legacy project."),
        "legacy_primary_birth": {
            "source": rel(f"{SR}/data/A_sym_primary_birth_figure.json"),
            "note": ("The legacy script plot_asym_primary_birth.py only evaluated the A_old PALC records under A_sym "
                     "(512 phases, offset 0.213); it did not solve them."),
            "record_A_sym_exchange_defect": {k: v["A_sym_offgrid_exchange_defect"]
                                             for k, v in legacy["Fourier_curves"].items()},
            "record_omega": {k: v["omega"] for k, v in legacy["Fourier_curves"].items()},
            "record_h": {k: v["h"] for k, v in legacy["Fourier_curves"].items()},
            "period_two_h": legacy["h"],
            "leading_period_two_multiplier_modulus": legacy["leading_period_two_multiplier_modulus"]},
        "paper": {
            "h_c": {"printed": "5.5222246e-7", "value": 5.52222459685552e-7,
                    "source": (main.source(r"h_c=5.5222246\times10^{-7}", "Section 6.1, printed value") + "; "
                               + audit.source("h_c = 5.52222459685552e-7", "full-precision value"))},
            "modulus_low": {"h": 5.4946134739e-7, "h_printed": "5.4946135e-7", "printed": "0.9991767",
                            "source": main.source("0.9991767", "Section 6.1")},
            "modulus_high": {"h": 5.579260172307548e-7, "h_printed": "5.5792602e-7", "printed": "1.0016684",
                             "source": main.source("1.0016684", "Section 6.1")},
            "figure4_defect_bound": {
                "value": 5e-14, "phases": 512, "offset": 0.213,
                "source": (main.source(r"$5\times10^{-14}$", "Figure 4 caption") + "; "
                           + audit.source("1456-1466") + "; legacy check: 512 phases, offset 0.213")},
            "C_NS_attracting": {"source": main.source("The attracting circle pair", "Section 6.1")}},
    }


def tab01(root, main, audit):
    start = main.line("label{tab:asym-common-circles}")
    rows = {}
    for number in range(start, start + 20):
        line = main.lines[number - 1]
        for latex, key in ((r"$C_{\mathrm{NS}}$", "C_NS"), ("$C_0$", "C0"), ("$C_1$", "C1"), ("$C_2$", "C2")):
            if line.startswith(latex + " &"):
                rows[key] = dict(text=line, line=number)
    if set(rows) != set(CIRCLES):
        raise SystemExit(f"Table 1 rows not found after {MAIN} line {start}")
    return {
        "_comment": ("Table 1 as printed in main.tex, written by "
                     "inputs/reference_builders/build_reference_values_circles.py."),
        "label": "tab:asym-common-circles",
        "source": f"{MAIN} lines {min(r['line'] for r in rows.values())}-{max(r['line'] for r in rows.values())} "
                  f"(Table 1, tab:asym-common-circles, Section 6.2); {audit.source('1479-1505')}",
        "printed_rows": {k: v["text"] for k, v in rows.items()},
        "rho_P": {"C_NS": "0.03369894", "C0": "-0.01226718", "C1": "0.00244958", "C2": "0.00275643"},
        "leading_normal_rate": {"C_NS": "+6.086e-2", "C0": "-1.224e-6", "C1": "-2.698e-5", "C2": "-4.071e-4"},
        "leading_rate_definition": ("table_leading_rate of shared/circles_h10514 normal_rates.json: the first "
                                    "weighted-Birkhoff QR rate at horizon 131072 P returns, phase 0, frame seed 2, "
                                    "spline grid 16384 (the trial of the legacy heredoc for C_NS and of "
                                    "classify_h10514_three_circle_normals.py for C0-C2)"),
    }


def figure(root, relative, receipt_name, asset, caption_file, caption_strings, extra):
    legacy = json.loads((root / SR / "data" / receipt_name).read_text())
    paper_asset = REPO / "reference/paper_figures" / asset
    if fsha(paper_asset) != legacy["figure_sha256"]:
        raise SystemExit(f"paper asset {asset} differs from the legacy figure {legacy['figure_path']}")
    sources = "; ".join(caption_file.source(s) for s in caption_strings)
    out = {"_comment": (f"Reference values for {relative}, written by "
                        "inputs/reference_builders/build_reference_values_circles.py."),
           "paper_asset": f"reference/paper_figures/{asset}", "paper_asset_sha256": fsha(paper_asset),
           "legacy_figure_sha256": legacy["figure_sha256"],
           "legacy_figure_source": (rel(f"{SR}/data/{receipt_name}") + " (figure_sha256); the paper asset is the "
                                    "unedited legacy output"),
           "caption": dict(extra, source=sources)}
    return out


def c0_bracket(root, main, audit):
    data = root / SR / "data"
    d = json.loads((data / "A_sym_C0_secondary_normal_crossing_bracket.json").read_text())
    v = json.loads((data / "A_sym_C0_secondary_normal_crossing_bracket_verification.json").read_text())
    rows = []
    for r in d["rows"]:
        lo, hi = r["lower_center_normal_trial"], r["upper_center_changed_trial"]
        rows.append(dict(h_hex=r["h_hex"], lower_iterations=r["lower_anchor"]["iterations"],
                         upper_iterations=r["upper_anchor"]["iterations"], lower_rho_P=r["lower_anchor"]["rho_P"],
                         upper_rho_P=r["upper_anchor"]["rho_P"],
                         lower_return_offgrid=r["lower_anchor"]["independent_offgrid"]["return_offgrid"],
                         upper_return_offgrid=r["upper_anchor"]["independent_offgrid"]["return_offgrid"],
                         two_anchor_rotation_difference=r["two_anchor_rotation_difference"],
                         two_anchor_sampled_set_distance=r["two_anchor_sampled_set_distance"],
                         lower_trial=dict(weighted=lo["weighted"], rank2_mean=lo["rank2_mean"], horizon=lo["horizon"],
                                          phase=lo["phase"], grid=lo["cocycle_grid"]),
                         upper_trial=dict(weighted=hi["weighted"], rank2_mean=hi["rank2_mean"], horizon=hi["horizon"],
                                          phase=hi["phase"], grid=hi["cocycle_grid"])))
    report = f"{SR}/A_SYM_C0_SECONDARY_NORMAL_CROSSING.md"
    Locator(root, report).line("3.89e-15")
    return {
        "_comment": ("Reference values for the Section 6.3 C0 secondary normal-rate bracket, written by "
                     "inputs/reference_builders/build_reference_values_circles.py. The workflow never reads the "
                     "legacy project."),
        "legacy_bracket": {"source": rel(f"{SR}/data/A_sym_C0_secondary_normal_crossing_bracket.json"),
                           "report": rel(report), "status": d["status"], "lower_h_hex": d["lower_h_hex"],
                           "upper_h_hex": d["upper_h_hex"],
                           "input_sha256": {Path(k).name: val for k, val in d["input_sha256"].items()},
                           "rows": rows},
        "legacy_verification": {"source": rel(f"{SR}/data/A_sym_C0_secondary_normal_crossing_bracket_verification.json"),
                                "maximum_direct_return_defect": v["maximum_direct_return_defect"],
                                "direct_phases_per_center": v["direct_phases_per_center"], "seed_base": 105472},
        "report_values": {"max_independent_return_offgrid": 3.89e-15, "max_rotation_difference": 5.1e-17,
                          "max_set_distance": 1.33e-6, "max_direct_return_defect": 8.11e-15, "source": rel(report)},
        "paper": {"crossing_h": {"printed": "1.05147235e-6",
                                 "source": main.source(r"h=1.05147235\times10^{-6}", "Section 6.3")},
                  "bracket": {"lower": "1.05147230e-6", "upper": "1.05147240e-6",
                              "source": (main.source(r"h=1.05147230\times10^{-6}", "Section 6.3") + "; "
                                         + audit.source("1510-1513"))}},
    }


def build(root):
    main = Locator(root, MAIN)
    supp = Locator(root, SUPP)
    audit = Locator(root, AUDIT)
    counts = {"attracting": {"positive": 0, "negative": 5}, "saddle": {"positive": 1, "negative": 4}}
    return {
        "shared/circles_h10514": circles_h10514(root, main, audit),
        "shared/cns_primary": cns_primary(root, main, audit),
        "sections/s06_numerical_bifurcation/tab01_common_circles_h10514": tab01(root, main, audit),
        "sections/s06_numerical_bifurcation/fig05_four_circles_h10514": figure(
            root, "Figure 5 (fig:four-panel-circles)", "A_sym_h10514_four_circle_figure.json",
            "Multistability/four_circles_h10514.pdf", main,
            ("label{fig:four-panel-circles}", "attract nearby trajectories", "has one"),
            dict(h="1.0514e-6", projection="X1-X2", attracting=["C0", "C1", "C2"], saddle="C_NS",
                 panel_labels={"C_NS": r"$C_{\mathrm{NS}}$", "C0": "$C_0$", "C1": "$C_1$", "C2": "$C_2$"},
                 expected_sign_counts=counts)),
        "sections/s06_numerical_bifurcation/txt_c0_secondary_normal_bracket": c0_bracket(root, main, audit),
        "supplement/figS01_four_circle_projections": figure(
            root, "Figure S1 (fig:same-plot-circles)", "A_sym_h10514_four_projections_figure.json",
            "Multistability/four_circles_projections.pdf", supp,
            ("label{fig:same-plot-circles}", r"$X_1$--$X_2$, $X_1$--$X_3$, and $X_2$--$X_3$",
             r"$W_1$--$W_2$, $W_1$--$W_3$, and $W_2$--$W_3$", r"attracting and $C_{\mathrm{NS}}$ is a saddle"),
            dict(h="1.0514e-6", projections=[[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]],
                 attracting=["C0", "C1", "C2"], saddle="C_NS",
                 legend_labels={"C_NS": r"$C_{\mathrm{NS}}$", "C0": "$C_0$", "C1": "$C_1$", "C2": "$C_2$"},
                 expected_sign_counts=counts)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the existing files instead of writing")
    args = parser.parse_args()
    root = legacy_root()
    different = []
    for folder, payload in build(root).items():
        path = REPO / folder / "reference_values.json"
        text = json.dumps(payload, indent=1) + "\n"
        if args.check:
            if not path.is_file() or path.read_text() != text:
                different.append(str(path))
            continue
        path.write_text(text)
        print("wrote", path)
    if args.check:
        print("differences:" if different else "all reference files match", *different, sep="\n  ")
        return 1 if different else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
