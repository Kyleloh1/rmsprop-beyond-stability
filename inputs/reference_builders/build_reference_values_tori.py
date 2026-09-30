#!/usr/bin/env python3
"""Build the reference_values.json files of the torus workflows from the legacy project.

Workflows
---------
shared/tori_h10514, sections/s06_numerical_bifurcation/fig06_attracting_saddle_tori,
sections/s06_numerical_bifurcation/fig07_saddle_torus_c0, supplement/figS02_six_coexisting_sets.

Usage
-----
    export RMSPROP_LEGACY_ROOT=/path/to/RMSProp-Dynamics
    python inputs/reference_builders/build_reference_values_tori.py [--check]

The repository root is found from this file (two levels up); the legacy root
must be given by the environment variable RMSPROP_LEGACY_ROOT. The script
reads the legacy project only (never writes to it) and

* extracts the legacy receipt values (A_old torus fields evaluated under
  A_sym), legacy content hashes and legacy figure hashes;
* locates every number printed in the paper in main.tex / supplemetary.tex
  (it fails if a printed string is not found) and records the line;
* checks that each legacy figure hash equals the paper asset under
  reference/paper_figures;
* writes the four reference_values.json files, or with ``--check`` compares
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paper_assets_2026_09_30 import paper_asset_entry  # noqa: E402
from rmsprop_supp.io.manifest import sha256_array  # noqa: E402

SR_DATA = "investigations/symmetric_routes_to_chaos_2026-09-27/data"
SR_CODE = "investigations/symmetric_routes_to_chaos_2026-09-27/code"
SR_FIGURES = "investigations/symmetric_routes_to_chaos_2026-09-27/figures"
TEX_DIR = "a_current_draft_paper/overleaf_ready"
H_HEX = "0x1.1a3ba86837a39p-20"
FOLDERS = {
    "tori_h10514": "shared/tori_h10514",
    "fig06_attracting_saddle_tori": "sections/s06_numerical_bifurcation/fig06_attracting_saddle_tori",
    "fig07_saddle_torus_c0": "sections/s06_numerical_bifurcation/fig07_saddle_torus_c0",
    "figS02_six_coexisting_sets": "supplement/figS02_six_coexisting_sets",
}


def legacy_root():
    value = os.environ.get("RMSPROP_LEGACY_ROOT")
    if not value:
        raise SystemExit("set RMSPROP_LEGACY_ROOT to the RMSProp-Dynamics project folder")
    root = Path(value).resolve()
    if not (root / SR_DATA).is_dir():
        raise SystemExit(f"{root} does not contain {SR_DATA}")
    return root


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Tex:
    """Finds printed strings in a LaTeX source and reports 'file line N'."""

    def __init__(self, root, name):
        self.name = name
        self.lines = (root / TEX_DIR / name).read_text().splitlines()

    def where(self, needle):
        hits = [i + 1 for i, line in enumerate(self.lines) if needle in line]
        if not hits:
            raise SystemExit(f"{self.name}: printed string {needle!r} not found")
        return f"{self.name} line {hits[0]}"


def build(root):
    main, supp = Tex(root, "main.tex"), Tex(root, "supplemetary.tex")
    data = root / SR_DATA
    pair = json.loads((data / "A_sym_h10514_torus_pair_figure.json").read_text())
    secondary = json.loads((data / "A_sym_h10514_secondary_ns.json").read_text())
    c0_fig = json.loads((data / "A_sym_h10514_saddle_torus_c0_figure.json").read_text())
    six_fig = json.loads((data / "A_sym_h10514_six_sets_figure.json").read_text())
    with np.load(data / "A_sym_h10514_torus_sections.npz") as z:
        section_hashes = {name: sha256_array(z[name]) for name in ("attracting", "saddle")}
    rates = {t["name"]: t["normal_trial"]["rows"][-1] for t in secondary["tori"]}
    for t in secondary["tori"]:
        if t["normal_trial"]["rows"][-1]["horizon"] != 262144 or t["normal_trial"]["grid"] != [2048, 256]:
            raise SystemExit("unexpected legacy normal trial layout in A_sym_h10514_secondary_ns.json")
    pattern = {name: [int(np.sum(np.array(r["weighted"]) > 0)), int(np.sum(np.array(r["weighted"]) < 0))]
               for name, r in rates.items()}
    # The legacy figures were the paper assets until 2026-09-30, when the manuscript sync replaced them
    # (paper_assets_2026_09_30.py); check each receipt against its own legacy PDF.
    for receipt in (pair, c0_fig, six_fig):
        legacy_pdf = root / SR_FIGURES / Path(receipt["figure_path"]).name
        if file_sha(legacy_pdf) != receipt["figure_sha256"]:
            raise SystemExit(f"legacy figure {legacy_pdf} differs from its receipt")
    omega_where = main.where("(0.01226026,0.00502821)")
    rate_where = main.where(r"$-2.289\times10^{-6}$ and $+1.178\times10^{-6}$")
    cut_fig06 = main.where(r"$X_1=0.18905212$, selecting $X_2>-0.5$")
    cut_fig07 = main.where(r"$X_1=0.18905212$ in $W_1$--$W_3$")
    two_points = main.where("crosses the section at two points")
    offgrid_where = main.where(r"the two-tori shown nearby have defects below $3\times10^{-12}$")
    s02_where = supp.where("Four invariant-circle pairs and two invariant-torus families coexist")
    s01_where = supp.where(r"The upper row shows the $X_1$--$X_2$, $X_1$--$X_3$, and $X_2$--$X_3$ projections")
    main.where(r"$(0.01226366,0.00507259)$")
    h_where = main.where(r"At $h=1.0514\times10^{-6}$, the attracting circle coexists with two")
    kinds_where = main.where("invariant two-tori, one attracting and one saddle")

    tori = {
        "h_hex": H_HEX,
        "fine_trial": {
            "values": [4096, 512, 0.73, 1.17, 7],
            "source": "legacy torus_downward_2026-09-05/code/normal.py __main__ (grid > 2048: n1/8, phase (.73, 1.17), "
                      "seed 7) and the task specification of the fine cross-check",
        },
        "sign_pattern": {
            **pattern,
            "source": f"{SR_DATA}/A_sym_h10514_secondary_ns.json (tori[*].normal_trial.rows[-1].weighted: "
                      "[count > 0, count < 0]; the legacy script asserts the leading signs) and "
                      f"{kinds_where} (one attracting, one saddle torus)",
        },
        "frozen_guess_sha256": {name: file_sha(REPO / "inputs/frozen/tori_h10514" / f"{name}_common.npz")
                                for name in ("attracting", "saddle")},
        "paper": {
            "h_source": f"{h_where} (Section 6.3, sec:c0-secondary-response); = constants.H_COMMON",
            "omega_over_2pi": {"attracting": ["0.01226026", "0.00502821"], "saddle": ["0.01226366", "0.00507259"]},
            "omega_source": f"{omega_where} (Section 6.3: torus rotations Omega/(2 pi), cycles per P return)",
            "leading_rate": {"attracting": "-2.289e-6", "saddle": "+1.178e-6"},
            "rates_source": f"{rate_where} (Section 6.3: leading normal rates per P return)",
            "offgrid_source": f"{offgrid_where} (Section 5.1)",
            "section_cut": "0.18905212",
            "section_source": f"{cut_fig06} (caption fig:c0-candidate-torus) and {cut_fig07} "
                              "(caption fig:saddle-torus-c0)",
        },
        "legacy_A_sym_checks_of_A_old_fields": {
            "source": f"{SR_DATA}/A_sym_h10514_torus_pair_figure.json (torus_checks, section_cut_X1): the A_old "
                      "fields evaluated under the A_sym map",
            **{name: {"offgrid": pair["torus_checks"][name]["quality"]["offgrid"],
                      "nodal_residual": pair["torus_checks"][name]["nodal_residual"],
                      "min_tangent_singular": pair["torus_checks"][name]["quality"]["min_tangent_singular"],
                      "leading_rate_262144": rates[name]["weighted"][0]} for name in ("attracting", "saddle")},
            "rates_source": f"{SR_DATA}/A_sym_h10514_secondary_ns.json (tori[*].normal_trial.rows[-1].weighted[0]; "
                            "2048 x 256, phase 0, seed 2, horizon 262144)",
            "section_cut_hex": float(pair["section_cut_X1"]).hex(),
            "sections_content_sha256": section_hashes,
            "sections_source": f"{SR_DATA}/A_sym_h10514_torus_sections.npz (content sha256 of arrays attracting "
                               "and saddle; sections of the A_old fields)",
        },
    }
    fig06 = {
        "h_hex": H_HEX,
        "h_source": f"{cut_fig06} caption of fig:c0-candidate-torus (h = 1.0514e-6 = constants.H_COMMON)",
        "section_cut": "0.18905212",
        "caption_source": f"{cut_fig06} caption of fig:c0-candidate-torus: panels (a,b) in X1-X2-X3; panel (c) "
                          "sections at X1 = 0.18905212",
        "surface_coordinates": [0, 1, 2],
        "surface_coordinates_source": f"{cut_fig06} caption: 'one P-invariant component of each torus in X1--X2--X3'",
        "section_coordinates": [3, 5],
        "section_coordinates_source": f"{SR_CODE}/plot_h10514_torus_pair.py (panel (c) plots columns 3 and 5, "
                                      "W1-W3; the caption does not name them)",
        "legacy_figure_sha256": pair["figure_sha256"],
        "legacy_figure_source": f"{SR_DATA}/A_sym_h10514_torus_pair_figure.json:figure_sha256 (equals "
                                "reference/paper_figures/Multistability/attracting_saddle_tori.pdf before "
                                "2026-09-30)",
        "paper_asset_2026_09_30": paper_asset_entry("Multistability/attracting_saddle_tori.pdf"),
    }
    fig07 = {
        "h_hex": H_HEX,
        "h_source": f"{cut_fig07} caption of fig:saddle-torus-c0 (h = 1.0514e-6 = constants.H_COMMON)",
        "section_cut": "0.18905212",
        "caption_source": f"{cut_fig07}-{two_points.split()[-1]} caption of fig:saddle-torus-c0: 'Each inset shows "
                          "the section X1 = 0.18905212 in W1-W3. The torus section is a closed curve. The displayed "
                          "component of C_0 crosses the section at two points with X_2>-0.5; the inset shows the "
                          "one nearest the torus section, and the other lies outside the inset.' (caption of "
                          "2026-09-30; D4 resolved)",
        "circle_section_points": 2,
        "circle_section_points_source": two_points,
        "inset_coordinates": [3, 5],
        "inset_coordinates_source": f"{cut_fig07} ('in W1--W3')",
        "legacy_circle_section_point": c0_fig["circle_section_point"],
        "legacy_source": f"{SR_DATA}/A_sym_h10514_saddle_torus_c0_figure.json:circle_section_point (A_sym C0, cut "
                         "from the A_old attracting field)",
        "legacy_figure_sha256": c0_fig["figure_sha256"],
        "legacy_figure_source": "A_sym_h10514_saddle_torus_c0_figure.json:figure_sha256 (equals "
                                "reference/paper_figures/Multistability/saddle_torus_c0.pdf before 2026-09-30)",
        "paper_asset_2026_09_30": paper_asset_entry("Multistability/saddle_torus_c0.pdf"),
    }
    figs02 = {
        "h_hex": H_HEX,
        "h_source": f"{s02_where} caption of fig:six-coexisting-sets (h = 1.0514e-6 = constants.H_COMMON)",
        "set_counts": {"circle_pairs": 4, "torus_families": 2,
                       "source": f"{s02_where}: 'Four invariant-circle pairs and two invariant-torus families'"},
        "projections": [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]],
        "caption_source": f"{s02_where} ('The six projections ... match Figure fig:same-plot-circles') and "
                          f"{s01_where} (X1-X2, X1-X3, X2-X3; W1-W2, W1-W3, W2-W3)",
        "legacy_figure_sha256": six_fig["figure_sha256"],
        "legacy_figure_source": f"{SR_DATA}/A_sym_h10514_six_sets_figure.json:figure_sha256 (equals "
                                "reference/paper_figures/Multistability/six_sets_projections.pdf before "
                                "2026-09-30)",
        "paper_asset_2026_09_30": paper_asset_entry("Multistability/six_sets_projections.pdf"),
    }
    return {"tori_h10514": tori, "fig06_attracting_saddle_tori": fig06, "fig07_saddle_torus_c0": fig07,
            "figS02_six_coexisting_sets": figs02}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the existing files; write nothing")
    args = parser.parse_args()
    payloads = build(legacy_root())
    differences = 0
    for workflow_id, payload in payloads.items():
        path = REPO / FOLDERS[workflow_id] / "reference_values.json"
        text = json.dumps(payload, indent=2) + "\n"
        if args.check:
            same = path.is_file() and path.read_text() == text
            differences += not same
            print(f"{'same' if same else 'DIFFERENT'}: {path}")
        else:
            path.write_text(text)
            print(f"wrote {path}")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
