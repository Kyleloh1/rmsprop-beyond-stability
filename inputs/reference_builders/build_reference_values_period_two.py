#!/usr/bin/env python3
"""Rebuild reference_values.json of fig02_corner_continuation and fig04_primary_circle_birth.

Every number that these two workflows compare against comes from the legacy
RMSProp-Dynamics project: printed values in the manuscript, legacy receipts,
the legacy MANUSCRIPT_NUMERICAL_AUDIT and the legacy period-two synthesis
tables (A_old 'case A'). This script extracts them read-only and writes the
two reference files, so the extraction is reproducible. The workflows
themselves never read the legacy project.

Usage
-----
    RMSPROP_LEGACY_ROOT=/path/to/RMSProp-Dynamics python build_reference_values_period_two.py [--write]

Without --write the script compares the rebuilt values with the files on disk
and exits with status 1 when they differ; with --write it overwrites them.

Inputs (all under RMSPROP_LEGACY_ROOT, read only)
------
a_current_draft_paper/main.tex
investigations/symmetric_routes_to_chaos_2026-09-27/MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md
investigations/symmetric_routes_to_chaos_2026-09-27/data/A_sym_period_two_figure_requalification.json
investigations/symmetric_routes_to_chaos_2026-09-27/data/A_sym_primary_birth_figure.json
investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_primary_birth.py
paper_empirical_bifurcation/scripts/experiments/period_two/{period_two_synthesis,period_two_core}.py
paper_empirical_bifurcation/derived_data/period_two_synthesis/{corner_admissibility,event_table,
    corner_class_paths,corner_path_points,corner_stability_transitions,branch_graph,all_branch_points}.csv

The only computed (not copied) values are the stability sign-flip counts of the
requalification, which the legacy heredoc printed but did not save; they are
produced by this repository's ``rmsprop_supp.period_two.requalify`` and marked
as not independent.
"""

import argparse
import collections
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paper_assets_2026_09_30 import paper_asset_entry  # noqa: E402

FIG02 = REPO / "sections" / "s05_period_two_methods" / "fig02_corner_continuation" / "reference_values.json"
FIG04 = REPO / "sections" / "s06_numerical_bifurcation" / "fig04_primary_circle_birth" / "reference_values.json"
SYN = "paper_empirical_bifurcation/derived_data/period_two_synthesis"
SRD = "investigations/symmetric_routes_to_chaos_2026-09-27"
AUDIT = f"{SRD}/MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md"
MAIN = "a_current_draft_paper/main.tex"
PRIMARY = {"s1": "A-B05", "s2": "A-B09", "s3": "A-B06", "s4": "A-B10"}  # focused_revision.PRIMARY['A']


def legacy_root():
    root = os.environ.get("RMSPROP_LEGACY_ROOT")
    if not root:
        raise SystemExit("set RMSPROP_LEGACY_ROOT to the RMSProp-Dynamics project folder")
    root = Path(root).resolve()
    if not (root / MAIN).is_file():
        raise SystemExit(f"{root} does not look like the RMSProp-Dynamics project ({MAIN} missing)")
    return root


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(root, name, case="A", key="case"):
    with open(root / SYN / name, newline="") as handle:
        return [r for r in csv.DictReader(handle) if r.get(key) == case]


def line_of(path, text):
    """1-based line number of the first line containing ``text`` (SystemExit when absent)."""
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if text in line:
            return number, line
    raise SystemExit(f"{text!r} not found in {path}")


def printed(root):
    main = root / MAIN
    fold_line, _ = line_of(main, "2.18839, 13.35115, 4.41042")
    hstar_line, _ = line_of(main, "h_*\\approx1.6949\\times10^{-7}")
    corners_line, _ = line_of(main, "$s_1=(+++)$, $s_2=(++-)$, $s_3=(+-+)$, and $s_4=(+--)$")
    hc_line, _ = line_of(main, "h_c=5.5222246\\times10^{-7}")
    mod_line, _ = line_of(main, "0.9991767")
    cap_line, _ = line_of(main, "$5\\times10^{-14}$")
    app_line, _ = line_of(main, "0.55222246")
    return dict(fold=fold_line, hstar=hstar_line, corners=corners_line, hc=hc_line, moduli=mod_line, caption=cap_line, appendix=app_line)


def audit_values(root):
    path = root / AUDIT
    hc_line, text = line_of(path, "Solving modulus = 1 on the A_sym branch gives h_c")
    h_c = float(re.search(r"h_c = ([0-9.e+-]+?)\.? \|", text).group(1))
    req_line, req_text = line_of(path, "5,954 rows")
    return dict(h_c=h_c, h_c_line=hc_line, h_c_text=text.split("|")[2].strip(), requal_line=req_line,
                requal_text=req_text.split("|")[2].strip())


def published_paths(root):
    points = rows(root, "corner_path_points.csv")
    out = {}
    graph = {r["branch_id"]: r for r in rows(root, "branch_graph.csv", key="case_id")}
    for corner, branch in PRIMARY.items():
        q = sorted((r for r in points if r["corner_id"] == corner), key=lambda r: int(r["path_order"]))
        marks = {r["endpoint_marker"]: r for r in q if r["endpoint_marker"]}
        dims = collections.Counter(("undefined" if not r["unstable_dimension"] else
                                    str(int(float(r["unstable_dimension"])))) for r in q)
        record = dict(branch=branch, seed_type=graph[branch]["seed_type"], nodes=len(q),
                      sheet_nodes=[sum(r["sheet_id"] == str(k) for r in q) for k in (1, 2) if
                                   any(r["sheet_id"] == str(k) for r in q)],
                      fold_node_rho=float(marks["fold"]["rho"]) if "fold" in marks else None,
                      end_rho=float(q[-1]["rho"]), end_x=[float(q[-1][f"X{j}"]) for j in (1, 2, 3)],
                      end_marker=q[-1]["endpoint_marker"],
                      unstable_types=dict(sorted(collections.Counter(r["unstable_type"] for r in q).items())),
                      unstable_dimension_counts=dict(sorted(dims.items())),
                      attracting_nodes=sum(r["unstable_type"] == "none" for r in q))
        if corner == "s4":
            attracting = [float(r["rho"]) for r in q if r["unstable_type"] == "none"]
            record["attracting_rho_range"] = [min(attracting), max(attracting)]
        out[corner] = record
    w = {f"W{j}": max(float(r[f"W{j}"]) for r in points) for j in (1, 2, 3)}
    transitions = rows(root, "corner_stability_transitions.csv")
    ns = next(r for r in transitions if r["corner_id"] == "s4" and "complex conjugate" in r["event_interpretation"])
    collision = next(r for r in transitions if r["corner_id"] == "s1" and "collision" in r["event_interpretation"])
    out["s4"]["unit_circle_crossing_rho"] = float(ns["rho_event"])
    out["s4"]["unit_circle_crossing_note"] = ("interpolated between matched multipliers, then fixed-kappa correction "
                                              f"(analyze_case); critical pair {ns['critical_multipliers']}")
    out["w_max"] = w
    out["s1_complex_to_real_collision_rho"] = float(collision["rho_event"])
    out["note"] = ("The published Figure 2 plots the focused 'primary' arcs of focused_revision.PRIMARY['A']. "
                   "Only s1's corner-seeded traversal (A-B01) survived deduplication; it stalled after its fold "
                   "(see corner_traversal_s1), so the plotted s1, s2, s3 arcs came from support-multistart seeds "
                   "and s4 from a threshold seed.")
    return out


def branch_residuals(root, branches):
    """Max reduced, one-step and two-step residuals per legacy branch (all_branch_points.csv)."""
    maxima = {b: [0.0, 0.0, 0.0, 0] for b in branches}
    with open(root / SYN / "all_branch_points.csv", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["case_id"] == "A" and r["branch_id"] in maxima:
                m = maxima[r["branch_id"]]
                m[0] = max(m[0], float(r["reduced_residual"]))
                m[1] = max(m[1], float(r["full_map_residual"]))
                m[2] = max(m[2], float(r["two_step_residual"]))
                m[3] += 1
    return maxima


def legacy_a_old(root):
    adm = {f"s{r['corner_class']}": r for r in rows(root, "corner_admissibility.csv", key="case_id")}
    events = rows(root, "event_table.csv", key="case_id")
    refined = {}
    for corner, branch in (("s1", "A-B05"), ("s2", "A-B09"), ("s3", "A-B06")):
        e = next(r for r in events if r["branch_id"] == branch and r["event_type"] == "fold_candidate"
                 and r["refined"] == "True")
        refined[corner] = dict(branch=branch, rho=float(e["rho"]), kappa=float(e["kappa"]),
                               x=[float(e[f"X{j}"]) for j in (1, 2, 3)])
    graph = {r["branch_id"]: r for r in rows(root, "branch_graph.csv", key="case_id")}
    maxima = branch_residuals(root, ["A-B01", "A-B05", "A-B06", "A-B09", "A-B10"])
    b01 = graph["A-B01"]
    return dict(
        note=("Legacy 'case A' of the period-two synthesis used the A_old Euler matrix (angles 60,-60,-143.5 deg, "
              "eigenvalues 0.5,0.8,1.18); |A_sym - A_old| <= 2.8e-17 entrywise. Extracted by "
              "inputs/reference_builders/build_reference_values_period_two.py from "
              f"RMSProp-Dynamics/{SYN}/*.csv; never read at run time."),
        source_sha256={name: sha(root / SYN / name) for name in (
            "corner_admissibility.csv", "event_table.csv", "corner_path_points.csv",
            "corner_stability_transitions.csv", "branch_graph.csv", "all_branch_points.csv")},
        admissibility_min_margin={k: float(v["minimum_margin"]) for k, v in sorted(adm.items())},
        seed_asymptotic_error_kappa_4e_4={k: float(v["asymptotic_error_k4e4"]) for k, v in sorted(adm.items())},
        seed_asymptotic_error_ratio_halving={k: [float(v["asymptotic_error_ratio_halving_1"]),
                                                 float(v["asymptotic_error_ratio_halving_2"])]
                                             for k, v in sorted(adm.items())},
        refined_fold=refined,
        published_paths=published_paths(root),
        corner_traversal_s1=dict(
            branch="A-B01", seed_type=b01["seed_type"], nodes=int(b01["point_count"]),
            stop_reasons=[b01["stop_reason_1"], b01["stop_reason_2"]], rho_min=float(b01["rho_min"]),
            max_reduced_residual=maxima["A-B01"][0], max_two_step_residual=maxima["A-B01"][2],
            source="branch_graph.csv and all_branch_points.csv row A-B01 (the only corner-seeded Case A arc kept "
                   "after deduplication)"),
        legacy_two_step_residual_max=dict(
            {b: maxima[b][2] for b in ("A-B05", "A-B06", "A-B09", "A-B10")},
            note="The legacy gates were on the reduced and one-step full-map residuals (numerical_controls.csv: "
                 "residual_gate, full_map_gate); the two-step residuals of the published arcs exceed 2e-10."),
    )


def requalification(root, audit):
    from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
    from rmsprop_supp.period_two.requalify import requalify_branch_table
    receipt_path = root / SRD / "data" / "A_sym_period_two_figure_requalification.json"
    receipt = json.loads(receipt_path.read_text())
    model = load_exact_model(REPO / "inputs" / "frozen" / "model" / "exact_model.json")
    port = requalify_branch_table(root / SYN / "all_branch_points.csv", a_sym_spec(model, "runtime"))
    return dict(
        note=(f"Legacy receipt RMSProp-Dynamics/{SRD}/data/A_sym_period_two_figure_requalification.json (keys "
              "case_A_rows, max_reduced_residual, p99_reduced_residual, max_spectral_radius_change, "
              f"p99_spectral_radius_change), rounded in RMSProp-Dynamics/{AUDIT} line {audit['requal_line']}. "
              "The legacy 'max_reduced_residual' is the gradient-form residual."),
        audit_text=audit["requal_text"],
        receipt_sha256=sha(receipt_path),
        source_sha256=receipt["source_sha256"],
        case_A_rows=receipt["case_A_rows"],
        max_reduced_residual=receipt["max_reduced_residual"],
        p99_reduced_residual=receipt["p99_reduced_residual"],
        max_spectral_radius_change=receipt["max_spectral_radius_change"],
        p99_spectral_radius_change=receipt["p99_spectral_radius_change"],
        sign_flips_port={k: list(v) for k, v in port.sign_flips.items()},
        sign_flips_note=("NOT INDEPENDENT: computed by this repository's requalify_branch_table (the legacy heredoc "
                         "printed these counts but did not save them); reported as info only."),
    )


def legacy_settings(root):
    """Corner-seed parameters and PALC call arguments of the legacy synthesis."""
    folder = root / "paper_empirical_bifurcation" / "scripts" / "experiments" / "period_two"
    synth = (folder / "period_two_synthesis.py").read_text()
    core = (folder / "period_two_core.py").read_text()
    kappas = [float(v) for v in re.search(r"corner_kappas = \[([^\]]*)\]", synth).group(1).split(",")]
    m = re.search(r"continue_seed\(case, x, kappa, ds0=([0-9.e-]+), ds_max=([0-9.e-]+),\s*max_steps=(\d+), "
                  r"kappa_min=([0-9.e-]+)\)", synth)
    ds_min = float(re.search(r"ds_min: float = ([0-9.e-]+)", core).group(1))
    return dict(seed_kappas=kappas, ds0=float(m.group(1)), ds_max=float(m.group(2)), ds_min=ds_min,
                max_steps=int(m.group(3)), kappa_min=float(m.group(4)),
                source="period_two_synthesis.seed_stage (corner_kappas) and continuation_stage (continue_seed "
                       "arguments); period_two_core.continue_direction (ds_min default)")


def fig02(root):
    lines = printed(root)
    audit = audit_values(root)
    return {
        "printed_fold_rho": {"s1": "2.18839", "s2": "13.35115", "s3": "4.41042",
                             "source": f"{MAIN} line {lines['fold']} (Section 5.3.2): 's_1, s_2, s_3 encounter fold "
                                       "bifurcations at rho ~ 2.18839, 13.35115, 4.41042'"},
        "printed_h_star": {"value": "1.6949e-7", "source": f"{MAIN} line {lines['hstar']} (Section 5.3)"},
        "legacy_settings": legacy_settings(root),
        "printed_corner_classes": {"value": ["+++", "++-", "+-+", "+--"],
                                   "source": f"{MAIN} line {lines['corners']} (Section 5.3.2)"},
        "primary_crossing_h_c": {
            "value": audit["h_c"], "printed": "5.5222246e-7",
            "source": (f"RMSProp-Dynamics/{AUDIT} line {audit['h_c_line']} ('{audit['h_c_text']}'): digits printed "
                       f"in the legacy audit, independent of this repository; printed value {MAIN} line "
                       f"{lines['hc']}. The s4 path crosses the unit circle at the same orbit.")},
        "check_tolerances": {
            "seed_error_ratio": {"lower": 3.9, "upper": 4.1,
                                 "why": "O(c^2) corner asymptotics: halving kappa divides the seed error by 4"},
            "margin_rtol": {"value": 1e-12, "why": "A_old reference; the matrices differ by <= 2.8e-17"},
            "fold_rho_rtol": {"value": 1e-12, "why": "A_old reference; the matrices differ by <= 2.8e-17"},
            "fold_x_atol": {"value": 1e-10, "why": "A_old reference fold coordinates"},
            "end_x_atol": {"value": 1e-9, "why": "kappa_min landings of A_old and A_sym arcs"},
            "w_max_atol": {"value": 1e-7, "why": "legacy corner_path_points W columns"},
            "seed_error_rtol": {"value": 1e-6, "why": "legacy corner_admissibility asymptotic_error_k4e4"},
            "legacy_crossing_atol": {"value": 2e-5, "why": "legacy crossing rho was interpolated between nodes"},
            "h_c_rtol": {"value": 1e-9, "why": "crossing located on the continued branch vs the audit root"},
            "requalification_rtol": {"value": 1e-12, "why": "same stored points and arithmetic"},
            "legacy_stall_rho_rtol": {"value": 1e-12, "why": "legacy step control rerun under A_sym vs A-B01"},
        },
        "legacy_A_old": legacy_a_old(root),
        "requalification": requalification(root, audit),
    }


def fig04(root):
    lines = printed(root)
    audit = audit_values(root)
    script = (root / SRD / "code" / "plot_asym_primary_birth.py").read_text()
    receipt_path = root / SRD / "data" / "A_sym_primary_birth_figure.json"
    receipt = json.loads(receipt_path.read_text())
    h_values = [float(v) for v in re.search(r"H=np\.array\(\[([^\]]*)\]\)", script).group(1).split(",")]
    x0 = [float(v) for v in re.search(r"x=np\.array\(\[([^\]]*)\]\)", script).group(1).split(",")]
    gates = [float(v) for v in re.findall(r"<(\d+e-\d+)\)?\n", script)]
    return {
        "panel_h": {"values": h_values, "caption": ["5.4946", "5.5793", "6.0431"],
                    "text": ["5.4946135e-7", "5.5792602e-7"],
                    "source": f"legacy plot_asym_primary_birth.py H; {MAIN} lines {lines['moduli']} and "
                              f"{lines['caption']} (Section 6.1 text and caption fig:primary-crossing-composite)"},
        "orbit_x0": {"value": x0, "source": "legacy plot_asym_primary_birth.py x = np.array([...])"},
        "leading_modulus": {"legacy_receipt": receipt["leading_period_two_multiplier_modulus"],
                            "printed": ["0.9991767", "1.0016684"],
                            "source": f"RMSProp-Dynamics/{SRD}/data/A_sym_primary_birth_figure.json "
                                      f"(sha256 {sha(receipt_path)}); {MAIN} line {lines['moduli']}"},
        "primary_crossing": {
            "h_c": audit["h_c"], "printed_section_6_1": "5.5222246e-7", "printed_appendix_units_1e-6": "0.55222246",
            "provenance": ("PRINTED in the legacy audit (not recomputed here): RMSProp-Dynamics/"
                           f"{AUDIT} line {audit['h_c_line']}: '{audit['h_c_text']}'. The unsaved heredoc that "
                           "produced it (.specstory/history/2026-09-28_02-27-26Z-can-you-conduct-a.md near line "
                           "6480) is reconstructed as rmsprop_supp.period_two.crossing.primary_crossing; its "
                           "printed output is not in the transcript."),
            "source": f"{MAIN} lines {lines['hc']} (Section 6.1) and {lines['appendix']} (Appendix A event table)"},
        "orbit_gates": {"gradient_residual": gates[0], "exchange_residual": gates[1],
                        "source": "legacy plot_asym_primary_birth.py asserts"},
        "circles": {
            "caption_exchange_defect_bound": 5e-14,
            "caption_source": f"{MAIN} line {lines['caption']} ('off-grid exchange defects below 5 x 10^-14')",
            "legacy_gate": gates[2] if len(gates) > 2 else 1e-11,
            "legacy_receipt": {name: dict(h=v["h"], omega=v["omega"],
                                          A_sym_offgrid_exchange_defect=v["A_sym_offgrid_exchange_defect"])
                               for name, v in receipt["Fourier_curves"].items()},
            "legacy_note": ("The legacy figure evaluated the A_old PALC Fourier records under A_sym without "
                            "correcting them; here the circles come from shared/cns_primary, corrected under A_sym "
                            "at the same h.")},
        "check_tolerances": {
            "moduli_rtol": {"value": 1e-12, "why": "same orbit solve and arithmetic up to BLAS vs explicit sums"},
            "h_c_rtol": {"value": 1e-11, "why": "brentq xtol 1e-13 in units of 1e-7"},
            "modulus_at_root_max": {"value": 1e-12, "why": "|mu_max(h_c) - 1| after brentq"},
            "complex_imag_min": {"value": 1e-8, "why": "REAL_IMAG_TOL of the stability labels"},
            "conjugate_pair_atol": {"value": 1e-12, "why": "the two critical multipliers are conjugate"},
            "omega_atol": {"value": 1e-11, "why": "A_sym-corrected circle vs the uncorrected A_old record"},
        },
        "legacy_figure_sha256": receipt["figure_sha256"],
        "paper_asset_2026_09_30": paper_asset_entry("Bif-Analysis-Images/primary_circle_birth.pdf"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="overwrite the reference files")
    args = parser.parse_args()
    root = legacy_root()
    status = 0
    for path, payload in ((FIG02, fig02(root)), (FIG04, fig04(root))):
        text = json.dumps(payload, indent=2) + "\n"
        if args.write:
            path.write_text(text)
            print("wrote", path)
        elif not path.is_file() or path.read_text() != text:
            print("differs:", path)
            status = 1
        else:
            print("up to date:", path)
    return status


if __name__ == "__main__":
    sys.exit(main())
