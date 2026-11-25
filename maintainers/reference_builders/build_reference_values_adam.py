#!/usr/bin/env python3
"""Build the reference_values.json files of the autonomous-Adam workflows from the legacy project.

Workflows
---------
workflows/shared/adam_atlas, workflows/shared/adam_gallery, workflows/shared/adam_circles,
workflows/adam/adam_small_momentum_circles, adam_small_momentum_attractors,
adam_circle_continuation, adam_h_beta1_atlas,
the Adam gallery, continuation and FTLE-scan workflows under workflows/adam/ and workflows/extras/.

Usage
-----
    export RMSPROP_LEGACY_ROOT=/path/to/RMSProp-Dynamics
    python maintainers/reference_builders/build_reference_values_adam.py [--check] [--rebuild-fma-free]

The repository root is found from this file (two levels up); the legacy root
must be given by the environment variable RMSPROP_LEGACY_ROOT. The script
reads the legacy project only (never writes to it) and

* reads the legacy arrays A_sym_adam_atlas.bin, A_sym_adam_gallery.bin,
  A_sym_adam_h105_ftle.bin, the receipts A_sym_adam_atlas_gallery_figure.json and
  A_sym_adam_circle_figure.json, A_sym_adam_small_momentum_circles.npz and the
  continuation outputs adam_circle_continuation{,_seed10}.{npz,csv} and
  *_summary.json of remaining-experiments/adam/numerical/data;
* computes file hashes, the legacy class map, per-orbit cloud statistics
  (``diagnostics.clouds``: mean/std, bounding box, occupied cells, content
  SHA-256) and phase-invariant circle summaries (``circles.adam_circle``);
* locates every printed paper string in main.tex / supplemetary.tex (it fails
  if a string is not found) and records file and line;
* takes the FMA-free rebuild values (hashes, counts, three exponents) either
  from the existing reference files or, with ``--rebuild-fma-free``, by
  compiling copies of the unmodified legacy asym_adam_atlas.cpp and
  asym_adam_gallery.cpp with ``c++ -O3 -std=c++17 -ffp-contract=off`` in a
  temporary directory (it then also checks that the default-contraction build
  reproduces the legacy files);
* writes the sixteen reference_values.json files, or with ``--check`` compares
  them with the existing files and exits non-zero on a difference.

The workflows never read the legacy project at run time; they read only the
JSON files written here.
"""

import argparse
import base64
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from rmsprop_supp.circles.adam_circle import geometry_summary, rms_amplitude_x  # noqa: E402
from rmsprop_supp.diagnostics.clouds import cloud_occupancy, cloud_statistics  # noqa: E402
from rmsprop_supp.io.manifest import sha256_array  # noqa: E402

SR = "investigations/symmetric_routes_to_chaos_2026-09-27"
ADAM = "remaining-experiments/adam/numerical/data"
MAIN = "a_current_draft_paper/overleaf_ready/main.tex"
SUPP = "a_current_draft_paper/overleaf_ready/supplemetary.tex"
ATLAS_DTYPE = np.dtype([("h", "<f8"), ("a", "<f8"), ("ftle", "<f8"), ("e1", "<f8"), ("e2", "<f8"),
                        ("kind", "<i4"), ("pad", "<i4")])
HEADER_DTYPE = np.dtype([("h", "<f8"), ("a", "<f8"), ("ftle", "<f8"), ("burn", "<i4"), ("measure", "<i4"),
                         ("kept", "<i4"), ("pad", "<i4")])
FIG16_BETA1 = (0.0, 0.01, 0.02)
GALLERY_GROUPS = [[1.92e-6, [0.0, .01, .02, .025, .05, .10, .15, .20, .25, .30, .4, .5, .6, .7, .8, .9]],
                  [3e-6, [0.0, .01, .02, .05, .10, .15, .20, .25, .30, .4, .5, .6, .7, .8, .9]],
                  [1.05e-6, [0.0, .02, .10, .30, .50, .65, .70, .72, .73, .270, .272, .274, .276, .278, .280]]]
START = [0.3, 0.4, -0.3, 0.0, 0.0, 0.0, 0.2, 0.2, 0.2]
FMA_FREE_SOURCE = ("unmodified legacy {} rebuilt in a scratch directory with Apple clang 21.0.0, -O3 -std=c++17 "
                   "-ffp-contract=off, arm64 (the default -ffp-contract=on rebuild reproduces the legacy file byte "
                   "for byte); 2026-09-29, recomputable with --rebuild-fma-free")
BUILDER = "maintainers/reference_builders/build_reference_values_adam.py"
GALLERY_FIGURES = {
    "adam_h1p92_node_gallery": ("S7", "fig:adam_fixed_h1p92_beta1_node_gallery", 1.92e-6,
                                       [0.0, .01, .02, .05, .10, .15, .20, .25, .30]),
    "adam_h1p92_high_gallery": ("S8", "fig:adam_fixed_h1p92_beta1_high_gallery", 1.92e-6,
                                       [.4, .5, .6, .7, .8, .9]),
    "adam_h3p00_node_gallery": ("S9", "fig:adam_fixed_h3p00_beta1_node_gallery", 3e-6,
                                       [0.0, .01, .02, .05, .10, .15, .20, .25, .30]),
    "adam_h3p00_high_gallery": ("S10", "fig:adam_fixed_h3p00_beta1_high_gallery", 3e-6,
                                       [.4, .5, .6, .7, .8, .9]),
    "adam_h1p05_attractors": ("S12", "fig:supp-adam_fixed_h1p05_beta1_attractors", 1.05e-6,
                                     [0.0, .02, .10, .30, .50, .65, .70, .72, .73]),
    "adam_h1p05_near_0p3": ("S13", "fig:supp-adam_fixed_h1p05_beta1_near_0p3_attractors", 1.05e-6,
                                   [.270, .272, .274, .276, .278, .280]),
    "adam_h1p92_small_beta1": ("S15", "fig:supp-adam_fixed_h1p92_beta1_0_0p025_0p05_attractors", 1.92e-6,
                                      [0.0, .025, .05]),
}
PANELS_SOURCE = (f"RMSProp-Dynamics/{SR}/data/A_sym_adam_gallery.bin (FMA-contracted legacy build): population "
                 "mean/std of X1, X2 over the 50,000 stored states, bounding box, occupied cells of a 200 x 200 grid "
                 "over the box, and the content SHA-256 of the (50000, 2) array")
OCCUPANCY_NOTE = ("occupancy = cells of a 200 x 200 grid over the legacy cloud's bounding box (box) occupied by the "
                  "50,000 stored legacy states (diagnostics.clouds.cloud_occupancy)")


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

    def source(self, text, what=""):
        hits = [i + 1 for i, line in enumerate(self.lines) if text in line]
        if not hits:
            raise SystemExit(f"'{text}' not found in {self.relative}")
        return f"{self.relative} line {hits[0]}" + (f" ({what})" if what else "")


# ---------------------------------------------------------------------------
# legacy data
# ---------------------------------------------------------------------------
def read_gallery(path):
    raw = Path(path).read_bytes()
    size = HEADER_DTYPE.itemsize + 50000 * 16
    orbits = []
    for start in range(0, len(raw), size):
        head = np.frombuffer(raw, dtype=HEADER_DTYPE, count=1, offset=start)[0]
        xy = np.frombuffer(raw, dtype="<f8", count=100000, offset=start + HEADER_DTYPE.itemsize).reshape(50000, 2)
        orbits.append((float(head["h"]), float(head["a"]), int(head["measure"]), xy))
    return orbits


def panel_record(h, beta1, measure, xy):
    stats = cloud_statistics(xy)
    box = [xy.min(0).tolist(), xy.max(0).tolist()]
    return dict(h=h, beta1=beta1, measure=measure, mean_x1=stats["mean_x1"], mean_x2=stats["mean_x2"],
                std_x1=stats["std_x1"], std_x2=stats["std_x2"], box=box, occupancy=cloud_occupancy(xy, box),
                content_sha256=sha256_array(np.ascontiguousarray(xy)))


def select_panels(panels, h, betas):
    out = []
    for b in betas:
        match = [p for p in panels if p["h"] == h and abs(p["beta1"] - b) < 1e-12]
        if len(match) != 1:
            raise SystemExit(f"no unique legacy orbit at h={h}, beta1={b}")
        out.append(match[0])
    return out


def fma_free_values(root, rebuild):
    """FMA-free rebuild values: recomputed from the legacy C++ (rebuild) or carried over."""
    if not rebuild:
        atlas = json.loads((REPO / "workflows/shared/adam_atlas/reference_values.json").read_text())
        gallery = json.loads((REPO / "workflows/shared/adam_gallery/reference_values.json").read_text())
        fig16 = json.loads((REPO / "workflows/extras/adam_small_momentum_attractors/reference_values.json")
                           .read_text())
        return dict(atlas_sha256=atlas["fma_free_sha256"], counts=atlas["fma_free_counts"],
                    gallery_sha256=gallery["gallery_fma_free_sha256"],
                    scan_sha256=gallery["ftle_scan"]["fma_free_sha256"], cells=fig16["fma_free_atlas_cells"])
    code = root / SR / "code"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in ("asym_adam_atlas.cpp", "asym_adam_gallery.cpp"):
            (tmp / name).write_bytes((code / name).read_bytes())
        results = {}
        for contract in ("off", "on"):
            for program in ("asym_adam_atlas", "asym_adam_gallery"):
                subprocess.run(["c++", "-O3", "-std=c++17", f"-ffp-contract={contract}", f"{program}.cpp", "-o",
                                f"{program}_{contract}"], cwd=tmp, check=True)
            subprocess.run([f"./asym_adam_atlas_{contract}", f"atlas_{contract}.bin"], cwd=tmp, check=True,
                           stderr=subprocess.DEVNULL)
            subprocess.run([f"./asym_adam_gallery_{contract}", f"gallery_{contract}.bin", f"ftle_{contract}.bin"],
                           cwd=tmp, check=True)
            results[contract] = {k: fsha(tmp / f"{k}_{contract}.bin") for k in ("atlas", "gallery", "ftle")}
        data = root / SR / "data"
        legacy = dict(atlas=fsha(data / "A_sym_adam_atlas.bin"), gallery=fsha(data / "A_sym_adam_gallery.bin"),
                      ftle=fsha(data / "A_sym_adam_h105_ftle.bin"))
        if results["on"] != legacy:
            raise SystemExit(f"the default-contraction rebuild does not reproduce the legacy files: {results['on']}")
        atlas = np.fromfile(tmp / "atlas_off.bin", dtype=ATLAS_DTYPE)
        cells = {}
        for b in FIG16_BETA1:
            row = atlas[(atlas["h"] == 1.92e-6) & (atlas["a"] == b)][0]
            cells[f"{b:g}"] = float(row["ftle"])
        return dict(atlas_sha256=results["off"]["atlas"], gallery_sha256=results["off"]["gallery"],
                    scan_sha256=results["off"]["ftle"], cells=cells,
                    counts={str(k): int(np.count_nonzero(atlas["kind"] == k)) for k in range(5)})


def continuation_branch(root, stem):
    data = root / ADAM
    with open(data / f"{stem}.csv") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((data / f"{stem}_summary.json").read_text())
    with np.load(data / f"{stem}.npz") as z:
        count = int(z["node_count"])
        rms = [rms_amplitude_x(z[f"K_{i:03d}"]) for i in range(count)]
    return dict(rows=rows, summary=summary, rms=rms, sha=fsha(data / f"{stem}.npz"))


# ---------------------------------------------------------------------------
# reference files
# ---------------------------------------------------------------------------
def build(root, rebuild):
    main = Locator(root, MAIN)
    supp = Locator(root, SUPP)
    data = root / SR / "data"
    atlas_path, gallery_path, ftle_path = (data / "A_sym_adam_atlas.bin", data / "A_sym_adam_gallery.bin",
                                           data / "A_sym_adam_h105_ftle.bin")
    receipt = json.loads((data / "A_sym_adam_atlas_gallery_figure.json").read_text())
    circle_receipt = json.loads((data / "A_sym_adam_circle_figure.json").read_text())
    if receipt["input_hashes"]["A_sym_adam_atlas.bin"] != fsha(atlas_path):
        raise SystemExit("A_sym_adam_atlas.bin does not match its receipt hash")
    atlas = np.fromfile(atlas_path, dtype=ATLAS_DTYPE)
    kind = atlas["kind"].astype(np.int8).tobytes()
    legacy_counts = {str(k): int(np.count_nonzero(atlas["kind"] == k)) for k in range(5)}
    if legacy_counts != {k: v for k, v in receipt["atlas_counts"].items()}:
        raise SystemExit("legacy atlas counts differ from the receipt")
    cells = {}
    for b in FIG16_BETA1:
        row = atlas[(atlas["h"] == 1.92e-6) & (atlas["a"] == b)][0]
        cells[f"{b:g}"] = dict(ftle=float(row["ftle"]), e1=float(row["e1"]), e2=float(row["e2"]), kind=int(row["kind"]))
    panels = [panel_record(h, b, m, xy) for h, b, m, xy in read_gallery(gallery_path)]
    ftle = np.fromfile(ftle_path).reshape(-1, 2)
    fma = fma_free_values(root, rebuild)
    fma_atlas_source = FMA_FREE_SOURCE.format("asym_adam_atlas.cpp")
    fma_gallery_source = FMA_FREE_SOURCE.format("asym_adam_gallery.cpp")
    counts_source = main.source("classifies $6{,}867$ samples as origin", "Section 8, counts before Figure 18")
    ftle_source = main.source("0.00155", "Section 8, exponents of Figure 16")
    atlas_caption = main.source(r"\label{fig:adam-h-beta1-diagram}", "Figure 18 label; caption on the line before")
    count_bands = {"relative": 0.01, "minimum_cells": 3,
                   "source": ("statistical band per class: max(1% of the printed count, 3 cells). Calibration: the "
                              "FMA-free rebuild of the legacy source changes the class-2/3 counts by 7 cells (0.1%) "
                              "and classes 0, 1, 4 by 0 (see fma_sensitivity in workflows/shared/adam_atlas); the band is ten "
                              "times the observed rounding sensitivity")}
    out = {}
    out["workflows/shared/adam_atlas"] = {
        "_comment": f"Written by {BUILDER}; the workflow never reads the legacy project.",
        "printed_counts": legacy_counts, "printed_counts_source": counts_source + " (= receipt atlas_counts)",
        "legacy_sha256": fsha(atlas_path), "legacy_source": rel(f"{SR}/data/A_sym_adam_atlas.bin"),
        "fma_free_sha256": fma["atlas_sha256"], "fma_free_source": fma_atlas_source, "fma_free_counts": fma["counts"],
        "legacy_kind_int8_sha256": hashlib.sha256(kind).hexdigest(),
        "legacy_kind_zlib_base64": base64.b64encode(zlib.compress(kind, 9)).decode(),
        "legacy_kind_note": ("column 'kind' of the legacy A_sym_adam_atlas.bin (legacy row order: outer beta1, inner "
                             "h), as int8, zlib-compressed and base64-encoded"),
        "fma_sensitivity": ("legacy (FMA) vs FMA-free rebuild: 609 of 35,295 cells change class, all between class 2 "
                            "(circles/tori) and class 3 (chaotic) (2->3: 308, 3->2: 301); classes 0, 1, 4 are "
                            "unchanged; net count change 7"),
        "legacy_fig16_cells": cells,
        "printed_fig16_ftle": ["0.00155", "0.00331", "0.00637"], "printed_fig16_ftle_source": ftle_source,
        "caption": {"start": START, "burn": 12000, "measure": 8000, "tail": 128, "ftle_threshold": 1e-3,
                    "recurrence_threshold": 1e-6, "h_extra": [1.92e-6, 3.00e-6], "grid": [195, 181],
                    "source": atlas_caption + "; thresholds " + main.source("label{eq:two-parameter-classification}")},
        "count_bands": count_bands,
        "fig16_cells": {"h": 1.92e-6, "beta1": list(FIG16_BETA1), "source": ftle_source},
    }
    gallery_source = rel(f"{SR}/data/A_sym_adam_gallery.bin")
    out["workflows/shared/adam_gallery"] = {
        "_comment": f"Written by {BUILDER}; the workflow never reads the legacy project.",
        "gallery_legacy_sha256": fsha(gallery_path), "gallery_legacy_source": gallery_source,
        "gallery_fma_free_sha256": fma["gallery_sha256"], "fma_free_source": fma_gallery_source,
        "panels_note": PANELS_SOURCE, "occupancy_note": OCCUPANCY_NOTE, "panels": panels,
        "ftle_scan": {"legacy_sha256": fsha(ftle_path), "fma_free_sha256": fma["scan_sha256"],
                      "legacy_source": rel(f"{SR}/data/A_sym_adam_h105_ftle.bin"),
                      "beta1": ftle[:, 0].tolist(), "ftle": ftle[:, 1].tolist()},
        "caption": {"groups": GALLERY_GROUPS, "start": START, "burn": 100000, "measure": 240000, "kept": 50000,
                    "measure_overrides": [[1.05e-6, 50000]],
                    "source": ("panel momenta of Figs. 16, 18 A-E and supplement captions S7-S10, S12, S13, S15 (the "
                               "union is the legacy asym_adam_gallery.cpp groups); "
                               + main.source(r"\label{fig:adam-small-chaos}", "Figure 16 label"))},
        "scan_caption": {"count": 81, "first": 0.0, "last": 0.8, "burn": 30000, "measure": 20000,
                         "source": supp.source(r"\label{fig:supp-adam_fixed_h1p05_beta1_ftle}", "Figure S14 label")},
    }
    branches = {}
    for stem, legacy_stem, key in (("A_0055", "adam_circle_continuation", "h78089"),
                                   ("A_0011", "adam_circle_continuation_seed10", "h63026")):
        b = continuation_branch(root, legacy_stem)
        branches[stem] = b
        out.setdefault("workflows/shared/adam_circles", {"_comment": f"Written by {BUILDER}; the workflow never reads the "
                                                           "legacy project."})
        out["workflows/shared/adam_circles"][stem] = dict(
            source=rel(f"{ADAM}/{legacy_stem}.{{npz,csv}} and {legacy_stem}_summary.json (legacy A_old-seeded "
                       "branch, A_old map; rechecked under A_sym in A_sym_adam_circle_figure.json)"),
            source_npz_sha256=b["sha"], h=circle_receipt["branches"][key]["h"],
            node_count=b["summary"]["accepted_nodes"], endpoint_beta1=b["summary"]["alpha_max"],
            last_nondegenerate_beta1=b["summary"]["breakdown"]["last_nondegenerate_alpha"],
            legacy_max_A_sym_offgrid_P_defect=circle_receipt["branches"][key]["max_A_sym_offgrid_P_defect"],
            beta1=[float(r["alpha"]) for r in b["rows"]], delta=[float(r["delta_return_radians"]) for r in b["rows"]],
            rms_X=b["rms"], nearest_normal_exponent=[float(r["nearest_normal_exponent"]) for r in b["rows"]],
            newton_iterations=[int(r["newton_iterations"]) for r in b["rows"]])
    small_path = data / "A_sym_adam_small_momentum_circles.npz"
    with np.load(small_path) as z:
        small = {name: dict(delta=float(z["delta" + name[1:] if name != "K0" else "delta0"]), **geometry_summary(z[name]))
                 for name in ("K0", "K001", "K002")}
    printed = {"endpoint_beta1": "0.21509", "fig15_h": "7.80889203e-7", "fig17_h": "7.8089e-7",
               "figS11_h": ["6.3026e-7", "7.8089e-7"],
               "source": "; ".join([main.source("0.21509", "Section 8 text"),
                                    main.source(r"h=7.80889203\times10^{-7}", "Figure 15 caption"),
                                    main.source(r"h=7.8089\times10^{-7}", "Figure 17 caption"),
                                    supp.source(r"6.3026\times10^{-7},7.8089\times10^{-7}", "Figure S11 caption")])}
    small_source = rel(f"{SR}/data/A_sym_adam_small_momentum_circles.npz (K0 = legacy A_old node 0; K001, K002 "
                       "corrected under A_sym from interpolated A_old nodes)")
    corrections_source = rel(f"{SR}/data/A_sym_adam_circle_figure.json:small_momentum_corrections (Newton "
                             "iterations and A_sym off-grid P defects of the beta1 = 0.01, 0.02 corrections)")
    out["workflows/shared/adam_circles"]["printed"] = printed
    out["workflows/shared/adam_circles"]["small"] = dict(
        source=small_source, source_sha256=fsha(small_path), h=float(np.load(small_path)["h"]),
        note=("phase-invariant summaries: zero Fourier mode (mean) and rms of the non-constant modes per coordinate "
              "(X1..W3), and delta"),
        K000=small["K0"], K001=small["K001"], K002=small["K002"],
        legacy_corrections=circle_receipt["small_momentum_corrections"], corrections_source=corrections_source)
    fig15_caption = main.source(r"h=7.80889203\times10^{-7}", "Figure 15 caption")
    out["workflows/adam/adam_small_momentum_circles"] = {
        "_comment": f"Written by {BUILDER}.",
        "printed_h": "7.80889203e-7", "printed_source": fig15_caption,
        "legacy_source": small_source,
        "legacy_note": ("phase-invariant summaries per coordinate X1..W3: mean = zero Fourier mode, rms = sqrt of the "
                        "energy of the non-constant modes; delta in radians per P return"),
        "legacy": small,
        "legacy_offgrid_defects": {"K001": circle_receipt["small_momentum_corrections"][0]["offgrid_P_defect"],
                                   "K002": circle_receipt["small_momentum_corrections"][1]["offgrid_P_defect"]},
        "legacy_offgrid_source": corrections_source,
        "caption": {"beta1s": [0.0, 0.01, 0.02], "source": fig15_caption},
    }
    fig16_panels = select_panels(panels, 1.92e-6, FIG16_BETA1)
    out["workflows/extras/adam_small_momentum_attractors"] = {
        "_comment": f"Written by {BUILDER}.",
        "printed_ftle": ["0.00155", "0.00331", "0.00637"], "printed_ftle_source": ftle_source,
        "legacy_atlas_cells": cells, "legacy_atlas_source": rel(f"{SR}/data/A_sym_adam_atlas.bin rows h = 1.92e-6"),
        "fma_free_atlas_cells": fma["cells"], "fma_free_source": fma_atlas_source,
        "panels_source": PANELS_SOURCE, "occupancy_note": OCCUPANCY_NOTE, "panels": fig16_panels,
        "caption": {"h": 1.92e-6, "beta1s": list(FIG16_BETA1), "stride": 4, "burn": 100000, "measure": 240000,
                    "kept": 50000, "source": main.source(r"\label{fig:adam-small-chaos}",
                                                         "Figure 16 label; caption on the line before")},
        "atlas_window": {"burn_window": [12000, 8000], "source": atlas_caption},
    }
    fig17_caption = main.source(r"h=7.8089\times10^{-7}", "Figure 17 caption")
    out["workflows/adam/adam_circle_continuation"] = {
        "_comment": f"Written by {BUILDER}.",
        "printed_h": "7.8089e-7", "printed_last_beta1": "0.21509",
        "printed_source": fig17_caption + "; " + main.source("0.21509", "Section 8 text"),
        "legacy_source": out["workflows/shared/adam_circles"]["A_0055"]["source"],
        "legacy_node_count": branches["A_0055"]["summary"]["accepted_nodes"],
        "legacy_beta1": out["workflows/shared/adam_circles"]["A_0055"]["beta1"],
        "legacy_nodes": [0, 4, 8, 11, 13],
        "legacy_nodes_source": rel(f"{SR}/code/plot_asym_adam_circles.py plot_continuation (chosen = [0,4,8,11,13])"),
    }
    portraits = [["A", 1.05e-6, 0.0], ["B", 1.92e-6, 0.0], ["C", 1.92e-6, 0.02], ["D", 3e-6, 0.3], ["E", 3e-6, 0.9]]
    out["workflows/adam/adam_h_beta1_atlas"] = {
        "_comment": f"Written by {BUILDER}.",
        "printed_counts": legacy_counts, "printed_source": counts_source,
        "fma_free_counts": fma["counts"], "fma_free_source": fma_atlas_source,
        "panels_source": PANELS_SOURCE, "occupancy_note": OCCUPANCY_NOTE,
        "panels": [select_panels(panels, h, [b])[0] for _, h, b in portraits],
        "caption": {"portraits": portraits, "grid": [195, 181, 0.9], "uniform_h_count": 193,
                    "uniform_h_range": [1e-7, 3.2e-6], "h_extra": [1.92e-6, 3.0e-6], "source": atlas_caption},
        "count_bands": count_bands,
    }
    for folder, (num, label, h, betas) in GALLERY_FIGURES.items():
        measure = 50000 if h == 1.05e-6 else 240000
        group = "extras" if folder == "adam_h1p92_small_beta1" else "adam"
        out[f"workflows/{group}/{folder}"] = {
            "_comment": f"Written by {BUILDER}.",
            "caption": {"h": h, "beta1s": betas, "stride": 4, "burn": 100000, "measure": measure, "kept": 50000,
                        "source": supp.source(r"\label{" + label + "}", f"Figure {num} label; caption on the line before")},
            "panels_source": PANELS_SOURCE, "occupancy_note": OCCUPANCY_NOTE,
            "panels": select_panels(panels, h, betas),
        }
    s11 = supp.source(r"6.3026\times10^{-7},7.8089\times10^{-7}", "Figure S11 caption")
    out["workflows/adam/adam_continued_circles"] = {
        "_comment": f"Written by {BUILDER}.",
        "legacy_source": rel(f"{ADAM}/adam_circle_continuation{{_seed10,}}.csv (legacy A_old branches)"),
        "A_0011": dict(printed_h="6.3026e-7", node_count=branches["A_0011"]["summary"]["accepted_nodes"],
                       beta1=out["workflows/shared/adam_circles"]["A_0011"]["beta1"],
                       source=out["workflows/shared/adam_circles"]["A_0011"]["source"]),
        "A_0055": dict(printed_h="7.8089e-7", node_count=branches["A_0055"]["summary"]["accepted_nodes"],
                       beta1=out["workflows/shared/adam_circles"]["A_0055"]["beta1"],
                       source=out["workflows/shared/adam_circles"]["A_0055"]["source"]),
        "printed_source": s11,
    }
    s14 = supp.source("0.72203", "Figure S14 caption")
    out["workflows/adam/adam_h1p05_ftle"] = {
        "_comment": f"Written by {BUILDER}.",
        "printed_beta1_star": "0.72203", "printed_source": s14 + " (hard-coded as axvline(.72203) in the legacy plot)",
        "legacy_source": rel(f"{SR}/data/A_sym_adam_h105_ftle.bin (FMA-contracted legacy build)"),
        "legacy_sha256": fsha(ftle_path), "legacy_beta1": ftle[:, 0].tolist(), "legacy_ftle": ftle[:, 1].tolist(),
        "caption": {"h": 1.05e-6, "count": 81, "first": 0.0, "last": 0.8, "burn": 30000, "measure": 20000,
                    "source": s14},
    }
    # The legacy figures were the paper assets until 2026-09-30, when the manuscript sync replaced them
    # (paper_assets_2026_09_30.py); check the receipt against the legacy PDFs themselves.
    for figure in ("small_momentum_attractors_A_sym.pdf", "h_beta1_atlas_A_sym.pdf"):
        if receipt["figure_hashes"][figure] != fsha(root / SR / "figures" / figure):
            raise SystemExit(f"legacy figure {figure} differs from its receipt")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the existing files instead of writing")
    parser.add_argument("--rebuild-fma-free", action="store_true",
                        help="recompute the FMA-free rebuild values by compiling the legacy C++ (needs c++)")
    args = parser.parse_args()
    root = legacy_root()
    different = []
    for folder, payload in build(root, args.rebuild_fma_free).items():
        path = REPO / folder / "reference_values.json"
        text = json.dumps(payload, indent=2) + "\n"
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
