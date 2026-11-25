#!/usr/bin/env python3
"""Copy / extract the frozen inputs from the original RMSProp-Dynamics project.

This script documents exactly where every file in inputs/frozen/ came from. It
is run once by the maintainers; users of the supplementary repository never
need it (the frozen files are committed).

Usage
-----
    RMSPROP_LEGACY_ROOT=/path/to/RMSProp-Dynamics python maintainers/build_frozen_inputs.py

Every file is copied (never moved). Its source path, source SHA-256, copy
SHA-256, model identity and role are written to inputs/frozen/PROVENANCE.json
and summarized in inputs/frozen/PROVENANCE.md; MANIFEST.sha256 lists the copies.
"""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "inputs" / "frozen"
SR = "investigations/symmetric_routes_to_chaos_2026-09-27"

# (destination, source relative to the legacy root, model identity, role)
COPIES = [
    ("model/exact_model.json", "CAP_results/d3/source_bundle/exact_model.json",
     "A_sym exact rational specification", "defines the map of every fixed-matrix figure"),
    ("circles_h10514/C0_1.05140000.npz", "investigations/empirical_stages_A_F_2026-09-05/data/C0_1.05140000.npz",
     "A_old solution (h stored one ulp below H)", "Newton initial guess for the A_sym circle C0"),
    ("circles_h10514/C1_1.05140000.npz", "investigations/empirical_stages_A_F_2026-09-05/data/C1_1.05140000.npz",
     "A_old solution", "Newton initial guess for the A_sym circle C1"),
    ("circles_h10514/C2_1.05140000.npz", "investigations/empirical_stages_A_F_2026-09-05/data/C2_1.05140000.npz",
     "A_old solution", "Newton initial guess for the A_sym circle C2"),
    ("circles_h10514/C_NS_filled_1.051400000000_accepted.npz",
     "investigations/routes_to_chaos_2026-09-27/data/C_NS_filled_1.051400000000_accepted.npz",
     "A_old solution (h stored one ulp below H)", "Newton initial guess for the A_sym circle C_NS"),
    ("tori_h10514/attracting_common.npz", "investigations/torus_upward_2026-09-05/data/attracting_common.npz",
     "A_old torus (solved one ulp below H)", "Newton-Krylov initial guess for the A_sym attracting torus"),
    ("tori_h10514/saddle_common.npz", "investigations/torus_upward_2026-09-05/data/saddle_common.npz",
     "A_old torus", "Newton-Krylov initial guess for the A_sym saddle torus"),
    ("c0_bracket/A_sym_C0_h10537_invariance_seed.npz", f"{SR}/data/A_sym_C0_h10537_invariance_seed.npz",
     "A_sym solution", "upper anchor of the C0 secondary-normal bracket (Section 6.3 text)"),
] + [
    (f"c0_bracket/C0_{tag}.npz", f"investigations/empirical_revision_2026-09-05/data/C0_{tag}.npz",
     "A_old solution", "initial guess for C0 continuation near the secondary crossing")
    for tag in ("1.05144000", "1.05146000", "1.05147000", "1.05148000", "1.05150000")
]

PALC_SOURCE = ("investigations/learning_rate_bifurcation_timeline_2026-08-14/data/common/"
               "first_transition/component_palc_circles.mat")
PALC_IDS = ("D-0003", "A-0009", "A-0011", "A-0055")
MASTER_INPUT = f"{SR}/data/A_sym_master_sweep_input.bin"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if "RMSPROP_LEGACY_ROOT" not in os.environ:
        sys.exit("set RMSPROP_LEGACY_ROOT to the original RMSProp-Dynamics project folder")
    legacy = Path(os.environ["RMSPROP_LEGACY_ROOT"])
    if not legacy.is_dir():
        sys.exit(f"legacy root {legacy} not found")
    records = []
    for destination, source, model, role in COPIES:
        src = legacy / source
        dst = FROZEN / destination
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        records.append(dict(file=destination, source=source, source_sha256=sha256(src),
                            sha256=sha256(dst), bytes=dst.stat().st_size, model=model, role=role))

    # PALC Fourier records (primary circles and Adam seeds): extract four records.
    from scipy.io import loadmat
    src = legacy / PALC_SOURCE
    rows = loadmat(src, squeeze_me=True, struct_as_record=False)["rec"]
    chosen = {r.id: r for r in rows if r.id in PALC_IDS}
    arrays = {}
    for rid in PALC_IDS:
        r = chosen[rid]
        key = rid.replace("-", "_")
        arrays[f"{key}_h"] = np.float64(r.h)
        arrays[f"{key}_omega"] = np.float64(r.omega)
        arrays[f"{key}_N"] = np.int64(r.N)
        arrays[f"{key}_Gamma"] = np.asarray(r.GammaRe, dtype=float) + 1j * np.asarray(r.GammaIm, dtype=float)
    dst = FROZEN / "cns_primary/palc_records.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, ids=np.array(PALC_IDS), **arrays)
    records.append(dict(file="cns_primary/palc_records.npz", source=PALC_SOURCE, source_sha256=sha256(src),
                        sha256=sha256(dst), bytes=dst.stat().st_size,
                        model="A_old PALC circle records (Fourier, modes -N..N, columns K1|K2)",
                        role=("initial guesses for the A_sym primary circles (D-0003, A-0009) and the "
                              "Adam seed circles (A-0011, A-0055); extracted records only")))

    # Master-sweep learning-rate grid: column 0 of the legacy input file (its
    # generator was never saved; the jitter columns are regenerated from the
    # RNG seed 20260928 and checked bitwise by the workflow).
    src = legacy / MASTER_INPUT
    table = np.fromfile(src, dtype="<f8").reshape(-1, 4)
    dst = FROZEN / "master_sweep/master_sweep_h.npy"
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, table[:, 0].copy())
    records.append(dict(file="master_sweep/master_sweep_h.npy", source=MASTER_INPUT, source_sha256=sha256(src),
                        sha256=sha256(dst), bytes=dst.stat().st_size,
                        model="parameter grid (model independent)",
                        role="9000 learning rates of the Fig. 3 sequential sweep (column 0 of the legacy input)"))

    (FROZEN / "PROVENANCE.json").write_text(json.dumps(records, indent=2) + "\n")
    lines = ["# Frozen inputs", "",
             "Copied (never moved) from the original project by `maintainers/build_frozen_inputs.py`.",
             "A_old objects are used only as Newton initial guesses; every figure object is solved under A_sym.",
             "", "| File | Source | Model | Role | SHA-256 |", "|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| `{r['file']}` | `{r['source']}` | {r['model']} | {r['role']} | `{r['sha256'][:16]}...` |")
    (FROZEN / "PROVENANCE.md").write_text("\n".join(lines) + "\n")
    manifest = [f"{sha256(p)}  {p.relative_to(FROZEN).as_posix()}"
                for p in sorted(FROZEN.rglob("*")) if p.is_file() and p.name not in ("MANIFEST.sha256",)]
    (FROZEN / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n")
    print(f"wrote {len(records)} frozen inputs")


if __name__ == "__main__":
    main()
