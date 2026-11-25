#!/usr/bin/env python3
"""Regenerate the 20 paper figures of the 2026-09-30 manuscript sync.

Historical. This driver refers to the workflow folders of 2026-09-30
(shared/, sections/, supplement/ and scripts/) and runs only from a checkout
of git tag pre-release-2026-11-18, where it lived at
scripts/paper_figures_2026_09_30.py. The submitted manuscript is reproduced by
``python reproduce.py paper``.

Usage
-----
    .venv/bin/python scripts/paper_figures_2026_09_30.py            full runs of every workflow below
    .venv/bin/python scripts/paper_figures_2026_09_30.py --compare  compare the outputs with reference/paper_figures

What it runs
------------
Every workflow below runs in full mode (never quick) under the output version
``paper-2026-09-30``, in dependency order: first the shared workflows, then the
figure workflows. ``WorkflowContext.upstream`` reads upstream outputs of the
same version, so the whole chain is regenerated here and nothing is read from
``outputs/<id>/v1``. Outputs go to ``outputs/<id>/paper-2026-09-30/``.

The driver stops with exit status 1 at the first workflow whose receipt records
a failed check. After a complete run it writes
``outputs/paper-2026-09-30_driver_summary.json``: options, check summary, every
bitwise check, every warned check and the SHA-256 of every paper figure. A
failed bitwise check stops the driver; a warned one is non-decisive by the
repository's convention (docs/CONVENTIONS.md).

Options of the paper version
----------------------------
- Recoloured orbit clouds, with the legacy arithmetic of the published arrays,
  so the plotted data equal the published data bit for bit and only the colour
  changes (``coloring='uniform'``, the default):
  - Figs. 16, 18 and S7-S10, S12, S13, S15: ``fp_contract='legacy_clang'`` and
    ``companion_figure=False``;
  - Fig. S6: ``odd_matvec_order='blas_fma_chain'``;
  - Fig. 10: default options (its FMA-free port reproduces the legacy atlas
    output and portraits bit for bit).
- Objects recomputed under A_sym, default arithmetic:
  - Fig. 2 with ``fold_marker='refined'`` (D6);
  - Figs. 4, 6, 7, 15, 17 and S11 with default options;
  - Fig. S2 with ``torus_components='both'`` (D3).
- Fig. 1 with ``reference_lines=True`` (D14).
- Verification only, no paper asset: Table 1 (``tab01_common_circles_h10514``)
  and the Figure 14 reduction steps (``fig14_loss_triggered_schedule``).

``--compare`` renders each regenerated paper figure and the asset of the same
name in ``reference/paper_figures`` at 110 dpi, as ``reproduce.py
figures-compare`` does, and reports the SHA-256 equality and the normalized
pixel RMSE. It exits with status 1 unless every pair is identical.

Evidence: REPRODUCIBLE_FLOATING_POINT, as for every workflow.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rmsprop_supp.io.manifest import sha256_file  # noqa: E402
from rmsprop_supp.paths import setup_project_paths  # noqa: E402
from rmsprop_supp.workflow import output_folder  # noqa: E402

VERSION = "paper-2026-09-30"

SHARED = (
    ("adam_gallery", {}),
    ("adam_atlas", {}),
    ("cns_primary", {}),
    ("adam_circles", {}),
    ("circles_h10514", {}),
    ("tori_h10514", {}),
)

LEGACY_CLANG = dict(fp_contract="legacy_clang", companion_figure=False)

FIGURES = (
    # recoloured orbit clouds, legacy arithmetic of the published arrays
    ("fig16_small_momentum_attractors", LEGACY_CLANG),
    ("fig18_h_beta1_atlas", LEGACY_CLANG),
    ("figS07_adam_h1p92_node_gallery", LEGACY_CLANG),
    ("figS08_adam_h1p92_high_gallery", LEGACY_CLANG),
    ("figS09_adam_h3p00_node_gallery", LEGACY_CLANG),
    ("figS10_adam_h3p00_high_gallery", LEGACY_CLANG),
    ("figS12_adam_h1p05_attractors", LEGACY_CLANG),
    ("figS13_adam_h1p05_near_0p3", LEGACY_CLANG),
    ("figS15_adam_h1p92_small_beta1", LEGACY_CLANG),
    ("figS06_strange_attractor_gallery", dict(odd_matvec_order="blas_fma_chain")),
    ("fig10_h_beta_atlas", {}),
    # objects recomputed under A_sym, default arithmetic
    ("fig02_corner_continuation", dict(fold_marker="refined")),
    ("fig04_primary_circle_birth", {}),
    ("fig06_attracting_saddle_tori", {}),
    ("fig07_saddle_torus_c0", {}),
    ("figS02_six_coexisting_sets", dict(torus_components="both")),
    ("fig15_small_momentum_circles", {}),
    ("fig17_circle_continuation", {}),
    ("figS11_adam_continued_circles", {}),
    # caption reference lines
    ("fig01_high_h_scaling", dict(reference_lines=True)),
)

# Verification only: no paper asset of this sync comes from these runs. They
# check Table 1 against the same upstream circles and the Figure 14 reduction
# steps, so every number quoted with the regenerated figures has a receipt of
# this version.
VERIFY = (
    ("tab01_common_circles_h10514", {}),
    ("fig14_loss_triggered_schedule", {}),
)


def load_workflow(workflow_id):
    """Import ``<shared|sections/*|supplement>/<workflow_id>/workflow.py`` as a module."""
    matches = [p for p in (list(ROOT.glob(f"shared/{workflow_id}/workflow.py"))
                           + list(ROOT.glob(f"sections/*/{workflow_id}/workflow.py"))
                           + list(ROOT.glob(f"supplement/{workflow_id}/workflow.py")))]
    if len(matches) != 1:
        raise SystemExit(f"workflow {workflow_id!r}: expected one workflow.py, found {matches}")
    name = "wf_" + workflow_id
    spec = importlib.util.spec_from_file_location(name, matches[0])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if module.WORKFLOW_ID != workflow_id:
        raise SystemExit(f"{matches[0]}: WORKFLOW_ID {module.WORKFLOW_ID!r} != {workflow_id!r}")
    return module


def paper_figure(module):
    """(output name, paper asset) of the workflow's main figure.

    PAPER_FIGURES may also map a ``*_legacy_clang.pdf`` companion to the same
    asset for ``figures-compare``; the paper figure is the entry whose output
    name equals the asset's file name.
    """
    entries = [(name, asset) for name, asset in module.PAPER_FIGURES.items() if Path(asset).name == name]
    if len(entries) != 1:
        raise SystemExit(f"{module.WORKFLOW_ID}: expected one main paper figure, found {entries}")
    return entries[0]


def check_order(modules):
    """Require every upstream workflow to run earlier in this driver."""
    seen = set()
    for workflow_id, _ in SHARED + FIGURES + VERIFY:
        missing = [u for u in modules[workflow_id].REQUIRES if u not in seen]
        if missing:
            raise SystemExit(f"{workflow_id} requires {missing}, which do not run before it")
        seen.add(workflow_id)


def run_all():
    """Run the chain; stop with status 1 at the first failed check."""
    modules = {w: load_workflow(w) for w, _ in SHARED + FIGURES + VERIFY}
    check_order(modules)
    for workflow_id, _ in FIGURES:
        paper_figure(modules[workflow_id])
    paths = setup_project_paths()
    summary = dict(version=VERSION, driver=str(Path(__file__).relative_to(ROOT)),
                   driver_sha256=sha256_file(Path(__file__)),
                   rmsprop_legacy_root_set=bool(os.environ.get("RMSPROP_LEGACY_ROOT")), workflows=[])
    figure_ids = {w for w, _ in FIGURES}
    for workflow_id, overrides in SHARED + FIGURES + VERIFY:
        module = modules[workflow_id]
        options = module.Options(version=VERSION, quick=False, **overrides)
        print(f"[run ] {workflow_id} {overrides or '(default options)'}", flush=True)
        started = time.time()
        result = module.run(options)
        counts = {s: sum(c.status == s for c in result.checks) for s in ("pass", "fail", "warn", "info")}
        print(f"[done] {workflow_id} in {time.time() - started:.1f}s  checks {counts}", flush=True)
        if not result.passed:
            for c in result.checks:
                if c.status == "fail":
                    print(f"       FAIL {c.key}: value={c.value!r} reference={c.reference!r} ({c.mode})")
            print(f"[stop] {workflow_id} has failed checks", flush=True)
            return 1
        receipt = json.loads(result.receipt_path.read_text())
        figures = {}
        if workflow_id in figure_ids:
            output_name, asset = paper_figure(module)
            pdf = result.output_dir / "figures" / output_name
            figures[asset] = dict(output=str(pdf.relative_to(ROOT)), sha256=sha256_file(pdf))
        summary["workflows"].append(dict(
            workflow_id=workflow_id, overrides=overrides, receipt=str(result.receipt_path.relative_to(ROOT)),
            check_summary=receipt["check_summary"], paper_figures=figures,
            bitwise=[dict(key=c["key"], status=c["status"], note=c.get("note")) for c in receipt["checks"]
                     if c["mode"] == "bitwise"],
            not_passed=[dict(key=c["key"], status=c["status"], mode=c["mode"], note=c.get("note"))
                        for c in receipt["checks"] if c["status"] in ("warn", "fail")]))
    target = paths.outputs / f"{VERSION}_driver_summary.json"
    target.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {target}")
    return 0


def compare():
    """Compare each regenerated paper figure with reference/paper_figures (SHA-256 and pixel RMSE)."""
    paths = setup_project_paths()
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "reproduce.py")
    reproduce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reproduce)
    identical = True
    with tempfile.TemporaryDirectory() as scratch:
        for workflow_id, _ in FIGURES:
            output_name, asset = paper_figure(load_workflow(workflow_id))
            new = output_folder(paths, workflow_id, VERSION) / "figures" / output_name
            old = paths.reference / "paper_figures" / asset
            if not new.is_file() or not old.is_file():
                print(f"missing  {asset}")
                identical = False
                continue
            stem = Path(scratch) / Path(asset).stem
            for label, pdf in (("paper", old), ("new", new)):
                subprocess.run(["pdftoppm", "-png", "-r", "110", "-singlefile", str(pdf), f"{stem}_{label}"],
                               check=True)
            rmse = reproduce._pixel_rmse(f"{stem}_paper.png", f"{stem}_new.png")
            same = sha256_file(new) == sha256_file(old)
            identical &= same or float(rmse) == 0.0
            print(f"{'same' if same else 'DIFF'} sha256  RMSE {rmse:>10}  {asset}")
    return 0 if identical else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="compare outputs with reference/paper_figures")
    args = parser.parse_args()
    return compare() if args.compare else run_all()


if __name__ == "__main__":
    sys.exit(main())
