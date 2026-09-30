#!/usr/bin/env python3
"""Reproduce the figures, Table 1 and quoted numbers of the RMSProp paper.

Usage
-----
    python reproduce.py list                       list workflows in paper order
    python reproduce.py run <id> [<id> ...] [--quick] [--no-deps] [--force-deps]
    python reproduce.py all [--quick]              run every workflow in dependency order
    python reproduce.py verify [--quick]           aggregate receipts -> VERIFICATION_REPORT.md
    python reproduce.py figures-compare [--quick]  paper vs regenerated figure PNGs side by side

Workflows live in shared/<id>/, sections/<section>/<id>/ and supplement/<id>/,
each with a workflow.py (see src/rmsprop_supp/workflow.py for the contract).
Outputs go to outputs/<id>/v1[-quick]/.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rmsprop_supp.paths import setup_project_paths  # noqa: E402
from rmsprop_supp.workflow import output_folder, receipt_is_current  # noqa: E402


BROKEN = {}


def discover():
    """Return {workflow_id: module} for every workflow.py, in paper order.

    A workflow whose module cannot be imported is reported (and recorded in
    ``BROKEN``) but does not prevent the others from running.
    """
    files = sorted((ROOT / "shared").glob("*/workflow.py"))
    files += sorted((ROOT / "sections").glob("*/*/workflow.py"))
    files += sorted((ROOT / "supplement").glob("*/workflow.py"))
    modules = {}
    for path in files:
        name = "wf_" + path.parent.name
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as error:  # report and continue; see BROKEN
            BROKEN[path.parent.name] = f"{type(error).__name__}: {error}"
            print(f"[error] cannot import {path.parent.name}: {BROKEN[path.parent.name]}", file=sys.stderr)
            continue
        if module.WORKFLOW_ID != path.parent.name:
            raise SystemExit(f"{path}: WORKFLOW_ID {module.WORKFLOW_ID!r} != folder name")
        modules[module.WORKFLOW_ID] = module
    return modules


def order(targets, modules, with_deps=True):
    """Topological order of ``targets`` (and their upstream workflows)."""
    seen, result = set(), []

    def visit(workflow_id, stack=()):
        if workflow_id in stack:
            raise SystemExit(f"dependency cycle: {' -> '.join(stack + (workflow_id,))}")
        if workflow_id in seen:
            return
        if workflow_id not in modules:
            raise SystemExit(f"unknown workflow {workflow_id!r}")
        if with_deps:
            for upstream in modules[workflow_id].REQUIRES:
                visit(upstream, stack + (workflow_id,))
        seen.add(workflow_id)
        result.append(workflow_id)

    for target in targets:
        visit(target)
    return result


def run_ids(ids, modules, quick, with_deps=True, force_deps=False):
    """Run ``ids`` (and, unless ``with_deps`` is False, their upstream workflows).

    An upstream workflow is skipped only when its receipt exists, has no
    failed check and was produced by the current package sources and
    workflow file; otherwise it is rerun. A workflow whose upstream failed in
    this invocation is not run.
    """
    paths = setup_project_paths()
    plan = order(ids, modules, with_deps)
    failures, blocked = [], []
    for workflow_id in plan:
        module = modules[workflow_id]
        failed_upstream = [u for u in module.REQUIRES if u in failures or u in blocked]
        if failed_upstream:
            print(f"[stop] {workflow_id}: upstream {', '.join(failed_upstream)} failed", flush=True)
            blocked.append(workflow_id)
            continue
        receipt_path = output_folder(paths, workflow_id, "v1", quick) / "receipt.json"
        is_target = workflow_id in ids
        if not is_target and receipt_path.is_file() and not force_deps:
            current, reason = receipt_is_current(paths, json.loads(receipt_path.read_text()),
                                                 Path(module.__file__))
            if current:
                print(f"[skip] {workflow_id}: upstream output is current")
                continue
            print(f"[redo] {workflow_id}: {reason}")
        print(f"[run ] {workflow_id} ({module.TITLE}){' [quick]' if quick else ''}", flush=True)
        started = time.time()
        result = module.run(module.Options(quick=quick))
        summary = {s: sum(c.status == s for c in result.checks) for s in ("pass", "fail", "warn")}
        print(f"[done] {workflow_id} in {time.time() - started:.1f}s  checks {summary}", flush=True)
        if not result.passed:
            failures.append(workflow_id)
            for c in result.checks:
                if c.status == "fail":
                    print(f"       FAIL {c.key}: value={c.value!r} reference={c.reference!r} ({c.mode})")
    return failures + blocked


def verify(modules, quick):
    """Aggregate every receipt into a Markdown verification report."""
    paths = setup_project_paths()
    lines = ["# Verification report", "",
             f"Mode: {'quick' if quick else 'full'} runs. Generated by `python reproduce.py verify"
             f"{' --quick' if quick else ''}`.", "",
             "Status legend: pass / fail / warn (bitwise mismatch where a statistical check decides) / info.",
             "", "| Workflow | Title | pass | fail | warn | info | wall s |", "|---|---|---|---|---|---|---|"]
    details = []
    missing = []
    stale = []
    from rmsprop_supp.workflow import package_source_hashes, tree_digest
    current_tree = tree_digest(package_source_hashes(paths))
    totals = dict(pass_=0, fail=0, warn=0, info=0)
    for workflow_id, module in modules.items():
        receipt_path = output_folder(paths, workflow_id, "v1", quick) / "receipt.json"
        if not receipt_path.is_file():
            missing.append(workflow_id)
            continue
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("package_tree_sha256") != current_tree or any(
                not u.get("produced_by_current_sources", True) for u in receipt.get("upstream", [])):
            stale.append(workflow_id)
        s = receipt["check_summary"]
        totals["pass_"] += s.get("pass", 0)
        totals["fail"] += s.get("fail", 0)
        totals["warn"] += s.get("warn", 0)
        totals["info"] += s.get("info", 0)
        lines.append(f"| `{workflow_id}` | {module.TITLE} | {s.get('pass', 0)} | {s.get('fail', 0)} | "
                     f"{s.get('warn', 0)} | {s.get('info', 0)} | {receipt['wall_seconds']} |")
        details += ["", f"## `{workflow_id}`: {module.TITLE}", "",
                    "| Check | Mode | Status | Value | Reference | Source |", "|---|---|---|---|---|---|"]
        for c in receipt["checks"]:
            details.append(f"| {c['key']} | {c['mode']} | {c['status']} | {_short(c['value'])} | "
                           f"{_short(c['reference'])} | {c['reference_source']} |")
    lines += ["", f"Totals: {totals['pass_']} pass, {totals['fail']} fail, {totals['warn']} warn, "
              f"{totals['info']} info."]
    if BROKEN:
        lines += ["", "Could not be imported: " + ", ".join(f"`{m}` ({e})" for m, e in BROKEN.items())]
    if missing:
        lines += ["", "Not run: " + ", ".join(f"`{m}`" for m in missing)]
    if stale:
        lines += ["", "Produced by different package sources than the current tree (rerun for a "
                  "consistent report): " + ", ".join(f"`{m}`" for m in stale)]
    else:
        lines += ["", "Every receipt was produced by the current package sources."]
    target = (paths.docs if not quick else paths.outputs) / "VERIFICATION_REPORT.md"
    target.write_text("\n".join(lines + details) + "\n")
    print(f"wrote {target}")
    return totals["fail"] == 0 and not missing and not stale and not BROKEN


def _short(value, limit=60):
    text = json.dumps(value) if not isinstance(value, str) else value
    text = text.replace("|", "/")
    return text if len(text) <= limit else text[:limit - 3] + "..."


def figures_compare(modules, quick):
    """Render paper and regenerated figures to PNG and place them side by side."""
    paths = setup_project_paths()
    target = paths.outputs / ("figure_comparison" + ("-quick" if quick else ""))
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for workflow_id, module in modules.items():
        for output_name, paper_asset in getattr(module, "PAPER_FIGURES", {}).items():
            new = output_folder(paths, workflow_id, "v1", quick) / "figures" / output_name
            old = paths.reference / "paper_figures" / paper_asset
            if not new.is_file() or not old.is_file():
                rows.append((workflow_id, output_name, "missing"))
                continue
            stem = target / f"{workflow_id}__{Path(output_name).stem}"
            for label, pdf in (("paper", old), ("new", new)):
                subprocess.run(["pdftoppm", "-png", "-r", "110", "-singlefile", str(pdf),
                                f"{stem}_{label}"], check=True)
            subprocess.run(["magick", f"{stem}_paper.png", f"{stem}_new.png", "-background", "white",
                            "-splice", "0x0", "+append", f"{stem}_side_by_side.png"], check=True)
            rows.append((workflow_id, output_name, f"{stem.name}_side_by_side.png  "
                         f"(normalized RMSE {_pixel_rmse(f'{stem}_paper.png', f'{stem}_new.png')})"))
    index = target / "INDEX.md"
    index.write_text("# Paper (left) vs regenerated (right)\n\n" +
                     "\n".join(f"- `{w}` {o}: {s}" for w, o, s in rows) + "\n")
    print(f"wrote {index}")


def _pixel_rmse(paper_png, new_png):
    """Normalized RMS pixel difference (0 = identical) after resizing ``new`` to the paper size."""
    size = subprocess.run(["magick", "identify", "-format", "%wx%h", paper_png], capture_output=True,
                          text=True, check=True).stdout.strip()
    resized = new_png.replace("_new.png", "_new_resized.png")
    subprocess.run(["magick", new_png, "-resize", f"{size}!", resized], check=True)
    out = subprocess.run(["magick", "compare", "-metric", "RMSE", paper_png, resized, "null:"],
                         capture_output=True, text=True)
    text = (out.stderr or out.stdout).strip()
    Path(resized).unlink(missing_ok=True)
    return text.split("(")[-1].rstrip(")") if "(" in text else text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["list", "run", "all", "verify", "figures-compare"])
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-deps", action="store_true")
    parser.add_argument("--force-deps", action="store_true")
    args = parser.parse_args()
    modules = discover()
    if args.command == "list":
        for workflow_id, module in modules.items():
            requires = ", ".join(module.REQUIRES) or "-"
            print(f"{workflow_id:42s} {module.TITLE}  [requires: {requires}]")
        return 0
    if args.command == "run":
        failures = run_ids(args.ids, modules, args.quick, not args.no_deps, args.force_deps)
        return 1 if failures else 0
    if args.command == "all":
        failures = run_ids(list(modules), modules, args.quick, True, False)
        print("failed checks in: " + (", ".join(failures) if failures else "none"))
        if BROKEN:
            print("could not import: " + ", ".join(BROKEN))
        return 1 if failures or BROKEN else 0
    if args.command == "verify":
        return 0 if verify(modules, args.quick) else 1
    if args.command == "figures-compare":
        figures_compare(modules, args.quick)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
