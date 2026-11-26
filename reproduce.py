#!/usr/bin/env python3
"""Reproduce the figures, Table 1 and quoted numbers of the RMSProp paper.

Usage
-----
    python reproduce.py list                       list the scripts and the paper items they produce
    python reproduce.py run [<name> ...] [--quick] [--no-deps] [--force-deps]
                                                   every figure and table of the paper, or the named scripts
                                                   (a unique prefix such as fig05 is enough)
    python reproduce.py verify [--quick]           collect the checks into docs/VERIFICATION_REPORT.md
    python reproduce.py figures-compare [--quick]  paper and regenerated figures side by side
    python reproduce.py index                      write scripts/README.md (what each script reads and writes)

The scripts are scripts/<group>/<name>.py (see src/rmsprop_dynamics/workflow.py
for what a script defines). Each declares the files it reads (INPUTS) and
writes (OUTPUTS); the scripts whose outputs it reads are run first. ``run``
uses each script's default options, which are the settings of the paper.
Outputs go to outputs/<name>/ (quick: outputs/quick/<name>/), and the figures
are also copied to outputs/paper_figures/<path of the figure in the paper's
source>.
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rmsprop_dynamics.io.manifest import sha256_file
from rmsprop_dynamics.paths import setup_project_paths, workflow_files  # noqa: E402
from rmsprop_dynamics.paper_map import load_paper_map  # noqa: E402
from rmsprop_dynamics.workflow import output_folder, receipt_is_current, upstream_ids  # noqa: E402


BROKEN = {}


def discover():
    """Return {script name: module} for every script, folder by folder.

    A workflow whose module cannot be imported is reported (and recorded in
    ``BROKEN``) but does not prevent the others from running.
    """
    files = workflow_files(setup_project_paths())
    modules = {}
    for path in files:
        name = "wf_" + path.stem
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as error:  # report and continue; see BROKEN
            BROKEN[path.stem] = f"{type(error).__name__}: {error}"
            print(f"[error] cannot import {path.stem}: {BROKEN[path.stem]}", file=sys.stderr)
            continue
        if module.WORKFLOW_ID != path.stem:
            raise SystemExit(f"{path}: WORKFLOW_ID {module.WORKFLOW_ID!r} != file name")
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
            for upstream in upstream_ids(modules[workflow_id].INPUTS):
                visit(upstream, stack + (workflow_id,))
        seen.add(workflow_id)
        result.append(workflow_id)

    for target in targets:
        visit(target)
    return result


def options_for(module, quick):
    """Options of ``module`` for one run: its defaults, which are the paper's settings."""
    return module.Options(quick=quick)


def expand(names, modules):
    """Script names from command-line names; a unique prefix (e.g. 'fig05') selects one script."""
    out = []
    for name in names:
        matches = [w for w in modules if w == name] or [w for w in modules if w.startswith(name)]
        if len(matches) != 1:
            raise SystemExit(f"{name!r} matches {len(matches)} scripts: {', '.join(matches) or 'none'}")
        out.append(matches[0])
    return out


def run_ids(ids, modules, quick, with_deps=True, force_deps=False):
    """Run ``ids`` (and, unless ``with_deps`` is False, their upstream workflows).

    An upstream workflow is skipped only when its receipt exists, has no
    failed check and was produced by the current package sources and
    workflow file; otherwise it is rerun. A workflow whose upstream failed in
    this invocation is not run. Every script, upstream ones included, runs
    with its default options, which are the paper's settings.
    """
    paths = setup_project_paths()
    plan = order(ids, modules, with_deps)
    failures, blocked = [], []
    for workflow_id in plan:
        module = modules[workflow_id]
        failed_upstream = [u for u in upstream_ids(module.INPUTS) if u in failures or u in blocked]
        if failed_upstream:
            print(f"[stop] {workflow_id}: upstream {', '.join(failed_upstream)} failed", flush=True)
            blocked.append(workflow_id)
            continue
        receipt_path = output_folder(paths, workflow_id, quick) / "receipt.json"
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
        try:
            result = module.run(options_for(module, quick))
        except Exception:
            traceback.print_exc()
            print(f"[fail] {workflow_id} raised an error after {time.time() - started:.1f}s", flush=True)
            failures.append(workflow_id)
            continue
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
    mapped = load_paper_map(paths).workflow_ids()
    unmapped = [w for w in mapped if w not in modules]
    wanted = [w for w in mapped if w in modules]
    modules = {w: modules[w] for w in order(wanted, modules)}
    flags = " --quick" if quick else ""
    lines = ["# Verification report", "",
             f"Checks of the {'quick' if quick else 'full'} runs. Generated by "
             f"`python reproduce.py verify{flags}`.", "",
             "Status legend: pass / fail / warn (bitwise mismatch where a statistical check decides) / info.",
             "", "| Script | Title | pass | fail | warn | info | wall s |", "|---|---|---|---|---|---|---|"]
    details = []
    missing = []
    stale = []
    invalid_outputs = []
    from rmsprop_dynamics.workflow import package_source_hashes, tree_digest
    current_tree = tree_digest(package_source_hashes(paths))
    totals = dict(pass_=0, fail=0, warn=0, info=0)
    for workflow_id, module in modules.items():
        receipt_path = output_folder(paths, workflow_id, quick) / "receipt.json"
        if not receipt_path.is_file():
            missing.append(workflow_id)
            continue
        receipt = json.loads(receipt_path.read_text())
        current_sources = (receipt.get("package_tree_sha256") == current_tree
                           and receipt.get("workflow_sha256") == sha256_file(Path(module.__file__)))
        upstream_current = all(
            (paths.root / u["folder"] / "MANIFEST.sha256").is_file()
            and sha256_file(paths.root / u["folder"] / "MANIFEST.sha256") == u["manifest_sha256"]
            and u.get("produced_by_current_sources", True)
            for u in receipt.get("upstream", [])
        )
        inputs_current = all(
            (paths.root / i["path"]).is_file() and sha256_file(paths.root / i["path"]) == i["sha256"]
            for i in receipt.get("inputs", [])
        )
        if not (current_sources and upstream_current and inputs_current):
            stale.append(workflow_id)
        folder = receipt_path.parent
        manifest = folder / "MANIFEST.sha256"
        if not manifest.is_file():
            invalid_outputs.append(f"{workflow_id}/MANIFEST.sha256")
        else:
            for line in manifest.read_text().splitlines():
                digest, name = line.split("  ", 1)
                path = folder / name
                if not path.is_file() or sha256_file(path) != digest:
                    invalid_outputs.append(f"{workflow_id}/{name}")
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
    if unmapped:
        lines += ["", "Scripts named in paper_map.toml but missing: " + ", ".join(f"`{m}`" for m in unmapped)]
    if missing:
        lines += ["", "Not run: " + ", ".join(f"`{m}`" for m in missing)]
    if stale:
        lines += ["", "Receipts with outdated sources, inputs or upstream dependencies (rerun for a "
                  "consistent report): " + ", ".join(f"`{m}`" for m in stale)]
    else:
        lines += ["", "Every receipt was produced by the current package sources."]
    if invalid_outputs:
        lines += ["", "Output manifest mismatches: " + ", ".join(f"`{p}`" for p in invalid_outputs)]
    target = (paths.docs if not quick else paths.outputs / "quick") / "VERIFICATION_REPORT.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines + details) + "\n")
    print(f"wrote {target}")
    if not collect_paper_figures(quick):
        return False
    return totals["fail"] == 0 and not unmapped and not missing and not stale and not invalid_outputs and not BROKEN


def _short(value, limit=60):
    text = json.dumps(value) if not isinstance(value, str) else value
    text = text.replace("|", "/")
    return text if len(text) <= limit else text[:limit - 3] + "..."


def figures_compare(modules, quick):
    """Render manuscript and regenerated figures to PNG and place them side by side.

    The pairs come from paper_map.toml. The index records each pair's page
    sizes and the normalized RMS pixel difference.
    """
    paths = setup_project_paths()
    target = (paths.outputs / "quick" if quick else paths.outputs) / "figure_comparison"
    target.mkdir(parents=True, exist_ok=True)
    pairs = [(f.workflow, f.output, f.asset, f"Fig. {f.number}") for f in load_paper_map(paths).figures]
    rows = []
    for workflow_id, output_name, paper_asset, number in pairs:
        new = output_folder(paths, workflow_id, quick) / "figures" / output_name
        old = paths.reference / "paper_figures" / paper_asset
        if not new.is_file() or not old.is_file():
            rows.append((number, workflow_id, output_name, "missing"))
            continue
        stem = target / f"{workflow_id}__{Path(output_name).stem}"
        for label, pdf in (("paper", old), ("new", new)):
            subprocess.run(["pdftoppm", "-png", "-r", "110", "-singlefile", str(pdf),
                            f"{stem}_{label}"], check=True)
        subprocess.run(["magick", f"{stem}_paper.png", f"{stem}_new.png", "-background", "white",
                        "-splice", "0x0", "+append", f"{stem}_side_by_side.png"], check=True)
        rows.append((number, workflow_id, output_name, f"{stem.name}_side_by_side.png  "
                     f"(pages {_page_size(old)} vs {_page_size(new)} pt; normalized RMSE "
                     f"{_pixel_rmse(f'{stem}_paper.png', f'{stem}_new.png')})"))
    index = target / "INDEX.md"
    index.write_text("# Manuscript (left) vs regenerated (right)\n\n" +
                     "\n".join(f"- {n} `{w}` {o}: {s}".replace("-  ", "- ") for n, w, o, s in rows) + "\n")
    print(f"wrote {index}")
    return bool(rows) and all(row[3] != "missing" for row in rows)


def _page_size(pdf):
    """'width x height' of the first page of ``pdf`` in pt (from pdfinfo)."""
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Page size:"):
            parts = line.split()
            return f"{float(parts[2]):.1f}x{float(parts[4]):.1f}"
    return "?"


def collect_paper_figures(quick):
    """Copy every paper figure to outputs/paper_figures/<asset>; write outputs/SUMMARY.json (quick: under outputs/quick/)."""
    paths = setup_project_paths()
    paper_map = load_paper_map(paths)
    target = paths.outputs / "quick" if quick else paths.outputs
    rows = []
    for f in paper_map.figures:
        src = output_folder(paths, f.workflow, quick) / "figures" / f.output
        entry = dict(number=f.number, label=f.label, workflow=f.workflow, asset=f.asset)
        if src.is_file():
            dst = target / "paper_figures" / f.asset
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            entry.update(status="produced", sha256=sha256_file(dst),
                         submitted_sha256=sha256_file(paths.reference / "paper_figures" / f.asset))
        else:
            entry.update(status="missing")
        rows.append(entry)
    tables = []
    for t in paper_map.tables:
        receipts = {w: output_folder(paths, w, quick) / "receipt.json" for w in t.workflows}
        status = {w: (json.loads(r.read_text())["check_summary"] if r.is_file() else "missing")
                  for w, r in receipts.items()}
        tables.append(dict(number=t.number, label=t.label, workflows=status))
    target.mkdir(parents=True, exist_ok=True)
    (target / "SUMMARY.json").write_text(json.dumps(dict(manuscript=paper_map.manuscript, figures=rows,
                                                         tables=tables), indent=1) + "\n")
    produced = sum(r["status"] == "produced" for r in rows)
    print(f"paper figures produced: {produced} of {len(rows)}; wrote {target / 'SUMMARY.json'}")
    for r in rows:
        if r["status"] != "produced":
            print(f"  missing: Fig. {r['number']} ({r['workflow']})")
    missing_tables = [
        f"{table['number']} ({workflow_id})"
        for table in tables
        for workflow_id, result in table["workflows"].items()
        if result == "missing" or result["fail"]
    ]
    if missing_tables:
        print("Incomplete table scripts: " + ", ".join(missing_tables))
    return produced == len(rows) and not missing_tables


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


def script_index(modules):
    """Markdown page listing, folder by folder, each script with its paper item, inputs and outputs."""
    paths = setup_project_paths()
    paper_map = load_paper_map(paths)
    lines = ["# Scripts", "",
             "One script per figure, table or shared computation of the paper. Scripts whose",
             "names start with `compute_` produce data that several figures or tables use.",
             "Each script lists the files it reads in `INPUTS` and the files it writes in",
             "`OUTPUTS`; reading or writing any other file is an error. The notes on each",
             "script are in the `.md` file of the same name, and the printed numbers it is",
             "checked against are in `reference/printed_values/<script>.json`.", "",
             "Run one script, and the scripts whose outputs it reads, with",
             "`python reproduce.py run <script>` (a unique prefix such as `fig05` is enough).", "",
             "This page is written by `python reproduce.py index`.", ""]
    by_group = {}
    for workflow_id, module in modules.items():
        by_group.setdefault(Path(module.__file__).parent.name, []).append((workflow_id, module))
    for group, items in by_group.items():
        lines += [f"## `{group}/`", "", "| Script | Paper | Reads | Writes |", "|---|---|---|---|"]
        for workflow_id, module in items:
            used = ", ".join(paper_map.label_of(workflow_id)) or "shared data"
            reads = "<br>".join(f"`{p}`" for p in module.INPUTS) or "-"
            prefix = f"outputs/{workflow_id}/"
            writes = "<br>".join(f"`{p[len(prefix):]}`" for p in module.OUTPUTS) or "-"
            lines.append(f"| [`{workflow_id}`]({group}/{workflow_id}.py) ([notes]({group}/{workflow_id}.md)) | "
                         f"{used} | {reads} | {writes} |")
        lines.append("")
    lines += ["Paths under Writes are relative to `outputs/<script>/`. Every script also writes",
              "`receipt.json` (inputs and outputs with their SHA-256, options, checks, environment) and",
              "`MANIFEST.sha256` there. A quick run (`--quick`) writes to `outputs/quick/<script>/`.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["list", "run", "verify", "figures-compare", "index"])
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-deps", action="store_true")
    parser.add_argument("--force-deps", action="store_true")
    args = parser.parse_args()
    modules = discover()
    if args.command == "list":
        paper_map = load_paper_map(setup_project_paths())
        for workflow_id, module in modules.items():
            requires = ", ".join(upstream_ids(module.INPUTS)) or "-"
            used = ", ".join(paper_map.label_of(workflow_id)) or "shared computation"
            print(f"{workflow_id:36s} {used:24s} {module.TITLE}  [uses: {requires}]")
        missing = [w for w in paper_map.workflow_ids() if w not in modules]
        if missing:
            print("named in paper_map.toml but not yet implemented: " + ", ".join(missing))
        return 0
    if args.command == "run":
        paper_map = load_paper_map(setup_project_paths())
        missing = [w for w in paper_map.workflow_ids() if w not in modules]
        if not args.ids and missing:
            print("Missing mapped workflows: " + ", ".join(missing), file=sys.stderr)
            return 1
        wanted = expand(args.ids, modules) if args.ids else paper_map.workflow_ids()
        failures = run_ids(wanted, modules, args.quick, not args.no_deps, args.force_deps)
        complete = collect_paper_figures(args.quick)
        print("failed checks in: " + (", ".join(failures) if failures else "none"))
        return 1 if failures or BROKEN or (not args.ids and not complete) else 0
    if args.command == "verify":
        return 0 if verify(modules, args.quick) else 1
    if args.command == "figures-compare":
        return 0 if figures_compare(modules, args.quick) else 1
    if args.command == "index":
        target = setup_project_paths().scripts / "README.md"
        target.write_text(script_index(modules))
        print(f"wrote {target}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
