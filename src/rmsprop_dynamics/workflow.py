"""Common machinery for the figure / table workflows.

A workflow lives in its own folder ``workflows/<group>/<id>/`` (groups shared,
rmsprop, survey, adam and extras) and consists of

    workflow.py            the code (this module's conventions)
    README.md              what it reproduces, inputs, outputs, runtime
    reference_values.json  numbers the run is verified against

``workflow.py`` must define

    WORKFLOW_ID : str          equal to the folder name
    TITLE : str                one line, e.g. 'Figure 1: normalized radius scaling'
    REQUIRES : tuple of str    upstream WORKFLOW_IDs (run first)
    PAPER_FIGURES : dict       output figure file name -> paper asset path
                               (relative to reference/paper_figures), for
                               ``reproduce.py figures-compare``
    Options : frozen dataclass deriving from BaseOptions
    run(options=None) -> WorkflowResult

Inside ``run`` a ``WorkflowContext`` gives the output folders, records inputs
and outputs with SHA-256, collects verification checks and writes

    outputs/<id>/<version>[-quick]/data/...        arrays (npz, json, csv, bin)
    outputs/<id>/<version>[-quick]/figures/...     figures (pdf)
    outputs/<id>/<version>[-quick]/receipt.json    provenance + checks
    outputs/<id>/<version>[-quick]/MANIFEST.sha256
"""

import json
import shutil
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from .constants import EXACT_MODEL_SHA256
from .errors import require
from .io.environment import environment_record
from .io.manifest import save_npz, sha256_file, write_json, write_manifest
from .paths import setup_project_paths

EVIDENCE = "REPRODUCIBLE_FLOATING_POINT"
NOT_CLAIMED = ("Floating-point computation only. No interval enclosure, no existence, "
               "stability, chaos or bifurcation proof is claimed.")


@dataclass(frozen=True)
class BaseOptions:
    """Options shared by every workflow.

    Fields
    ------
    version  : output folder label ('paper'); outputs go to outputs/<id>/<version>[-quick]
    quick    : reduced-size run for smoke testing; checks are relaxed and marked
    workers  : threads for parallel numba kernels (0 = numba default)
    style    : 'as_published' reproduces the figure as published on 2026-09-30;
               'stix_uniform' applies STIX fonts everywhere; 'paper' draws the
               figure as printed in the submitted manuscript (STIX text that
               prints at 9 pt at ``design_width_pt``; see plotting.paper).
               The default here is 'as_published'; every workflow that draws a
               paper figure overrides it with 'paper' in its own Options
    design_width_pt : printed width of the paper figure in pt, used only with
               style='paper' (0 = not a paper figure; every figure workflow
               sets its own value)
    """

    version: str = "paper"
    quick: bool = False
    workers: int = 0
    style: str = "as_published"
    design_width_pt: float = 0.0

    def __post_init__(self):
        require(isinstance(self.version, str) and self.version, "rmsprop_dynamics:workflow:BadVersion",
                "version must be a non-empty string")
        require(self.workers >= 0, "rmsprop_dynamics:workflow:BadWorkers", f"workers={self.workers}")
        require(self.style in ("as_published", "stix_uniform", "paper"), "rmsprop_dynamics:workflow:BadStyle",
                f"style={self.style!r}")
        require(self.design_width_pt >= 0, "rmsprop_dynamics:workflow:BadDesignWidth",
                f"design_width_pt={self.design_width_pt!r}")


@dataclass(frozen=True)
class WorkflowResult:
    """What ``run`` returns.

    Fields
    ------
    workflow_id, output_dir, figures (tuple of Path), data (tuple of Path),
    receipt_path, checks (tuple of Check), passed (bool: no check failed)
    """

    workflow_id: str
    output_dir: Path
    figures: tuple
    data: tuple
    receipt_path: Path
    checks: tuple
    passed: bool


def output_folder(paths, workflow_id, version="paper", quick=False):
    """Folder holding the outputs of a workflow.

    Inputs
    ------
    paths : ProjectPaths;  workflow_id : str;  version : str;  quick : bool

    Outputs
    -------
    Path ``outputs/<workflow_id>/<version>[-quick]`` (not created here).
    """
    return paths.outputs / workflow_id / (version + ("-quick" if quick else ""))


class WorkflowContext:
    """Bookkeeping for one workflow run.

    Inputs
    ------
    workflow_file : the ``__file__`` of the workflow module
    workflow_id   : its WORKFLOW_ID
    options       : its Options instance
    """

    def __init__(self, workflow_file, workflow_id, options):
        require(isinstance(options, BaseOptions), "rmsprop_dynamics:workflow:BadOptions",
                "options must derive from BaseOptions")
        self.workflow_file = Path(workflow_file).resolve()
        self.folder = self.workflow_file.parent
        require(self.folder.name == workflow_id, "rmsprop_dynamics:workflow:IdMismatch",
                f"WORKFLOW_ID {workflow_id!r} != folder {self.folder.name!r}")
        self.workflow_id = workflow_id
        self.options = options
        self.paths = setup_project_paths()
        self.output_dir = output_folder(self.paths, workflow_id, options.version, options.quick)
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.data_dir = self.output_dir / "data"
        self.figure_dir = self.output_dir / "figures"
        self.data_dir.mkdir(parents=True)
        self.figure_dir.mkdir(parents=True)
        self.inputs = []
        self.upstreams = []
        self.outputs = []
        self.checks = []
        self.extra = {}
        self.started = time.time()

    # ----- inputs -------------------------------------------------------
    def frozen(self, relative_path, expected_sha256=None):
        """Return ``inputs/frozen/<relative_path>`` and record it (with SHA-256)."""
        path = self.paths.frozen / relative_path
        require(path.is_file(), "rmsprop_dynamics:workflow:MissingInput", f"missing frozen input {path}")
        digest = sha256_file(path)
        if expected_sha256 is not None:
            require(digest == expected_sha256, "rmsprop_dynamics:workflow:InputHashMismatch",
                    f"{path} sha256 {digest} != {expected_sha256}")
        self.inputs.append(dict(path=str(Path("inputs/frozen") / relative_path), sha256=digest,
                                bytes=path.stat().st_size))
        return path

    def exact_model_path(self):
        """Path of the frozen exact A_sym specification (recorded as an input)."""
        return self.frozen("model/exact_model.json", EXACT_MODEL_SHA256)

    def upstream(self, workflow_id):
        """Output folder of an upstream workflow (same version and quick flag).

        Inputs
        ------
        workflow_id : the upstream WORKFLOW_ID

        Outputs
        -------
        Path of its output folder. The upstream's manifest hash, and whether
        it was produced by the current package sources, are recorded in this
        receipt.

        Raises ``rmsprop_dynamics:workflow:MissingUpstream`` when it has not been
        run and ``rmsprop_dynamics:workflow:FailedUpstream`` when its receipt
        records failed checks. ``reproduce.py run`` reruns missing, failed or
        stale upstream workflows automatically.
        """
        folder = output_folder(self.paths, workflow_id, self.options.version, self.options.quick)
        receipt_path = folder / "receipt.json"
        require(receipt_path.is_file(), "rmsprop_dynamics:workflow:MissingUpstream",
                f"run workflow {workflow_id!r} first (expected {receipt_path})")
        receipt = json.loads(receipt_path.read_text())
        require(receipt.get("check_summary", {}).get("fail", 0) == 0, "rmsprop_dynamics:workflow:FailedUpstream",
                f"upstream {workflow_id!r} has failed checks; fix and rerun it first")
        current = receipt.get("package_tree_sha256") == tree_digest(package_source_hashes(self.paths))
        if not current:
            print(f"[note] upstream {workflow_id!r} was produced by different package sources "
                  f"(rerun it with reproduce.py for a consistent chain)")
        manifest = folder / "MANIFEST.sha256"
        self.upstreams.append(dict(workflow_id=workflow_id, folder=str(folder.relative_to(self.paths.root)),
                                   manifest_sha256=sha256_file(manifest),
                                   produced_by_current_sources=bool(current)))
        return folder

    def reference(self):
        """Contents of this workflow's reference_values.json ({} if absent)."""
        path = self.folder / "reference_values.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    # ----- outputs ------------------------------------------------------
    def save_npz(self, name, **arrays):
        """Save arrays to data/<name> and record their content hashes."""
        path = self.data_dir / name
        hashes = save_npz(path, **arrays)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="npz",
                                 content_sha256=hashes))
        return path

    def save_json(self, name, payload):
        """Write data/<name> as JSON and record it."""
        path = write_json(self.data_dir / name, payload)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="json",
                                 sha256=sha256_file(path)))
        return path

    def save_bytes(self, name, payload):
        """Write raw bytes (e.g. a legacy .bin layout) to data/<name> and record it."""
        path = self.data_dir / name
        path.write_bytes(payload)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="bytes",
                                 sha256=sha256_file(path)))
        return path

    def save_text(self, name, text):
        """Write text (csv, tex) to data/<name> and record it."""
        path = self.data_dir / name
        path.write_text(text)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="text",
                                 sha256=sha256_file(path)))
        return path

    def save_figure(self, fig, name, paper_typography=None, **savefig_kwargs):
        """Save a matplotlib figure to figures/<name> with deterministic PDF metadata.

        With ``style='paper'`` and a PDF name, the text is set by
        ``plotting.paper.paper_pdf_bytes`` at ``options.design_width_pt`` and
        the typography record is stored in the receipt; ``savefig_kwargs`` are
        then ignored. ``paper_typography`` passes keyword arguments to
        ``paper_pdf_bytes`` (for example ``uniform_text=False``).
        """
        import matplotlib.pyplot as plt
        path = self.figure_dir / name
        metadata = savefig_kwargs.pop("metadata", {})
        typography = None
        if getattr(self.options, "style", None) == "paper" and path.suffix.lower() == ".pdf":
            from .plotting.paper import paper_pdf_bytes
            require(self.options.design_width_pt > 0, "rmsprop_dynamics:workflow:NoDesignWidth",
                    f"{self.workflow_id}: style='paper' needs design_width_pt > 0")
            content, typography = paper_pdf_bytes(fig, self.options.design_width_pt, **(paper_typography or {}))
            path.write_bytes(content)
        else:
            if path.suffix.lower() == ".pdf":
                metadata = {"CreationDate": None, "ModDate": None, **metadata}
            fig.savefig(path, metadata=metadata or None, **savefig_kwargs)
        plt.close(fig)
        entry = dict(path=str(path.relative_to(self.output_dir)), kind="figure", sha256=sha256_file(path))
        if typography is not None:
            entry["typography"] = typography
        self.outputs.append(entry)
        return path

    # ----- checks -------------------------------------------------------
    def check(self, *checks):
        """Record one or more ``verification.Check`` objects."""
        self.checks.extend(checks)

    def note(self, **values):
        """Record extra JSON-friendly values in the receipt under 'results'."""
        self.extra.update(values)

    # ----- finish -------------------------------------------------------
    def finish(self, model_binding=None):
        """Write receipt.json and MANIFEST.sha256; return a WorkflowResult.

        The receipt records the SHA-256 of every source file of the package
        (``package_source_sha256``), one digest of that whole listing
        (``package_tree_sha256``) and the hash of this workflow's file, so a
        later run can tell whether the outputs are stale.
        """
        package = package_source_hashes(self.paths)
        statuses = [c.status for c in self.checks]
        receipt = dict(
            schema="rmsprop-supp-receipt-v1",
            workflow_id=self.workflow_id,
            evidence=EVIDENCE,
            not_claimed=NOT_CLAIMED,
            generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            wall_seconds=round(time.time() - self.started, 3),
            options=_options_dict(self.options),
            model_binding=model_binding,
            package_tree_sha256=tree_digest(package),
            package_source_sha256=package,
            workflow_file=str(self.workflow_file.relative_to(self.paths.root)),
            workflow_sha256=sha256_file(self.workflow_file),
            inputs=self.inputs,
            upstream=self.upstreams,
            outputs=self.outputs,
            results=self.extra,
            checks=[c.as_dict() for c in self.checks],
            check_summary={s: statuses.count(s) for s in ("pass", "fail", "warn", "info")},
            environment=environment_record(),
        )
        receipt_path = write_json(self.output_dir / "receipt.json", receipt)
        write_manifest(self.output_dir)
        figures = tuple(self.output_dir / o["path"] for o in self.outputs if o["kind"] == "figure")
        data = tuple(self.output_dir / o["path"] for o in self.outputs if o["kind"] != "figure")
        return WorkflowResult(self.workflow_id, self.output_dir, figures, data, receipt_path,
                              tuple(self.checks), "fail" not in statuses)


def package_source_hashes(paths):
    """SHA-256 of every ``.py`` file of the package.

    Inputs
    ------
    paths : ProjectPaths (the package must be the repository checkout, as
            installed by ``pip install -e .``)

    Outputs
    -------
    dict relative path -> SHA-256 for every file under src/rmsprop_dynamics.
    """
    files = sorted(paths.src.rglob("*.py"))
    return {str(f.relative_to(paths.root)): sha256_file(f) for f in files}


def tree_digest(hashes):
    """One SHA-256 summarizing a hash listing.

    Inputs
    ------
    hashes : dict path -> sha256 (e.g. from ``package_source_hashes``)

    Outputs
    -------
    SHA-256 of the sorted ``path  sha256`` lines.
    """
    import hashlib
    text = "\n".join(f"{path}  {digest}" for path, digest in sorted(hashes.items()))
    return hashlib.sha256(text.encode()).hexdigest()


def receipt_is_current(paths, receipt, workflow_file):
    """True when a receipt passed all checks and matches the current sources.

    Inputs
    ------
    paths         : ProjectPaths
    receipt       : parsed receipt.json dict
    workflow_file : Path of the workflow.py that produced it

    Outputs
    -------
    (current: bool, reason: str)
    """
    if receipt.get("check_summary", {}).get("fail", 0):
        return False, "upstream receipt has failed checks"
    if receipt.get("package_tree_sha256") != tree_digest(package_source_hashes(paths)):
        return False, "package sources changed since the upstream run"
    if receipt.get("workflow_sha256") != sha256_file(workflow_file):
        return False, "workflow file changed since the upstream run"
    return True, "current"


def _options_dict(options):
    record = {}
    for f in fields(options):
        value = getattr(options, f.name)
        record[f.name] = list(value) if isinstance(value, tuple) else value
    return json.loads(json.dumps(record, default=str))


def model_binding(spec, exact_model=None):
    """Receipt record of the map parameters actually used.

    Inputs
    ------
    spec : RMSPropMapSpec (or a list of them)
    exact_model : ExactModelSpec or None

    Outputs
    -------
    dict with the exact-model path and SHA-256 (when given) and the hex bit
    patterns of A, beta, 1-beta and epsilon of every spec.
    """
    specs = spec if isinstance(spec, (list, tuple)) else [spec]
    record = dict(maps=[s.describe() for s in specs])
    if exact_model is not None:
        record.update(exact_model_path="inputs/frozen/model/exact_model.json",
                      exact_model_sha256=exact_model.source_sha256)
    return record
