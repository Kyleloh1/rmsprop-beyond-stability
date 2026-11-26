"""Common machinery of the scripts that reproduce the paper.

Each figure, table or shared computation of the paper has one script,
``scripts/<group>/<name>.py``, with notes in ``<name>.md`` beside it and the
printed numbers it is checked against in ``reference/printed_values/<name>.json``.
A script defines

    WORKFLOW_ID : str          its file name without .py
    TITLE : str                one line, e.g. 'Figure 1: normalized radius scaling'
    INPUTS : tuple of str      every file it reads, as a path from the repository
                               root: saved inputs under inputs/frozen/, and files
                               written by other scripts under outputs/<script>/
    OUTPUTS : tuple of str     every file it writes, under outputs/<WORKFLOW_ID>/
    PAPER_FIGURES : dict       output figure file name -> paper asset path
                               (relative to reference/paper_figures), for
                               ``reproduce.py figures-compare``
    Options : frozen dataclass deriving from BaseOptions; its defaults are the
              settings of the paper
    run(options=None) -> WorkflowResult

The scripts that a script depends on are those whose outputs appear in its
INPUTS; ``reproduce.py`` runs them first. Inside ``run`` a ``WorkflowContext``
opens the inputs (``ctx.input``), saves the outputs (``ctx.save_npz``,
``ctx.save_figure``, ...), records both with SHA-256, collects the checks and
writes

    outputs/<id>/data/...        arrays (npz, json, csv, bin)
    outputs/<id>/figures/...     figures (pdf)
    outputs/<id>/receipt.json    inputs, outputs, options, checks, environment
    outputs/<id>/MANIFEST.sha256

Reading a file that is not in INPUTS, or writing one that is not in OUTPUTS,
is an error. In a full run every declared file must be read and written;
this is recorded as a check. A quick run (``--quick``) writes to
outputs/quick/<id>/ and reads the quick outputs of other scripts.
"""

import json
import shutil
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .constants import EXACT_MODEL_SHA256
from .errors import require
from .io.environment import environment_record
from .io.manifest import save_npz, sha256_file, write_json, write_manifest
from .paths import printed_values_file, setup_project_paths
from .verification import check_equal, info

EVIDENCE = "REPRODUCIBLE_FLOATING_POINT"
NOT_CLAIMED = ("Floating-point computation only. No interval enclosure, no existence, "
               "stability, chaos or bifurcation proof is claimed.")


@dataclass(frozen=True)
class BaseOptions:
    """Options shared by every script.

    Fields
    ------
    quick    : reduced-size run for smoke testing; checks are relaxed and marked;
               outputs go to outputs/quick/<id>
    workers  : threads for parallel numba kernels (0 = numba default)
    style    : 'as_published' reproduces the figure as published on 2026-09-30;
               'stix_uniform' applies STIX fonts everywhere; 'paper' draws the
               figure as printed in the submitted manuscript (STIX text that
               prints at 9 pt at ``design_width_pt``; see plotting.paper).
               The default here is 'as_published'; every script that draws a
               paper figure overrides it with 'paper' in its own Options
    design_width_pt : printed width of the paper figure in pt, used only with
               style='paper' (0 = not a paper figure; every figure script
               sets its own value)
    """

    quick: bool = False
    workers: int = 0
    style: str = "as_published"
    design_width_pt: float = 0.0

    def __post_init__(self):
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


def output_folder(paths, workflow_id, quick=False):
    """Folder holding the outputs of a script.

    Inputs
    ------
    paths : ProjectPaths;  workflow_id : str;  quick : bool

    Outputs
    -------
    Path ``outputs/<workflow_id>`` (quick: ``outputs/quick/<workflow_id>``), not created here.
    """
    return (paths.outputs / "quick" if quick else paths.outputs) / workflow_id


def upstream_ids(inputs):
    """The scripts whose outputs are among ``inputs``.

    Inputs
    ------
    inputs : iterable of declared paths (a script's INPUTS)

    Outputs
    -------
    tuple of script names, in order of first appearance.
    """
    ids = []
    for path in inputs:
        parts = PurePosixPath(path).parts
        if parts[0] == "outputs" and parts[1] not in ids:
            ids.append(parts[1])
    return tuple(ids)


def resolve_declared(paths, declared, quick=False):
    """File of a declared path in this run.

    Inputs
    ------
    paths : ProjectPaths
    declared : str, 'inputs/frozen/...' or 'outputs/<script>/...'
    quick : bool (outputs of other scripts are read from their quick run)

    Outputs
    -------
    Path. Raises rmsprop_dynamics:workflow:BadDeclaredPath for any other form.
    """
    parts = PurePosixPath(declared).parts
    if parts[:2] == ("inputs", "frozen") and len(parts) > 2:
        return paths.root.joinpath(*parts)
    require(parts[0] == "outputs" and len(parts) > 3 and parts[2] in ("data", "figures"),
            "rmsprop_dynamics:workflow:BadDeclaredPath",
            f"{declared!r} is neither inputs/frozen/... nor outputs/<script>/(data|figures)/...")
    return output_folder(paths, parts[1], quick).joinpath(*parts[2:])


class WorkflowContext:
    """Bookkeeping for one script run.

    Inputs
    ------
    workflow_file : the ``__file__`` of the script
    workflow_id   : its WORKFLOW_ID
    options       : its Options instance
    inputs        : its INPUTS (declared files it reads)
    outputs       : its OUTPUTS (declared files it writes)
    """

    def __init__(self, workflow_file, workflow_id, options, inputs, outputs):
        require(isinstance(options, BaseOptions), "rmsprop_dynamics:workflow:BadOptions",
                "options must derive from BaseOptions")
        self.workflow_file = Path(workflow_file).resolve()
        require(self.workflow_file.stem == workflow_id, "rmsprop_dynamics:workflow:IdMismatch",
                f"WORKFLOW_ID {workflow_id!r} != file name {self.workflow_file.name!r}")
        self.workflow_id = workflow_id
        self.options = options
        self.paths = setup_project_paths()
        self.declared_inputs = tuple(inputs)
        self.declared_outputs = tuple(outputs)
        for path in self.declared_inputs:
            resolve_declared(self.paths, path)
        prefix = f"outputs/{workflow_id}/"
        bad = [o for o in self.declared_outputs if not o.startswith(prefix)
               or PurePosixPath(o).parts[2] not in ("data", "figures")]
        require(not bad, "rmsprop_dynamics:workflow:BadDeclaredPath",
                f"outputs must be {prefix}data/... or {prefix}figures/...: {bad}")
        self.output_dir = output_folder(self.paths, workflow_id, options.quick)
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.data_dir = self.output_dir / "data"
        self.figure_dir = self.output_dir / "figures"
        self.data_dir.mkdir(parents=True)
        self.figure_dir.mkdir(parents=True)
        self.inputs = []
        self.read = set()
        self.upstreams = []
        self.outputs = []
        self.checks = []
        self.extra = {}
        self.started = time.time()

    # ----- inputs -------------------------------------------------------
    def input(self, declared, expected_sha256=None):
        """Open one declared input.

        Inputs
        ------
        declared : str, exactly as listed in the script's INPUTS
        expected_sha256 : optional SHA-256 the file must have

        Outputs
        -------
        Path of the file in this run (outputs of other scripts are read from
        outputs/quick/ in a quick run). The file and its SHA-256 are recorded in
        the receipt; for another script's output, so are that script's
        manifest hash and whether it was produced by the current sources.
        Raises ``rmsprop_dynamics:workflow:UndeclaredInput`` when ``declared``
        is not in INPUTS, ``MissingInput`` when the file does not exist and
        ``FailedUpstream`` when the script that wrote it has failed checks.
        """
        require(declared in self.declared_inputs, "rmsprop_dynamics:workflow:UndeclaredInput",
                f"{self.workflow_id} reads {declared!r}, which is not in its INPUTS")
        path = resolve_declared(self.paths, declared, self.options.quick)
        parts = PurePosixPath(declared).parts
        if parts[0] == "outputs":
            self._record_upstream(parts[1])
        require(path.is_file(), "rmsprop_dynamics:workflow:MissingInput",
                f"missing input {path}" + (f" (run {parts[1]} first)" if parts[0] == "outputs" else ""))
        digest = sha256_file(path)
        if expected_sha256 is not None:
            require(digest == expected_sha256, "rmsprop_dynamics:workflow:InputHashMismatch",
                    f"{path} sha256 {digest} != {expected_sha256}")
        if declared not in self.read:
            self.read.add(declared)
            self.inputs.append(dict(path=str(path.relative_to(self.paths.root)), sha256=digest,
                                    bytes=path.stat().st_size))
        return path

    def frozen(self, relative_path, expected_sha256=None):
        """Open the declared input ``inputs/frozen/<relative_path>`` (see ``input``)."""
        return self.input(str(PurePosixPath("inputs/frozen") / relative_path), expected_sha256)

    def exact_model_path(self):
        """Path of the frozen exact A_sym specification (a declared input)."""
        return self.frozen("model/exact_model.json", EXACT_MODEL_SHA256)

    def _record_upstream(self, workflow_id):
        if any(u["workflow_id"] == workflow_id for u in self.upstreams):
            return
        folder = output_folder(self.paths, workflow_id, self.options.quick)
        receipt_path = folder / "receipt.json"
        require(receipt_path.is_file(), "rmsprop_dynamics:workflow:MissingUpstream",
                f"run {workflow_id!r} first (expected {receipt_path})")
        receipt = json.loads(receipt_path.read_text())
        require(receipt.get("check_summary", {}).get("fail", 0) == 0, "rmsprop_dynamics:workflow:FailedUpstream",
                f"{workflow_id!r} has failed checks; fix and rerun it first")
        current = receipt.get("package_tree_sha256") == tree_digest(package_source_hashes(self.paths))
        if not current:
            print(f"[note] {workflow_id!r} was produced by different package sources "
                  f"(rerun it with reproduce.py for a consistent chain)")
        self.upstreams.append(dict(workflow_id=workflow_id, folder=str(folder.relative_to(self.paths.root)),
                                   manifest_sha256=sha256_file(folder / "MANIFEST.sha256"),
                                   produced_by_current_sources=bool(current)))

    def reference(self):
        """Contents of reference/printed_values/<id>.json ({} if absent)."""
        path = printed_values_file(self.paths, self.workflow_id)
        return json.loads(path.read_text()) if path.is_file() else {}

    # ----- outputs ------------------------------------------------------
    def _output_path(self, folder, name):
        path = folder / name
        declared = f"outputs/{self.workflow_id}/{path.relative_to(self.output_dir).as_posix()}"
        require(declared in self.declared_outputs, "rmsprop_dynamics:workflow:UndeclaredOutput",
                f"{self.workflow_id} writes {declared!r}, which is not in its OUTPUTS")
        return path

    def save_npz(self, name, **arrays):
        """Save arrays to data/<name> (a declared output) and record their content hashes."""
        path = self._output_path(self.data_dir, name)
        hashes = save_npz(path, **arrays)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="npz",
                                 content_sha256=hashes))
        return path

    def save_json(self, name, payload):
        """Write data/<name> (a declared output) as JSON and record it."""
        path = write_json(self._output_path(self.data_dir, name), payload)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="json",
                                 sha256=sha256_file(path)))
        return path

    def save_bytes(self, name, payload):
        """Write raw bytes (e.g. a legacy .bin layout) to data/<name> (a declared output) and record it."""
        path = self._output_path(self.data_dir, name)
        path.write_bytes(payload)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="bytes",
                                 sha256=sha256_file(path)))
        return path

    def save_text(self, name, text):
        """Write text (csv, tex) to data/<name> (a declared output) and record it."""
        path = self._output_path(self.data_dir, name)
        path.write_text(text)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="text",
                                 sha256=sha256_file(path)))
        return path

    def save_figure(self, fig, name, paper_typography=None, **savefig_kwargs):
        """Save a matplotlib figure to figures/<name> (a declared output) with deterministic PDF metadata.

        With ``style='paper'`` and a PDF name, the text is set by
        ``plotting.paper.paper_pdf_bytes`` at ``options.design_width_pt`` and
        the typography record is stored in the receipt; ``savefig_kwargs`` are
        then ignored. ``paper_typography`` passes keyword arguments to
        ``paper_pdf_bytes`` (for example ``uniform_text=False``).
        """
        import matplotlib.pyplot as plt
        path = self._output_path(self.figure_dir, name)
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
    def _declaration_checks(self):
        written = {f"outputs/{self.workflow_id}/{o['path']}" for o in self.outputs}
        unread = sorted(set(self.declared_inputs) - self.read)
        unwritten = sorted(set(self.declared_outputs) - written)
        source = "the script's INPUTS and OUTPUTS"
        if self.options.quick:
            return [info("declared inputs not read in the quick run", unread),
                    info("declared outputs not written in the quick run", unwritten)]
        return [check_equal("declared inputs that were not read", unread, [], source, mode="exact"),
                check_equal("declared outputs that were not written", unwritten, [], source, mode="exact")]

    def finish(self, model_binding=None):
        """Write receipt.json and MANIFEST.sha256; return a WorkflowResult.

        Before writing, two checks compare the files read and written with
        INPUTS and OUTPUTS (in a quick run they are recorded as info). The
        receipt records the SHA-256 of every source file of the package
        (``package_source_sha256``), one digest of that whole listing
        (``package_tree_sha256``) and the hash of the script, so a later run
        can tell whether the outputs are stale.
        """
        self.checks.extend(self._declaration_checks())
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
            declared_inputs=list(self.declared_inputs),
            declared_outputs=list(self.declared_outputs),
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
