"""Common machinery of the scripts that reproduce the paper.

Each figure, table or shared computation has one script ``scripts/<group>/<name>.py``, checked
against the printed numbers in ``reference/printed_values/<name>.json``. A script defines

    SCRIPT_ID    its file name without .py
    TITLE          one line, e.g. 'Figure 1: normalized radius scaling'
    INPUTS         every file it reads, from the repository root: saved inputs under
                   inputs/saved/ and files of other scripts under outputs/<script>/
    OUTPUTS        every file it writes, under outputs/<SCRIPT_ID>/
    PAPER_FIGURES  output figure name -> paper asset path below reference/paper_figures,
                   for ``reproduce.py figures-compare``
    Options        a frozen dataclass deriving from BaseOptions, defaulting to the paper's settings
    run(options=None) -> ScriptResult

``reproduce.py`` first runs the scripts whose outputs appear in INPUTS. Inside ``run`` a
``ScriptContext`` opens inputs (``ctx.input``), saves outputs (``ctx.save_npz``,
``ctx.save_figure``, ...) with their SHA-256, collects the checks and writes
outputs/<id>/data/, outputs/<id>/figures/, outputs/<id>/receipt.json (inputs, outputs, options,
checks, environment) and outputs/<id>/MANIFEST.sha256. Reading a file not in INPUTS or writing
one not in OUTPUTS is an error, and a full run checks that every declared file was read and
written. A quick run (``--quick``) writes to outputs/quick/<id>/ and reads the quick outputs of
other scripts.
"""

import json
import shutil
import time
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .constants import EXACT_MODEL_SHA256
from .errors import require
from .io.environment import environment_record
from .io.manifest import save_npz, sha256_file, write_json, write_manifest
from .paths import printed_values_file, setup_project_paths
from .verification import check_equal, info

@dataclass(frozen=True)
class BaseOptions:
    """Options that every script has; a script's own ``Options`` class derives from this one."""

    quick: bool = False  # reduced-size smoke run; checks relaxed and marked, outputs in outputs/quick/<id>
    workers: int = 0  # threads of parallel numba kernels (0 = numba default)
    style: str = "preset"  # 'preset', 'stix_uniform' or 'paper' (plotting.style); figure scripts set it
    design_width_pt: float = 0.0  # design width in pt with style='paper' (plotting.paper); 0 for no paper figure

    def __post_init__(self):
        """Check the number of threads, the plotting style and the design width."""
        require(self.workers >= 0, "rmsprop_dynamics:script:BadWorkers", f"workers={self.workers}")
        require(self.style in ("preset", "stix_uniform", "paper"), "rmsprop_dynamics:script:BadStyle",
                f"style={self.style!r}")
        require(self.design_width_pt >= 0, "rmsprop_dynamics:script:BadDesignWidth",
                f"design_width_pt={self.design_width_pt!r}")


@dataclass(frozen=True)
class ScriptResult:
    """What a script's ``run`` returns: where its files are and how its checks ended.

    ``figures`` and ``data`` are tuples of the files written, ``checks`` the tuple of
    ``verification.Check`` objects, and ``passed`` is True when no check failed.
    """

    script_id: str
    output_dir: Path
    figures: tuple
    data: tuple
    receipt_path: Path
    checks: tuple
    passed: bool


def output_folder(paths, script_id, quick=False):
    """Return the output folder of a script, ``outputs/<script_id>`` or ``outputs/quick/<script_id>`` if ``quick``.

    The folder is not created here.
    """
    return (paths.outputs / "quick" if quick else paths.outputs) / script_id


def upstream_ids(inputs):
    """Return the names of the scripts whose outputs appear among ``inputs``, in order of first appearance.

    ``inputs`` is a script's INPUTS; these scripts, called its upstream scripts, must run before it.
    """
    ids = []
    for path in inputs:
        parts = PurePosixPath(path).parts
        if parts[0] == "outputs" and parts[1] not in ids:
            ids.append(parts[1])
    return tuple(ids)


def resolve_declared(paths, declared, quick=False):
    """Return the path of a declared file ('inputs/saved/...' or 'outputs/<script>/...') for this run.

    In a quick run, files under outputs/ are taken from outputs/quick/ instead. Any other form raises
    rmsprop_dynamics:script:BadDeclaredPath.
    """
    parts = PurePosixPath(declared).parts
    if parts[:2] == ("inputs", "saved") and len(parts) > 2:
        return paths.root.joinpath(*parts)
    require(parts[0] == "outputs" and len(parts) > 3 and parts[2] in ("data", "figures"),
            "rmsprop_dynamics:script:BadDeclaredPath",
            f"{declared!r} is neither inputs/saved/... nor outputs/<script>/(data|figures)/...")
    return output_folder(paths, parts[1], quick).joinpath(*parts[2:])


class ScriptContext:
    """Opens the inputs and saves the outputs of one script run, and collects its checks and its receipt.

    It is built from the script's ``__file__``, SCRIPT_ID, Options instance, INPUTS and OUTPUTS.
    The methods and their order of use are described at the top of this module.
    """

    def __init__(self, script_path, script_id, options, inputs, outputs):
        """Check the declared files and create an empty output folder, deleting the script's previous outputs."""
        require(isinstance(options, BaseOptions), "rmsprop_dynamics:script:BadOptions",
                "options must derive from BaseOptions")
        self.script_path = Path(script_path).resolve()
        require(self.script_path.stem == script_id, "rmsprop_dynamics:script:IdMismatch",
                f"SCRIPT_ID {script_id!r} != file name {self.script_path.name!r}")
        self.script_id = script_id
        self.options = options
        self.paths = setup_project_paths()
        self.declared_inputs = tuple(inputs)
        self.declared_outputs = tuple(outputs)
        for path in self.declared_inputs:
            resolve_declared(self.paths, path)
        prefix = f"outputs/{script_id}/"
        bad = [o for o in self.declared_outputs if not o.startswith(prefix)
               or PurePosixPath(o).parts[2] not in ("data", "figures")]
        require(not bad, "rmsprop_dynamics:script:BadDeclaredPath",
                f"outputs must be {prefix}data/... or {prefix}figures/...: {bad}")
        self.output_dir = output_folder(self.paths, script_id, options.quick)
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

    # Reading declared inputs.
    def input(self, declared, expected_sha256=None):
        """Return the path of the input ``declared``, written exactly as in INPUTS, and record the file.

        The file and its SHA-256 go into the receipt; for another script's output so do the hash of that
        script's manifest and whether the current sources produced it. With ``expected_sha256`` the file
        must have this hash. Raises ``rmsprop_dynamics:script:UndeclaredInput`` for a path not in INPUTS,
        ``MissingInput`` for a missing file and ``FailedUpstream`` when the producing script has failed checks.
        """
        require(declared in self.declared_inputs, "rmsprop_dynamics:script:UndeclaredInput",
                f"{self.script_id} reads {declared!r}, which is not in its INPUTS")
        path = resolve_declared(self.paths, declared, self.options.quick)
        parts = PurePosixPath(declared).parts
        if parts[0] == "outputs":
            self._record_upstream(parts[1])
        require(path.is_file(), "rmsprop_dynamics:script:MissingInput",
                f"missing input {path}" + (f" (run {parts[1]} first)" if parts[0] == "outputs" else ""))
        digest = sha256_file(path)
        if expected_sha256 is not None:
            require(digest == expected_sha256, "rmsprop_dynamics:script:InputHashMismatch",
                    f"{path} sha256 {digest} != {expected_sha256}")
        if declared not in self.read:
            self.read.add(declared)
            self.inputs.append(dict(path=str(path.relative_to(self.paths.root)), sha256=digest,
                                    bytes=path.stat().st_size))
        return path

    def saved(self, relative_path, expected_sha256=None):
        """Return the path of the declared input ``inputs/saved/<relative_path>`` (see ``input``)."""
        return self.input(str(PurePosixPath("inputs/saved") / relative_path), expected_sha256)

    def exact_model_path(self):
        """Return the path of the file with the exact entries of A, after checking its SHA-256.

        ``inputs/saved/model/exact_model.json`` must be among the script's INPUTS.
        """
        return self.saved("model/exact_model.json", EXACT_MODEL_SHA256)

    def _record_upstream(self, script_id):
        """Check that the script ``script_id``, whose output this one reads, has run, and record its run.

        Its receipt must exist and have no failed check; a note is printed if it was made by other
        package sources. A script that was recorded before is skipped.
        """
        if any(u["script_id"] == script_id for u in self.upstreams):
            return
        folder = output_folder(self.paths, script_id, self.options.quick)
        receipt_path = folder / "receipt.json"
        require(receipt_path.is_file(), "rmsprop_dynamics:script:MissingUpstream",
                f"run {script_id!r} first (expected {receipt_path})")
        receipt = json.loads(receipt_path.read_text())
        require(receipt.get("check_summary", {}).get("fail", 0) == 0, "rmsprop_dynamics:script:FailedUpstream",
                f"{script_id!r} has failed checks; fix and rerun it first")
        current = receipt.get("package_tree_sha256") == tree_digest(package_source_hashes(self.paths))
        if not current:
            print(f"[note] {script_id!r} was produced by different package sources "
                  f"(rerun it with reproduce.py for a consistent chain)")
        self.upstreams.append(dict(script_id=script_id, folder=str(folder.relative_to(self.paths.root)),
                                   manifest_sha256=sha256_file(folder / "MANIFEST.sha256"),
                                   produced_by_current_sources=bool(current)))

    def reference(self):
        """Return the contents of reference/printed_values/<id>.json as a dict, {} if there is no such file.

        The path and SHA-256 of the file go into the receipt.
        """
        path = printed_values_file(self.paths, self.script_id)
        if not path.is_file():
            return {}
        relative = str(path.relative_to(self.paths.root))
        if all(i["path"] != relative for i in self.inputs):
            self.inputs.append(dict(path=relative, sha256=sha256_file(path), bytes=path.stat().st_size))
        return json.loads(path.read_text())

    # Writing declared outputs.
    def _output_path(self, folder, name):
        """Return the path of the output ``name`` in ``folder`` after checking that it is among OUTPUTS."""
        path = folder / name
        declared = f"outputs/{self.script_id}/{path.relative_to(self.output_dir).as_posix()}"
        require(declared in self.declared_outputs, "rmsprop_dynamics:script:UndeclaredOutput",
                f"{self.script_id} writes {declared!r}, which is not in its OUTPUTS")
        return path

    def save_npz(self, name, **arrays):
        """Save the named arrays to data/<name>, a declared output; record their content hashes and return the path."""
        path = self._output_path(self.data_dir, name)
        hashes = save_npz(path, **arrays)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="npz",
                                 content_sha256=hashes))
        return path

    def save_json(self, name, payload):
        """Write ``payload`` as JSON to data/<name>, a declared output; record the file and return its path."""
        path = write_json(self._output_path(self.data_dir, name), payload)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="json",
                                 sha256=sha256_file(path)))
        return path

    def save_bytes(self, name, payload):
        """Write raw bytes, e.g. of an array, to data/<name>, a declared output; record the file and return its path."""
        path = self._output_path(self.data_dir, name)
        path.write_bytes(payload)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="bytes",
                                 sha256=sha256_file(path)))
        return path

    def save_text(self, name, text):
        """Write text (csv, tex) to data/<name>, a declared output; record the file and return its path."""
        path = self._output_path(self.data_dir, name)
        path.write_text(text)
        self.outputs.append(dict(path=str(path.relative_to(self.output_dir)), kind="text",
                                 sha256=sha256_file(path)))
        return path

    def save_figure(self, fig, name, paper_typography=None, **savefig_kwargs):
        """Save ``fig`` to figures/<name>, a declared output, close it and return the path.

        PDF files are written without dates, so that the same figure gives the same bytes. With
        ``style='paper'`` and a PDF name, ``plotting.paper.paper_pdf_bytes`` sets the text size for the
        design width ``options.design_width_pt``, a record of the sizes goes into the receipt and
        ``savefig_kwargs`` are ignored; ``paper_typography`` holds keyword arguments for ``paper_pdf_bytes``.
        """
        import matplotlib.pyplot as plt
        path = self._output_path(self.figure_dir, name)
        metadata = savefig_kwargs.pop("metadata", {})
        typography = None
        if getattr(self.options, "style", None) == "paper" and path.suffix.lower() == ".pdf":
            from .plotting.paper import paper_pdf_bytes
            require(self.options.design_width_pt > 0, "rmsprop_dynamics:script:NoDesignWidth",
                    f"{self.script_id}: style='paper' needs design_width_pt > 0")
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

    # Checks and notes.
    def check(self, *checks):
        """Add one or more ``verification.Check`` objects to the checks of this run."""
        self.checks.extend(checks)

    def note(self, **values):
        """Add named values, which must be writable as JSON, to 'results' in the receipt."""
        self.extra.update(values)

    # Receipt and manifest.
    def _declaration_checks(self):
        """Return two checks that every file in INPUTS was read and every file in OUTPUTS was written.

        In a quick run they are recorded as 'info' and not judged.
        """
        written = {f"outputs/{self.script_id}/{o['path']}" for o in self.outputs}
        unread = sorted(set(self.declared_inputs) - self.read)
        unwritten = sorted(set(self.declared_outputs) - written)
        source = "the script's INPUTS and OUTPUTS"
        if self.options.quick:
            return [info("declared inputs not read in the quick run", unread),
                    info("declared outputs not written in the quick run", unwritten)]
        return [check_equal("declared inputs that were not read", unread, [], source, mode="exact"),
                check_equal("declared outputs that were not written", unwritten, [], source, mode="exact")]

    def finish(self, model_binding=None):
        """Write receipt.json and MANIFEST.sha256 and return the ``ScriptResult`` of the run.

        ``model_binding`` is the record of the map parameters made by the function of that name. The
        comparison of the files read and written with INPUTS and OUTPUTS is added to the checks. The
        receipt records the SHA-256 of every package source file (``package_source_sha256``), one hash of
        that list (``package_tree_sha256``) and the hash of the script, so that a later run can tell
        whether the outputs still belong to the sources.
        """
        self.checks.extend(self._declaration_checks())
        package = package_source_hashes(self.paths)
        statuses = [c.status for c in self.checks]
        receipt = dict(
            schema="rmsprop-receipt-v1",
            script_id=self.script_id,
            generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            wall_seconds=round(time.time() - self.started, 3),
            options=_options_dict(self.options),
            model_binding=model_binding,
            package_tree_sha256=tree_digest(package),
            package_source_sha256=package,
            script_path=str(self.script_path.relative_to(self.paths.root)),
            script_sha256=sha256_file(self.script_path),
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
        return ScriptResult(self.script_id, self.output_dir, figures, data, receipt_path,
                              tuple(self.checks), "fail" not in statuses)


def package_source_hashes(paths):
    """Return {path from the repository root: SHA-256} for every ``.py`` file under src/rmsprop_dynamics."""
    files = sorted(paths.src.rglob("*.py"))
    return {str(f.relative_to(paths.root)): sha256_file(f) for f in files}


def tree_digest(hashes):
    """Return one SHA-256 for a dict {path: SHA-256}, the hash of its sorted lines ``path  sha256``."""
    import hashlib
    text = "\n".join(f"{path}  {digest}" for path, digest in sorted(hashes.items()))
    return hashlib.sha256(text.encode()).hexdigest()


def receipt_is_current(paths, receipt, script_path, folder=None):
    """Return (current, reason): whether the outputs described by a receipt still belong to the present files.

    ``receipt`` is the dict read from a receipt.json. It is current if no check failed and the package
    sources, the script, its inputs (including the printed-values file) and the manifests of its
    upstream scripts are unchanged. With ``folder``, the files listed in its MANIFEST.sha256 must also
    be present and unchanged. ``reason`` is a short text, 'current' if all holds.
    """
    if receipt.get("check_summary", {}).get("fail", 0):
        return False, "receipt has failed checks"
    if receipt.get("package_tree_sha256") != tree_digest(package_source_hashes(paths)):
        return False, "package sources changed since the run"
    if receipt.get("script_sha256") != sha256_file(script_path):
        return False, "script changed since the run"
    for i in receipt.get("inputs", []):
        path = paths.root / i["path"]
        if not path.is_file() or sha256_file(path) != i["sha256"]:
            return False, f"input {i['path']} changed or missing"
    for u in receipt.get("upstream", []):
        manifest = paths.root / u["folder"] / "MANIFEST.sha256"
        if not manifest.is_file() or sha256_file(manifest) != u["manifest_sha256"]:
            return False, f"upstream {u['script_id']} was rerun or removed"
        if not u.get("produced_by_current_sources", True):
            return False, f"upstream {u['script_id']} was produced by other package sources"
    if folder is not None:
        manifest = folder / "MANIFEST.sha256"
        if not manifest.is_file():
            return False, "outputs missing"
        for line in manifest.read_text().splitlines():
            digest, name = line.split("  ", 1)
            if not (folder / name).is_file() or sha256_file(folder / name) != digest:
                return False, f"output {name} changed or missing"
    return True, "current"


def _options_dict(options):
    """Return the fields of an options object as a dict of JSON values; other objects become strings."""
    record = {}
    for f in fields(options):
        value = getattr(options, f.name)
        record[f.name] = list(value) if isinstance(value, tuple) else value
    return json.loads(json.dumps(record, default=str))


def model_binding(spec, exact_model=None):
    """Return a dict that records the map parameters of a run for its receipt.

    ``spec`` is one map specification or a list of them, recorded by their ``describe`` methods;
    ``exact_model`` adds the path and SHA-256 of the file with the exact entries of A.
    """
    specs = spec if isinstance(spec, (list, tuple)) else [spec]
    record = dict(maps=[s.describe() for s in specs])
    if exact_model is not None:
        record.update(exact_model_path="inputs/saved/model/exact_model.json",
                      exact_model_sha256=exact_model.source_sha256)
    return record
