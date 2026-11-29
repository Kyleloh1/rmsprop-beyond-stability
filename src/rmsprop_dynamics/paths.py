"""Project path discovery.

Every workflow builds its file locations from the ``ProjectPaths`` of ``setup_project_paths``;
no path is relative to the working directory and none is hard-coded.
"""

from dataclasses import dataclass
from pathlib import Path

from .errors import require


@dataclass(frozen=True)
class ProjectPaths:
    """Folders of the repository used by the workflows."""

    root: Path  # repository root, containing reproduce.py
    src: Path
    scripts: Path  # one script per figure, table or shared computation, in WORKFLOW_GROUPS folders
    inputs: Path
    frozen: Path  # inputs/frozen
    reference: Path  # the paper's figures, and in printed_values/ the numbers each script is checked against
    outputs: Path  # generated, git-ignored
    docs: Path
    tests: Path


def setup_project_paths(root=None):
    """Return the ``ProjectPaths`` of the repository at ``root`` (None: the one holding this file).

    ``outputs`` is created if missing; every other folder must exist.
    """
    if root is None:
        root = Path(__file__).resolve().parents[2]
    root = Path(root).resolve()
    require((root / "reproduce.py").is_file(), "rmsprop_dynamics:paths:NotRepositoryRoot",
            f"{root} does not contain reproduce.py")
    paths = ProjectPaths(
        root=root,
        src=root / "src" / "rmsprop_dynamics",
        scripts=root / "scripts",
        inputs=root / "inputs",
        frozen=root / "inputs" / "frozen",
        reference=root / "reference",
        outputs=root / "outputs",
        docs=root / "docs",
        tests=root / "tests",
    )
    for name in ("src", "scripts", "frozen", "reference", "docs"):
        folder = getattr(paths, name)
        require(folder.is_dir(), "rmsprop_dynamics:paths:MissingFolder", f"missing folder {folder}")
    paths.outputs.mkdir(exist_ok=True)
    return paths


WORKFLOW_GROUPS = ("period_two", "circles_and_tori", "routes_to_chaos", "surveys", "extensions", "adam")


def workflow_files(paths):
    """Every script ``scripts/<group>/<id>.py``, groups in ``WORKFLOW_GROUPS`` order and names sorted within each."""
    files = []
    for group in WORKFLOW_GROUPS:
        files += sorted((paths.scripts / group).glob("*.py"))
    return files


def script_file(paths, workflow_id):
    """The script ``scripts/<group>/<workflow_id>.py``; there must be exactly one."""
    matches = [f for f in workflow_files(paths) if f.stem == workflow_id]
    require(len(matches) == 1, "rmsprop_dynamics:paths:UnknownWorkflow",
            f"script {workflow_id!r}: {len(matches)} files")
    return matches[0]


def printed_values_file(paths, workflow_id):
    """Path ``reference/printed_values/<workflow_id>.json`` of a script's printed values (it need not exist)."""
    return paths.reference / "printed_values" / f"{workflow_id}.json"
