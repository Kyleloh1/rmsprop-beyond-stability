"""Project path discovery.

Every script builds its file locations from the ``ProjectPaths`` of ``setup_project_paths``;
no path is relative to the working directory and none is hard-coded.
"""

from dataclasses import dataclass
from pathlib import Path

from .errors import require


@dataclass(frozen=True)
class ProjectPaths:
    """The folders of the repository used by the scripts, as absolute paths."""

    root: Path  # repository root, containing reproduce.py
    src: Path
    scripts: Path  # one script per figure, table or shared computation, in SCRIPT_GROUPS folders
    inputs: Path
    saved: Path  # inputs/saved
    reference: Path  # the paper's figures, and in printed_values/ the numbers each script is checked against
    outputs: Path  # generated, git-ignored
    docs: Path
    tests: Path


def setup_project_paths(root=None):
    """Return the ``ProjectPaths`` of the repository at ``root`` (None: the one holding this file).

    ``outputs`` is created if missing; src, scripts, inputs/saved, reference and docs must exist.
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
        saved=root / "inputs" / "saved",
        reference=root / "reference",
        outputs=root / "outputs",
        docs=root / "docs",
        tests=root / "tests",
    )
    for name in ("src", "scripts", "saved", "reference", "docs"):
        folder = getattr(paths, name)
        require(folder.is_dir(), "rmsprop_dynamics:paths:MissingFolder", f"missing folder {folder}")
    paths.outputs.mkdir(exist_ok=True)
    return paths


SCRIPT_GROUPS = ("period_two", "circles_and_tori", "routes_to_chaos", "surveys", "extensions", "adam")


def script_files(paths):
    """Return the paths of all scripts ``scripts/<group>/<id>.py``.

    The groups are in the order of ``SCRIPT_GROUPS``, and the names are sorted within each.
    """
    files = []
    for group in SCRIPT_GROUPS:
        files += sorted((paths.scripts / group).glob("*.py"))
    return files


def script_file(paths, script_id):
    """Return the path of the script ``scripts/<group>/<script_id>.py``; exactly one such file must exist."""
    matches = [f for f in script_files(paths) if f.stem == script_id]
    require(len(matches) == 1, "rmsprop_dynamics:paths:UnknownScript",
            f"script {script_id!r}: {len(matches)} files")
    return matches[0]


def printed_values_file(paths, script_id):
    """Return the path ``reference/printed_values/<script_id>.json``; the file need not exist.

    It holds the numbers printed in the paper that the script is checked against.
    """
    return paths.reference / "printed_values" / f"{script_id}.json"
