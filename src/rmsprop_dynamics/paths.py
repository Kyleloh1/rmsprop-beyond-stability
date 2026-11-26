"""Project path discovery (the Python analog of setupProjectPaths.m).

Every workflow builds its file locations from the ``ProjectPaths`` returned by
``setup_project_paths``; no path is relative to the current working directory
and no absolute path is hard-coded.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from .errors import require


@dataclass(frozen=True)
class ProjectPaths:
    """Locations used by the workflows.

    Fields
    ------
    root        repository root (contains reproduce.py)
    src         src/rmsprop_dynamics
    scripts     scripts/ (one script per figure, table or shared computation,
                in folders by the part of the paper; see WORKFLOW_GROUPS)
    inputs      inputs/ (frozen inputs live in inputs/frozen)
    frozen      inputs/frozen
    reference   reference/ (the paper's figures, and in printed_values/ the
                printed numbers each script is checked against)
    outputs     outputs/ (generated; git-ignored)
    docs        docs/
    tests       tests/
    legacy_root optional path to the original RMSProp-Dynamics project; used
                only by optional comparisons, never required. Taken from the
                environment variable RMSPROP_LEGACY_ROOT when set.
    """

    root: Path
    src: Path
    scripts: Path
    inputs: Path
    frozen: Path
    reference: Path
    outputs: Path
    docs: Path
    tests: Path
    legacy_root: object = None


def setup_project_paths(root=None):
    """Return the ``ProjectPaths`` of this repository.

    Inputs
    ------
    root : path-like or None
        Repository root. ``None`` locates it from this file
        (``src/rmsprop_dynamics/paths.py`` -> two levels up from ``src``).

    Outputs
    -------
    ProjectPaths
        All folders listed in the class docstring. ``outputs`` is created if
        missing; every other folder must already exist.
    """
    if root is None:
        root = Path(__file__).resolve().parents[2]
    root = Path(root).resolve()
    require((root / "reproduce.py").is_file(), "rmsprop_dynamics:paths:NotRepositoryRoot",
            f"{root} does not contain reproduce.py")
    legacy = os.environ.get("RMSPROP_LEGACY_ROOT")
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
        legacy_root=Path(legacy) if legacy else None,
    )
    for name in ("src", "scripts", "frozen", "reference", "docs"):
        folder = getattr(paths, name)
        require(folder.is_dir(), "rmsprop_dynamics:paths:MissingFolder", f"missing folder {folder}")
    paths.outputs.mkdir(exist_ok=True)
    return paths


WORKFLOW_GROUPS = ("period_two", "circles_and_tori", "routes_to_chaos", "surveys", "extensions", "adam")


def workflow_files(paths):
    """Every script of the repository, folder by folder.

    Inputs
    ------
    paths : ProjectPaths

    Outputs
    -------
    list of Path
        ``scripts/<group>/<id>.py`` for the groups in ``WORKFLOW_GROUPS``
        order, sorted by name within each group.
    """
    files = []
    for group in WORKFLOW_GROUPS:
        files += sorted((paths.scripts / group).glob("*.py"))
    return files


def script_file(paths, workflow_id):
    """The script of ``workflow_id``.

    Inputs
    ------
    paths : ProjectPaths;  workflow_id : str

    Outputs
    -------
    Path ``scripts/<group>/<workflow_id>.py``; an error is raised if there is
    none or more than one.
    """
    matches = [f for f in workflow_files(paths) if f.stem == workflow_id]
    require(len(matches) == 1, "rmsprop_dynamics:paths:UnknownWorkflow",
            f"script {workflow_id!r}: {len(matches)} files")
    return matches[0]


def printed_values_file(paths, workflow_id):
    """The printed values a script is checked against.

    Inputs
    ------
    paths : ProjectPaths;  workflow_id : str

    Outputs
    -------
    Path ``reference/printed_values/<workflow_id>.json`` (it need not exist).
    """
    return paths.reference / "printed_values" / f"{workflow_id}.json"
