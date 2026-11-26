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
    workflows   workflows/ (one folder per computation, grouped by the
                part of the paper they belong to; see WORKFLOW_GROUPS)
    inputs      inputs/ (frozen inputs live in inputs/frozen)
    frozen      inputs/frozen
    reference   reference/ (paper figures, legacy artifact summaries)
    outputs     outputs/ (generated; git-ignored)
    docs        docs/
    tests       tests/
    legacy_root optional path to the original RMSProp-Dynamics project; used
                only by optional comparisons, never required. Taken from the
                environment variable RMSPROP_LEGACY_ROOT when set.
    """

    root: Path
    src: Path
    workflows: Path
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
        workflows=root / "workflows",
        inputs=root / "inputs",
        frozen=root / "inputs" / "frozen",
        reference=root / "reference",
        outputs=root / "outputs",
        docs=root / "docs",
        tests=root / "tests",
        legacy_root=Path(legacy) if legacy else None,
    )
    for name in ("src", "workflows", "frozen", "reference", "docs"):
        folder = getattr(paths, name)
        require(folder.is_dir(), "rmsprop_dynamics:paths:MissingFolder", f"missing folder {folder}")
    paths.outputs.mkdir(exist_ok=True)
    return paths


WORKFLOW_GROUPS = ("period_two", "circles_and_tori", "routes_to_chaos", "surveys", "extensions", "adam")


def workflow_files(paths):
    """Every ``workflow.py`` of the repository, group by group.

    Inputs
    ------
    paths : ProjectPaths

    Outputs
    -------
    list of Path
        ``workflows/<group>/<id>/workflow.py`` for the groups in
        ``WORKFLOW_GROUPS`` order, sorted by id within each group.
    """
    files = []
    for group in WORKFLOW_GROUPS:
        files += sorted((paths.workflows / group).glob("*/workflow.py"))
    return files


def workflow_folder(paths, workflow_id):
    """Folder ``workflows/<group>/<workflow_id>`` of one workflow.

    Inputs
    ------
    paths : ProjectPaths
    workflow_id : str

    Outputs
    -------
    Path
        The unique folder with that name; an error is raised if there is none
        or more than one.
    """
    matches = [f.parent for f in workflow_files(paths) if f.parent.name == workflow_id]
    require(len(matches) == 1, "rmsprop_dynamics:paths:UnknownWorkflow",
            f"workflow {workflow_id!r}: {len(matches)} folders")
    return matches[0]


def workflow_folder(paths, workflow_id):
    """Folder of the workflow ``workflow_id``.

    Inputs
    ------
    paths : ProjectPaths;  workflow_id : str

    Outputs
    -------
    Path ``workflows/<group>/<workflow_id>``. Raises RmspropError when the
    workflow does not exist.
    """
    matches = [paths.workflows / group / workflow_id for group in WORKFLOW_GROUPS
               if (paths.workflows / group / workflow_id / "workflow.py").is_file()]
    require(len(matches) == 1, "rmsprop_dynamics:paths:UnknownWorkflow", f"workflow {workflow_id!r}")
    return matches[0]
