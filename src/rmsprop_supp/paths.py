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
    src         src/rmsprop_supp
    workflows   workflows/ (one folder per computation, grouped as
                shared/, rmsprop/, survey/, adam/ and extras/)
    shared      workflows/shared, the computations used by several figures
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
    shared: Path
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
        (``src/rmsprop_supp/paths.py`` -> two levels up from ``src``).

    Outputs
    -------
    ProjectPaths
        All folders listed in the class docstring. ``outputs`` is created if
        missing; every other folder must already exist.
    """
    if root is None:
        root = Path(__file__).resolve().parents[2]
    root = Path(root).resolve()
    require((root / "reproduce.py").is_file(), "rmsprop_supp:paths:NotRepositoryRoot",
            f"{root} does not contain reproduce.py")
    legacy = os.environ.get("RMSPROP_LEGACY_ROOT")
    paths = ProjectPaths(
        root=root,
        src=root / "src" / "rmsprop_supp",
        workflows=root / "workflows",
        shared=root / "workflows" / "shared",
        inputs=root / "inputs",
        frozen=root / "inputs" / "frozen",
        reference=root / "reference",
        outputs=root / "outputs",
        docs=root / "docs",
        tests=root / "tests",
        legacy_root=Path(legacy) if legacy else None,
    )
    for name in ("src", "workflows", "shared", "frozen", "reference", "docs"):
        folder = getattr(paths, name)
        require(folder.is_dir(), "rmsprop_supp:paths:MissingFolder", f"missing folder {folder}")
    paths.outputs.mkdir(exist_ok=True)
    return paths


WORKFLOW_GROUPS = ("shared", "rmsprop", "survey", "adam", "extras")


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
    require(len(matches) == 1, "rmsprop_supp:paths:UnknownWorkflow",
            f"workflow {workflow_id!r}: {len(matches)} folders")
    return matches[0]
