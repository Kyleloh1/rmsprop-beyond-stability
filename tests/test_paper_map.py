"""paper_map.toml agrees with the workflows and the submitted figure files.

* Every figure in the map has its submitted file in reference/paper_figures,
  and every file there is in the map.
* Every workflow named in the map exists.
* A figure's output name is one of its workflow's PAPER_FIGURES, and every
  workflow's PAPER_OPTIONS are valid options.
"""

import importlib.util

from rmsprop_dynamics.paper_map import load_paper_map
from rmsprop_dynamics.paths import setup_project_paths, workflow_files

PATHS = setup_project_paths()
MAP = load_paper_map(PATHS)


def _modules():
    modules = {}
    for path in workflow_files(PATHS):
        spec = importlib.util.spec_from_file_location("wf_map_" + path.parent.name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[module.WORKFLOW_ID] = module
    return modules


MODULES = _modules()


def test_assets_and_map_agree():
    reference = PATHS.reference / "paper_figures"
    on_disk = {str(p.relative_to(reference)) for p in reference.rglob("*.pdf")}
    in_map = {f.asset for f in MAP.figures}
    assert in_map == on_disk, (sorted(in_map - on_disk), sorted(on_disk - in_map))


def test_every_mapped_workflow_exists():
    missing = [w for w in MAP.workflow_ids() if w not in MODULES]
    assert not missing, f"Mapped workflows are missing: {missing}"


def test_figure_outputs_are_declared():
    for figure in MAP.figures:
        module = MODULES.get(figure.workflow)
        if module is None:
            continue
        assert figure.output in module.PAPER_FIGURES, (figure.number, figure.workflow, figure.output)
        assert module.PAPER_FIGURES[figure.output] == figure.asset, (figure.number, figure.asset)


def test_paper_options_are_valid():
    for workflow_id, module in MODULES.items():
        options = module.Options(**getattr(module, "PAPER_OPTIONS", {}))
        if any(f.workflow == workflow_id for f in MAP.figures):
            assert options.style == "paper" and options.design_width_pt > 0, workflow_id
