"""paper_map.toml agrees with the scripts and the submitted figure files.

* Every figure in the map has its submitted file in reference/paper_figures,
  and every file there is in the map.
* Every script named in the map exists.
* A figure's output name is one of its script's PAPER_FIGURES, and every
  script's default options draw it in the paper's style.
"""

import importlib.util

from rmsprop_dynamics.paper_map import load_paper_map
from rmsprop_dynamics.paths import setup_project_paths, script_files

PATHS = setup_project_paths()
MAP = load_paper_map(PATHS)


def _modules():
    """Import every script and return {SCRIPT_ID: module}."""
    modules = {}
    for path in script_files(PATHS):
        spec = importlib.util.spec_from_file_location("script_map_" + path.parent.name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[module.SCRIPT_ID] = module
    return modules


MODULES = _modules()


def test_assets_and_map_agree():
    """The figure files on disk are exactly those of the map."""
    reference = PATHS.reference / "paper_figures"
    on_disk = {str(p.relative_to(reference)) for p in reference.rglob("*.pdf")}
    in_map = {f.asset for f in MAP.figures}
    assert in_map == on_disk, (sorted(in_map - on_disk), sorted(on_disk - in_map))


def test_every_mapped_script_exists():
    """Every script named in the map exists."""
    missing = [w for w in MAP.script_ids() if w not in MODULES]
    assert not missing, f"Mapped scripts are missing: {missing}"


def test_figure_outputs_are_declared():
    """Each figure of the map is declared in the PAPER_FIGURES of its script, with the same paper file."""
    for figure in MAP.figures:
        module = MODULES.get(figure.script)
        if module is None:
            continue
        assert figure.output in module.PAPER_FIGURES, (figure.number, figure.script, figure.output)
        assert module.PAPER_FIGURES[figure.output] == figure.asset, (figure.number, figure.asset)


def test_default_options_are_the_paper_style():
    """Every script that draws a paper figure uses the paper's style and page width by default."""
    for script_id, module in MODULES.items():
        options = module.Options()
        if any(f.script == script_id for f in MAP.figures):
            assert options.style == "paper" and options.design_width_pt > 0, script_id
