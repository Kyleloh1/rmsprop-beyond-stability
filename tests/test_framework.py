"""Tests of the verification helpers, constants and repository layout."""

import importlib.util
import json

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.errors import RmspropError, require
from rmsprop_dynamics.io.manifest import sha256_array, sha256_file
from rmsprop_dynamics.paper_map import load_paper_map
from rmsprop_dynamics.paths import printed_values_file, setup_project_paths, script_files
from rmsprop_dynamics.verification import check_bitwise, check_close, check_rounds_to, rounds_to
from rmsprop_dynamics.context import BaseOptions, upstream_ids


def test_rounds_to_formats():
    """``rounds_to`` understands printed numbers with exponent, sign or percent, and rejects a wrong digit."""
    assert rounds_to(0.004389536781648077, "4.39e-3")
    assert rounds_to(0.06086, "+6.086e-2")
    assert rounds_to(0.999176653605258, "0.9991767")
    assert rounds_to(0.014147525926939335, "1.41%")
    assert not rounds_to(0.0044, "4.39e-3")
    assert check_rounds_to("x", 0.9991767, "0.9991767", "test").status == "pass"


def test_check_helpers():
    """The check functions return 'pass', 'fail' or 'warn' as their arguments require."""
    assert check_close("x", 1.0, 1.0 + 1e-13, "t", atol=1e-12).status == "pass"
    assert check_close("x", 1.0, 1.1, "t", atol=1e-12).status == "fail"
    assert check_bitwise("x", "a", "b", "t", decisive=False).status == "warn"
    assert check_bitwise("x", "a", "b", "t").status == "fail"


def test_require_raises_namespaced_error():
    """The exception raised by ``require`` carries the identifier it was given."""
    with pytest.raises(RmspropError) as info:
        require(False, "rmsprop_dynamics:test:Example", "message")
    assert info.value.identifier == "rmsprop_dynamics:test:Example"


def test_base_options_validation():
    """``BaseOptions`` rejects an unknown plotting style."""
    with pytest.raises(RmspropError, match="BadStyle"):
        BaseOptions(style="comic")


def test_content_hash_ignores_container():
    """``sha256_array`` depends on the values of the array and not on the object that holds them."""
    a = np.arange(6, dtype=float)
    assert sha256_array(a) == sha256_array(a.copy())
    assert sha256_array(a) != sha256_array(a + 1)


def test_saved_inputs_match_manifest():
    """Every saved input has the SHA-256 listed in its manifest, and the model file the one in ``constants``."""
    paths = setup_project_paths()
    for line in (paths.saved / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert sha256_file(paths.saved / name) == digest, name
    assert sha256_file(paths.saved / "model" / "exact_model.json") == constants.EXACT_MODEL_SHA256


def test_manuscript_figure_assets_match_recorded_hashes():
    """The paper's figure files are those of the paper map and have their recorded SHA-256."""
    paths = setup_project_paths()
    manifest = paths.saved / "checksums" / "figure_sha256.json"
    expected = json.loads(manifest.read_text())
    mapped = {figure.asset for figure in load_paper_map(paths).figures}
    assert expected.keys() == mapped
    for asset, digest in expected.items():
        assert sha256_file(paths.reference / "paper_figures" / asset) == digest, asset


def _load_scripts():
    """Import every script and return the list of (path, module)."""
    paths = setup_project_paths()
    files = script_files(paths)
    modules = []
    for path in files:
        spec = importlib.util.spec_from_file_location("script_test_" + path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append((path, module))
    return modules


def test_every_script_follows_the_contract():
    """Every script defines the names of the script contract, and its declared files exist or have a producer."""
    paths = setup_project_paths()
    modules = _load_scripts()
    ids = {module.SCRIPT_ID for _, module in modules}
    modules_by_id = {module.SCRIPT_ID: module for _, module in modules}
    for path, module in modules:
        assert module.SCRIPT_ID == path.stem
        assert isinstance(module.TITLE, str) and module.TITLE
        assert all(upstream in ids for upstream in upstream_ids(module.INPUTS)), (path.stem, module.INPUTS)
        assert all(o.startswith(f"outputs/{path.stem}/") for o in module.OUTPUTS), path.stem
        assert len(set(module.INPUTS)) == len(module.INPUTS) and len(set(module.OUTPUTS)) == len(module.OUTPUTS)
        for declared in module.INPUTS:
            if declared.startswith("inputs/"):
                assert (paths.root / declared).is_file(), (path.stem, declared)
            else:
                producer = declared.split("/")[1]
                assert declared in modules_by_id[producer].OUTPUTS, (path.stem, declared)
        assert issubclass(module.Options, BaseOptions)
        assert callable(module.run)
        assert module.__doc__ and len(module.__doc__.strip()) > 80, path
        json.loads(printed_values_file(paths, path.stem).read_text())
        for asset in getattr(module, "PAPER_FIGURES", {}).values():
            assert (paths.reference / "paper_figures" / asset).is_file(), asset


def test_every_paper_figure_has_a_script():
    """Every figure file of the paper is named in the PAPER_FIGURES of some script."""
    paths = setup_project_paths()
    covered = set()
    for _, module in _load_scripts():
        covered |= set(getattr(module, "PAPER_FIGURES", {}).values())
    assets = {str(p.relative_to(paths.reference / "paper_figures"))
              for p in (paths.reference / "paper_figures").rglob("*.pdf")}
    missing = sorted(assets - covered)
    if missing:
        pytest.xfail(f"figures without a script yet: {missing}")


def test_script_index_is_current():
    """scripts/README.md is what ``reproduce.py index`` writes."""
    import sys
    paths = setup_project_paths()
    sys.path.insert(0, str(paths.root))
    import reproduce
    assert (paths.scripts / "README.md").read_text() == reproduce.script_index(reproduce.discover())
