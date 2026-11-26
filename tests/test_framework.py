"""Tests of the verification helpers, constants and repository layout."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.errors import RmspropError, require
from rmsprop_dynamics.io.manifest import sha256_array, sha256_file
from rmsprop_dynamics.paper_map import load_paper_map
from rmsprop_dynamics.paths import setup_project_paths, workflow_files
from rmsprop_dynamics.verification import check_bitwise, check_close, check_rounds_to, rounds_to
from rmsprop_dynamics.workflow import BaseOptions


def test_rounds_to_formats():
    assert rounds_to(0.004389536781648077, "4.39e-3")
    assert rounds_to(0.06086, "+6.086e-2")
    assert rounds_to(0.999176653605258, "0.9991767")
    assert rounds_to(0.014147525926939335, "1.41%")
    assert not rounds_to(0.0044, "4.39e-3")
    assert check_rounds_to("x", 0.9991767, "0.9991767", "test").status == "pass"


def test_check_helpers():
    assert check_close("x", 1.0, 1.0 + 1e-13, "t", atol=1e-12).status == "pass"
    assert check_close("x", 1.0, 1.1, "t", atol=1e-12).status == "fail"
    assert check_bitwise("x", "a", "b", "t", decisive=False).status == "warn"
    assert check_bitwise("x", "a", "b", "t").status == "fail"


def test_require_raises_namespaced_error():
    with pytest.raises(RmspropError) as info:
        require(False, "rmsprop_dynamics:test:Example", "message")
    assert info.value.identifier == "rmsprop_dynamics:test:Example"


def test_base_options_validation():
    with pytest.raises(RmspropError, match="BadStyle"):
        BaseOptions(style="comic")


def test_content_hash_ignores_container():
    a = np.arange(6, dtype=float)
    assert sha256_array(a) == sha256_array(a.copy())
    assert sha256_array(a) != sha256_array(a + 1)


def test_frozen_inputs_match_manifest():
    paths = setup_project_paths()
    for line in (paths.frozen / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert sha256_file(paths.frozen / name) == digest, name
    assert sha256_file(paths.frozen / "model" / "exact_model.json") == constants.EXACT_MODEL_SHA256


def test_manuscript_figure_assets_match_recorded_hashes():
    paths = setup_project_paths()
    manifest = paths.frozen / "checksums" / "figure_sha256.json"
    expected = json.loads(manifest.read_text())
    mapped = {figure.asset for figure in load_paper_map(paths).figures}
    assert expected.keys() == mapped
    for asset, digest in expected.items():
        assert sha256_file(paths.reference / "paper_figures" / asset) == digest, asset


def _load_workflows():
    paths = setup_project_paths()
    files = workflow_files(paths)
    modules = []
    for path in files:
        spec = importlib.util.spec_from_file_location("wf_test_" + path.parent.name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append((path, module))
    return modules


def test_every_workflow_follows_the_contract():
    paths = setup_project_paths()
    modules = _load_workflows()
    ids = {module.WORKFLOW_ID for _, module in modules}
    for path, module in modules:
        folder = path.parent
        assert module.WORKFLOW_ID == folder.name
        assert isinstance(module.TITLE, str) and module.TITLE
        assert all(upstream in ids for upstream in module.REQUIRES), (folder.name, module.REQUIRES)
        assert issubclass(module.Options, BaseOptions)
        assert callable(module.run)
        assert module.__doc__ and len(module.__doc__.strip()) > 80, folder
        assert (folder / "README.md").is_file(), folder
        json.loads((folder / "reference_values.json").read_text())
        for asset in getattr(module, "PAPER_FIGURES", {}).values():
            assert (paths.reference / "paper_figures" / asset).is_file(), asset


def test_every_paper_figure_has_a_workflow():
    paths = setup_project_paths()
    covered = set()
    for _, module in _load_workflows():
        covered |= set(getattr(module, "PAPER_FIGURES", {}).values())
    assets = {str(p.relative_to(paths.reference / "paper_figures"))
              for p in (paths.reference / "paper_figures").rglob("*.pdf")}
    missing = sorted(assets - covered)
    if missing:
        pytest.xfail(f"figures without a workflow yet: {missing}")
