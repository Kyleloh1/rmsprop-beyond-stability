"""Guards against silent mistakes: mismatched 1-beta, vacuous checks, stale receipts, platform hashes."""

import types

import numpy as np
import pytest

from rmsprop_dynamics import verification
from rmsprop_dynamics.circles.cocycle import NormalRateTrialsResult
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.io.manifest import sha256_file, write_manifest
from rmsprop_dynamics.model.adam import AdamMapSpec
from rmsprop_dynamics.model.maps import rmsprop_step_original
from rmsprop_dynamics.context import package_source_hashes, receipt_is_current, tree_digest

A = np.diag([1.0, 2.0, 3.0])


def test_original_step_rejects_beta_without_matching_one_minus_beta():
    """Changing beta alone is rejected; with a matching 1 - beta the step uses it."""
    with pytest.raises(RmspropError):
        rmsprop_step_original(np.ones(3), np.zeros(3), 0.1, A, beta=0.9)
    _, v = rmsprop_step_original(np.array([1.0, 0, 0]), np.zeros(3), 0.1, np.eye(3), beta=0.9, one_minus_beta=0.1)
    assert v[0] == pytest.approx(0.1)


def test_adam_spec_rejects_beta2_without_matching_one_minus_beta2():
    """Changing beta2 alone is rejected; with a matching 1 - beta2 it is accepted."""
    with pytest.raises(RmspropError):
        AdamMapSpec(a=A, beta2=0.9)
    AdamMapSpec(a=A, beta2=0.9, one_minus_beta2=1.0 - 0.9)


def test_all_counts_is_false_without_trials():
    """``all_counts`` is false, not true, when there are no trials."""
    empty = types.SimpleNamespace(sign_counts=())
    assert not NormalRateTrialsResult.all_counts(empty, dict(positive=0, negative=5))


def test_hash_mismatch_is_a_warning_on_another_platform(monkeypatch):
    """A bitwise mismatch fails on the reference platform and is a warning on any other."""
    assert verification.check_bitwise("k", "a", "b", "s").status == (
        "fail" if (verification.platform.system(), verification.platform.machine())
        == verification.REFERENCE_PLATFORM else "warn")
    monkeypatch.setattr(verification.platform, "system", lambda: "Linux")
    monkeypatch.setattr(verification.platform, "machine", lambda: "x86_64")
    check = verification.check_bitwise("k", "a", "b", "s")
    assert check.status == "warn" and "Linux x86_64" in check.note
    assert verification.check_bitwise("k", "a", "a", "s").status == "pass"


def test_receipt_goes_stale_when_an_input_or_output_changes(tmp_path):
    """A receipt is current until an input file changes or an output file disappears."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("x = 1\n")
    script = tmp_path / "script.py"
    script.write_text("y = 2\n")
    data = tmp_path / "input.json"
    data.write_text('{"value": 1}')
    out = tmp_path / "out"
    out.mkdir()
    (out / "result.txt").write_text("result")
    write_manifest(out)
    paths = types.SimpleNamespace(root=tmp_path, src=tmp_path / "src")
    receipt = dict(package_tree_sha256=tree_digest(package_source_hashes(paths)), script_sha256=sha256_file(script),
                   inputs=[dict(path="input.json", sha256=sha256_file(data))])
    assert receipt_is_current(paths, receipt, script, out) == (True, "current")
    data.write_text('{"value": 99}')
    assert not receipt_is_current(paths, receipt, script, out)[0]
    data.write_text('{"value": 1}')
    (out / "result.txt").unlink()
    assert not receipt_is_current(paths, receipt, script, out)[0]
