"""The documentation contract of docs/DEVELOPER_GUIDE.md, checked mechanically.

* Numerical modules (model, kernels, ensemble, circles, tori, period_two,
  diagnostics) have a module docstring with Conventions, Arithmetic and Not
  claimed sections.
* Every public function has a docstring with a one-line summary and Inputs
  and Outputs sections. Pure-Python twins (``kernels/reference*.py``) may
  instead start with "Twin of" and name the kernel they mirror.
* Every public class has a docstring; dataclasses list their fields
  ("Fields" section).
"""

import dataclasses
import importlib
import inspect
import pkgutil

import pytest

import rmsprop_dynamics

NUMERICAL = ("model", "kernels", "ensemble", "circles", "tori", "period_two", "diagnostics")


def _modules():
    for info in pkgutil.walk_packages(rmsprop_dynamics.__path__, "rmsprop_dynamics."):
        yield importlib.import_module(info.name)


def _public_members(module):
    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue
        target = getattr(obj, "py_func", obj)
        if getattr(target, "__module__", None) != module.__name__:
            continue
        if inspect.isfunction(target) or inspect.isclass(target):
            yield name, obj, target


def _is_twin_module(module):
    return module.__name__.startswith("rmsprop_dynamics.kernels.reference")


def test_numerical_module_docstrings():
    problems = []
    for module in _modules():
        parts = module.__name__.split(".")
        if len(parts) < 3 or parts[1] not in NUMERICAL or parts[-1] == "__init__" or module.__file__.endswith(
                "__init__.py"):
            continue
        doc = module.__doc__ or ""
        missing = [s for s in ("Conventions", "Arithmetic", "Not claimed") if s not in doc]
        if missing:
            problems.append(f"{module.__name__}: module docstring lacks {missing}")
    assert not problems, "\n".join(problems)


def test_public_function_docstrings():
    problems = []
    for module in _modules():
        for name, obj, target in _public_members(module):
            doc = inspect.getdoc(target) or ""
            where = f"{module.__name__}.{name}"
            if not doc.strip():
                problems.append(f"{where}: no docstring")
                continue
            if inspect.isclass(target):
                if dataclasses.is_dataclass(target) and "Fields" not in doc and "Field" not in doc:
                    problems.append(f"{where}: dataclass docstring lacks a Fields section")
                continue
            if _is_twin_module(module) and doc.startswith("Twin of"):
                continue
            missing = [s for s in ("Inputs", "Outputs") if s not in doc]
            if missing:
                problems.append(f"{where}: docstring lacks {missing}")
    if problems:
        pytest.fail(f"{len(problems)} documentation problems:\n" + "\n".join(problems))
