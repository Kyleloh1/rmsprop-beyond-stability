"""Shared test settings: tests marked ``reference_platform`` compare with bits saved on macOS arm64."""

import platform

import pytest

from rmsprop_dynamics.verification import REFERENCE_PLATFORM


def pytest_collection_modifyitems(config, items):
    """Skip ``reference_platform`` tests elsewhere, where the system math library may change the last bits."""
    if (platform.system(), platform.machine()) == REFERENCE_PLATFORM:
        return
    skip = pytest.mark.skip(reason=f"compares with bits saved on {' '.join(REFERENCE_PLATFORM)}")
    for item in items:
        if "reference_platform" in item.keywords:
            item.add_marker(skip)
