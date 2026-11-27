"""Shared test setup."""

import os

# Headless rendering: EGL works on this machine without a display.
os.environ.setdefault("MUJOCO_GL", "egl")

import pytest  # noqa: E402

from harvest.orchard import RowConfig, generate_row  # noqa: E402
from harvest.scene import build_scene  # noqa: E402


@pytest.fixture(scope="session")
def row():
    return generate_row(RowConfig(), seed=1)


@pytest.fixture(scope="session")
def scene(row):
    """Two arms beside a typical row."""
    return build_scene(row)


@pytest.fixture(scope="session")
def bare_scene():
    """Two arms and the vehicle, no row."""
    return build_scene(None)
