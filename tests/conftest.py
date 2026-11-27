"""Shared test setup."""

import os

# Headless rendering: EGL works on this machine without a display.
os.environ.setdefault("MUJOCO_GL", "egl")
