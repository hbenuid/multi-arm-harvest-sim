"""Locations of files the code needs, resolved from the repository root."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets"
UR5E_DIR = ASSETS_DIR / "universal_robots_ur5e"
UR5E_XML = UR5E_DIR / "ur5e.xml"
UR5E_SCENE_XML = UR5E_DIR / "scene.xml"
RESULTS_DIR = REPO_ROOT / "results"
