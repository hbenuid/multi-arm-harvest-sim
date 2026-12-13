"""
Locations of files the code needs, resolved from the repository root.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / 'assets'
UR5E_DIR = ASSETS_DIR / 'universal_robots_ur5e'
UR5E_XML = UR5E_DIR / 'ur5e.xml'
UR5E_SCENE_XML = UR5E_DIR / 'scene.xml'
# An experiment run from a frozen copy of the code (scripts/run_experiment.py --snapshot)
# still writes to the main checkout's results/.
RESULTS_DIR = Path(os.environ.get('HARVEST_RESULTS_DIR', REPO_ROOT / 'results'))
