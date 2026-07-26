# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolved filesystem paths for goalkeeper robot / ball assets."""

from __future__ import annotations

from pathlib import Path

# source/goalkeeper/goalkeeper/assets/paths.py -> Humanoid-Goalkeeper
REPO_ROOT = Path(__file__).resolve().parents[4]
EXTENSION_ROOT = Path(__file__).resolve().parents[2]  # source/goalkeeper

# Source URDFs (Isaac Gym era assets in this repo)
G1_URDF_PATH = REPO_ROOT / "legged_gym" / "resources" / "robots" / "g1" / "urdf" / "g1_29.urdf"
BALL_URDF_PATH = REPO_ROOT / "legged_gym" / "resources" / "gymassets" / "urdf" / "ball.urdf"

# Converted / generated USD cache (written by scripts/convert_assets_to_usd.py).
# Isaac Lab UrdfConverter writes layered assets as <usd_dir>/<name>/<name>.usda.
G1_USD_DIR = EXTENSION_ROOT / "data" / "assets" / "g1"
G1_USD_PATH = G1_USD_DIR / "g1_29" / "g1_29.usda"
BALL_USD_DIR = EXTENSION_ROOT / "data" / "assets" / "ball"
BALL_USD_PATH = BALL_USD_DIR / "ball" / "ball.usda"
