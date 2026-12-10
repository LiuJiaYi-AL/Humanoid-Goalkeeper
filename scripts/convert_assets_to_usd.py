#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert goalkeeper G1 / ball URDFs to USD via Isaac Lab's UrdfConverter.

Usage (with lab_gk / Isaac Sim env activated):

    python scripts/convert_assets_to_usd.py

Outputs:
    source/goalkeeper/data/assets/g1/g1_29.usd
    source/goalkeeper/data/assets/ball/ball.usd
"""

from __future__ import annotations

from pathlib import Path

from isaaclab.app import AppLauncher

# Launch Kit headless before importing converter (needs Isaac Sim).
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

from goalkeeper.assets.paths import (  # noqa: E402
    BALL_URDF_PATH,
    BALL_USD_DIR,
    G1_URDF_PATH,
    G1_USD_DIR,
)


def convert_urdf(asset_path: Path, usd_dir: Path, usd_file_name: str, fix_base: bool) -> Path:
    usd_dir.mkdir(parents=True, exist_ok=True)
    cfg = UrdfConverterCfg(
        asset_path=str(asset_path),
        usd_dir=str(usd_dir),
        usd_file_name=usd_file_name,
        fix_base=fix_base,
        force_usd_conversion=True,
        merge_fixed_joints=False,
        collider_type="convex_hull",
        self_collision=not fix_base,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        )
        if not fix_base
        else None,
    )
    converter = UrdfConverter(cfg)
    out = Path(converter.usd_path)
    print(f"[INFO] Converted {asset_path} -> {out}")
    return out


def main():
    if not G1_URDF_PATH.is_file():
        raise FileNotFoundError(f"Missing G1 URDF: {G1_URDF_PATH}")
    if not BALL_URDF_PATH.is_file():
        raise FileNotFoundError(f"Missing ball URDF: {BALL_URDF_PATH}")

    convert_urdf(G1_URDF_PATH, G1_USD_DIR, "g1_29.usd", fix_base=False)
    convert_urdf(BALL_URDF_PATH, BALL_USD_DIR, "ball.usd", fix_base=False)
    print("[INFO] Asset conversion complete.")


if __name__ == "__main__":
    import traceback
    try:
        main()
    except BaseException:
        traceback.print_exc()
    finally:
        try:
            simulation_app.close()
        except BaseException:
            traceback.print_exc()
