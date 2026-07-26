# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Soccer ball RigidObjectCfg for the goalkeeper task.

Matches ``ball.urdf`` (radius 0.1 m, mass 0.1 kg). Prefers a local converted USD;
falls back to an in-memory ``SphereCfg`` spawn that is physically equivalent.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

from .paths import BALL_USD_PATH

BALL_RADIUS = 0.1
BALL_MASS = 0.1


def _make_ball_spawn_cfg() -> sim_utils.UsdFileCfg | sim_utils.SphereCfg:
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        rigid_body_enabled=True,
        disable_gravity=False,
        max_depenetration_velocity=10.0,
        linear_damping=0.0,
        angular_damping=0.0,
        max_linear_velocity=1000.0,
        max_angular_velocity=1000.0,
    )
    mass_props = sim_utils.MassPropertiesCfg(mass=BALL_MASS)
    collision_props = sim_utils.CollisionPropertiesCfg()
    physics_material = sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=0.5,
        dynamic_friction=0.5,
        restitution=0.5,
    )
    visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.95, 0.95))

    # Prefer URDF→USD output from scripts/convert_assets_to_usd.py.
    if BALL_USD_PATH.is_file():
        return sim_utils.UsdFileCfg(
            usd_path=str(BALL_USD_PATH),
            rigid_props=rigid_props,
            mass_props=mass_props,
            collision_props=collision_props,
            physics_material=physics_material,
        )

    # Physically equivalent to ball.urdf (r=0.1 m, m=0.1 kg) when USD is absent.
    return sim_utils.SphereCfg(
        radius=BALL_RADIUS,
        rigid_props=rigid_props,
        mass_props=mass_props,
        collision_props=collision_props,
        physics_material=physics_material,
        visual_material=visual_material,
    )


BALL_CFG = RigidObjectCfg(
    spawn=_make_ball_spawn_cfg(),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(3.5, 0.0, 1.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        lin_vel=(0.0, 0.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
    ),
)
"""Goalkeeper ball (URDF→USD or SphereCfg equivalent)."""
