# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Soccer ball RigidObjectCfg for the goalkeeper task.

Matches the cosoccer recording ball (``soccer.usda``): radius 0.11 m, mass 0.4 kg,
restitution 1.0, friction 0.1. Spawned as a sphere with those parameters. The
converted ``ball.urdf`` USD is r=0.1 m / 0.1 kg and is not used.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

BALL_RADIUS = 0.11
BALL_MASS = 0.4
# soccer.usda PhysicsMaterial on the ball geom.
BALL_RESTITUTION = 1.0
BALL_STATIC_FRICTION = 0.1
BALL_DYNAMIC_FRICTION = 0.1


def _make_ball_spawn_cfg() -> sim_utils.SphereCfg:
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
        static_friction=BALL_STATIC_FRICTION,
        dynamic_friction=BALL_DYNAMIC_FRICTION,
        restitution=BALL_RESTITUTION,
    )
    visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.6, 0.9))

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
"""Goalkeeper ball, same mass / radius / material as the recorded soccer ball."""
