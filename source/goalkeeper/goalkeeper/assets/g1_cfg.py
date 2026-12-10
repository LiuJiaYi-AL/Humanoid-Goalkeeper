# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 29-DoF ArticulationCfg for the goalkeeper task.

PD gains and default joint angles match ``G129Cfg`` from the Isaac Gym stack.
The robot is spawned from the repo URDF (converted to USD via ``UrdfFileCfg``,
or from a pre-converted local USD if present).
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from .paths import G1_URDF_PATH, G1_USD_DIR, G1_USD_PATH

# Provisional pelvis height before foot-planting correction at reset.
G1_INIT_ROOT_Z = 0.8
# Approximate ankle_roll_link → sole offset in the foot link frame (z-up).
G1_FOOT_SOLE_OFFSET_Z = 0.036

# Joint order matches Unitree g1_29.urdf / Isaac Gym dof ordering used by init_pos.
G1_JOINT_NAMES: list[str] = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Default pose when action = 0 (from G129Cfg.init_state.default_joint_angles).
G1_DEFAULT_JOINT_POS: dict[str, float] = {
    "left_hip_pitch_joint": -0.1,
    "left_hip_roll_joint": 0.2,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2,
    "left_ankle_roll_joint": -0.2,
    "right_hip_pitch_joint": -0.1,
    "right_hip_roll_joint": -0.2,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.3,
    "right_ankle_pitch_joint": -0.2,
    "right_ankle_roll_joint": 0.2,
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.5,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.2,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.5,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.2,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

# Domain-rand reset pose (G129Cfg.init_state.init_pos), aligned with G1_JOINT_NAMES.
G1_INIT_JOINT_POS: list[float] = [
    -0.34930936,
    -0.03763366,
    -0.22198406,
    0.93093884,
    -0.50943524,
    -0.08583859,
    0.13749947,
    -0.44516975,
    -0.06791031,
    0.11570476,
    -0.17351833,
    0.34241587,
    -0.00869134,
    0.00670955,
    0.01293622,
    0.00395479,
    0.49003497,
    -0.00168978,
    1.2062242,
    -0.01060604,
    0.00490874,
    -0.00869134,
    0.00319979,
    -0.4975251,
    -0.00450607,
    1.20307243,
    0.00536893,
    0.0053766,
    0.00324437,
]

# PD gains from G129Cfg.control (substring match on joint name).
G1_STIFFNESS: dict[str, float] = {
    "hip_yaw": 150.0,
    "hip_roll": 150.0,
    "hip_pitch": 150.0,
    "knee": 300.0,
    "ankle": 40.0,
    "shoulder": 150.0,
    "elbow": 150.0,
    "waist": 150.0,
    "wrist": 20.0,
}
G1_DAMPING: dict[str, float] = {
    "hip_yaw": 2.0,
    "hip_roll": 2.0,
    "hip_pitch": 2.0,
    "knee": 4.0,
    "ankle": 2.0,
    "shoulder": 2.0,
    "elbow": 2.0,
    "waist": 2.0,
    "wrist": 0.5,
}


def stiffness_for_joint(joint_name: str) -> float:
    for key, value in G1_STIFFNESS.items():
        if key in joint_name:
            return value
    return 0.0


def damping_for_joint(joint_name: str) -> float:
    for key, value in G1_DAMPING.items():
        if key in joint_name:
            return value
    return 0.0


def _make_g1_spawn_cfg() -> sim_utils.UrdfFileCfg | sim_utils.UsdFileCfg:
    """Prefer pre-converted USD; otherwise spawn from URDF (converts + caches to usd_dir)."""
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        retain_accelerations=False,
        linear_damping=0.01,
        angular_damping=0.01,
        max_linear_velocity=1000.0,
        max_angular_velocity=1000.0,
        max_depenetration_velocity=1.0,
    )
    articulation_props = sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=True,
        fix_root_link=False,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=4,
    )

    if G1_USD_PATH.is_file():
        return sim_utils.UsdFileCfg(
            usd_path=str(G1_USD_PATH),
            activate_contact_sensors=True,
            rigid_props=rigid_props,
            articulation_props=articulation_props,
        )

    G1_USD_DIR.mkdir(parents=True, exist_ok=True)
    return sim_utils.UrdfFileCfg(
        asset_path=str(G1_URDF_PATH),
        usd_dir=str(G1_USD_DIR),
        usd_file_name="g1_29.usd",
        fix_base=False,
        force_usd_conversion=False,
        activate_contact_sensors=True,
        rigid_props=rigid_props,
        articulation_props=articulation_props,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",  # effort mode; PD applied in env
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        collider_type="convex_hull",
        merge_fixed_joints=False,  # keep rubber hands as separate bodies
        self_collision=True,
    )


# Effort limits aligned with Unitree G1 / Isaac Lab G1_29DOF_CFG.
_LEG_EFFORT = {
    ".*_hip_yaw_joint": 88.0,
    ".*_hip_roll_joint": 88.0,
    ".*_hip_pitch_joint": 88.0,
    ".*_knee_joint": 139.0,
}
_FOOT_EFFORT = {
    ".*_ankle_pitch_joint": 50.0,
    ".*_ankle_roll_joint": 50.0,
}
_WAIST_EFFORT = {
    "waist_yaw_joint": 88.0,
    "waist_roll_joint": 50.0,
    "waist_pitch_joint": 50.0,
}

G1_GOALKEEPER_CFG = ArticulationCfg(
    spawn=_make_g1_spawn_cfg(),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, G1_INIT_ROOT_Z),
        rot=(0.0, 0.0, 0.0, 1.0),  # xyzw identity — facing +x (ball approach)
        joint_pos=G1_DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # Stiffness/damping kept at 0: env applies explicit PD torques (matches Isaac Gym).
        "legs": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit=_LEG_EFFORT,
            stiffness=0.0,
            damping=0.0,
            armature=0.01,
        ),
        "feet": IdealPDActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit=_FOOT_EFFORT,
            stiffness=0.0,
            damping=0.0,
            armature=0.01,
        ),
        "waist": IdealPDActuatorCfg(
            joint_names_expr=["waist_.*_joint"],
            effort_limit=_WAIST_EFFORT,
            stiffness=0.0,
            damping=0.0,
            armature=0.01,
        ),
        "arms": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
            ],
            effort_limit=25.0,
            stiffness=0.0,
            damping=0.0,
            armature=0.01,
        ),
        "wrists": IdealPDActuatorCfg(
            joint_names_expr=[".*_wrist_pitch_joint", ".*_wrist_yaw_joint"],
            effort_limit=5.0,
            stiffness=0.0,
            damping=0.0,
            armature=0.01,
        ),
    },
)
"""G1 29-DoF goalkeeper articulation (URDF→USD, custom PD / default pose)."""
