# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for Isaac-Goalkeeper-Direct-v0 (ported from G129Cfg)."""

from __future__ import annotations

from dataclasses import field

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg
from isaaclab.utils.configclass import configclass

from goalkeeper.assets import BALL_CFG, G1_GOALKEEPER_CFG
from goalkeeper.assets.paths import REPO_ROOT
from goalkeeper.tasks.direct.goalkeeper.tuning_presets import LAB_REW_SCALES, LAB_TRAIN_OVERRIDES


@configclass
class GoalkeeperDatasetCfg:
    """Motion clip folder for 6-style AMP (from G129Cfg.dataset)."""

    folder: str = str(REPO_ROOT / "legged_gym" / "resources" / "datasets" / "goalkeeper")
    joint_mapping: str = str(
        REPO_ROOT / "legged_gym" / "resources" / "datasets" / "goalkeeper" / "joint_id.txt"
    )
    frame_rate: int = 30
    min_time: float = 0.1


@configclass
class GoalkeeperAmpCfg:
    """AMP discriminator observation / mix coefficients (from G129Cfg.amp)."""

    enabled: bool = True
    obs_type: str = "dof"
    num_obs: int = 29 * 2  # concatenated (old, new) DoF frames
    amp_coef: float = float(LAB_TRAIN_OVERRIDES["amp_coef"])
    num_steps: int = 2


@configclass
class GoalkeeperEnvCfg(DirectRLEnvCfg):
    """DirectRLEnv config matching the Isaac Gym G129 goalkeeper task."""

    # --- timing (G129: sim.dt=0.005, decimation=4, episode=3s) ---
    decimation = 4
    episode_length_s = 3.0

    # --- spaces ---
    # actor: 96 one-step × 10 history; critic/privileged: 113
    num_actor_history = 10
    num_dofs = 29
    num_ballobs = 3
    num_one_step_observations = 6 + 3 + 29 * 2 + 29  # 96
    num_privileged_obs = 6 + 3 + 29 * 2 + 29 + 3 + 1 + 6 + 6 + 1  # 113
    action_space = 29
    observation_space = 960  # 96 * 10
    state_space = 113

    # --- AMP / motion imitation ---
    dataset: GoalkeeperDatasetCfg = GoalkeeperDatasetCfg()
    amp: GoalkeeperAmpCfg = GoalkeeperAmpCfg()

    # --- simulation ---
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 200.0, render_interval=decimation)

    # --- scene ---
    # Default sized for RTX 5060 8 GB + HIMPPO/AMP; override with --num_envs on larger GPUs.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=int(LAB_TRAIN_OVERRIDES["num_envs"]), env_spacing=5.0, replicate_physics=True
    )

    # --- assets ---
    robot_cfg: ArticulationCfg = G1_GOALKEEPER_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    ball_cfg: RigidObjectCfg = BALL_CFG.replace(prim_path="/World/envs/env_.*/Ball")
    ground_cfg: GroundPlaneCfg = GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        )
    )
    # Feet only — layered URDF USD lacks ContactReportAPI on many intermediate links.
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*ankle_roll_link",
        history_length=3,
        update_period=0.005,
        track_air_time=True,
    )

    # --- control ---
    action_scale = 0.25
    control_type = "P"
    clip_actions = 100.0
    clip_observations = 100.0

    # body / joint name patterns (from G129Cfg)
    upper_body_link = "pelvis"
    torso_link = "torso_link"
    contact_foot_name = "ankle_roll_link"
    hand_name = "rubber_hand"
    knee_names = ("left_knee_link", "right_knee_link")
    waist_joints = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    curriculum_joints = (
        "waist_yaw_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
    )
    left_arm_joints = (
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    )
    right_arm_joints = (
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    )
    elbow_joints = ("left_elbow_joint", "right_elbow_joint")
    wrist_joints = (
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    )

    # --- observation scales ---
    lin_vel_obs_scale = 2.0
    ang_vel_obs_scale = 0.25
    dof_pos_obs_scale = 1.0
    dof_vel_obs_scale = 0.05
    ball_vel_obs_scale = 0.2
    ball_pos_obs_scale = 0.3

    # --- noise ---
    add_noise = True
    noise_level = 1.0
    noise_ball = 0.08
    noise_dof_pos = 0.01
    noise_dof_vel = 1.5
    noise_ang_vel = 0.2
    noise_gravity = 0.05

    # --- domain randomization ---
    randomize_joint_injection = True
    joint_injection_range = (-0.01, 0.01)
    randomize_actuation_offset = True
    actuation_offset_range = (-0.01, 0.01)
    randomize_kp = True
    kp_range = (0.8, 1.2)
    randomize_kd = True
    kd_range = (0.8, 1.2)
    randomize_initial_joint_pos = True
    continue_keep = True
    initial_joint_pos_scale = (0.5, 1.5)
    initial_joint_pos_offset = (-0.1, 0.1)
    push_robots = True
    push_interval_s = 15.0
    max_push_vel_xy = 1.5
    ball_interval_s = 0.5
    max_ball_vel = 0.5
    delay = True

    # --- play / eval ---
    play = False

    # --- reward thresholds ---
    catch_th = 0.5
    handheight_th = 1.0
    reach_th = 0.2
    strict_th = 0.15
    catch_sigma = 5.0
    soft_dof_pos_limit = 0.9
    soft_dof_vel_limit = 0.9
    soft_torque_limit = 0.95
    # Gym used 1000; Isaac Sim foot forces often read higher — see tuning_presets.lab.
    max_contact_force = float(LAB_TRAIN_OVERRIDES["max_contact_force"])
    only_positive_rewards = False

    # Reward scale preset name: "lab" (default, Sim-retuned) or "gym" (exact G129Cfg).
    reward_preset: str = "lab"

    # reward scales (raw; multiplied by step_dt at runtime, matching Gym)
    rew_scales: dict[str, float] = field(default_factory=lambda: dict(LAB_REW_SCALES))

    # 6 end-region command ranges (string keys required by isaaclab configclass.to_dict).
    command_ranges: dict[str, dict[str, list[float]]] = field(
        default_factory=lambda: {
            "0": {
                "width": [0.2, 1.2],
                "height": [0.4, 1.2],
                "maxw": [0.0, 1.8],
                "maxh": [0.3, 1.5],
                "evalw": [0.0, 1.5],
                "evalh": [0.3, 1.5],
            },
            "1": {
                "width": [-1.2, -0.2],
                "height": [0.4, 1.2],
                "maxw": [-1.8, -0.0],
                "maxh": [0.3, 1.5],
                "evalw": [-1.5, 0.0],
                "evalh": [0.3, 1.5],
            },
            "2": {
                "width": [0.0, 1.0],
                "height": [1.2, 1.6],
                "maxw": [0.0, 1.5],
                "maxh": [1.2, 1.8],
                "evalw": [0.0, 1.5],
                "evalh": [1.2, 1.8],
            },
            "3": {
                "width": [-1.0, 0.0],
                "height": [1.2, 1.6],
                "maxw": [-1.5, 0.0],
                "maxh": [1.2, 1.8],
                "evalw": [-1.5, 0.0],
                "evalh": [1.2, 1.8],
            },
            "4": {
                "width": [0.2, 1.2],
                "height": [0.1, 0.3],
                "maxw": [0.0, 1.8],
                "maxh": [0.1, 0.3],
                "evalw": [0.0, 1.5],
                "evalh": [0.1, 0.3],
            },
            "5": {
                "width": [-1.2, -0.2],
                "height": [0.1, 0.3],
                "maxw": [-1.8, -0.0],
                "maxh": [0.1, 0.3],
                "evalw": [-1.5, -0.0],
                "evalh": [0.1, 0.3],
            },
        }
    )


def _goalkeeper_env_cfg_to_dict(self) -> dict:
    """``class_to_dict`` leaves ResolvableString inside tuples; stringify for OmegaConf/Hydra."""
    from isaaclab.utils.dict import class_to_dict

    data = class_to_dict(self)
    contact = data.get("contact_sensor")
    if contact is not None and contact.get("cloning_contexts") is not None:
        contact["cloning_contexts"] = [str(x) for x in contact["cloning_contexts"]]
    return data


# configclass installs its own to_dict; replace after decoration.
GoalkeeperEnvCfg.to_dict = _goalkeeper_env_cfg_to_dict  # type: ignore[method-assign]
