# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DirectRLEnv for Isaac-Goalkeeper-Direct-v0.

Ports scene setup, PD control, ball trajectories, observations, rewards,
terminations, resets, and AMP motion loading from the Isaac Gym
``LeggedRobot`` goalkeeper task. Use ``HimVecEnvWrapper`` + ``train_himppo.py``
for 6-discriminator AMP / HIMPPO training.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files import spawn_ground_plane
from isaaclab.utils.math import quat_apply_inverse, sample_uniform

from goalkeeper.assets import G1_INIT_JOINT_POS, G1_JOINT_NAMES, damping_for_joint, stiffness_for_joint
from goalkeeper.utils.motion_lib import MotionLib, load_imitation_dataset

from .goalkeeper_env_cfg import GoalkeeperEnvCfg

# Region id → motion / discriminator key (matches Gym HIMPPO).
AMP_MOTION_KEYS = ("lefthand", "righthand", "leftjump", "rightjump", "leftstep", "rightstep")


class GoalkeeperEnv(DirectRLEnv):
    cfg: GoalkeeperEnvCfg

    def __init__(self, cfg: GoalkeeperEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.dt = self.step_dt
        self.num_actions = int(self.cfg.action_space)
        self.num_dofs = self.cfg.num_dofs
        self.num_one_step_obs = self.cfg.num_one_step_observations
        self.actor_obs_length = int(self.cfg.observation_space)
        self.num_ballobs = self.cfg.num_ballobs
        # Aliases expected by HIMOnPolicyRunner / HimVecEnvWrapper.
        self.num_obs = self.actor_obs_length
        self.num_privileged_obs = int(self.cfg.num_privileged_obs)
        self.actor_history_length = int(self.cfg.num_actor_history)
        self.num_amp_obs = int(self.cfg.amp.num_obs)
        self.amp_obs_type = self.cfg.amp.obs_type

        self._resolve_body_and_joint_indices()
        self._init_buffers()
        self._prepare_reward_function()
        self._init_motions()
        self._termination_ids = torch.zeros(0, dtype=torch.long, device=self.device)
        self._termination_privileged_obs = torch.zeros(
            0, self.num_privileged_obs, dtype=torch.float, device=self.device
        )

    # ------------------------------------------------------------------
    # Scene
    # ------------------------------------------------------------------

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.ball = RigidObject(self.cfg.ball_cfg)
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)

        spawn_ground_plane(prim_path="/World/ground", cfg=self.cfg.ground_cfg)

        src, dest = "/World/envs/env_0", "/World/envs/env_{}"
        pos = cloner.grid_transforms(self.scene.num_envs, self.scene.cfg.env_spacing, device=self.device)[0]
        plan = cloner.ClonePlan.from_env_0(src, dest, self.scene.num_envs, self.device, pos)
        cloner.replicate(plan, stage=self.scene.stage)

        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])

        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["ball"] = self.ball
        self.scene.sensors["contact_sensor"] = self._contact_sensor

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ------------------------------------------------------------------
    # Indices / buffers
    # ------------------------------------------------------------------

    def _resolve_body_and_joint_indices(self):
        self.dof_names = list(self.robot.joint_names)
        self.body_names = list(self.robot.body_names)

        # Map Gym (G1_JOINT_NAMES) ↔ Lab USD joint order.
        # Policy obs/actions/AMP use Gym order so ``goalkeeper.pt`` stays loadable.
        self.joint_order = []
        for name in G1_JOINT_NAMES:
            if name not in self.dof_names:
                raise RuntimeError(f"Expected joint '{name}' not found in robot. Have: {self.dof_names}")
            self.joint_order.append(self.dof_names.index(name))
        self.joint_order = torch.tensor(self.joint_order, device=self.device, dtype=torch.long)
        self.inv_joint_order = torch.argsort(self.joint_order)

        self.upper_body_index = self.body_names.index(self.cfg.upper_body_link)
        self.torso_index = self.body_names.index(self.cfg.torso_link)

        knee_ids = [self.body_names.index(n) for n in self.cfg.knee_names]
        self.knee_indices = torch.tensor(knee_ids, device=self.device, dtype=torch.long)

        hand_names = [n for n in self.body_names if self.cfg.hand_name in n]
        if len(hand_names) < 2:
            # Fallback if fixed joints were merged: use wrist roll links.
            hand_names = [n for n in self.body_names if "wrist_yaw_link" in n or "rubber_hand" in n]
        if len(hand_names) < 2:
            raise RuntimeError(f"Could not find left/right hands in body names: {self.body_names}")
        # Ensure left then right order.
        hand_names = sorted(hand_names)
        self.hand_indices = torch.tensor(
            [self.body_names.index(n) for n in hand_names[:2]], device=self.device, dtype=torch.long
        )

        feet_names = [n for n in self.body_names if self.cfg.contact_foot_name in n]
        feet_names = sorted(feet_names)
        self.contact_feet_indices = torch.tensor(
            [self.body_names.index(n) for n in feet_names], device=self.device, dtype=torch.long
        )
        self._feet_sensor_ids, _ = self._contact_sensor.find_sensors(
            [self.body_names[i] for i in self.contact_feet_indices.tolist()]
        )

        def _joint_ids(names: Sequence[str]) -> torch.Tensor:
            return torch.tensor([self.dof_names.index(n) for n in names], device=self.device, dtype=torch.long)

        self.curriculum_dof_indices = _joint_ids(self.cfg.curriculum_joints)
        self.waist_joint_indices = _joint_ids(self.cfg.waist_joints)
        self.elbow_joint_indices = _joint_ids(self.cfg.elbow_joints)
        self.wrist_joint_indices = _joint_ids(self.cfg.wrist_joints)
        self.upper_body_joint_indices = torch.cat([self.elbow_joint_indices, self.wrist_joint_indices])

    def _init_buffers(self):
        n = self.num_envs
        d = self.device

        self.gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=d).repeat(n, 1)
        self.actions = torch.zeros(n, self.num_actions, device=d)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.torques = torch.zeros(n, self.num_dofs, device=d)
        self.last_dof_vel = torch.zeros(n, self.num_dofs, device=d)
        self.last_torques = torch.zeros_like(self.torques)
        self.joint_pos_target = torch.zeros(n, self.num_dofs, device=d)

        # PD gains in Lab joint order.
        p_gains = torch.zeros(self.num_dofs, device=d)
        d_gains = torch.zeros(self.num_dofs, device=d)
        for i, name in enumerate(self.dof_names):
            p_gains[i] = stiffness_for_joint(name)
            d_gains[i] = damping_for_joint(name)
        self.p_gains = p_gains
        self.d_gains = d_gains

        self.default_dof_pos = self.robot.data.default_joint_pos.torch.clone()
        # Gym-order default for policy obs (matches G129 / goalkeeper.pt layout).
        self.default_dof_pos_gym = self.default_dof_pos[:, self.joint_order]
        # Stand / reset pose from Gym init_pos, remapped into Lab joint order.
        stand = torch.zeros(self.num_dofs, device=d)
        for i, lab_idx in enumerate(self.joint_order.tolist()):
            stand[lab_idx] = G1_INIT_JOINT_POS[i]
        self.standpos = stand.unsqueeze(0)
        self.init_dof_pos = self.default_dof_pos.clone()

        self.Kp_factors = torch.ones(n, self.num_dofs, device=d)
        self.Kd_factors = torch.ones(n, self.num_dofs, device=d)
        self.joint_injection = torch.zeros(n, self.num_dofs, device=d)
        self.actuation_offset = torch.zeros(n, self.num_dofs, device=d)

        if self.cfg.randomize_kp:
            self.Kp_factors = sample_uniform(*self.cfg.kp_range, (n, self.num_dofs), d)
        if self.cfg.randomize_kd:
            self.Kd_factors = sample_uniform(*self.cfg.kd_range, (n, self.num_dofs), d)

        # Effort / vel limits from articulation data.
        # Converted USD often reports effort=1e9; fall back to Unitree URDF-scale limits.
        self.torque_limits = self.robot.data.joint_effort_limits.torch[0].clone()
        self.dof_vel_limits = self.robot.data.soft_joint_vel_limits.torch[0].clone()
        self.dof_pos_limits = self.robot.data.soft_joint_pos_limits.torch[0].clone()
        urdf_effort = self._urdf_effort_limits()
        bad_effort = (self.torque_limits <= 0) | (self.torque_limits > 1.0e5)
        if bool(bad_effort.any()):
            self.torque_limits = torch.where(bad_effort, urdf_effort, self.torque_limits)

        # Ball / region bookkeeping.
        six = n // 6
        rem = n - 6 * six
        regions = []
        for r in range(6):
            count = six + (1 if r < rem else 0)
            regions.append(torch.full((count,), r, dtype=torch.long, device=d))
        self.end_regions = torch.cat(regions)

        self.command_ranges = torch.zeros(n, 4, device=d)
        self.command_bound = torch.zeros(n, 4, device=d)
        self.init_ranges = torch.zeros(4, device=d)
        for env_idx in range(n):
            region = int(self.end_regions[env_idx].item())
            ranges = self.cfg.command_ranges[str(region)]
            if self.cfg.play:
                self.command_ranges[env_idx, 0] = ranges["evalw"][0]
                self.command_ranges[env_idx, 1] = ranges["evalw"][1]
                self.command_ranges[env_idx, 2] = ranges["evalh"][0]
                self.command_ranges[env_idx, 3] = ranges["evalh"][1]
            else:
                self.command_ranges[env_idx, 0] = ranges["width"][0]
                self.command_ranges[env_idx, 1] = ranges["width"][1]
                self.command_ranges[env_idx, 2] = ranges["height"][0]
                self.command_ranges[env_idx, 3] = ranges["height"][1]
            self.command_bound[env_idx, 0] = ranges["maxw"][0]
            self.command_bound[env_idx, 1] = ranges["maxw"][1]
            self.command_bound[env_idx, 2] = ranges["maxh"][0]
            self.command_bound[env_idx, 3] = ranges["maxh"][1]

        self.init_ranges[0] = self.cfg.command_ranges["1"]["maxw"][0]
        self.init_ranges[1] = self.cfg.command_ranges["0"]["maxw"][1]
        self.init_ranges[2] = self.cfg.command_ranges["4"]["maxh"][0]
        self.init_ranges[3] = self.cfg.command_ranges["2"]["maxh"][1]

        self.end_target = torch.zeros(n, 3, device=d)
        self.catchstep = 50 * torch.ones(n, dtype=torch.int, device=d)
        self.dist = 5.0 * torch.ones(n, device=d)
        self.ball_vel = torch.zeros(n, device=d)
        self.has_in_air = torch.zeros(n, dtype=torch.bool, device=d)
        self.stop_flag = torch.zeros(n, device=d)
        self.success_flag = torch.zeros(n, device=d)
        self.success_rate = torch.zeros(n, 3, device=d)
        self.ball_start = torch.zeros(n, 3, device=d)
        self.ball_end = torch.zeros(n, 3, device=d)
        self.ball_last = torch.zeros(n, 3, device=d)
        self.vanish_step = torch.randint(0, 30, (n,), device=d)
        self.startstep = 50 - random.randint(3, 10)

        self.obs_history = torch.zeros(n, self.actor_obs_length, device=d)
        self.noise_scale_vec = self._get_noise_scale_vec()

        self.last_step_counter = 0
        self.curriculumupdate = 0
        self.curriculumsigma = self.cfg.catch_sigma
        self.push_interval = max(1, int(self.cfg.push_interval_s / self.dt))
        self.ball_interval = max(1, int(self.cfg.ball_interval_s / self.dt))

        # Intermediate kinematics caches (filled each step).
        self.base_quat = torch.zeros(n, 4, device=d)
        self.base_lin_vel = torch.zeros(n, 3, device=d)
        self.base_ang_vel = torch.zeros(n, 3, device=d)
        self.projected_gravity = torch.zeros(n, 3, device=d)
        self.torso_pos = torch.zeros(n, 3, device=d)

        # Cached policy / critic obs for HIM runner get_*_observations().
        self.obs_buf = torch.zeros(n, self.actor_obs_length, device=d)
        self.privileged_obs_buf = torch.zeros(n, self.num_privileged_obs, device=d)

    def _get_noise_scale_vec(self) -> torch.Tensor:
        noise_vec = torch.zeros(self.num_ballobs + 6 + 2 * self.num_dofs + self.num_actions, device=self.device)
        nl = self.cfg.noise_level
        noise_vec[: self.num_ballobs] = self.cfg.noise_ball * nl
        noise_vec[self.num_ballobs : self.num_ballobs + 3] = (
            self.cfg.noise_ang_vel * nl * self.cfg.ang_vel_obs_scale
        )
        noise_vec[self.num_ballobs + 3 : self.num_ballobs + 6] = self.cfg.noise_gravity * nl
        noise_vec[self.num_ballobs + 6 : self.num_ballobs + 6 + self.num_dofs] = (
            self.cfg.noise_dof_pos * nl * self.cfg.dof_pos_obs_scale
        )
        noise_vec[self.num_ballobs + 6 + self.num_dofs : self.num_ballobs + 6 + 2 * self.num_dofs] = (
            self.cfg.noise_dof_vel * nl * self.cfg.dof_vel_obs_scale
        )
        return noise_vec

    def _prepare_reward_function(self):
        self.reward_scales = {k: v * self.dt for k, v in self.cfg.rew_scales.items() if v != 0.0}
        self.reward_names: list[str] = []
        self.reward_functions: list = []
        for name in self.reward_scales:
            if name == "termination":
                continue
            self.reward_names.append(name)
            self.reward_functions.append(getattr(self, f"_reward_{name}"))

        self.eereach_init = self.reward_scales.get("eereach", 0.0)
        self.success_init = self.reward_scales.get("success", 0.0)
        self.stop_init = self.reward_scales.get("stopball", 0.0)
        self.torque_init = self.reward_scales.get("torque_limits", 0.0)
        self.dof_pos_init = self.reward_scales.get("dof_pos_limits", 0.0)

        self.episode_sums = {
            name: torch.zeros(self.num_envs, device=self.device) for name in self.reward_scales
        }

    def _init_motions(self):
        """Load 6 region motion libraries for AMP expert sampling."""
        self.motions: dict[str, MotionLib] = {}
        if not self.cfg.amp.enabled:
            return

        folder = self.cfg.dataset.folder
        mapping_path = self.cfg.dataset.joint_mapping
        multidataset, mapping = load_imitation_dataset(folder, mapping_path)
        missing = [k for k in AMP_MOTION_KEYS if k not in multidataset]
        if missing:
            raise FileNotFoundError(
                f"AMP motion files missing under {folder}: {missing}. "
                f"Found keys: {sorted(multidataset.keys())}"
            )

        # Gym joint order so expert AMP obs match ``get_amp_observations`` / goalkeeper.pt.
        for key in AMP_MOTION_KEYS:
            self.motions[key] = MotionLib(
                multidataset[key],
                mapping,
                list(G1_JOINT_NAMES),
                keyframe_names=[],
                fps=self.cfg.dataset.frame_rate,
                min_dt=self.cfg.dataset.min_time,
                device=str(self.device),
                amp_obs_type=self.cfg.amp.obs_type,
                num_steps=self.cfg.amp.num_steps,
                env_fps=1.0 / self.dt,
            )

    def _lab_to_gym_dof(self, x: torch.Tensor) -> torch.Tensor:
        """Permute last dim from Lab USD joint order → G1_JOINT_NAMES order."""
        return x[..., self.joint_order]

    def _gym_to_lab_dof(self, x: torch.Tensor) -> torch.Tensor:
        """Permute last dim from G1_JOINT_NAMES order → Lab USD joint order."""
        return x[..., self.inv_joint_order]

    def _urdf_effort_limits(self) -> torch.Tensor:
        """Unitree G1 effort limits (N·m) by joint name substring; Lab joint order."""
        # Matches g1_29.urdf <limit effort="..."> values.
        table = (
            ("hip_pitch", 88.0),
            ("hip_roll", 139.0),
            ("hip_yaw", 88.0),
            ("knee", 139.0),
            ("ankle", 50.0),
            ("waist_yaw", 88.0),
            ("waist_roll", 50.0),
            ("waist_pitch", 50.0),
            ("shoulder", 25.0),
            ("elbow", 25.0),
            ("wrist_roll", 25.0),
            ("wrist_pitch", 5.0),
            ("wrist_yaw", 5.0),
        )
        limits = torch.full((self.num_dofs,), 50.0, device=self.device)
        for i, name in enumerate(self.dof_names):
            for key, val in table:
                if key in name:
                    limits[i] = val
                    break
        return limits

    def _compute_termination_observations(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Privileged critic obs at termination (before reset), without mutating history."""
        self._refresh_intermediate_state()

        dof_pos = self._lab_to_gym_dof(self.robot.data.joint_pos.torch)
        dof_vel = self._lab_to_gym_dof(self.robot.data.joint_vel.torch)
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        body_pos = self.robot.data.body_pos_w.torch

        hand_pos = body_pos[:, self.hand_indices]
        hand_pos_l = quat_apply_inverse(self.base_quat, hand_pos[:, 0] - self.torso_pos)
        hand_pos_r = quat_apply_inverse(self.base_quat, hand_pos[:, 1] - self.torso_pos)
        initial_vanish = (self.catchstep < self.startstep).view(-1, 1)
        end_target_local = quat_apply_inverse(self.base_quat, ball_pos - self.torso_pos) * initial_vanish

        current_obs = torch.cat(
            (
                end_target_local,
                self.base_ang_vel * self.cfg.ang_vel_obs_scale,
                self.projected_gravity,
                (dof_pos - self.default_dof_pos_gym) * self.cfg.dof_pos_obs_scale,
                dof_vel * self.cfg.dof_vel_obs_scale,
                self.actions,
                self.base_lin_vel * self.cfg.lin_vel_obs_scale,
                self.end_regions.unsqueeze(-1).float() / 3.0,
                quat_apply_inverse(self.base_quat, self.end_target - self.torso_pos),
                quat_apply_inverse(self.base_quat, ball_lin_vel) * self.cfg.ball_vel_obs_scale,
                hand_pos_r,
                hand_pos_l,
                self.dist.unsqueeze(-1),
            ),
            dim=-1,
        )
        clip = self.cfg.clip_observations
        return torch.clip(current_obs[env_ids], -clip, clip)

    def _reset_envs_from_buffer(self) -> torch.Tensor | None:
        """Snapshot termination privileged obs before reset (HIMPPO bootstrap / smoothness)."""
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self._termination_ids = reset_env_ids.long()
            self._termination_privileged_obs = self._compute_termination_observations(self._termination_ids)
            self._reset_idx(reset_env_ids)
        else:
            self._termination_ids = reset_env_ids.long()
            self._termination_privileged_obs = torch.zeros(
                0, self.num_privileged_obs, dtype=torch.float, device=self.device
            )
        return reset_env_ids

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _refresh_intermediate_state(self):
        """Update kinematics caches used by rewards / obs / dones."""
        body_quat = self.robot.data.body_quat_w.torch
        body_lin_vel = self.robot.data.body_lin_vel_w.torch
        body_ang_vel = self.robot.data.body_ang_vel_w.torch
        body_pos = self.robot.data.body_pos_w.torch

        ub_quat = body_quat[:, self.upper_body_index]
        self.base_quat[:] = self.robot.data.root_quat_w.torch
        self.base_lin_vel[:] = quat_apply_inverse(ub_quat, body_lin_vel[:, self.upper_body_index])
        self.base_ang_vel[:] = quat_apply_inverse(ub_quat, body_ang_vel[:, self.upper_body_index])
        self.projected_gravity[:] = quat_apply_inverse(ub_quat, self.gravity_vec)
        self.torso_pos[:] = body_pos[:, self.torso_index]

        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        origins = self.scene.env_origins

        ball_local_x = ball_pos[:, 0] - origins[:, 0]
        approach = (ball_local_x < 0.5) & (ball_local_x > 0.1) & (ball_lin_vel[:, 0] - self.ball_vel < 2.0)
        approach_ids = approach.nonzero(as_tuple=False).flatten()
        self.end_target[approach_ids] = ball_pos[approach_ids].clone()
        self.end_target[:, 0] = torch.clip(
            self.end_target[:, 0], min=origins[:, 0] + 0.1, max=origins[:, 0] + 1.0
        )

        hand_pos = body_pos[:, self.hand_indices]
        hand_l, hand_r = hand_pos[:, 0], hand_pos[:, 1]
        for region, hand in (
            (0, hand_l),
            (1, hand_r),
            (2, hand_l),
            (3, hand_r),
            (4, hand_l),
            (5, hand_r),
        ):
            mask = self.end_regions == region
            if mask.any():
                self.dist[mask] = torch.norm(self.end_target[mask] - hand[mask], dim=1)

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        clip = self.cfg.clip_actions
        # Policy actions are in Gym (G1_JOINT_NAMES) order.
        self.actions = torch.clip(actions, -clip, clip).to(self.device)

        if self.cfg.delay:
            # Approximate Gym per-substep delay with a blend factor in [0, 1].
            alpha = torch.rand(self.num_envs, 1, device=self.device)
            delayed = self.last_actions + (self.actions - self.last_actions) * alpha
        else:
            delayed = self.actions

        if self.cfg.randomize_joint_injection:
            self.joint_injection = (
                sample_uniform(*self.cfg.joint_injection_range, (self.num_envs, self.num_dofs), self.device)
                * self.torque_limits.unsqueeze(0)
            )
            self.joint_injection[:, self.curriculum_dof_indices] = 0.0

        self._compute_torques(self._gym_to_lab_dof(delayed))

        # Ball drag + optional velocity nudge (Gym _randomize_balls).
        self._apply_ball_forces()
        if self.cfg.push_robots and (self.common_step_counter % self.push_interval == 0):
            self._push_robots()

        self.catchstep -= 1

    def _apply_action(self) -> None:
        self.robot.set_joint_effort_target_index(target=self.torques)

    def _compute_torques(self, actions: torch.Tensor) -> None:
        actions_scaled = actions * self.cfg.action_scale
        self.joint_pos_target = self.default_dof_pos + actions_scaled
        hold = self.catchstep > self.startstep
        self.joint_pos_target[hold] = self.init_dof_pos[hold]

        dof_pos = self.robot.data.joint_pos.torch
        dof_vel = self.robot.data.joint_vel.torch
        torques = (
            self.p_gains * self.Kp_factors * (self.joint_pos_target - dof_pos)
            - self.d_gains * self.Kd_factors * dof_vel
        )
        torques = torques + self.actuation_offset + self.joint_injection
        self.torques = torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _apply_ball_forces(self):
        # Apply drag in velocity space. Permanent-wrench GPU apply hits
        # misaligned-address errors with the converted ball USD on some drivers.
        airforce = self._compute_drag_force()
        airforce = airforce + torch.empty_like(airforce).uniform_(-0.5, 0.5)
        mass = 0.1
        root_vel = self.ball.data.root_vel_w.torch.clone()
        root_vel[:, :3] = root_vel[:, :3] + airforce * (self.physics_dt / mass)

        if self.common_step_counter > 0 and (self.common_step_counter % self.ball_interval == 0):
            max_vel = self.cfg.max_ball_vel
            root_vel[:, :3] = root_vel[:, :3] + sample_uniform(
                -max_vel, max_vel, root_vel[:, :3].shape, self.device
            )

        self.ball.write_root_velocity_to_sim_index(root_velocity=root_vel)

    def _compute_drag_force(self, rho=1.225, drag_coeff=0.47, radius=0.1) -> torch.Tensor:
        velocity = self.ball.data.root_lin_vel_w.torch
        cross_area = math.pi * (radius**2)
        speed = torch.norm(velocity, dim=1, keepdim=True)
        return -0.5 * rho * drag_coeff * cross_area * speed * velocity

    def _push_robots(self):
        max_vel = self.cfg.max_push_vel_xy
        root_vel = self.robot.data.root_vel_w.torch.clone()
        root_vel[:, 0:2] = sample_uniform(-max_vel, max_vel, (self.num_envs, 2), self.device)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root_vel)

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _get_observations(self) -> dict:
        self._refresh_intermediate_state()

        dof_pos = self._lab_to_gym_dof(self.robot.data.joint_pos.torch)
        dof_vel = self._lab_to_gym_dof(self.robot.data.joint_vel.torch)
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        body_pos = self.robot.data.body_pos_w.torch

        hand_pos = body_pos[:, self.hand_indices]
        hand_pos_l = quat_apply_inverse(self.base_quat, hand_pos[:, 0] - self.torso_pos)
        hand_pos_r = quat_apply_inverse(self.base_quat, hand_pos[:, 1] - self.torso_pos)

        initial_vanish = (self.catchstep < self.startstep).view(-1, 1)
        end_target_local = quat_apply_inverse(self.base_quat, ball_pos - self.torso_pos) * initial_vanish

        flying = (
            (end_target_local[:, 0] > 0.05)
            & (end_target_local[:, 0] < 3.4)
            & (end_target_local[:, 1] > -2.0)
            & (end_target_local[:, 1] < 2.0)
            & (end_target_local[:, 2] < 1.8)
            & (self.catchstep > 0)
            & ((end_target_local[:, 0] < self.ball_last[:, 0]) | (self.ball_last[:, 0] == 0.0))
        ).view(-1, 1)
        random_vanish = (self.catchstep > self.vanish_step).view(-1, 1)
        self.ball_last = end_target_local.clone()

        current_obs = torch.cat(
            (
                end_target_local,
                self.base_ang_vel * self.cfg.ang_vel_obs_scale,
                self.projected_gravity,
                (dof_pos - self.default_dof_pos_gym) * self.cfg.dof_pos_obs_scale,
                dof_vel * self.cfg.dof_vel_obs_scale,
                self.actions,
                self.base_lin_vel * self.cfg.lin_vel_obs_scale,
                self.end_regions.unsqueeze(-1).float() / 3.0,
                quat_apply_inverse(self.base_quat, self.end_target - self.torso_pos),
                quat_apply_inverse(self.base_quat, ball_lin_vel) * self.cfg.ball_vel_obs_scale,
                hand_pos_r,
                hand_pos_l,
                self.dist.unsqueeze(-1),
            ),
            dim=-1,
        )

        current_actor_obs = current_obs[:, : self.num_one_step_obs].clone()
        if self.cfg.add_noise:
            current_actor_obs = current_actor_obs + (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec
            current_actor_obs[:, : self.num_ballobs] *= flying * random_vanish
        else:
            current_actor_obs[:, : self.num_ballobs] *= flying

        self.obs_history = torch.cat(
            (self.obs_history[:, self.num_one_step_obs :], current_actor_obs), dim=-1
        )

        clip = self.cfg.clip_observations
        policy_obs = torch.clip(self.obs_history, -clip, clip)
        critic_obs = torch.clip(current_obs, -clip, clip)
        self.obs_buf[:] = policy_obs
        self.privileged_obs_buf[:] = critic_obs

        # Book-keeping for next step (matches Gym post_physics order after obs).
        # actions stay in Gym order; dof_vel/torques used by rewards stay Lab order.
        self.last_last_actions[:] = self.last_actions
        self.last_actions[:] = self.actions
        self.last_dof_vel[:] = self.robot.data.joint_vel.torch
        self.last_torques[:] = self.torques

        return {"policy": policy_obs, "critic": critic_obs}

    def get_observations(self) -> torch.Tensor:
        return self.obs_buf

    def get_privileged_observations(self) -> torch.Tensor:
        return self.privileged_obs_buf

    def get_amp_observations(self) -> torch.Tensor:
        """Per-frame AMP state: absolute DoF positions (Gym / G1_JOINT_NAMES order), shape (N, 29)."""
        return self._lab_to_gym_dof(self.robot.data.joint_pos.torch).clone()

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------

    def _get_rewards(self) -> torch.Tensor:
        self._refresh_intermediate_state()

        if "eereach" in self.reward_scales:
            self.reward_scales["eereach"] = self.eereach_init * (1 + 0.5 * self.curriculumupdate)
        if "success" in self.reward_scales:
            self.reward_scales["success"] = self.success_init * (1 + 0.5 * self.curriculumupdate)
        if "stopball" in self.reward_scales:
            self.reward_scales["stopball"] = self.stop_init * (1 + 0.5 * self.curriculumupdate)
        if self.curriculumupdate > 1.0:
            self.reward_scales["dof_pos_limits"] = self.dof_pos_init * 2.0
            self.reward_scales["torque_limits"] = self.torque_init * 2.0
        if self.curriculumupdate > 2.0:
            self.reward_scales["dof_pos_limits"] = self.dof_pos_init * 3.0
            self.reward_scales["torque_limits"] = self.torque_init * 3.0

        rew_buf = torch.zeros(self.num_envs, device=self.device)
        for name, fn in zip(self.reward_names, self.reward_functions):
            rew = fn() * self.reward_scales[name]
            rew_buf += rew
            self.episode_sums[name] += rew

        if self.cfg.only_positive_rewards:
            rew_buf = torch.clip(rew_buf, min=0.0)
        return rew_buf

    # ------------------------------------------------------------------
    # Terminations
    # ------------------------------------------------------------------

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._refresh_intermediate_state()

        body_pos = self.robot.data.body_pos_w.torch
        knee_low = torch.min(body_pos[:, self.knee_indices, 2], dim=-1).values < 0.10
        gravity_term = torch.norm(self.projected_gravity[:, 0:2], dim=-1) > 0.8

        net_forces = self._contact_sensor.data.net_forces_w.torch
        if net_forces is not None and len(self._feet_sensor_ids) > 0:
            foot_forces = net_forces[:, self._feet_sensor_ids]
            sharp = torch.mean(torch.norm(foot_forces, dim=-1), dim=-1) > 1.5 * self.cfg.max_contact_force
        else:
            sharp = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        terminated = knee_low | gravity_term | sharp
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).view(-1)
        if len(env_ids) == 0:
            return

        # Log episode reward means + per-env terminal stats (for eval / tuning).
        self.extras.setdefault("log", {})
        for key in self.episode_sums:
            self.extras["log"][f"Episode_Reward/{key}"] = torch.mean(
                self.episode_sums[key][env_ids] / torch.clip(self.episode_length_buf[env_ids], min=1) / self.dt
            ).item()
            self.episode_sums[key][env_ids] = 0.0

        # Snapshot before success_flag is cleared by ball/root reset below.
        self.extras["episode_success"] = self.success_flag[env_ids].detach().clone()
        self.extras["episode_region"] = self.end_regions[env_ids].detach().clone()
        self.extras["episode_env_ids"] = env_ids.detach().clone()

        self.success_rate[env_ids, 0] += self.success_flag[env_ids]
        self.success_rate[env_ids, 1] += 1
        reachcount = self.success_rate[:, 1] > 9
        self.success_rate[reachcount, 2] = self.success_rate[reachcount, 0] / self.success_rate[reachcount, 1]
        self.success_rate[reachcount, 0:2] *= 0.0

        super()._reset_idx(env_ids)

        self._reset_dofs(env_ids)
        self._reset_root_and_ball(env_ids)

        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.last_torques[env_ids] = 0.0
        self.obs_history[env_ids] = 0.0

        if self.cfg.randomize_kp:
            self.Kp_factors[env_ids] = sample_uniform(
                *self.cfg.kp_range, (len(env_ids), self.num_dofs), self.device
            )
        if self.cfg.randomize_kd:
            self.Kd_factors[env_ids] = sample_uniform(
                *self.cfg.kd_range, (len(env_ids), self.num_dofs), self.device
            )
        if self.cfg.randomize_actuation_offset:
            self.actuation_offset[env_ids] = (
                sample_uniform(*self.cfg.actuation_offset_range, (len(env_ids), self.num_dofs), self.device)
                * self.torque_limits.unsqueeze(0)
            )
            self.actuation_offset[:, self.curriculum_dof_indices] = 0.0

        # Curriculum update (every ~500 policy steps of resets).
        if (self.common_step_counter - self.last_step_counter) > 500:
            self.startstep = 50 - random.randint(3, 10)
            self.curriculumupdate = int(torch.mean(self.episode_length_buf[env_ids].float()).item() / 50.0)
            self.command_ranges[:, 0] = torch.clip(
                self.command_ranges[:, 0] - 0.3 * self.curriculumupdate,
                self.command_bound[:, 0],
                self.command_bound[:, 1],
            )
            self.command_ranges[:, 1] = torch.clip(
                self.command_ranges[:, 1] + 0.3 * self.curriculumupdate,
                self.command_bound[:, 0],
                self.command_bound[:, 1],
            )
            self.command_ranges[:, 2] = torch.clip(
                self.command_ranges[:, 2] - 0.3 * self.curriculumupdate,
                self.command_bound[:, 2],
                self.command_bound[:, 3],
            )
            self.command_ranges[:, 3] = torch.clip(
                self.command_ranges[:, 3] + 0.3 * self.curriculumupdate,
                self.command_bound[:, 2],
                self.command_bound[:, 3],
            )
            self.last_step_counter = self.common_step_counter

    def _reset_dofs(self, env_ids: torch.Tensor):
        dof_upper = self.dof_pos_limits[:, 1].view(1, -1)
        dof_lower = self.dof_pos_limits[:, 0].view(1, -1)
        n = len(env_ids)

        if self.cfg.continue_keep and torch.rand(1).item() > 0.2:
            donor = torch.randint(0, self.num_envs, (n,), device=self.device)
            joint_pos = self.robot.data.joint_pos.torch[donor].clone()
        elif self.cfg.randomize_initial_joint_pos:
            init_pos = self.standpos * sample_uniform(
                *self.cfg.initial_joint_pos_scale, (n, self.num_dofs), self.device
            )
            init_pos += sample_uniform(*self.cfg.initial_joint_pos_offset, (n, self.num_dofs), self.device)
            joint_pos = torch.clip(init_pos, dof_lower, dof_upper)
        else:
            joint_pos = self.standpos.repeat(n, 1)

        joint_vel = torch.zeros_like(joint_pos)
        self.init_dof_pos[env_ids] = joint_pos.clone()
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

    def _reset_root_and_ball(self, env_ids: torch.Tensor):
        origins = self.scene.env_origins[env_ids]

        root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] = origins + torch.tensor([0.0, 0.0, 0.8], device=self.device)
        root_pose[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)  # xyzw
        root_vel = sample_uniform(-0.3, 0.3, (len(env_ids), 6), self.device)

        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)

        ball_vel = self.assign_ball_states(env_ids)
        ball_pose = torch.zeros(len(env_ids), 7, device=self.device)
        ball_pose[:, :3] = self.ball_start[env_ids]
        ball_pose[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        ball_root_vel = torch.zeros(len(env_ids), 6, device=self.device)
        ball_root_vel[:, :3] = ball_vel

        self.ball.write_root_pose_to_sim_index(root_pose=ball_pose, env_ids=env_ids)
        self.ball.write_root_velocity_to_sim_index(root_velocity=ball_root_vel, env_ids=env_ids)

        self.ball_vel[env_ids] = ball_vel[:, 0]
        self.has_in_air[env_ids] = False
        self.stop_flag[env_ids] = 0.0
        self.success_flag[env_ids] = 0.0
        self.dist[env_ids] = 5.0
        self.ball_last[env_ids] = 0.0
        self.vanish_step[env_ids] = torch.randint(0, 30, (len(env_ids),), device=self.device)

    def assign_ball_states(self, ball_ids: torch.Tensor, g: float = 9.81) -> torch.Tensor:
        dtype = torch.float
        device = self.device
        n = len(ball_ids)

        self.catchstep[ball_ids] = 50

        ball_start_local = torch.stack(
            [
                2.0 * torch.rand(n, dtype=dtype, device=device) + 3.0,
                torch.rand(n, dtype=dtype, device=device) * (self.init_ranges[1] - self.init_ranges[0])
                + self.init_ranges[0],
                torch.rand(n, dtype=dtype, device=device) * (self.init_ranges[3] - self.init_ranges[2])
                + self.init_ranges[2],
            ],
            dim=1,
        )
        ball_end_local = torch.stack(
            [
                -0.5 * torch.rand(n, dtype=dtype, device=device) - 0.1,
                torch.rand(n, dtype=dtype, device=device)
                * (self.command_ranges[ball_ids, 1] - self.command_ranges[ball_ids, 0])
                + self.command_ranges[ball_ids, 0],
                torch.rand(n, dtype=dtype, device=device)
                * (self.command_ranges[ball_ids, 3] - self.command_ranges[ball_ids, 2])
                + self.command_ranges[ball_ids, 2],
            ],
            dim=1,
        )

        origins = self.scene.env_origins[ball_ids]
        self.ball_start[ball_ids] = ball_start_local + origins
        self.ball_start[ball_ids, 2] = ball_start_local[:, 2]
        self.ball_end[ball_ids] = ball_end_local + origins
        self.ball_end[ball_ids, 2] = ball_end_local[:, 2]

        catch_prop = (0.1 - ball_start_local[:, 0:1]) / (ball_end_local[:, 0:1] - ball_start_local[:, 0:1])
        delta_pos = self.ball_end[ball_ids] - self.ball_start[ball_ids]

        t_flight = 0.4 + 0.6 * torch.rand(1, dtype=dtype, device=device)
        if self.cfg.play:
            t_flight = 0.5 + 0.5 * torch.rand(1, dtype=dtype, device=device)

        self.end_target[ball_ids] = self.ball_start[ball_ids] + delta_pos * catch_prop

        ball_vel = torch.empty_like(delta_pos)
        ball_vel[:, 0:2] = delta_pos[:, 0:2] / t_flight
        ball_vel[:, 2] = (delta_pos[:, 2] + 0.5 * g * t_flight**2) / t_flight
        return ball_vel

    # ------------------------------------------------------------------
    # Reward terms (ported from legged_robot.py)
    # ------------------------------------------------------------------

    def _foot_contact_forces(self) -> torch.Tensor:
        net = self._contact_sensor.data.net_forces_w.torch
        if net is None or len(self._feet_sensor_ids) == 0:
            return torch.zeros(self.num_envs, 2, 3, device=self.device)
        return net[:, self._feet_sensor_ids]

    def _reward_eereach(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        origins = self.scene.env_origins
        body_lin_vel = self.robot.data.body_lin_vel_w.torch

        phase1 = (
            (ball_pos[:, 0] - origins[:, 0] > 1.5) & (ball_lin_vel[:, 0] - self.ball_vel < 2.0)
        ).nonzero(as_tuple=False).flatten()

        taskrew = torch.zeros(self.num_envs, device=self.device)
        end_target_local = self.end_target - self.torso_pos
        asidegoal = torch.clip(end_target_local[:, 1], -1.0, 1.0)
        asidegoal[torch.abs(asidegoal) < 0.3] = 0.0
        verticalgoal = torch.clip(self.torso_pos[:, 2] - torch.clip(self.end_target[:, 2], 0.3, 1.2), 0.0, 1.0)
        phase1_rew = 1.0 - (verticalgoal + torch.abs(asidegoal)) / 2.0

        behind = (ball_pos[:, 0] - origins[:, 0] < 0.0) | (ball_lin_vel[:, 0] - self.ball_vel > 2.0)
        jump_scale = 3.0 + 3.0 * self.curriculumupdate
        ub_vy = body_lin_vel[:, self.upper_body_index, 1]
        ub_vz = body_lin_vel[:, self.upper_body_index, 2]

        vel_sigma = taskrew.clone()
        vel_sigma[self.end_regions == 0] = 1 + 3.0 * torch.clip(ub_vy[self.end_regions == 0], 0.0, 3.0)
        vel_sigma[self.end_regions == 1] = 1 - 3.0 * torch.clip(ub_vy[self.end_regions == 1], -3.0, 0.0)
        vel_sigma[self.end_regions == 4] = 1 + 3.0 * torch.clip(ub_vy[self.end_regions == 4], 0.0, 3.0)
        vel_sigma[self.end_regions == 5] = 1 - 3.0 * torch.clip(ub_vy[self.end_regions == 5], -3.0, 0.0)
        vel_sigma[self.end_regions == 2] = 1 + jump_scale * torch.clip(ub_vz[self.end_regions == 2], 0.0, 3.0)
        vel_sigma[self.end_regions == 3] = 1 + jump_scale * torch.clip(ub_vz[self.end_regions == 3], 0.0, 3.0)
        vel_sigma[behind] = 2.0

        taskrew = 1 - 1 / (1 + torch.exp(-self.curriculumsigma * (self.dist - self.cfg.reach_th)))
        taskrew = taskrew * vel_sigma
        taskrew[phase1] = phase1_rew[phase1]
        return taskrew * (1 - torch.clip(torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1), 0.0, 1.0))

    def _reward_success(self):
        return (self.success_flag + 1.0) * (self.dist < self.cfg.strict_th)

    def _reward_stopball(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        origins = self.scene.env_origins
        changevel = (ball_lin_vel[:, 0] - self.ball_vel > 2.0) & ((ball_pos[:, 0] - origins[:, 0]) > 0.0)
        stopped_ids = (changevel | ((ball_pos[:, 0] - origins[:, 0]) < 0.0)).nonzero(as_tuple=False).flatten()
        success_ids = ((self.stop_flag == 0) & changevel).nonzero(as_tuple=False).flatten()
        rew_stop = 1.0 * (self.stop_flag == 0) * changevel
        self.success_flag[success_ids] = 1.0
        self.stop_flag[stopped_ids] = 1.0
        return rew_stop

    def _reward_feetorientaion(self):
        body_quat = self.robot.data.body_quat_w.torch
        left_g = quat_apply_inverse(body_quat[:, self.contact_feet_indices[0]], self.gravity_vec)
        right_g = quat_apply_inverse(body_quat[:, self.contact_feet_indices[1]], self.gravity_vec)
        feet_orientation = torch.sum(torch.square(left_g[:, :2]), dim=1) + torch.sum(
            torch.square(right_g[:, :2]), dim=1
        )
        return torch.exp(feet_orientation * -5)

    def _reward_successland(self):
        foot_fz = self._foot_contact_forces()[:, :, 2]
        jump = self.robot.data.root_pos_w.torch[:, 2] > 1.0
        self.has_in_air = torch.logical_or(self.has_in_air, jump)
        has_contact = (foot_fz[:, 0] > 1.0) & (foot_fz[:, 1] > 1.0)
        one_feet = (
            ((foot_fz[:, 0] > 1.0) & (foot_fz[:, 1] < 1.0)) | ((foot_fz[:, 0] < 1.0) & (foot_fz[:, 1] > 1.0))
        ) & self.has_in_air
        landing = torch.logical_and(has_contact, self.has_in_air)
        jump_ids = (self.end_regions == 2) | (self.end_regions == 3)
        return (self.has_in_air.float() + landing.float() * 5.0 + one_feet.float() * -1.0) * jump_ids

    def _reward_feet_slippage(self):
        foot_vel = self.robot.data.body_lin_vel_w.torch[:, self.contact_feet_indices]
        contact = torch.norm(self._foot_contact_forces(), dim=-1) > 1.0
        contactvel = torch.sum(torch.norm(foot_vel, dim=-1) * contact, dim=1)
        return torch.exp(contactvel * -10)

    def _reward_penalize_sharpcontact(self):
        return (
            torch.mean(torch.norm(self._foot_contact_forces(), dim=-1), dim=-1) > self.cfg.max_contact_force
        ).float()

    def _reward_postorientation(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        behind = (ball_pos[:, 0] - self.scene.env_origins[:, 0] < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        return torch.exp(torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1) * -3) * behind

    def _reward_penalize_kneeheight(self):
        z = self.robot.data.body_pos_w.torch[:, self.knee_indices, 2]
        return (torch.min(z, dim=-1).values < 0.15).float()

    def _reward_postangvel(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        behind = (ball_pos[:, 0] - self.scene.env_origins[:, 0] < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        return torch.exp(torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1) * -3) * behind

    def _reward_postlinvel(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        behind = (ball_pos[:, 0] - self.scene.env_origins[:, 0] < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        return torch.exp(torch.sum(torch.square(self.base_lin_vel[:, 0:1]), dim=1) * -3) * behind

    def _reward_postupperdofpos(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        behind = (ball_pos[:, 0] - self.scene.env_origins[:, 0] < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        dof_pos = self.robot.data.joint_pos.torch
        mse = torch.sum(
            torch.square(dof_pos[:, self.upper_body_joint_indices] - self.default_dof_pos[:, self.upper_body_joint_indices]),
            dim=-1,
        )
        return torch.exp(mse * -1) * behind

    def _reward_postwaistdofpos(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        behind = (ball_pos[:, 0] - self.scene.env_origins[:, 0] < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        dof_pos = self.robot.data.joint_pos.torch
        mse = torch.sum(
            torch.square(dof_pos[:, self.waist_joint_indices] - self.default_dof_pos[:, self.waist_joint_indices]),
            dim=-1,
        )
        return torch.exp(-3 * mse) * behind

    def _reward_stayonline(self):
        return torch.clip(torch.abs(self.torso_pos[:, 0] - self.scene.env_origins[:, 0]), 0.2, 1.2) - 0.2

    def _reward_noretreat(self):
        return -1 * torch.clip(self.base_lin_vel[:, 0], -1.0, 0.0)

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_dof_acc(self):
        dof_vel = self.robot.data.joint_vel.torch
        return torch.sum(torch.square((self.last_dof_vel - dof_vel) / self.dt), dim=1)

    def _reward_smoothness(self):
        return torch.sum(
            torch.square(self.actions - self.last_actions - self.last_actions + self.last_last_actions), dim=1
        )

    def _reward_torques(self):
        return torch.sum(torch.square(self.torques / self.p_gains.unsqueeze(0).clamp(min=1e-6)), dim=1)

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.robot.data.joint_vel.torch), dim=1)

    def _reward_dof_pos_limits(self):
        dof_pos = self.robot.data.joint_pos.torch
        out = -(dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.0)
        out += (dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.0)
        return torch.sum(out, dim=1)

    def _reward_dof_vel_limits(self):
        dof_vel = self.robot.data.joint_vel.torch
        return torch.sum(
            (torch.abs(dof_vel) - self.dof_vel_limits * self.cfg.soft_dof_vel_limit).clip(min=0.0), dim=1
        )

    def _reward_torque_limits(self):
        return torch.sum(
            (torch.abs(self.torques) - self.torque_limits * self.cfg.soft_torque_limit).clip(min=0.0), dim=1
        )

    def _reward_deviation_waist_pitch_joint(self):
        dof_pos = self.robot.data.joint_pos.torch
        idx = self.waist_joint_indices[2]
        return torch.square(dof_pos[:, idx] - self.default_dof_pos[:, idx])
