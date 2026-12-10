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
from isaaclab.utils.math import quat_apply, quat_apply_inverse, sample_uniform

from goalkeeper.assets import (
    BALL_MASS,
    BALL_RADIUS,
    G1_FOOT_SOLE_OFFSET_Z,
    G1_INIT_JOINT_POS,
    G1_INIT_ROOT_Z,
    G1_JOINT_NAMES,
    damping_for_joint,
    stiffness_for_joint,
)
from goalkeeper.utils.motion_lib import MotionLib, load_imitation_dataset

from .goalkeeper_env_cfg import (
    AMP_STYLE_KEYS,
    AMP_STYLE_TO_REGION,
    GoalkeeperEnvCfg,
    classify_recorded_trajectories,
    median_recorded_catch_xy,
    recorded_release_index,
    shift_recorded_ball_pos,
)

# One-shot terms that must not be multiplied by control dt. A save happens on
# one step; scaling it by dt (~0.02) made a full catch worth ~1.6 while
# ``alive`` paid ~300 per episode, so standing still dominated.
ABSOLUTE_REWARD_KEYS = frozenset({"termination", "stopball", "success"})
from .tuning_presets import apply_play_overrides  # noqa: F401  (re-exported for callers)

# Back-compat alias for imports that still expect AMP_MOTION_KEYS.
AMP_MOTION_KEYS = AMP_STYLE_KEYS


def _apply_keeper_lock_window(cfg: GoalkeeperEnvCfg) -> None:
    """Extend the episode across ``keeper_lock_s`` and set the ball trigger.

    cosoccer freezes the keeper while the kicker winds up; the ball is kicked
    at the strike frame and is NOT held by the lock. This env has no kicker,
    so the ball is held at the serve point until the measured strike time
    (``keeper_ball_trigger_s``) and then launched — independent of the keeper
    freeze window (``keeper_lock_s``). ``episode_length_s`` grows by the lock
    so the keeper has time to react after release. Safe to re-call; a second
    call with the same values does not add the duration again.
    """
    lock_s = float(getattr(cfg, "keeper_lock_s", 0.0) or 0.0)
    added = float(getattr(cfg, "_keeper_lock_added_s", 0.0) or 0.0)
    # Ball trigger delay (measured kicker strike time), independent of the lock.
    trigger_s = float(getattr(cfg, "keeper_ball_trigger_s", 0.0) or 0.0)
    step_dt = float(cfg.sim.dt) * int(cfg.decimation)
    if trigger_s > 0.0:
        cfg.ball_spawn_delay_steps = max(int(cfg.ball_spawn_delay_steps), max(1, int(round(trigger_s / step_dt))))
    if lock_s <= 0.0:
        if added != 0.0:
            cfg.episode_length_s = float(cfg.episode_length_s) - added
            cfg._keeper_lock_added_s = 0.0
        return
    if added != lock_s:
        cfg.episode_length_s = float(cfg.episode_length_s) - added + lock_s
        cfg._keeper_lock_added_s = lock_s


class GoalkeeperEnv(DirectRLEnv):
    cfg: GoalkeeperEnvCfg

    def __init__(self, cfg: GoalkeeperEnvCfg, render_mode: str | None = None, **kwargs):
        # NOTE: apply_play_overrides() is intentionally NOT called here. The play
        # scripts (play_himppo.py, play_recorded_balls.py, eval_himppo.py) call it
        # themselves before gym.make, and may override fields afterwards (e.g.
        # --episode_length_s). Re-applying it here would clobber those user
        # overrides -- in particular resetting episode_length_s back to the play
        # default (5 s), which made episodes time out before a delayed recorded
        # ball could reach the keeper.
        _apply_keeper_lock_window(cfg)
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

        # Ball / region bookkeeping (optionally restricted via cfg.amp.styles).
        style_ids = self._resolve_active_style_ids()
        num_styles = len(style_ids)
        per = n // num_styles
        rem = n - per * num_styles
        regions = []
        for i, region_id in enumerate(style_ids):
            count = per + (1 if i < rem else 0)
            regions.append(torch.full((count,), region_id, dtype=torch.long, device=d))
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
        self.catchstep = self.cfg.catchstep_init * torch.ones(n, dtype=torch.int, device=d)
        self.dist = 5.0 * torch.ones(n, device=d)
        # Effector (hand for regions 0-3, foot for 4/5) world pos used by
        # _reward_stopball to tell a foot/hand save from a body block.
        self.effector_pos = torch.zeros(n, 3, device=d)
        # Pelvis world pos used to reject butt/pelvis blocks in _reward_stopball.
        self.pelvis_pos = torch.zeros(n, 3, device=d)
        self.ball_vel = torch.zeros(n, device=d)
        # Speed (m/s) at launch, used to grade how much of the shot the hand killed.
        self.ball_launch_speed = torch.ones(n, device=d)
        self.has_in_air = torch.zeros(n, dtype=torch.bool, device=d)
        self.stop_flag = torch.zeros(n, device=d)
        self.success_flag = torch.zeros(n, device=d)
        # success_flag stays 1 after a save; this marks that the one-shot bonus was paid.
        self.success_rewarded = torch.zeros(n, device=d)
        self.success_rate = torch.zeros(n, 3, device=d)
        self.ball_start = torch.zeros(n, 3, device=d)
        self.ball_end = torch.zeros(n, 3, device=d)
        self.ball_last = torch.zeros(n, 3, device=d)
        self._pending_ball_vel = torch.zeros(n, 3, device=d)
        self._ball_launched = torch.zeros(n, dtype=torch.bool, device=d)
        self.vanish_step = torch.randint(0, 30, (n,), device=d)
        self.startstep = self._sample_startstep()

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
        # Unit +x vector for _reward_faceforward (torso facing-forward check).
        self._unit_x = torch.tensor([1.0, 0.0, 0.0], device=d).expand(n, 3)

        # Cached policy / critic obs for HIM runner get_*_observations().
        self.obs_buf = torch.zeros(n, self.actor_obs_length, device=d)
        self.privileged_obs_buf = torch.zeros(n, self.num_privileged_obs, device=d)

        # Recorded kicked-ball trajectories (optional; replaces synthetic
        # ballistic serving when ``cfg.ball_trajectory_file`` is set).
        self._recorded_start_pos = None  # (T, 3) release-frame pose per trajectory
        self._recorded_start_vel = None  # (T, 3) release-frame velocity per trajectory
        self._recorded_end_pos = None    # (T, 3) last-frame pose (for end_target prior)
        self._num_recorded = 0
        self._recorded_regions = torch.empty(0, dtype=torch.long, device=d)
        # (2,) keeper-local xy where recorded balls cross catch height, or None.
        self._keeper_place_offset = None
        # Stage-1b kinematic slow-motion replay: full recorded pose/velocity
        # sequences (padded to max length) so the ball can be driven along the
        # exact recorded path at a stretched clock. ``_playback_traj_idx`` maps
        # each env to the recorded trajectory it is replaying; ``_playback_t``
        # is the per-env playback clock in recorded-frame units since release.
        self._recorded_pos_full = None     # (num_recorded, max_T, 3) shifted to served coords
        self._recorded_vel_full = None     # (num_recorded, max_T, 3)
        self._recorded_len = torch.empty(0, dtype=torch.long, device=d)
        self._recorded_release = torch.empty(0, dtype=torch.long, device=d)
        self._playback_traj_idx = torch.zeros(n, dtype=torch.long, device=d)
        self._playback_t = torch.zeros(n, device=d)
        # Per-env kinematic state: position (served-coord local) and FULL
        # trajectory-time velocity. During the recording these are snapped from
        # the recorded frames; after the recording they are integrated with
        # gravity at the slowed clock so the ball keeps following the SAME
        # spatial parabola (and lands at the same point) as the original flight.
        self._kin_pos = torch.zeros(n, 3, device=d)
        self._kin_vel_tau = torch.zeros(n, 3, device=d)
        # Per-env flag: once the kinematic ball touches the ground we hand it
        # back to physics (sim ground contact handles bouncing/rolling) and stop
        # overriding it. Lets the ball slide/bounce after landing instead of
        # being frozen or sinking.
        self._kin_done = torch.zeros(n, dtype=torch.bool, device=d)
        # Kinematic stand, matching cosoccer ``keeper_lock_s``. Pose is rewritten
        # every physics substep while ``_keeper_active_steps < _keeper_lock_steps``.
        lock_s = float(self.cfg.keeper_lock_s)
        self._keeper_lock_steps = int(round(lock_s / float(self.step_dt))) if lock_s > 0.0 else 0
        self._keeper_active_steps = torch.zeros(n, dtype=torch.long, device=d)
        self._keeper_freeze_pose = torch.zeros(n, 7, device=d)
        self._keeper_freeze_pose[:, 3] = 1.0
        self._keeper_freeze_dof = torch.zeros(n, self.num_dofs, device=d)
        self._keeper_zero_root_vel = torch.zeros(n, 6, device=d)
        self._keeper_zero_dof_vel = torch.zeros(n, self.num_dofs, device=d)
        self._keeper_hold = None
        if self._keeper_lock_steps > 0:
            print(
                f"[INFO] GoalkeeperEnv: keeper root and joints frozen for {lock_s:.2f}s "
                f"({self._keeper_lock_steps} steps), ball hidden until release. "
                f"Ball launch delay={int(self.cfg.ball_spawn_delay_steps)} steps "
                f"(keeper_ball_trigger_s={float(self.cfg.keeper_ball_trigger_s):.2f}s, independent). "
                f"episode_length_s={float(self.cfg.episode_length_s):.2f}s (includes the lock)."
            )
        self._load_recorded_balls()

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
        self.reward_scales = {}
        for key, value in self.cfg.rew_scales.items():
            if value == 0.0:
                continue
            self.reward_scales[key] = float(value) if key in ABSOLUTE_REWARD_KEYS else float(value) * self.dt
        self.reward_names: list[str] = []
        self.reward_functions: list = []
        for name in self.reward_scales:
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

    def _resolve_active_styles(self) -> list[str]:
        """Return validated AMP style names from ``cfg.amp.styles``."""
        styles = list(getattr(self.cfg.amp, "styles", AMP_STYLE_KEYS) or AMP_STYLE_KEYS)
        if not styles:
            raise ValueError("cfg.amp.styles is empty; provide at least one AMP style.")
        unknown = [s for s in styles if s not in AMP_STYLE_TO_REGION]
        if unknown:
            raise ValueError(
                f"Unknown AMP styles {unknown}. Choose from {list(AMP_STYLE_KEYS)}."
            )
        # Preserve canonical order, drop duplicates.
        ordered = [k for k in AMP_STYLE_KEYS if k in set(styles)]
        return ordered

    def _resolve_active_style_ids(self) -> list[int]:
        return [AMP_STYLE_TO_REGION[k] for k in self._resolve_active_styles()]

    def _init_motions(self):
        """Load selected region motion libraries for AMP expert sampling."""
        self.motions: dict[str, MotionLib] = {}
        if not self.cfg.amp.enabled:
            return

        active_styles = self._resolve_active_styles()
        folder = self.cfg.dataset.folder
        mapping_path = self.cfg.dataset.joint_mapping
        multidataset, mapping = load_imitation_dataset(folder, mapping_path)
        missing = [k for k in active_styles if k not in multidataset]
        if missing:
            raise FileNotFoundError(
                f"AMP motion files missing under {folder}: {missing}. "
                f"Found keys: {sorted(multidataset.keys())}"
            )

        # Gym joint order so expert AMP obs match ``get_amp_observations`` / goalkeeper.pt.
        for key in active_styles:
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

    def _sample_startstep(self) -> int:
        lo = int(self.cfg.startstep_offset_min)
        hi = int(self.cfg.startstep_offset_max)
        if lo > hi:
            lo, hi = hi, lo
        return int(self.cfg.catchstep_init) - random.randint(lo, hi)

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
        # Pelvis (hip/butt) world position -- used by _reward_stopball to reject
        # body blocks: a save only counts if the pelvis is far from the ball, so
        # a squat that drops the butt onto a ground ball can't farm stopball.
        self.pelvis_pos[:] = body_pos[:, self.upper_body_index]

        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        goal_x = self._goal_plane_x()

        ball_local_x = ball_pos[:, 0] - goal_x
        # Widen the tracking window so the effector (hand/foot) follows the
        # actual ball earlier, rather than only reacting in the last 0.5 m.
        # This encourages the keeper to extend the hand toward the ball in
        # flight instead of waiting at the predicted landing spot.
        approach = (ball_local_x < 1.5) & (ball_local_x > 0.1) & (ball_lin_vel[:, 0] - self.ball_vel < 2.0)
        approach_ids = approach.nonzero(as_tuple=False).flatten()
        self.end_target[approach_ids] = ball_pos[approach_ids].clone()
        self.end_target[:, 0] = torch.clip(
            self.end_target[:, 0], min=goal_x + 0.1, max=goal_x + 1.0
        )

        hand_pos = body_pos[:, self.hand_indices]
        hand_l, hand_r = hand_pos[:, 0], hand_pos[:, 1]
        # Step saves (regions 4/5) block ground balls with the foot, not the hand.
        foot_pos = body_pos[:, self.contact_feet_indices]
        foot_l, foot_r = foot_pos[:, 0], foot_pos[:, 1]
        for region, effector in (
            (0, hand_l),
            (1, hand_r),
            (2, hand_l),
            (3, hand_r),
            (4, foot_l),
            (5, foot_r),
        ):
            mask = self.end_regions == region
            if mask.any():
                self.dist[mask] = torch.norm(self.end_target[mask] - effector[mask], dim=1)
                self.effector_pos[mask] = effector[mask]

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def _keeper_lock_mask(self):
        """Envs still inside the kinematic freeze. ``None`` if the lock is disabled."""
        if self._keeper_lock_steps <= 0:
            return None
        return self._keeper_active_steps < self._keeper_lock_steps

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        locked = self._keeper_lock_mask()
        hold = locked is not None and bool(locked.any().item())
        self._keeper_hold = locked if hold else None
        if hold:
            actions = actions.clone()
            actions[locked] = 0.0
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
        if hold:
            self.torques[locked] = 0.0

        # Ball drag + optional velocity nudge (Gym _randomize_balls).
        self._apply_ball_forces()
        if self.cfg.push_robots and (self.common_step_counter % self.push_interval == 0):
            self._push_robots()

        self.catchstep -= 1
        if hold:
            # catchstep >= startstep zeros the actor ball position. Keep it
            # there so the visibility window starts when the body is released.
            self.catchstep[locked] = self.startstep
        self._maybe_launch_ball()
        if self._keeper_lock_steps > 0:
            self._keeper_active_steps += 1

    def _apply_action(self) -> None:
        hold = self._keeper_hold
        if hold is not None:
            ids = hold.nonzero(as_tuple=False).flatten()
            # Snap root and joints back to the planted stand and clear every
            # velocity so this substep adds no displacement.
            self.robot.write_root_pose_to_sim_index(
                root_pose=self._keeper_freeze_pose[ids], env_ids=ids
            )
            self.robot.write_root_velocity_to_sim_index(
                root_velocity=self._keeper_zero_root_vel[ids], env_ids=ids
            )
            self.robot.write_joint_position_to_sim_index(
                position=self._keeper_freeze_dof[ids], env_ids=ids
            )
            self.robot.write_joint_velocity_to_sim_index(
                velocity=self._keeper_zero_dof_vel[ids], env_ids=ids
            )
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

    def _maybe_launch_ball(self) -> None:
        delay = int(self.cfg.ball_spawn_delay_steps)
        if delay <= 0:
            return
        launch_ids = (
            (~self._ball_launched)
            & (self.episode_length_buf >= delay)
        ).nonzero(as_tuple=False).flatten()
        if len(launch_ids) == 0:
            return
        root_vel = torch.zeros(len(launch_ids), 6, device=self.device)
        root_vel[:, :3] = self._pending_ball_vel[launch_ids]
        self.ball.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=launch_ids)
        self._ball_launched[launch_ids] = True
        self.ball_vel[launch_ids] = self._pending_ball_vel[launch_ids, 0]

    def _hold_ball_before_launch(self) -> None:
        delay = int(self.cfg.ball_spawn_delay_steps)
        if delay <= 0:
            return
        hold_ids = (~self._ball_launched).nonzero(as_tuple=False).flatten()
        if len(hold_ids) == 0:
            return
        ball_pose = torch.zeros(len(hold_ids), 7, device=self.device)
        ball_pose[:, :3] = self.ball_start[hold_ids]
        ball_pose[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.ball.write_root_pose_to_sim_index(root_pose=ball_pose, env_ids=hold_ids)
        self.ball.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(len(hold_ids), 6, device=self.device),
            env_ids=hold_ids,
        )

    def _apply_ball_forces(self):
        self._hold_ball_before_launch()
        # Stage-1b kinematic slow-motion replay: drive the ball along the exact
        # recorded path (pose override) at a stretched clock. Bypasses physics
        # integration for the ball entirely; gravity droop over one step is
        # re-snapped next step (sub-cm). Only active for launched envs; the
        # not-yet-launched ones are held by _hold_ball_before_launch above.
        if self._num_recorded > 0 and bool(getattr(self.cfg, "recorded_ball_kinematic", False)):
            self._drive_recorded_ball_kinematic()
            return
        # Recorded kicks are free flight after the foot leaves the ball: the
        # cosoccer recorder has no drag and no velocity noise. Leaving the
        # synthetic drag on makes the replay slower and lower than the recording.
        if self._num_recorded > 0:
            return
        pending = int(self.cfg.ball_spawn_delay_steps) > 0
        if pending and not self._ball_launched.any():
            return
        active = self._ball_launched if pending else torch.ones(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        if not active.any():
            return
        # Apply drag in velocity space. Permanent-wrench GPU apply hits
        # misaligned-address errors with the converted ball USD on some drivers.
        airforce = self._compute_drag_force()
        if not self.cfg.play:
            airforce = airforce + torch.empty_like(airforce).uniform_(-0.5, 0.5)
        if pending:
            airforce = airforce * active.unsqueeze(-1)
        root_vel = self.ball.data.root_vel_w.torch.clone()
        root_vel[:, :3] = root_vel[:, :3] + airforce * (self.physics_dt / BALL_MASS)

        if self.common_step_counter > 0 and (self.common_step_counter % self.ball_interval == 0):
            max_vel = self.cfg.max_ball_vel
            delta = sample_uniform(-max_vel, max_vel, root_vel[:, :3].shape, self.device)
            if pending:
                delta = delta * active.unsqueeze(-1)
            root_vel[:, :3] = root_vel[:, :3] + delta

        if pending:
            root_vel[~active] = 0.0
        self.ball.write_root_velocity_to_sim_index(root_velocity=root_vel)

    def _compute_drag_force(self, rho=1.225, drag_coeff=0.47, radius=BALL_RADIUS) -> torch.Tensor:
        velocity = self.ball.data.root_lin_vel_w.torch
        cross_area = math.pi * (radius**2)
        speed = torch.norm(velocity, dim=1, keepdim=True)
        return -0.5 * rho * drag_coeff * cross_area * speed * velocity

    def _drive_recorded_ball_kinematic(self) -> None:
        """Stage-1b: drive the ball along the recorded path at a stretched clock.

        The ball follows the EXACT recorded spatial path (and lands at the same
        point as the original full-speed flight), only s times slower. Two phases:

        * In-recording: snap pos/vel from the interpolated recorded frames. The
          written sim velocity is s * recorded_vel (the apparent slowed speed).
        * Past-recording (the cosoccer recorder stops mid-flight, before the
          ball lands): keep integrating the SAME parabola with the FULL recorded
          end velocity and gravity, but advance trajectory-time tau by s*dt per
          step (not dt). Because the spatial parabola is pos(tau)=p0+v0*tau+
          0.5*g*tau^2, sampling it at s-slowed tau yields the identical spatial
          curve -- so the landing point matches the original. We must NOT hand
          the ball to physics with a scaled velocity: real gravity + s*v lands
          short (the bug this fixes). Gravity is integrated here (not by the
          sim) so it stays consistent with the slowed clock; the pose override
          each step cancels any sim gravity droop.

        Not-yet-launched envs are left to _hold_ball_before_launch.
        """
        if not self._ball_launched.any():
            return
        s = float(getattr(self.cfg, "recorded_ball_vel_scale", 1.0))
        g = 9.81
        dtau = s * self.dt                       # trajectory-time advance per control step
        launched = self._ball_launched.nonzero(as_tuple=False).flatten()
        traj = self._playback_traj_idx[launched]
        release = self._recorded_release[traj]
        flen = self._recorded_len[traj].float()
        f = release.float() + self._playback_t[launched]   # float frame index since release
        in_rec = f < (flen - 1.0)

        # --- in-recording: snap from the recording (exact path) ---
        if in_rec.any():
            drv = launched[in_rec]
            traj_d = traj[in_rec]
            fd = torch.clamp(f[in_rec], max=(flen[in_rec] - 2.0))
            f0 = fd.floor().long()
            frac = (fd - f0.float()).unsqueeze(-1)
            pos0 = self._recorded_pos_full[traj_d, f0]
            pos1 = self._recorded_pos_full[traj_d, f0 + 1]
            vel0 = self._recorded_vel_full[traj_d, f0]
            vel1 = self._recorded_vel_full[traj_d, f0 + 1]
            self._kin_pos[drv] = pos0 + (pos1 - pos0) * frac
            self._kin_vel_tau[drv] = vel0 + (vel1 - vel0) * frac

        # --- past-recording: integrate the same parabola at the slowed clock ---
        # Only drive envs still in flight and not yet handed to physics.
        active_past = (~in_rec) & (~self._kin_done[launched])
        if active_past.any():
            drv_p = launched[active_past]
            p = self._kin_pos[drv_p].clone()
            v = self._kin_vel_tau[drv_p].clone()
            p = p + v * dtau
            p[:, 2] = p[:, 2] - 0.5 * g * dtau * dtau
            v[:, 2] = v[:, 2] - g * dtau
            # Ground contact: hand the ball to physics (sim handles bouncing/
            # rolling with the last written slowed velocity) -- do NOT force
            # it to stop and do NOT clamp underground. Mark this env done so
            # we stop overriding it and let the sim take over.
            just_landed = (p[:, 2] <= BALL_RADIUS) & (~self._kin_done[drv_p])
            self._kin_done[drv_p[just_landed]] = True
            keep = ~just_landed
            if keep.any():
                drv_k = drv_p[keep]
                self._kin_pos[drv_k] = p[keep]
                self._kin_vel_tau[drv_k] = v[keep]

        # --- write all launched envs still under kinematic control ---
        driving = launched[~self._kin_done[launched]]
        if driving.numel() > 0:
            pos = self._kin_pos[driving].clone()
            vel_app = self._kin_vel_tau[driving] * s
            origins = self.scene.env_origins[driving]
            pose = torch.zeros(len(driving), 7, device=self.device)
            pose[:, :3] = pos + origins
            pose[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
            root_vel = torch.zeros(len(driving), 6, device=self.device)
            root_vel[:, :3] = vel_app
            self.ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=driving)
            self.ball.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=driving)
            self.ball_vel[driving] = torch.norm(vel_app, dim=-1)
        self._playback_t[launched] = self._playback_t[launched] + s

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

    def get_amp_reward_mask(self) -> torch.Tensor:
        """1 while the ball is still in front and untouched, else 0.

        Reference clips are the save itself. Scoring the two seconds of standing
        against a dive pins the discriminator at "fake" for the whole episode,
        so the reach never gets a similarity gradient.
        """
        ball_pos = self.ball.data.root_pos_w.torch
        in_flight = (ball_pos[:, 0] - self._goal_plane_x() > 0.05) & (self.stop_flag == 0)
        return in_flight.float()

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
        knee_low = torch.min(body_pos[:, self.knee_indices, 2], dim=-1).values < self.cfg.termination_knee_height
        gravity_term = torch.norm(self.projected_gravity[:, 0:2], dim=-1) > self.cfg.termination_gravity_xy

        net_forces = self._contact_sensor.data.net_forces_w.torch
        if net_forces is not None and len(self._feet_sensor_ids) > 0:
            foot_forces = net_forces[:, self._feet_sensor_ids]
            sharp = torch.mean(torch.norm(foot_forces, dim=-1), dim=-1) > (
                self.cfg.termination_sharp_contact_mult * self.cfg.max_contact_force
            )
        else:
            sharp = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        terminated = knee_low | gravity_term | sharp
        if not self.cfg.terminate_on_fall:
            terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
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
        length = torch.clip(self.episode_length_buf[env_ids], min=1)
        for key in self.episode_sums:
            summed = self.episode_sums[key][env_ids]
            if key in ABSOLUTE_REWARD_KEYS:
                self.extras["log"][f"Episode_Reward/{key}"] = torch.mean(summed).item()
            else:
                self.extras["log"][f"Episode_Reward/{key}"] = torch.mean(summed / length / self.dt).item()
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
        self._keeper_active_steps[env_ids] = 0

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
            self.startstep = self._sample_startstep()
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
        self._keeper_freeze_dof[env_ids] = joint_pos
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

    def _plant_root_from_feet(self, env_ids: torch.Tensor, root_pose: torch.Tensor) -> torch.Tensor:
        """Shift root z so the lower foot sole sits on the env ground (handles random squat)."""
        # Write a provisional root pose so FK reflects the just-reset joint angles.
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        foot_pos = self.robot.data.body_pos_w.torch[env_ids][:, self.contact_feet_indices]
        foot_quat = self.robot.data.body_quat_w.torch[env_ids][:, self.contact_feet_indices]
        # Sole point ≈ ankle frame origin + local (0, 0, -sole_offset).
        sole_offset = torch.tensor(
            [0.0, 0.0, -G1_FOOT_SOLE_OFFSET_Z], device=self.device, dtype=foot_pos.dtype
        ).view(1, 1, 3)
        sole_pos = foot_pos + quat_apply(foot_quat.reshape(-1, 4), sole_offset.expand_as(foot_pos).reshape(-1, 3)).view(
            foot_pos.shape
        )
        lowest_sole_z = sole_pos[:, :, 2].amin(dim=1)
        ground_z = self.scene.env_origins[env_ids, 2]
        root_pose = root_pose.clone()
        root_pose[:, 2] = root_pose[:, 2] - (lowest_sole_z - ground_z)
        return root_pose

    def _reset_root_and_ball(self, env_ids: torch.Tensor):
        origins = self.scene.env_origins[env_ids]

        root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        # Provisional height; corrected below from foot FK + sole offset.
        # Recorded kicks cross catch height behind the env origin, so the
        # keeper stands on that point instead of in front of the landing.
        root_pose[:, :3] = origins
        root_pose[:, 2] = origins[:, 2] + G1_INIT_ROOT_Z
        if self._keeper_place_offset is not None:
            root_pose[:, 0] = root_pose[:, 0] + self._keeper_place_offset[0]
            root_pose[:, 1] = root_pose[:, 1] + self._keeper_place_offset[1]
        root_pose[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)  # xyzw
        root_pose = self._plant_root_from_feet(env_ids, root_pose)
        if self.cfg.play or self._keeper_lock_steps > 0:
            root_vel = torch.zeros(len(env_ids), 6, device=self.device)
        else:
            root_vel = sample_uniform(-0.3, 0.3, (len(env_ids), 6), self.device)

        self._keeper_freeze_pose[env_ids] = root_pose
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
        launch_vel = self._pending_ball_vel[env_ids] if int(self.cfg.ball_spawn_delay_steps) > 0 else ball_vel
        self.ball_launch_speed[env_ids] = torch.linalg.vector_norm(launch_vel, dim=-1).clamp(min=1.0)
        self.has_in_air[env_ids] = False
        self.stop_flag[env_ids] = 0.0
        self.success_flag[env_ids] = 0.0
        self.success_rewarded[env_ids] = 0.0
        self.dist[env_ids] = 5.0
        self.effector_pos[env_ids] = 0.0
        self.pelvis_pos[env_ids] = 0.0
        self.ball_last[env_ids] = 0.0
        self.vanish_step[env_ids] = torch.randint(0, 30, (len(env_ids),), device=self.device)
        self._ball_launched[env_ids] = int(self.cfg.ball_spawn_delay_steps) <= 0
        # Only clear the pending launch velocity when delayed launch is disabled.
        # When ball_spawn_delay_steps > 0, assign_ball_states() already stored the
        # recorded/synthetic kick velocity into _pending_ball_vel for _maybe_launch_ball
        # to inject after the delay; zeroing it here would make the ball never move.
        if int(self.cfg.ball_spawn_delay_steps) <= 0:
            self._pending_ball_vel[env_ids] = 0.0

    def _sample_ball_flight_time(self) -> torch.Tensor:
        lo = float(self.cfg.ball_flight_time_min)
        hi = float(self.cfg.ball_flight_time_max)
        if lo > hi:
            lo, hi = hi, lo
        if self.cfg.play:
            # Slower balls give Gym ckpt more recovery time on Isaac Sim.
            lo = max(lo, 0.75)
            hi = max(hi, lo + 0.65)
        return lo + (hi - lo) * torch.rand(1, dtype=torch.float, device=self.device)

    def _load_recorded_balls(self) -> None:
        """Load recorded kicked-ball trajectories from ``cfg.ball_trajectory_file``.

        The initial state is the kick-release frame (first speed burst), not
        frame 0 and not the global speed peak. Frame 0 is still mid-strike.
        A later bounce can outrun the release, and spawning there puts the
        ball next to the keeper instead of ~10 m in front, which is the
        cosoccer serve distance. Physics then integrates gravity only (drag
        is skipped in ``_apply_ball_forces``), matching the recorder. The
        last-frame pose is kept as an ``end_target`` prior for obs/reward.
        """
        path = getattr(self.cfg, "ball_trajectory_file", None)
        if not path:
            return
        import os
        if not os.path.isfile(path):
            raise FileNotFoundError(f"ball_trajectory_file not found: {path}")
        data = torch.load(path, map_location="cpu", weights_only=False)
        trajs = data["trajectories"]
        if not trajs:
            raise ValueError(f"No trajectories in {path}")
        release = []
        start_pos = []
        start_vel = []
        full_pos_list = []   # list of (T_j, 3) per trajectory (for stage-1b kinematic replay)
        full_vel_list = []   # list of (T_j, 3) per trajectory
        for t in trajs:
            vel = t["vel"].float()
            pos = t["pos"].float()
            # First contact is still mid-strike. The release is the local
            # speed peak of that first burst, not a later bounce.
            k = recorded_release_index(vel)
            release.append(k)
            start_pos.append(pos[k])
            start_vel.append(vel[k])
            full_pos_list.append(pos)
            full_vel_list.append(vel)
        release = torch.tensor(release)
        start_pos = torch.stack(start_pos, dim=0)
        start_vel = torch.stack(start_vel, dim=0)
        end_pos = torch.stack([t["pos"][-1] for t in trajs], dim=0).float()
        self._recorded_start_pos = start_pos.to(self.device)
        self._recorded_start_vel = start_vel.to(self.device)
        self._recorded_end_pos = end_pos.to(self.device)
        self._num_recorded = len(trajs)
        # Stand on the median of the balls that are actually served (after
        # start-x / lateral shift), same point play_recorded_balls uses.
        served_pos = shift_recorded_ball_pos(
            start_pos,
            getattr(self.cfg, "recorded_ball_start_x", None),
            float(getattr(self.cfg, "recorded_ball_lateral_shift", 0.0) or 0.0),
        )
        self._keeper_place_offset = self._catch_point_offset(served_pos, start_vel)
        # Tag each trajectory with the style whose landing window it falls into,
        # measured at the keeper plane. Balls that miss every window are dropped
        # so the region head, AMP discriminator, and effector reward all see a
        # consistent label. Without this, --styles would stamp every env with a
        # fixed region while the recorded ball flies anywhere.
        if self._keeper_place_offset is not None:
            keeper_xy = (float(self._keeper_place_offset[0]), float(self._keeper_place_offset[1]))
        else:
            keeper_xy = (0.0, 0.0)
        regions, landing = classify_recorded_trajectories(
            served_pos, start_vel, keeper_xy, float(getattr(self.cfg, "recorded_ball_catch_height", 1.0))
        )
        keep = regions >= 0
        n_dropped = int((~keep).sum().item())
        if n_dropped > 0:
            print(
                f"[INFO] GoalkeeperEnv: dropping {n_dropped}/{len(trajs)} recorded "
                f"trajectories that do not land in any style window "
                f"(y_rel,z outside the six command_ranges)."
            )
        self._recorded_start_pos = served_pos[keep].to(self.device)
        self._recorded_start_vel = start_vel[keep].to(self.device)
        self._recorded_end_pos = end_pos[keep].to(self.device)
        self._recorded_regions = regions[keep].to(self.device)
        self._num_recorded = int(keep.sum().item())
        # Stage-1b kinematic replay needs the full per-trajectory pose/velocity
        # sequences, shifted by the same per-traj delta that placed the release
        # frame at (start_x, y+lateral_shift) so the whole flight translates
        # consistently. Pad to max length with the last valid frame so clamping
        # beyond the recording holds the landing pose.
        max_t = max(int(p.shape[0]) for p in full_pos_list)
        delta = served_pos - start_pos  # (N, 3) per-traj translation applied to release frame
        pos_pad = torch.zeros(len(trajs), max_t, 3, dtype=torch.float)
        vel_pad = torch.zeros(len(trajs), max_t, 3, dtype=torch.float)
        len_pad = torch.zeros(len(trajs), dtype=torch.long)
        for j, (p, v) in enumerate(zip(full_pos_list, full_vel_list)):
            tj = p.shape[0]
            pos_pad[j, :tj] = p + delta[j].unsqueeze(0)
            vel_pad[j, :tj] = v
            if tj < max_t:  # repeat last frame for clamping safety
                pos_pad[j, tj:] = pos_pad[j, tj - 1]
                vel_pad[j, tj:] = vel_pad[j, tj - 1]
            len_pad[j] = tj
        self._recorded_pos_full = pos_pad[keep].to(self.device)
        self._recorded_vel_full = vel_pad[keep].to(self.device)
        self._recorded_len = len_pad[keep].to(self.device)
        self._recorded_release = release[keep].to(self.device)
        if self._num_recorded == 0:
            raise ValueError(
                f"No recorded trajectories land in a style window for {path}; "
                f"check recorded_ball_start_x / lateral_shift or re-record closer kicks."
            )
        # Histogram of kept styles.
        style_names = list(AMP_STYLE_KEYS)
        counts = [int((self._recorded_regions == i).sum().item()) for i in range(6)]
        kept_str = ", ".join(f"{style_names[i]}={counts[i]}" for i in range(6) if counts[i])
        print(
            f"[INFO] GoalkeeperEnv: kept {self._num_recorded} tagged trajectories "
            f"({kept_str})."
        )
        print(
            f"[INFO] GoalkeeperEnv: loaded {self._num_recorded} recorded ball "
            f"trajectories from {path} (replacing synthetic ballistic serving). "
            f"release frame [{int(release.min())},{int(release.max())}], "
            f"start x: [{start_pos[:,0].min():.2f},{start_pos[:,0].max():.2f}] m, "
            f"mean speed {torch.norm(start_vel,dim=-1).mean():.2f} m/s, "
            f"mean vz {start_vel[:,2].mean():.2f} m/s"
        )
        if self._keeper_place_offset is not None:
            ox, oy = self._keeper_place_offset.tolist()
            print(
                f"[INFO] GoalkeeperEnv: keeper placed at the z="
                f"{float(self.cfg.recorded_ball_catch_height):.2f} m catch point "
                f"(x={ox:.2f} m, y={oy:.2f} m). At the origin the ball is still overhead."
            )

    def _catch_point_offset(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor | None:
        """Median keeper-local (x, y) where the served ball descends through catch height.

        ``pos`` / ``vel`` are release-frame states after spawn shifts, shape (N, 3).
        Returns None when placement is disabled or no trajectory reaches the height.
        """
        if not getattr(self.cfg, "recorded_ball_place_keeper", False):
            return None
        height = float(getattr(self.cfg, "recorded_ball_catch_height", 1.0))
        med = median_recorded_catch_xy(pos.detach().cpu(), vel.detach().cpu(), height)
        if med is None:
            return None
        return med.to(self.device)

    def _goal_plane_x(self) -> torch.Tensor:
        """World x of the goal line: env origin, or the keeper's catch-point x."""
        x = self.scene.env_origins[:, 0]
        if self._keeper_place_offset is not None:
            x = x + self._keeper_place_offset[0]
        return x

    def assign_ball_states(self, ball_ids: torch.Tensor, g: float = 9.81) -> torch.Tensor:
        dtype = torch.float
        device = self.device
        n = len(ball_ids)

        self.catchstep[ball_ids] = int(self.cfg.catchstep_init)

        # --- recorded-ball replay: pure initial conditions from a kicked ball ---
        if self._num_recorded > 0:
            if self.cfg.ball_trajectory_random:
                idx = torch.randint(0, self._num_recorded, (n,), device=device)
            else:
                idx = torch.arange(n, device=device) % self._num_recorded
            ball_vel = self._recorded_start_vel[idx].clone()
            lateral_shift = float(getattr(self.cfg, "recorded_ball_lateral_shift", 0.0) or 0.0)
            # Same shift the keeper offset was computed from, so the stand point
            # stays on the median of these served flights.
            ball_start_local = shift_recorded_ball_pos(
                self._recorded_start_pos[idx],
                getattr(self.cfg, "recorded_ball_start_x", None),
                lateral_shift,
            )
            ball_end_local = self._recorded_end_pos[idx].clone()
            if lateral_shift != 0.0:
                ball_end_local[:, 1] += lateral_shift
            # Stamp each env with the style label of the trajectory it just drew,
            # so the region head / AMP / effector reward match this ball's landing.
            self.end_regions[ball_ids] = self._recorded_regions[idx]

            origins = self.scene.env_origins[ball_ids]
            self.ball_start[ball_ids] = ball_start_local + origins
            self.ball_start[ball_ids, 2] = ball_start_local[:, 2]
            self.ball_end[ball_ids] = ball_end_local + origins
            self.ball_end[ball_ids, 2] = ball_end_local[:, 2]
            # end_target prior: where the recorded ball ended up (keeper-local +
            # origin). The dynamic approach detector in _refresh_state refines
            # this once the ball is in flight.
            self.end_target[ball_ids] = ball_end_local + origins
            self._pending_ball_vel[ball_ids] = ball_vel
            # Stage-1b kinematic replay: remember which recorded trajectory each
            # env is replaying and reset its playback clock. Motion is driven
            # by _apply_ball_forces (pose override), so the launch velocity is
            # irrelevant -- zero the pending vel to avoid a physics kick.
            if self._recorded_pos_full is not None and bool(getattr(self.cfg, "recorded_ball_kinematic", False)):
                self._playback_traj_idx[ball_ids] = idx
                self._playback_t[ball_ids] = 0.0
                self._pending_ball_vel[ball_ids] = 0.0
                # Seed kinematic state at the release frame (served-coord local pos,
                # full recorded release velocity). _drive_recorded_ball_kinematic
                # refreshes these from the recording each step while in-flight.
                self._kin_pos[ball_ids] = ball_start_local
                self._kin_vel_tau[ball_ids] = self._recorded_start_vel[idx]
                self._kin_done[ball_ids] = False
                # Kinematic replay drives the ball via pose override; return zero
                # velocity so _reset_idx writes no physics kick at reset.
                self._ball_launched[ball_ids] = int(self.cfg.ball_spawn_delay_steps) <= 0
                return torch.zeros_like(ball_vel)
            if int(self.cfg.ball_spawn_delay_steps) > 0:
                self._ball_launched[ball_ids] = False
                return torch.zeros_like(ball_vel)
            self._ball_launched[ball_ids] = True
            return ball_vel

        # --- default: synthetic ballistic serving between random start/end ---
        ball_start_local = torch.stack(
            [
                1.0 * torch.rand(n, dtype=dtype, device=device) + 3.0,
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

        t_flight = self._sample_ball_flight_time()

        self.end_target[ball_ids] = self.ball_start[ball_ids] + delta_pos * catch_prop

        ball_vel = torch.empty_like(delta_pos)
        ball_vel[:, 0:2] = delta_pos[:, 0:2] / t_flight
        ball_vel[:, 2] = (delta_pos[:, 2] + 0.5 * g * t_flight**2) / t_flight
        self._pending_ball_vel[ball_ids] = ball_vel
        if int(self.cfg.ball_spawn_delay_steps) > 0:
            self._ball_launched[ball_ids] = False
            return torch.zeros_like(ball_vel)
        self._ball_launched[ball_ids] = True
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
        # Pay only while the ball is still in front and untouched. The flight
        # is ~0.4 s of a 3 s episode; scoring the whole episode let a hand
        # resting near the landing spot farm this term after the ball had gone.
        # Body lateral speed is not a multiplier: shuffling was outscoring an
        # actual arm extension.
        ball_pos = self.ball.data.root_pos_w.torch
        goal_x = self._goal_plane_x()
        in_flight = (ball_pos[:, 0] - goal_x > 0.05) & (self.stop_flag == 0)
        hand_reach = torch.exp(-self.dist / 0.25)
        upright = 1.0 - torch.clip(torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1), 0.0, 1.0)
        return hand_reach * in_flight.float() * upright

    def _reward_success(self):
        # One-shot. success_flag stays 1 for the rest of the episode; paying it
        # every step turned one rare save into ~+1800 and swamped the batch.
        # stopball sets the flag after this function in the same step, so the
        # bonus lands on the following step.
        fresh = (self.success_flag > 0.0) & (self.success_rewarded == 0.0)
        self.success_rewarded[fresh] = 1.0
        return fresh.float()

    def _reward_stopball(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        goal_x = self._goal_plane_x()
        changevel = (ball_lin_vel[:, 0] - self.ball_vel > self.cfg.stopball_changevel_th) & ((ball_pos[:, 0] - goal_x) > 0.0)
        stopped_ids = (changevel | ((ball_pos[:, 0] - goal_x) < 0.0)).nonzero(as_tuple=False).flatten()
        # Gate the stop on the intended effector (hand/foot) being near the
        # ball's actual stop position AND the pelvis being far from the ball.
        # Foot-near-ball alone can't tell a foot save from a butt block when the
        # robot squats (butt drops next to the foot); requiring the pelvis far
        # rejects saves where the body is the blocking surface. A body/torso
        # block gets 0 reward + a matching penalty and isn't counted as success.
        eff_near_ball = torch.norm(ball_pos - self.effector_pos, dim=-1) < self.cfg.stopball_reach_th
        pelvis_far_ball = torch.norm(ball_pos - self.pelvis_pos, dim=-1) > self.cfg.stopball_pelvis_far_th
        legit_save = eff_near_ball & pelvis_far_ball
        first_stop = (self.stop_flag == 0) & changevel
        # Grade the legit-save reward by how fully the ball was stopped.
        # changevel only checks the x-velocity reversal, so a ball deflected in
        # x but still sliding sideways in y would otherwise earn the full
        # +stopball. A true full stop (residual speed norm below threshold) gets
        # +1; a mere x-deflection that leaves the ball still moving gets a
        # reduced fraction (stopball_partial_frac, default 0.5) so the policy
        # gets a clear gradient toward fully killing the ball's velocity rather
        # than just deflecting it in x.
        residual_speed = torch.norm(ball_lin_vel, dim=-1)
        # Fraction of the launch speed the contact removed. A 9 m/s shot slowed
        # to 6 m/s scores 0.33; slowed to 3 m/s scores 0.67. The old binary
        # (full credit only under 1 m/s, otherwise a flat 0.5) paid a light tap
        # the same as a real block, so the hand never learned to absorb.
        incoming = self.ball_launch_speed.clamp(min=1.0)
        save_grade = ((incoming - residual_speed) / incoming).clamp(0.0, 1.0)
        full_stop = residual_speed < float(self.cfg.stopball_success_speed)
        # Legit foot/hand save: +stopball (graded by residual speed). Body/torso
        # block: a SMALL penalty (0.125 * stopball = -10 at scale 80), NOT
        # -stopball. A full -stopball traps the keeper in negative territory:
        # standing in the goal means the ball naturally hits its legs/body
        # (passive block), and -80/step for those passive contacts leaves no
        # room to explore foot saves. -10 keeps a mild "don't present the body"
        # nudge without locking the policy into the squat-and-freeze local optimum.
        rew_stop = save_grade * first_stop * legit_save - 0.125 * first_stop * (~legit_save)
        # success_flag (and thus the success metric + _reward_success) only
        # counts FULL stops — a ball still sliding sideways is not a completed
        # save. Partial/x-only deflections still earn the graded stopball
        # reward above, so the gradient is preserved without inflating the
        # reported success rate.
        success_ids = (first_stop & legit_save & full_stop).nonzero(as_tuple=False).flatten()
        self.success_flag[success_ids] = 1.0
        self.stop_flag[stopped_ids] = 1.0
        return rew_stop

    def _reward_ball_lateral_vel(self):
        """Dense shaping penalty on residual lateral (y) ball speed AFTER contact.

        Original version fired whenever the effector was near the ball, which
        also penalised the legitimate approach phase (the ball is supposed to
        be moving laterally while the keeper intercepts it). This redesigned
        version fires only once the ball has been contacted (stop_flag set by
        _reward_stopball's changevel/ball-behind gate) AND the effector is
        still near the ball AND the ball is not yet fully stopped. It targets
        the actual failure mode — a ball touched/deflected in x but still
        sliding sideways — giving a continuous gradient toward fully killing
        the lateral velocity. Returns 0 during free flight and approach.
        """
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        eff_near_ball = torch.norm(ball_pos - self.effector_pos, dim=-1) < self.cfg.stopball_reach_th
        post_contact = self.stop_flag > 0
        residual_speed = torch.norm(ball_lin_vel, dim=-1)
        not_stopped = residual_speed >= self.cfg.stopball_max_residual_speed
        lateral_speed = torch.abs(ball_lin_vel[:, 1])
        return lateral_speed * (post_contact & eff_near_ball & not_stopped).float()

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
        behind = (ball_pos[:, 0] - self._goal_plane_x() < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        return torch.exp(torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1) * -3) * behind

    def _reward_penalize_kneeheight(self):
        z = self.robot.data.body_pos_w.torch[:, self.knee_indices, 2]
        return (torch.min(z, dim=-1).values < self.cfg.penalize_knee_height_threshold).float()

    def _reward_penalize_pelvislow(self):
        """Penalise the pelvis dropping below a standing height.

        Complements _reward_penalize_kneeheight: a hip-flex squat (the
        squat-and-freeze local optimum) keeps the knees above the knee-height
        threshold while dropping the pelvis toward the ball, so knee-height
        alone can't catch it. This fires 1.0 whenever the pelvis world z falls
        below penalize_pelvis_low_threshold, directly taxing the crouch that
        lets the keeper body-block ground balls instead of stepping to save.
        """
        return (self.pelvis_pos[:, 2] < self.cfg.penalize_pelvis_low_threshold).float()

    def _reward_postangvel(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        behind = (ball_pos[:, 0] - self._goal_plane_x() < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        return torch.exp(torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1) * -3) * behind

    def _reward_postlinvel(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        behind = (ball_pos[:, 0] - self._goal_plane_x() < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        return torch.exp(torch.sum(torch.square(self.base_lin_vel[:, 0:1]), dim=1) * -3) * behind

    def _reward_postupperdofpos(self):
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        behind = (ball_pos[:, 0] - self._goal_plane_x() < 0.0) | (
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
        behind = (ball_pos[:, 0] - self._goal_plane_x() < 0.0) | (
            ball_lin_vel[:, 0] - self.ball_vel > 2.0
        )
        dof_pos = self.robot.data.joint_pos.torch
        mse = torch.sum(
            torch.square(dof_pos[:, self.waist_joint_indices] - self.default_dof_pos[:, self.waist_joint_indices]),
            dim=-1,
        )
        return torch.exp(-3 * mse) * behind

    def _reward_stayonline(self):
        return torch.clip(torch.abs(self.torso_pos[:, 0] - self._goal_plane_x()), 0.2, 1.2) - 0.2

    def _reward_noretreat(self):
        return -1 * torch.clip(self.base_lin_vel[:, 0], -1.0, 0.0)

    def _reward_alive(self):
        """Upright survival bonus for stand-stage finetune (always-on dense signal)."""
        tilt = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        return torch.exp(tilt * -5.0)

    def _reward_termination(self):
        """One-shot fall penalty. Timeout is not a fall (uses reset_terminated)."""
        terminated = getattr(self, "reset_terminated", None)
        if terminated is None:
            return torch.zeros(self.num_envs, device=self.device)
        return terminated.float()

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_ang_vel_yaw(self):
        # Penalise yaw (z) angular velocity -- the keeper should face +x and
        # step to the ball, not spin on one foot to present the body. ang_vel_xy
        # only covers pitch/roll, so yaw was effectively free.
        return torch.square(self.base_ang_vel[:, 2])

    def _reward_faceforward(self):
        # Penalise the torso yaw angle deviating from facing +x (toward the
        # ball). A spin that settles at a rotated pose has ~0 yaw rate, so the
        # rate penalty alone won't fix a held rotation; this keeps the chest
        # pointed forward. Returns 0 when facing +x, up to 1 when turned 90 deg.
        torso_quat = self.robot.data.body_quat_w.torch[:, self.torso_index]
        forward = quat_apply(torso_quat, self._unit_x)
        return torch.square(forward[:, 1])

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
