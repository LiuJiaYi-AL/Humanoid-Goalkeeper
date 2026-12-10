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

# Region id → motion / discriminator key (matches Gym HIMPPO).
AMP_STYLE_KEYS = ("lefthand", "righthand", "leftjump", "rightjump", "leftstep", "rightstep")
AMP_STYLE_TO_REGION = {name: idx for idx, name in enumerate(AMP_STYLE_KEYS)}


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
    # Subset of AMP_STYLE_KEYS to train; default keeps all six styles.
    styles: list[str] = field(default_factory=lambda: list(AMP_STYLE_KEYS))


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
    # Ground matches the cosoccer recorder (friction 1.0, restitution 0.8, multiply).
    ground_cfg: GroundPlaneCfg = GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.8,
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
    # Pre-ball timing (env step_dt ≈ 0.02 s with decimation=4).
    catchstep_init: int = 50
    startstep_offset_min: int = 3
    startstep_offset_max: int = 10
    ball_flight_time_min: float = 0.4
    ball_flight_time_max: float = 1.0
    ball_spawn_delay_steps: int = 0
    # Seconds after each reset during which the keeper body is kinematic,
    # matching cosoccer ``KickVsGoalkeeperEnvCfg.keeper_lock_s``. Every physics
    # substep rewrites the reset root pose and stand joint positions and zeros
    # root/joint velocity and effort, so net displacement is zero. catchstep
    # stays at startstep, so the ball stays hidden from the actor obs. The
    # ball itself is NOT frozen by this knob — see ``keeper_ball_trigger_s``.
    # episode_length_s grows by this duration so the keeper has time to react
    # after release. 0 disables.
    keeper_lock_s: float = 4.2
    # Seconds after each reset before the ball is launched, matching the kicker
    # strike-frame ball-trigger time. Measured from 1024 recorded serves of
    # kicker ``2026-11-03_22-44-35_point`` (motion
    # ``football_stylized-001_right.npz``, dt=0.02 s): ball is still at 3.66 s,
    # first exceeds 1 m/s at median 3.68 s (range 3.60–3.72 s). Independent of
    # ``keeper_lock_s`` (cosoccer's ball is kicked by the kicker, not held by
    # the lock). Implemented via ``ball_spawn_delay_steps`` at env init.
    keeper_ball_trigger_s: float = 3.68
    # Seconds already folded into episode_length_s by the env. Not a user knob.
    _keeper_lock_added_s: float = 0.0

    # --- recorded-ball replay (replaces synthetic ballistic serving) ---
    # When set, ``assign_ball_states`` samples a recorded kicked-ball trajectory
    # from this file and uses its release-frame pose/velocity (peak speed, after
    # the foot leaves the ball) as the ball's initial state. Physics then drives
    # the flight without the synthetic drag used for the ballistic server. The
    # file is produced by ``scripts/record_kicked_balls.py`` in the cosoccer
    # env. Coordinates are keeper-local (keeper at origin facing +X).
    ball_trajectory_file: str | None = None
    # Randomize which recorded trajectory each env uses at every reset. If
    # False, env i always uses trajectory (i % num_trajectories) for
    # reproducible per-env ball sources.
    ball_trajectory_random: bool = True
    # Override the x-distance (m, keeper-local) at which recorded balls spawn.
    # When None, use each recorded trajectory's release-frame x. When set,
    # the ball is placed at this fixed distance in front of the keeper while the
    # lateral (y) and height (z) offsets still come from the recording. The
    # recorded kick velocity is preserved, so a larger value gives the keeper
    # more reaction time.
    recorded_ball_start_x: float | None = None
    # Rigid lateral (y) shift applied to every recorded ball, in meters. Both
    # the start y and the end/target y are shifted by this amount while the
    # recorded kick velocity is preserved, so the whole trajectory translates
    # laterally without changing speed/curve/timing. Use this to pull far
    # recorded balls into the keeper's reach for early-stage blocking training,
    # then taper toward 0.0 to restore the original distribution. Example: with
    # the default kicked_balls.pt, +0.43 brings 3/4 trajectories within ~0.4 m
    # of the keeper (covering both +y and -y), leaving only the farthest out.
    recorded_ball_lateral_shift: float = 0.0
    # Stand the keeper on the goal line (keeper-local x=0). Recorded kicks are
    # already expressed relative to that line, which is where the cosoccer
    # keeper stands (root on y=KEEPER_OFFSET_Y, not slid onto the catch point).
    # Moving the root to the z=catch_height descent changes the serve distance.
    # Set True only to stand on the median descent instead.
    recorded_ball_place_keeper: bool = False
    recorded_ball_catch_height: float = 1.0
    # Stage-1b curriculum: kinematic slow-motion replay of the recorded
    # trajectory. When True, the ball follows the EXACT recorded spatial path
    # (frame-by-frame pose override) instead of being launched with the
    # recorded release velocity and integrated by physics. ``recorded_ball_vel_scale``
    # is the playback time-stretch factor: s<1 slows the ball (1 sim step
    # advances s recorded frames) so the keeper gets more reaction time, while
    # the flight path / landing point / region tag are all preserved (they are
    # read from the recording, not recomputed from a scaled velocity). This
    # avoids the "scaled velocity -> shorter parabola -> ball never reaches the
    # keeper" problem that a naive velocity scale would cause. Anneal s from
    # ~0.3 up to 1.0; at s=1.0 kinematic replay matches the real-time recording.
    # Used by ``train_himppo --stage1b``; ignored unless ``ball_trajectory_file``
    # is set. Distinct from ``--finetune_stand`` (standing pre-training, a.k.a.
    # stage-1) and ``--stage2`` (full-speed recorded-ball task).
    recorded_ball_kinematic: bool = False
    recorded_ball_vel_scale: float = 1.0
    # Termination thresholds (see ``apply_play_overrides`` for relaxed play values).
    termination_gravity_xy = 0.8
    termination_knee_height = 0.10
    # Knee height (m) below which _reward_penalize_kneeheight fires. The Gym
    # default 0.15 only penalizes a near-ground knee, so a moderate squat (knees
    # ~0.2-0.3 m) goes unpunished and the keeper learns to squat low for stability.
    # 0.30 sets a floor that blocks deep squats but still allows the slight crouch
    # needed to reach ground balls; tune 0.26-0.34 if needed.
    penalize_knee_height_threshold = 0.30
    # Pelvis (hip) world z (m) below which _reward_penalize_pelvislow fires.
    # Standing pelvis is ~0.8 m; a hip-flex squat (the squat-and-freeze local
    # optimum that knee-height alone can't catch, since the knees stay above
    # 0.30 m while the pelvis drops to ~0.4-0.5 m) drops the pelvis well below
    # standing. 0.65 lets the slight crouch needed to reach ground balls
    # through but blocks the deep hip-flex squat; tune 0.60-0.70 if needed.
    penalize_pelvis_low_threshold = 0.65
    termination_sharp_contact_mult = 1.5
    # When True, fall conditions (knee-low / gravity-tilt / sharp foot contact)
    # terminate the episode immediately and fire the one-shot _reward_termination
    # penalty. When False (the default for recorded-ball training), only the
    # episode timeout ends it -- a fallen keeper stays down for the rest of
    # the episode and keeps attempting saves. Useful when training against
    # recorded balls and you want the keeper to keep attempting saves across
    # the full episode even if it stumbles. Flip to True (or pass without
    # --no_terminate_on_fall) once the policy can reliably stand and you want
    # fall-triggered resets to keep the critic from fitting a long low-value tail.
    terminate_on_fall: bool = False

    # --- reward thresholds ---
    catch_th = 0.5
    handheight_th = 1.0
    reach_th = 0.2
    strict_th = 0.2
    # Max effector-to-ball distance (m) for a stop to count as a legit save in
    # _reward_stopball. A ball stopped with the effector farther than this is
    # treated as a body/torso block (e.g. pivoting to block with the butt) and is
    # penalised instead of rewarded, and not counted in the success metric.
    # Ball r=0.11 + hand/forearm ~0.2 + margin -> 0.45. Raising this lets partial
    # hand/forearm deflections get stopball credit instead of being penalized as
    # body blocks while the policy learns to make clean catches.
    stopball_reach_th = 0.45
    # Min pelvis-to-ball distance (m) for a save to count. When squatting the
    # butt drops near the foot, so foot-near-ball alone can't tell a foot save
    # from a butt block; requiring the pelvis far from the ball rejects saves
    # where the body (not the foot) is the blocking surface. Standing pelvis is
    # ~0.8 m, ground ball ~0.11 m -> ~0.7 m apart; a deep squat brings the
    # pelvis within ~0.3-0.4 m of the ball. 0.50 lets standing saves pass while
    # flagging squats that put the butt on the ball.
    stopball_pelvis_far_th = 0.5
    # Relative x-velocity drop (m/s) required to trigger a contact/stop event.
    # Lowering this makes it easier for the policy to get the stopball reward
    # signal during partial deflections, which helps learning before the policy
    # can produce a clean full stop.
    stopball_changevel_th = 1.0
    # Max total ball speed (m/s) for a stop to count as a FULL stop in
    # _reward_stopball. changevel only checks the x-velocity reversal, so a
    # ball deflected in x but still sliding sideways in y would otherwise earn
    # the full +stopball. Here the legit-save reward is graded: full +1 only
    # when the residual speed norm is below this threshold; a mere x-deflection
    # (ball still moving) gets a reduced fraction (see stopball_partial_frac).
    stopball_max_residual_speed = 1.0
    # Residual speed (m/s) below which a hand/foot contact counts as a save.
    # Recorded kicks leave the foot at ~9 m/s. Holding that under 1 m/s in one
    # contact almost never happens, so the success bonus never taught anything.
    # 4 m/s is a ball that has lost more than half its speed.
    stopball_success_speed = 4.0
    # Fraction of the stopball reward awarded when the ball was x-deflected
    # (changevel triggered) but the residual speed is still above
    # stopball_max_residual_speed (i.e. a block, not a full catch). 0.0 keeps
    # only true full stops; 1.0 disables grading. 0.5 gives a stronger signal
    # for partial saves while still reserving full credit for a clean stop.
    stopball_partial_frac = 0.5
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


def shift_recorded_ball_pos(pos, start_x: float | None = None, lateral_shift: float = 0.0):
    """Apply the same spawn shift used when serving a recorded ball.

    ``start_x`` replaces the release-frame x (y/z and velocity stay). ``lateral_shift``
    translates y. Catch-point placement must use this same shift, otherwise the
    keeper stands on the unshifted median while the ball lands somewhere else.
    """
    out = pos.clone()
    if start_x is not None:
        out[:, 0] = float(start_x)
    if lateral_shift != 0.0:
        out[:, 1] = out[:, 1] + float(lateral_shift)
    return out


def recorded_catch_xy(pos, vel, height: float = 1.0):
    """(x, y) where each ballistic flight descends through ``height``.

    ``pos`` / ``vel`` are release-frame states, shape (N, 3). Horizontal velocity
    is held constant and z is gravity only, matching recorded-ball replay (no drag).
    Returns an (M, 2) tensor of valid crossings, or None.
    """
    import torch

    g = 9.81
    a = -0.5 * g
    b = vel[:, 2]
    c = pos[:, 2] - float(height)
    disc = b * b - 4.0 * a * c
    sd = torch.sqrt(disc.clamp(min=0.0))
    # Later root is the way down (a < 0, so the algebra still picks the
    # larger positive time via maximum of the two roots).
    t = torch.maximum((-b + sd) / (2.0 * a), (-b - sd) / (2.0 * a))
    valid = (disc >= 0.0) & (t > 0.02)
    if not bool(valid.any()):
        return None
    return pos[valid, :2] + vel[valid, :2] * t[valid].unsqueeze(-1)


def median_recorded_catch_xy(pos, vel, height: float = 1.0):
    """Median keeper-local (x, y) of :func:`recorded_catch_xy`, or None."""
    xy = recorded_catch_xy(pos, vel, height)
    if xy is None:
        return None
    return xy.median(dim=0).values


def recorded_release_index(vel, speed_threshold: float = 3.0, window: int = 10) -> int:
    """Index of the kick release: local speed max of the first burst.

    Frame 0 is still mid-strike. The foot separates a few steps later, and that
    local peak is the free-flight initial state. A global argmax is wrong once
    the clip runs past the apex or a bounce: those later peaks can be faster
    than the release, and the ball would be spawned next to the keeper instead
    of at the kick, ~10 m in front.
    """
    import torch

    speed = torch.linalg.vector_norm(vel.float(), dim=-1)
    above = (speed > speed_threshold).nonzero(as_tuple=False).flatten()
    if len(above) == 0:
        return int(torch.argmax(speed).item())
    i0 = int(above[0].item())
    i1 = min(int(speed.shape[0]), i0 + int(window))
    return i0 + int(torch.argmax(speed[i0:i1]).item())


def _recorded_release_states(trajs):
    """Release-frame position and velocity, stacked (N, 3)."""
    import torch

    pos_list = []
    vel_list = []
    for t in trajs:
        vel = t["vel"].float()
        pos = t["pos"].float()
        k = recorded_release_index(vel)
        pos_list.append(pos[k])
        vel_list.append(vel[k])
    return torch.stack(pos_list, dim=0), torch.stack(vel_list, dim=0)


def classify_recorded_ball(y_rel: float, z: float) -> int:
    """Region id (0-5) for a recorded ball's landing point relative to the keeper.

    Returns -1 when the point does not land in any of the six style windows.
    Windows match ``command_ranges`` (nominal width/height):
      0 lefthand  (y 0.2-1.2, z 0.4-1.2)
      1 righthand (y -1.2--0.2, z 0.4-1.2)
      2 leftjump  (y 0.0-1.0, z 1.2-1.6)
      3 rightjump (y -1.0-0.0, z 1.2-1.6)
      4 leftstep  (y 0.2-1.2, z 0.1-0.3)
      5 rightstep (y -1.2--0.2, z 0.1-0.3)
    """
    windows = (
        (0, 0.2, 1.2, 0.4, 1.2),
        (1, -1.2, -0.2, 0.4, 1.2),
        (2, 0.0, 1.0, 1.2, 1.6),
        (3, -1.0, 0.0, 1.2, 1.6),
        (4, 0.2, 1.2, 0.1, 0.3),
        (5, -1.2, -0.2, 0.1, 0.3),
    )
    for rid, y0, y1, z0, z1 in windows:
        if min(y0, y1) <= y_rel <= max(y0, y1) and min(z0, z1) <= z <= max(z0, z1):
            return rid
    return -1


def classify_recorded_trajectories(pos, vel, keeper_xy, catch_height: float = 1.0):
    """Per-trajectory region id (0-5) or -1, using the ball's crossing of the keeper plane.

    ``pos`` / ``vel`` are release-frame states (N, 3). ``keeper_xy`` is the
    keeper-local (x, y) stand point. The ball is flown forward (gravity only)
    to the keeper's x; the landing (y_rel, z) is classified into a style window.
    Returns an (N,) int tensor and the (N, 2) landing points (y_rel, z).
    """
    import torch

    xk, yk = float(keeper_xy[0]), float(keeper_xy[1])
    # Time to reach the keeper plane x. vel[:, 0] is negative (ball comes from +x).
    vx = vel[:, 0]
    safe_vx = torch.where(vx.abs() < 1e-6, torch.full_like(vx, -1e-6), vx)
    t = (xk - pos[:, 0]) / safe_vx
    valid = t > 0.02
    g = 9.81
    y_rel = (pos[:, 1] + vel[:, 1] * t) - yk
    z = pos[:, 2] + vel[:, 2] * t - 0.5 * g * t * t
    landing = torch.stack([y_rel, z], dim=-1)
    regions = torch.full((pos.shape[0],), -1, dtype=torch.long)
    for i in range(pos.shape[0]):
        if not bool(valid[i]):
            continue
        regions[i] = classify_recorded_ball(float(y_rel[i]), float(z[i]))
    return regions, landing


def recorded_ball_env_spacing(
    path: str,
    margin: float = 4.0,
    minimum: float = 5.0,
    start_x: float | None = None,
    lateral_shift: float = 0.0,
    catch_height: float = 1.0,
) -> float:
    """Compute a safe ``env_spacing`` so recorded-ball flights don't overlap neighbors.

    The keeper stands at the median point where served balls descend through
    ``catch_height`` (several meters behind the recording origin). Spacing has
    to cover that rearward stand point as well as the release point, or the
    next env's ball spawns on this env's keeper.

    Args:
        path: .pt file produced by ``record_kicked_balls.py`` (or None/missing).
        margin: Extra clearance between one env's flight extent and the next (m).
        minimum: Floor value (never smaller than the cfg default).
        start_x: Same override passed to the env, if any.
        lateral_shift: Same y shift passed to the env, if any.
        catch_height: Height used for keeper placement.
    """
    import os

    if not path or not os.path.isfile(path):
        return minimum
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    trajs = data.get("trajectories")
    if not trajs:
        return minimum
    release_pos, release_vel = _recorded_release_states(trajs)
    served = shift_recorded_ball_pos(release_pos, start_x, lateral_shift)
    catch = recorded_catch_xy(served, release_vel, catch_height)
    xs = [served[:, 0], release_pos[:, 0]]
    ys = [served[:, 1]]
    if catch is not None:
        xs.append(catch[:, 0])
        ys.append(catch[:, 1])
    span_x = float(torch.cat(xs).max() - torch.cat(xs).min())
    span_y = float(torch.cat(ys).max() - torch.cat(ys).min())
    # Neighbor origin sits one spacing away. Each env's content extends
    # ``span`` around its own origin, so the gap is spacing - span.
    return max(minimum, span_x + margin, span_y + margin)


def apply_recorded_ball_setup(
    env_cfg: "GoalkeeperEnvCfg",
    path: str,
    start_x: float | None = None,
    lateral_shift: float = 0.0,
) -> None:
    """Serve recorded kicks with the keeper on the goal line.

    Matches the cosoccer scene: the keeper root stays at keeper-local x=0
    (the goal plane the trajectories were recorded against) and the ball is
    served from its release frame, about 10 m in front. Training and playback
    both call this so the stand point cannot drift between them.
    """
    env_cfg.ball_trajectory_file = path
    env_cfg.ball_trajectory_random = True
    env_cfg.recorded_ball_place_keeper = False
    env_cfg.recorded_ball_start_x = None if start_x is None else float(start_x)
    env_cfg.recorded_ball_lateral_shift = float(lateral_shift)
    env_cfg.scene.env_spacing = recorded_ball_env_spacing(
        path,
        start_x=env_cfg.recorded_ball_start_x,
        lateral_shift=float(env_cfg.recorded_ball_lateral_shift),
        catch_height=float(env_cfg.recorded_ball_catch_height),
    )
    apply_recorded_ball_physics(env_cfg, path)


def apply_recorded_ball_physics(env_cfg: "GoalkeeperEnvCfg", path: str) -> None:
    """Override ball + ground physics on ``env_cfg`` to match the recording.

    The goalkeeper ball already uses the recording parameters (0.4 kg, r=0.11 m,
    ground restitution 0.8). This still reads the metadata saved by
    ``record_kicked_balls.py`` and aligns ``env_cfg`` so the replayed flight
    matches the recorded flight. Safe to call with a missing/old file: falls
    back to cosoccer defaults (0.4 kg, r=0.11 m via USD swap, restitution=0.8).
    """
    import os

    import torch

    # Defaults match the cosoccer recording env (soccer ball on bouncy ground).
    ball_mass = 0.4
    ball_usd_path = None
    ground_restitution = 0.8
    ground_static_friction = 1.0
    ground_dynamic_friction = 1.0
    if path and os.path.isfile(path):
        meta = torch.load(path, map_location="cpu", weights_only=False)
        ball_mass = float(meta.get("ball_mass", ball_mass))
        ball_usd_path = meta.get("ball_usd_path", None)
        ground_restitution = float(meta.get("ground_restitution", ground_restitution))
        ground_static_friction = float(meta.get("ground_static_friction", ground_static_friction))
        ground_dynamic_friction = float(meta.get("ground_dynamic_friction", ground_dynamic_friction))

    # Ball mass (overrides a USD's baked-in mass when the spawn is a USD).
    env_cfg.ball_cfg.spawn.mass_props.mass = float(ball_mass)
    # Sphere spawn already uses r=0.11 m. A USD spawn can still be pointed at
    # the recorded soccer asset so the collision radius matches the file.
    if ball_usd_path and os.path.isfile(str(ball_usd_path)) and hasattr(env_cfg.ball_cfg.spawn, "usd_path"):
        env_cfg.ball_cfg.spawn.usd_path = str(ball_usd_path)
    # Ground material matches the recorder (restitution 0.8, friction 1.0,
    # multiply combine).
    mat = env_cfg.ground_cfg.physics_material
    mat.restitution = float(ground_restitution)
    mat.static_friction = float(ground_static_friction)
    mat.dynamic_friction = float(ground_dynamic_friction)
    mat.friction_combine_mode = "multiply"
    mat.restitution_combine_mode = "multiply"
    print(
        f"[INFO] Recorded-ball physics applied: ball mass={ball_mass} kg, "
        f"usd={ball_usd_path or '(unchanged)'}, ground restitution={ground_restitution}"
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
