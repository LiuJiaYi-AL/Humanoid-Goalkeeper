# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a HIMPPO keeper checkpoint with RECORDED kicked-ball trajectories.

Same as ``play_himppo.py`` but the ball is served from recorded kicker
trajectories (``--ball_trajectory_file``, produced by
``humanoidCoSoccer/scripts/record_kicked_balls.py``) instead of the synthetic
ballistic server. Use this to visualize the exact scenario the keeper will
see during retraining.

Example:
  python scripts/play_recorded_balls.py \
    --checkpoint legged_gym/resources/weight/goalkeeper.pt \
    --ball_trajectory_file ~/humanoidCoSoccer/logs/kicked_balls.pt \
    --num_envs 4
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from goalkeeper.rl.utils.checkpoint import GYM_REFERENCE_CKPT
from goalkeeper.tasks.direct.goalkeeper.goalkeeper_env_cfg import (
    AMP_STYLE_KEYS,
    apply_recorded_ball_setup,
)
from goalkeeper.tasks.direct.goalkeeper.tuning_presets import (
    PLAY_STABILITY_OVERRIDES,
    apply_play_overrides,
    apply_reward_preset,
    apply_stage1b_overrides,
)

parser = argparse.ArgumentParser(description="Play keeper with recorded kicked-ball trajectories.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments.")
parser.add_argument("--task", type=str, default="Isaac-Goalkeeper-Direct-v0", help="Task name.")
parser.add_argument(
    "--checkpoint",
    type=str,
    default=str(GYM_REFERENCE_CKPT),
    help="Path to model_*.pt (default: Gym goalkeeper.pt for behavior reference).",
)
parser.add_argument(
    "--ball_trajectory_file",
    type=str,
    required=True,
    help="Path to a .pt of recorded kicked-ball trajectories (from record_kicked_balls.py).",
)
parser.add_argument(
    "--recorded_ball_start_x",
    type=float,
    default=None,
    help=(
        "Override the x-distance (m, keeper-local) at which recorded balls spawn. "
        "When set, the ball is placed this many meters in front of the keeper "
        "(lateral y / height z still come from the recording); the recorded kick "
        "velocity is preserved."
    ),
)
parser.add_argument(
    "--recorded_ball_lateral_shift",
    type=float,
    default=0.0,
    help=(
        "Rigid lateral (y) shift (m) applied to every recorded ball (both start "
        "and end/target y); velocity unchanged. Use the same value as training "
        "to replay balls into the same reachable region."
    ),
)
parser.add_argument(
    "--keeper_at_origin",
    action="store_true",
    default=False,
    help=(
        "Place the keeper at keeper-local x=0 (the goal plane) instead of the "
        "median z=recorded_ball_catch_height crossing. Use the same value as "
        "training. Needed when recorded balls are still rising at the goal plane."
    ),
)
parser.add_argument(
    "--penalize_knee_height_threshold",
    type=float,
    default=None,
    help=(
        "Knee height (m) floor for _reward_penalize_kneeheight. Default uses the "
        "cfg value (0.30). Use the same value as training so evaluation matches "
        "the training posture constraint."
    ),
)
parser.add_argument(
    "--ball_spawn_delay_steps",
    type=int,
    default=None,
    help="Hold the ball stationary for N env steps before launching it (default: env cfg).",
)
parser.add_argument(
    "--no_terminate_on_fall",
    action="store_true",
    default=False,
    help="Disable fall-triggered reset (only episode timeout ends the episode).",
)
parser.add_argument(
    "--stage1b",
    action="store_true",
    default=False,
    help=(
        "Evaluate with stage-1b kinematic slow-motion replay: the ball follows "
        "the exact recorded path at a stretched clock (--recorded_ball_vel_scale "
        "< 1). Use the same vel_scale as training so eval matches the stage-1b "
        "scenario. Applies stage-2 randomization-off + kinematic on top of play "
        "overrides; reward re-weighting is inert at play time."
    ),
)
parser.add_argument(
    "--recorded_ball_vel_scale",
    type=float,
    default=None,
    help=(
        "Stage-1b kinematic replay time-stretch (only with --stage1b). s<1 slows "
        "the ball along the same recorded path. Defaults to the stage1b preset (0.3)."
    ),
)
parser.add_argument("--realtime", action="store_true", default=False, help="Sleep to match step_dt.")
parser.add_argument(
    "--reward_preset",
    type=str,
    default="gym",
    choices=["lab", "gym"],
    help="Reward/contact preset (default: gym for author goalkeeper.pt).",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help=f"Episode timeout seconds (play default: {PLAY_STABILITY_OVERRIDES['episode_length_s']}). "
    "The env adds keeper_lock_s on top of this value.",
)
parser.add_argument(
    "--keeper_lock_s",
    type=float,
    default=None,
    help="Freeze the keeper root and joints for this many seconds after each "
    "reset (cosoccer keeper lock). Default is the env cfg (4.2). 0 disables.",
)
parser.add_argument(
    "--keeper_ball_trigger_s",
    type=float,
    default=None,
    help="Seconds after each reset before the ball is launched, matching the "
    "kicker strike-frame ball-trigger time (measured 3.68 s). Independent of "
    "--keeper_lock_s. 0 launches at reset.",
)
parser.add_argument(
    "--styles",
    type=str,
    default="leftstep",
    help=(
        "Comma-separated AMP styles to spawn (only used for the motion-imitation "
        f"discriminator buffers; ball serving comes from --ball_trajectory_file). "
        f"Choices: {', '.join(AMP_STYLE_KEYS)}."
    ),
)
add_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

import goalkeeper.tasks  # noqa: F401
from goalkeeper.rl.runners import HIMOnPolicyRunner
from goalkeeper.tasks.direct.goalkeeper.agents.him_vec_env_wrapper import HimVecEnvWrapper
from goalkeeper.tasks.direct.goalkeeper.agents.rsl_rl_himppo_cfg import HIMPPORunnerCfg


def main():
    if not os.path.isfile(args_cli.checkpoint):
        raise FileNotFoundError(args_cli.checkpoint)
    if not os.path.isfile(args_cli.ball_trajectory_file):
        raise FileNotFoundError(args_cli.ball_trajectory_file)

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        if getattr(args_cli, "device", None) is not None:
            env_cfg.sim.device = args_cli.device
        env_cfg.play = True
        env_cfg.amp.enabled = True
        styles = [s.strip() for s in args_cli.styles.split(",") if s.strip()]
        unknown = [s for s in styles if s not in AMP_STYLE_KEYS]
        if not styles:
            raise ValueError("--styles is empty; pass at least one style name.")
        if unknown:
            raise ValueError(f"Unknown styles {unknown}. Choose from {list(AMP_STYLE_KEYS)}.")
        env_cfg.amp.styles = styles
        apply_reward_preset(env_cfg, args_cli.reward_preset)
        apply_play_overrides(env_cfg)
        if args_cli.episode_length_s is not None:
            env_cfg.episode_length_s = args_cli.episode_length_s
        if args_cli.keeper_lock_s is not None:
            env_cfg.keeper_lock_s = args_cli.keeper_lock_s
        if args_cli.keeper_ball_trigger_s is not None:
            env_cfg.keeper_ball_trigger_s = args_cli.keeper_ball_trigger_s

        # Keeper stays on the goal line, the same stand point as cosoccer.
        # Balls keep their recorded release pose (no start-x / lateral shift
        # unless those flags are set).
        apply_recorded_ball_setup(
            env_cfg,
            args_cli.ball_trajectory_file,
            start_x=args_cli.recorded_ball_start_x,
            lateral_shift=float(args_cli.recorded_ball_lateral_shift or 0.0),
        )
        if args_cli.keeper_at_origin:
            # Override median-catch placement so the keeper stands on the goal
            # plane (keeper-local x=0). Match the training-time setting.
            env_cfg.recorded_ball_place_keeper = False
        if args_cli.penalize_knee_height_threshold is not None:
            env_cfg.penalize_knee_height_threshold = float(args_cli.penalize_knee_height_threshold)
        if args_cli.ball_spawn_delay_steps is not None:
            env_cfg.ball_spawn_delay_steps = int(args_cli.ball_spawn_delay_steps)
        if args_cli.no_terminate_on_fall:
            env_cfg.terminate_on_fall = False
        if args_cli.stage1b:
            apply_stage1b_overrides(env_cfg)
            if args_cli.recorded_ball_vel_scale is not None:
                env_cfg.recorded_ball_vel_scale = float(args_cli.recorded_ball_vel_scale)

        train_cfg = HIMPPORunnerCfg()
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = HimVecEnvWrapper(env)

        runner = HIMOnPolicyRunner(env, train_cfg.to_dict(), log_dir=None, device=str(env.device))
        runner.load(args_cli.checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)
        print(f"[INFO] Playing checkpoint={args_cli.checkpoint}")
        print(f"[INFO] Ball source: recorded trajectories -> {args_cli.ball_trajectory_file}")
        if args_cli.stage1b:
            print(
                f"[INFO] Stage-1b kinematic replay: vel_scale="
                f"{env_cfg.recorded_ball_vel_scale:.2f} (ball follows recorded path, slowed)"
            )
        print(
            f"[INFO] Play stability: episode={env_cfg.episode_length_s}s "
            f"max_contact={env_cfg.max_contact_force} | styles={styles}"
        )

        obs, _ = env.reset()
        sim = env.unwrapped.sim
        step_dt = env.unwrapped.step_dt
        while True:
            if sim.visualizers and not any(v.is_running() and not v.is_closed for v in sim.visualizers):
                break
            with torch.inference_mode():
                actions = policy(obs)
                obs, *_ = env.step(actions)
            if args_cli.realtime:
                import time

                time.sleep(step_dt)
        env.close()


if __name__ == "__main__":
    main()
