# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a HIMPPO checkpoint on Isaac-Goalkeeper-Direct-v0."""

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
from goalkeeper.tasks.direct.goalkeeper.goalkeeper_env_cfg import AMP_STYLE_KEYS
from goalkeeper.tasks.direct.goalkeeper.tuning_presets import (
    PLAY_STABILITY_OVERRIDES,
    apply_play_overrides,
    apply_reward_preset,
)

parser = argparse.ArgumentParser(description="Play goalkeeper HIMPPO policy.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments.")
parser.add_argument("--task", type=str, default="Isaac-Goalkeeper-Direct-v0", help="Task name.")
parser.add_argument(
    "--checkpoint",
    type=str,
    default=str(GYM_REFERENCE_CKPT),
    help="Path to model_*.pt (default: Gym goalkeeper.pt for behavior reference).",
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
        "Comma-separated ball/AMP styles to spawn "
        f"(default: leftstep — easiest for Gym ckpt demo). "
        f"Choices: {', '.join(AMP_STYLE_KEYS)}. "
        "Use all six: --styles=lefthand,righthand,leftjump,rightjump,leftstep,rightstep"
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

        train_cfg = HIMPPORunnerCfg()
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = HimVecEnvWrapper(env)

        runner = HIMOnPolicyRunner(env, train_cfg.to_dict(), log_dir=None, device=str(env.device))
        runner.load(args_cli.checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)
        print(f"[INFO] Playing checkpoint={args_cli.checkpoint}")
        print(
            f"[INFO] Play stability: episode={env_cfg.episode_length_s}s "
            f"max_contact={env_cfg.max_contact_force} "
            f"gravity_xy<{env_cfg.termination_gravity_xy} "
            f"knee_z>{env_cfg.termination_knee_height} | styles={styles}"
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
