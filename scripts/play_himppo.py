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
from goalkeeper.tasks.direct.goalkeeper.tuning_presets import apply_reward_preset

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
    default="lab",
    choices=["lab", "gym"],
    help="Reward scale preset (does not affect inference actions; kept for env parity).",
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
        apply_reward_preset(env_cfg, args_cli.reward_preset)

        train_cfg = HIMPPORunnerCfg()
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = HimVecEnvWrapper(env)

        runner = HIMOnPolicyRunner(env, train_cfg.to_dict(), log_dir=None, device=str(env.device))
        runner.load(args_cli.checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)
        print(f"[INFO] Playing checkpoint={args_cli.checkpoint}")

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
