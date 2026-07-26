# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train Isaac-Goalkeeper-Direct-v0 with 6-discriminator AMP + HIMPPO."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from datetime import datetime

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from goalkeeper.tasks.direct.goalkeeper.tuning_presets import apply_reward_preset

parser = argparse.ArgumentParser(description="Train goalkeeper with HIMPPO + multi-style AMP.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
parser.add_argument("--task", type=str, default="Isaac-Goalkeeper-Direct-v0", help="Task name.")
parser.add_argument("--seed", type=int, default=1, help="Random seed.")
parser.add_argument("--max_iterations", type=int, default=None, help="Override runner max_iterations.")
parser.add_argument("--experiment_name", type=str, default=None, help="Log experiment name.")
parser.add_argument("--resume", action="store_true", default=False, help="Resume from checkpoint.")
parser.add_argument("--load_run", type=str, default=None, help="Run folder name under logs/ to resume.")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file or iteration index.")
parser.add_argument(
    "--logger",
    type=str,
    default="tensorboard",
    choices=["tensorboard", "wandb"],
    help="Logging backend.",
)
parser.add_argument(
    "--reward_preset",
    type=str,
    default="lab",
    choices=["lab", "gym"],
    help="Reward scales: lab (Sim-retuned, default) or gym (exact G129Cfg).",
)
parser.add_argument("--learning_rate", type=float, default=None, help="Override PPO learning rate.")
parser.add_argument("--amp_coef", type=float, default=None, help="Override AMP mix coefficient.")
parser.add_argument("--entropy_coef", type=float, default=None, help="Override entropy coefficient.")
parser.add_argument(
    "--save_interval",
    type=int,
    default=None,
    help="Checkpoint every N iterations (default from runner cfg).",
)
add_launcher_args(parser)
parser.set_defaults(headless=True)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

import goalkeeper.tasks  # noqa: F401
from goalkeeper.rl.runners import HIMOnPolicyRunner
from goalkeeper.tasks.direct.goalkeeper.agents.him_vec_env_wrapper import HimVecEnvWrapper
from goalkeeper.tasks.direct.goalkeeper.agents.rsl_rl_himppo_cfg import HIMPPORunnerCfg


def _find_checkpoint(log_root: str, load_run: str | None, checkpoint: str | None) -> str | None:
    if load_run is None and checkpoint is None:
        return None
    run_dir = os.path.join(log_root, load_run) if load_run else log_root
    if checkpoint is not None and os.path.isfile(checkpoint):
        return checkpoint
    if checkpoint is not None and checkpoint.isdigit():
        path = os.path.join(run_dir, f"model_{checkpoint}.pt")
        return path if os.path.isfile(path) else None
    # Latest model_*.pt in run_dir
    if not os.path.isdir(run_dir):
        return None
    models = sorted(
        [f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pt")],
        key=lambda x: int(x[len("model_") : -3]) if x[len("model_") : -3].isdigit() else -1,
    )
    return os.path.join(run_dir, models[-1]) if models else None


def main():
    torch.manual_seed(args_cli.seed)
    env_cfg, _ = resolve_task_config(args_cli.task, "")

    with launch_simulation(env_cfg, args_cli):
        if args_cli.num_envs is not None:
            env_cfg.scene.num_envs = args_cli.num_envs
        if getattr(args_cli, "device", None) is not None:
            env_cfg.sim.device = args_cli.device

        # Ensure AMP motions are loaded for HIMPPO.
        env_cfg.amp.enabled = True
        apply_reward_preset(env_cfg, args_cli.reward_preset)
        env_cfg.reward_preset = args_cli.reward_preset

        train_cfg = HIMPPORunnerCfg()
        if args_cli.max_iterations is not None:
            train_cfg.runner.max_iterations = args_cli.max_iterations
        if args_cli.experiment_name is not None:
            train_cfg.runner.experiment_name = args_cli.experiment_name
        if args_cli.learning_rate is not None:
            train_cfg.algorithm.learning_rate = args_cli.learning_rate
        if args_cli.amp_coef is not None:
            train_cfg.amp.amp_coef = args_cli.amp_coef
            env_cfg.amp.amp_coef = args_cli.amp_coef
        else:
            env_cfg.amp.amp_coef = train_cfg.amp.amp_coef
        if args_cli.entropy_coef is not None:
            train_cfg.algorithm.entropy_coef = args_cli.entropy_coef
        if args_cli.save_interval is not None:
            train_cfg.runner.save_interval = args_cli.save_interval
        train_cfg.runner.logger = args_cli.logger
        train_cfg.seed = args_cli.seed
        train_cfg_dict = train_cfg.to_dict()

        env = gym.make(args_cli.task, cfg=env_cfg)
        env = HimVecEnvWrapper(env)

        log_root = os.path.join("logs", "himppo", train_cfg.runner.experiment_name)
        os.makedirs(log_root, exist_ok=True)
        log_dir = os.path.join(log_root, datetime.now().strftime("%Y%m%d_%H%M%S"))
        if train_cfg.runner.run_name:
            log_dir = f"{log_dir}_{train_cfg.runner.run_name}"
        os.makedirs(log_dir, exist_ok=True)

        # Persist the exact knobs used for this run (tuning / resume reference).
        run_meta = {
            "task": args_cli.task,
            "reward_preset": args_cli.reward_preset,
            "num_envs": env.num_envs,
            "seed": args_cli.seed,
            "learning_rate": train_cfg.algorithm.learning_rate,
            "amp_coef": train_cfg.amp.amp_coef,
            "entropy_coef": train_cfg.algorithm.entropy_coef,
            "max_iterations": train_cfg.runner.max_iterations,
            "rew_scales": dict(env_cfg.rew_scales),
            "max_contact_force": env_cfg.max_contact_force,
        }
        with open(os.path.join(log_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(run_meta, f, indent=2)

        runner = HIMOnPolicyRunner(env, train_cfg_dict, log_dir=log_dir, device=str(env.device))
        if args_cli.resume:
            ckpt = _find_checkpoint(log_root, args_cli.load_run, args_cli.checkpoint)
            if ckpt is None:
                raise FileNotFoundError("Resume requested but no checkpoint found.")
            print(f"[INFO] Loading checkpoint: {ckpt}")
            runner.load(ckpt)

        print(f"[INFO] Logging to: {log_dir}")
        print(f"[INFO] Envs={env.num_envs} reward_preset={args_cli.reward_preset} "
              f"lr={train_cfg.algorithm.learning_rate} amp_coef={train_cfg.amp.amp_coef}")
        print(f"[INFO] AMP motions={list(env.motions.keys())}")
        print(f"[INFO] Key reward scales: stopball={env_cfg.rew_scales.get('stopball')} "
              f"sharpcontact={env_cfg.rew_scales.get('penalize_sharpcontact')} "
              f"max_contact_force={env_cfg.max_contact_force}")
        runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)
        env.close()


if __name__ == "__main__":
    main()
