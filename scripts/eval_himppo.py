# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a HIMPPO policy on Isaac-Goalkeeper-Direct-v0 and report metrics.

Use this to compare the Gym reference ``goalkeeper.pt`` (behavior reference) or
a Lab-trained ``model_*.pt`` against a zero/random baseline after retuning.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections import defaultdict

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from goalkeeper.rl.utils.checkpoint import GYM_REFERENCE_CKPT, validate_actor_critic_checkpoint
from goalkeeper.tasks.direct.goalkeeper.goalkeeper_env_cfg import (
    AMP_STYLE_KEYS,
    apply_recorded_ball_setup,
)
from goalkeeper.tasks.direct.goalkeeper.tuning_presets import (
    apply_play_overrides,
    apply_reward_preset,
    apply_stage1b_overrides,
)

parser = argparse.ArgumentParser(description="Evaluate goalkeeper HIMPPO / baselines.")
parser.add_argument("--num_envs", type=int, default=64, help="Parallel envs for eval.")
parser.add_argument("--task", type=str, default="Isaac-Goalkeeper-Direct-v0", help="Task name.")
parser.add_argument(
    "--checkpoint",
    type=str,
    default=str(GYM_REFERENCE_CKPT),
    help="Policy checkpoint (default: Gym goalkeeper.pt).",
)
parser.add_argument(
    "--policy",
    type=str,
    default="checkpoint",
    choices=["checkpoint", "zero", "random"],
    help="Action source.",
)
parser.add_argument("--num_episodes", type=int, default=128, help="Completed episodes to aggregate.")
parser.add_argument("--max_steps", type=int, default=None, help="Optional hard cap on env steps.")
parser.add_argument(
    "--reward_preset",
    type=str,
    default="lab",
    choices=["lab", "gym"],
    help="Reward scale preset used during eval.",
)
parser.add_argument("--seed", type=int, default=1, help="RNG seed.")
parser.add_argument("--json_out", type=str, default=None, help="Optional path to write metrics JSON.")
parser.add_argument(
    "--ball_trajectory_file",
    type=str,
    default=None,
    help=(
        "Optional recorded kicked-ball trajectory file (from record_kicked_balls.py). "
        "When set, eval serves balls from recordings instead of the synthetic "
        "ballistic server -- use this to evaluate recorded-ball checkpoints "
        "(stage-1b / stage-2) under the same ball distribution as training."
    ),
)
parser.add_argument(
    "--recorded_ball_start_x",
    type=float,
    default=None,
    help="Override the x-distance (m) at which recorded balls spawn (with --ball_trajectory_file).",
)
parser.add_argument(
    "--recorded_ball_lateral_shift",
    type=float,
    default=0.0,
    help="Rigid lateral (y) shift (m) applied to every recorded ball (with --ball_trajectory_file).",
)
parser.add_argument(
    "--styles",
    type=str,
    default=None,
    help=f"Comma-separated AMP styles to spawn (with --ball_trajectory_file). Choices: {', '.join(AMP_STYLE_KEYS)}.",
)
parser.add_argument(
    "--stage1b",
    action="store_true",
    default=False,
    help=(
        "Evaluate with stage-1b kinematic slow-motion replay (requires "
        "--ball_trajectory_file). The ball follows the exact recorded path at a "
        "stretched clock (--recorded_ball_vel_scale < 1). Use the same vel_scale "
        "as training so eval matches the stage-1b scenario."
    ),
)
parser.add_argument(
    "--recorded_ball_vel_scale",
    type=float,
    default=None,
    help="Stage-1b kinematic replay time-stretch (only with --stage1b). Defaults to the stage1b preset (0.3).",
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
add_launcher_args(parser)
parser.add_argument(
    "--headless",
    action="store_true",
    default=True,
    help="Compatibility flag (default: on). Omit --visualizer kit to run without GUI.",
)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

import goalkeeper.tasks  # noqa: F401
from goalkeeper.rl.runners import HIMOnPolicyRunner
from goalkeeper.tasks.direct.goalkeeper.agents.him_vec_env_wrapper import HimVecEnvWrapper
from goalkeeper.tasks.direct.goalkeeper.agents.rsl_rl_himppo_cfg import HIMPPORunnerCfg


def _policy_fn(mode: str, runner, env):
    if mode == "zero":
        return lambda obs: torch.zeros(env.num_envs, env.num_actions, device=env.device)
    if mode == "random":
        return lambda obs: torch.rand(env.num_envs, env.num_actions, device=env.device) * 2.0 - 1.0
    return runner.get_inference_policy(device=env.device)


def main():
    torch.manual_seed(args_cli.seed)

    if args_cli.policy == "checkpoint":
        if not os.path.isfile(args_cli.checkpoint):
            raise FileNotFoundError(args_cli.checkpoint)
        report = validate_actor_critic_checkpoint(args_cli.checkpoint, device="cpu")
        print("[validate]\n" + "\n".join(f"  {k}: {v}" for k, v in report.items() if k != "notes"))
        for note in report.get("notes", []):
            print(f"  note: {note}")
        if not report["ok"]:
            raise RuntimeError("Checkpoint failed ActorCritic shape validation.")

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        if getattr(args_cli, "device", None) is not None:
            env_cfg.sim.device = args_cli.device
        env_cfg.play = True  # play mode: disable randomization / relax termination
        env_cfg.amp.enabled = True
        apply_reward_preset(env_cfg, args_cli.reward_preset)
        env_cfg.reward_preset = args_cli.reward_preset
        # Apply play stability overrides explicitly (GoalkeeperEnv no longer does
        # this in __init__, so each play entry point must call it itself).
        apply_play_overrides(env_cfg)
        if args_cli.keeper_lock_s is not None:
            env_cfg.keeper_lock_s = args_cli.keeper_lock_s
        if args_cli.keeper_ball_trigger_s is not None:
            env_cfg.keeper_ball_trigger_s = args_cli.keeper_ball_trigger_s

        # Optional recorded-ball replay (eval recorded-ball checkpoints under
        # the same ball distribution / placement as training).
        if args_cli.ball_trajectory_file is not None:
            if not os.path.isfile(args_cli.ball_trajectory_file):
                raise FileNotFoundError(args_cli.ball_trajectory_file)
            if args_cli.styles is not None:
                styles = [s.strip() for s in args_cli.styles.split(",") if s.strip()]
                unknown = [s for s in styles if s not in AMP_STYLE_KEYS]
                if not styles:
                    raise ValueError("--styles is empty; pass at least one style name.")
                if unknown:
                    raise ValueError(f"Unknown styles {unknown}. Choose from {list(AMP_STYLE_KEYS)}.")
                env_cfg.amp.styles = styles
            apply_recorded_ball_setup(
                env_cfg,
                args_cli.ball_trajectory_file,
                start_x=args_cli.recorded_ball_start_x,
                lateral_shift=float(args_cli.recorded_ball_lateral_shift or 0.0),
            )
        if args_cli.stage1b:
            if args_cli.ball_trajectory_file is None:
                raise ValueError("--stage1b requires --ball_trajectory_file (kinematic replay needs recorded trajectories).")
            apply_stage1b_overrides(env_cfg)
            if args_cli.recorded_ball_vel_scale is not None:
                env_cfg.recorded_ball_vel_scale = float(args_cli.recorded_ball_vel_scale)
            print(
                f"[INFO] Stage-1b kinematic eval: vel_scale="
                f"{env_cfg.recorded_ball_vel_scale:.2f} (ball follows recorded path, slowed)"
            )

        train_cfg = HIMPPORunnerCfg()
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = HimVecEnvWrapper(env)

        runner = None
        if args_cli.policy == "checkpoint":
            runner = HIMOnPolicyRunner(env, train_cfg.to_dict(), log_dir=None, device=str(env.device))
            runner.load(args_cli.checkpoint, load_optimizer=False)
        policy = _policy_fn(args_cli.policy, runner, env)

        obs, _ = env.reset()
        unwrapped = env.unwrapped

        ep_rewards = []
        ep_lengths = []
        ep_success = []
        ep_regions = []
        reward_terms = defaultdict(list)
        terminated_eps = 0
        timeout_eps = 0

        cur_rew = torch.zeros(env.num_envs, device=env.device)
        cur_len = torch.zeros(env.num_envs, device=env.device)
        steps = 0
        max_steps = args_cli.max_steps if args_cli.max_steps is not None else args_cli.num_episodes * 200

        while len(ep_rewards) < args_cli.num_episodes and steps < max_steps:
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, rewards, dones, extras, _, _ = env.step(actions)

            cur_rew += rewards
            cur_len += 1
            steps += 1
            done_ids = (dones > 0).nonzero(as_tuple=False).flatten()
            if len(done_ids) == 0:
                continue

            # success_flag is cleared in _reset_idx; env writes episode_* into extras.
            ep_succ = extras.get("episode_success")
            ep_reg = extras.get("episode_region")
            ep_ids = extras.get("episode_env_ids")
            if ep_succ is None or ep_ids is None:
                ep_ids = done_ids
                ep_succ = torch.zeros(len(done_ids), device=env.device)
                ep_reg = unwrapped.end_regions[done_ids]
            time_outs = extras.get("time_outs")
            for i, env_id in enumerate(ep_ids.tolist()):
                ep_rewards.append(float(cur_rew[env_id].item()))
                ep_lengths.append(float(cur_len[env_id].item()))
                ep_success.append(float(ep_succ[i].item()))
                ep_regions.append(int(ep_reg[i].item()) if ep_reg is not None else -1)
                if time_outs is not None and bool(time_outs[env_id].item()):
                    timeout_eps += 1
                else:
                    terminated_eps += 1

            log = extras.get("log", {})
            for key, val in log.items():
                if key.startswith("Episode_Reward/"):
                    reward_terms[key.split("/", 1)[1]].append(float(val))

            cur_rew[done_ids] = 0.0
            cur_len[done_ids] = 0.0

        n = max(len(ep_rewards), 1)
        success_rate = sum(ep_success) / n
        metrics = {
            "policy": args_cli.policy,
            "checkpoint": args_cli.checkpoint if args_cli.policy == "checkpoint" else None,
            "reward_preset": args_cli.reward_preset,
            "num_envs": env.num_envs,
            "num_episodes": len(ep_rewards),
            "steps": steps,
            "ball_trajectory_file": args_cli.ball_trajectory_file,
            "recorded_ball_start_x": args_cli.recorded_ball_start_x,
            "recorded_ball_lateral_shift": float(args_cli.recorded_ball_lateral_shift or 0.0),
            "stage1b": bool(args_cli.stage1b),
            "recorded_ball_kinematic": bool(getattr(env_cfg, "recorded_ball_kinematic", False)),
            "recorded_ball_vel_scale": float(getattr(env_cfg, "recorded_ball_vel_scale", 1.0)),
            "styles": list(env_cfg.amp.styles) if args_cli.ball_trajectory_file is not None else None,
            "mean_episode_reward": sum(ep_rewards) / n,
            "mean_episode_length": sum(ep_lengths) / n,
            "success_rate": success_rate,
            "terminated_episodes": terminated_eps,
            "timeout_episodes": timeout_eps,
            "success_by_region": {},
            "reward_terms_mean": {k: sum(v) / len(v) for k, v in reward_terms.items() if v},
        }
        for region in range(6):
            idxs = [i for i, r in enumerate(ep_regions) if r == region]
            if idxs:
                metrics["success_by_region"][str(region)] = sum(ep_success[i] for i in idxs) / len(idxs)
            else:
                metrics["success_by_region"][str(region)] = None

        print("\n=== Eval summary ===")
        for key in (
            "policy",
            "checkpoint",
            "reward_preset",
            "num_episodes",
            "mean_episode_reward",
            "mean_episode_length",
            "success_rate",
            "terminated_episodes",
            "timeout_episodes",
        ):
            print(f"{key}: {metrics[key]}")
        print("success_by_region:", metrics["success_by_region"])
        if metrics["reward_terms_mean"]:
            print("reward_terms_mean:")
            for k, v in sorted(metrics["reward_terms_mean"].items()):
                print(f"  {k}: {v:.4f}")

        if args_cli.json_out:
            out = os.path.abspath(args_cli.json_out)
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            print(f"[INFO] Wrote {out}")

        env.close()
        return metrics


if __name__ == "__main__":
    main()
