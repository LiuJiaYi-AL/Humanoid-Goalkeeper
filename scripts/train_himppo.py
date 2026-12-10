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

from goalkeeper.tasks.direct.goalkeeper.goalkeeper_env_cfg import (
    AMP_STYLE_KEYS,
    apply_recorded_ball_setup,
)
from goalkeeper.tasks.direct.goalkeeper.tuning_presets import (
    FINETUNE_STAND_TRAIN_OVERRIDES,
    apply_finetune_stand_overrides,
    apply_reward_preset,
    apply_stage1b_overrides,
    apply_stage2_overrides,
    STAGE1B_TRAIN_OVERRIDES,
    STAGE2_TRAIN_OVERRIDES,
)
from goalkeeper.rl.utils.checkpoint import GYM_REFERENCE_CKPT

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
    "--reset_iteration",
    action="store_true",
    default=False,
    help="After loading a checkpoint, set iteration counter to 0 (useful for finetuning author weights).",
)
parser.add_argument(
    "--no_load_optimizer",
    action="store_true",
    default=False,
    help="Load policy weights only (recommended when finetuning author ckpt or changing --styles).",
)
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
parser.add_argument(
    "--styles",
    type=str,
    default=None,
    help=(
        "Comma-separated AMP styles to train "
        f"(default: all). Choices: {', '.join(AMP_STYLE_KEYS)}. "
        "Example: --styles=leftstep"
    ),
)
parser.add_argument("--learning_rate", type=float, default=None, help="Override PPO learning rate.")
parser.add_argument("--amp_coef", type=float, default=None, help="Override AMP mix coefficient.")
parser.add_argument("--entropy_coef", type=float, default=None, help="Override entropy coefficient.")
parser.add_argument(
    "--finetune_stand",
    action="store_true",
    default=False,
    help=(
        "Stage-1 finetune: parked ball, large alive + fall penalty, amp off, "
        "std freeze/clamp, early-stop on length collapse. "
        "Loads author goalkeeper.pt unless --checkpoint is set."
    ),
)
parser.add_argument(
    "--stage2",
    action="store_true",
    default=False,
    help=(
        "Stage-2 catch training: disable the aggressive domain randomization "
        "(push_robots, randomize_initial_joint_pos, obs noise, kp/kd/actuation "
        "randomization) that stage-1 never trained against. Without this, the "
        "stage-1 policy falls on step 1 of every reset because the env defaults "
        "have these ON. Ball flying, AMP, and full catch rewards stay enabled. "
        "Re-enable randomization later once the policy can catch reliably."
    ),
)
parser.add_argument(
    "--stage1b",
    action="store_true",
    default=False,
    help=(
        "Stage-1b curriculum: transitional slow-ball stage between finetune_stand "
        "(stage-1, standing) and stage-2 (full-speed recorded balls). Applies "
        "stage-2 overrides, then switches the recorded ball to KINEMATIC slow-motion "
        "replay -- the ball follows the exact recorded spatial path at a stretched "
        "clock (vel_scale < 1) so the keeper gets more reaction time, while flight "
        "path / landing / region tags are preserved. Also re-weights rewards toward "
        "stable landings. Requires --ball_trajectory_file. Anneal "
        "--recorded_ball_vel_scale from ~0.3 up to 1.0, then move to --stage2."
    ),
)
parser.add_argument(
    "--recorded_ball_vel_scale",
    type=float,
    default=None,
    help=(
        "Stage-1b kinematic replay time-stretch factor (only used with --stage1b). "
        "s<1 slows the ball: 1 sim step advances s recorded frames, so the ball "
        "traverses the same path s times slower. Anneal from ~0.3 to 1.0."
    ),
)
parser.add_argument(
    "--catchstep_init",
    type=int,
    default=None,
    help="Steps before catchstep reaches startstep window (default from env cfg / finetune preset).",
)
parser.add_argument(
    "--ball_spawn_delay_steps",
    type=int,
    default=None,
    help="Hold ball stationary for N env steps before launch (0=immediate).",
)
parser.add_argument(
    "--ball_trajectory_file",
    type=str,
    default=None,
    help=(
        "Path to a .pt of recorded kicked-ball trajectories (from "
        "humanoidCoSoccer/scripts/record_kicked_balls.py). When set, the "
        "keeper trains against real kicked balls (pure initial conditions) "
        "instead of the synthetic ballistic server."
    ),
)
parser.add_argument(
    "--recorded_ball_start_x",
    type=float,
    default=None,
    help=(
        "Override the x-distance (m, keeper-local) at which recorded balls spawn. "
        "When set, the ball is placed this many meters in front of the keeper "
        "(lateral y / height z still come from the recording); the recorded kick "
        "velocity is preserved. Ignored unless --ball_trajectory_file is set."
    ),
)
parser.add_argument(
    "--keeper_at_origin",
    action="store_true",
    default=False,
    help=(
        "Place the keeper at keeper-local x=0 (the goal plane) instead of the "
        "median z=recorded_ball_catch_height crossing of the served trajectories. "
        "Use this when the recorded balls are still rising at the goal plane (high "
        "vz lofted kicks), so the descending-through-catch-height point lies behind "
        "the goal and the default placement would put the keeper several meters "
        "behind the line. Ignored unless --ball_trajectory_file is set."
    ),
)
parser.add_argument(
    "--recorded_ball_lateral_shift",
    type=float,
    default=0.0,
    help=(
        "Rigid lateral (y) shift (m) applied to every recorded ball: both start "
        "and end/target y shift by this amount, velocity unchanged (flight shape "
        "and timing preserved). Use to pull far recorded balls into the keeper's "
        "reach for early blocking training, then taper toward 0.0. Ignored unless "
        "--ball_trajectory_file is set."
    ),
)
parser.add_argument(
    "--penalize_knee_height_threshold",
    type=float,
    default=None,
    help=(
        "Knee height (m) below which _reward_penalize_kneeheight fires. Default "
        "uses the cfg value (0.30). Raise (e.g. 0.32-0.34) for a more upright "
        "stance, lower (e.g. 0.26-0.28) if the keeper can no longer reach ground "
        "balls. Sets a floor on squat depth to break the 'squat-and-freeze' local "
        "optimum."
    ),
)
parser.add_argument(
    "--eereach_scale",
    type=float,
    default=None,
    help="Override the eereach reward scale (lab default 10).",
)
parser.add_argument(
    "--success_scale",
    type=float,
    default=None,
    help="Override the success reward scale (lab default 10).",
)
parser.add_argument(
    "--stopball_scale",
    type=float,
    default=None,
    help=(
        "Override the stopball reward scale (lab default 80). A completed "
        "hand/foot save is a single-step spike; raise this when that spike "
        "is invisible next to the posture penalties."
    ),
)
parser.add_argument(
    "--dof_vel_limits_scale",
    type=float,
    default=None,
    help=(
        "Override the _reward_dof_vel_limits scale (lab default -1.0). This term "
        "sums per-joint velocity-limit excess and can hit ~-40/step for the fast "
        "leg swings the step motion needs, dominating the reward and suppressing "
        "all movement. Lower magnitude (e.g. -0.3) so it nudges instead of "
        "crushing, letting the keeper learn to step to the ball."
    ),
)
parser.add_argument(
    "--no_terminate_on_fall",
    action="store_true",
    default=False,
    help="Disable fall-triggered reset (only episode timeout ends the episode).",
)
parser.add_argument(
    "--save_interval",
    type=int,
    default=None,
    help="Checkpoint every N iterations (default from runner cfg).",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help="Episode timeout seconds (default: 3.0 for training, 5.0 for play). "
    "Set longer (e.g. 10.0) when training against recorded kicked balls so the "
    "keeper has time to react and recover across the full ball flight. "
    "The env adds keeper_lock_s on top of this value.",
)
parser.add_argument(
    "--keeper_lock_s",
    type=float,
    default=None,
    help="Freeze the keeper root and joints for this many seconds after each "
    "reset (cosoccer keeper lock). The ball stays hidden from the actor obs "
    "until release. Default is the env cfg (4.2). 0 disables.",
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
# Isaac Lab 2.x dropped the --headless CLI flag; headless is the default unless
# --visualizer kit is set. Keep --headless as a no-op for older docs/commands.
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
        if args_cli.styles is not None:
            styles = [s.strip() for s in args_cli.styles.split(",") if s.strip()]
            unknown = [s for s in styles if s not in AMP_STYLE_KEYS]
            if not styles:
                raise ValueError("--styles is empty; pass at least one style name.")
            if unknown:
                raise ValueError(
                    f"Unknown styles {unknown}. Choose from {list(AMP_STYLE_KEYS)}."
                )
            env_cfg.amp.styles = styles
        apply_reward_preset(env_cfg, args_cli.reward_preset)
        env_cfg.reward_preset = args_cli.reward_preset

        if args_cli.stage2:
            apply_stage2_overrides(env_cfg)
            if args_cli.experiment_name is None:
                args_cli.experiment_name = "goalkeeper_stage2"
            s2 = STAGE2_TRAIN_OVERRIDES
            if args_cli.learning_rate is None:
                args_cli.learning_rate = float(s2["learning_rate"])
            if args_cli.entropy_coef is None:
                args_cli.entropy_coef = float(s2["entropy_coef"])
            if args_cli.amp_coef is None:
                args_cli.amp_coef = float(s2["amp_coef"])

        if args_cli.stage1b:
            apply_stage1b_overrides(env_cfg)
            if args_cli.recorded_ball_vel_scale is not None:
                env_cfg.recorded_ball_vel_scale = float(args_cli.recorded_ball_vel_scale)
            if not args_cli.ball_trajectory_file:
                raise ValueError("--stage1b requires --ball_trajectory_file (kinematic replay needs recorded trajectories).")
            if args_cli.experiment_name is None:
                args_cli.experiment_name = "goalkeeper_stage1b"
            # PPO stabilization knobs (mirrors FINETUNE_STAND_TRAIN_OVERRIDES): the
            # 10/14 stage1b run diverged (noise_std -> 1.16) because reaching broke
            # balance; clamp noise std, lower LR, lower entropy, fixed schedule so
            # the policy keeps the standing skill loaded from finetune_stand.
            s1b = STAGE1B_TRAIN_OVERRIDES
            if args_cli.learning_rate is None:
                args_cli.learning_rate = float(s1b["learning_rate"])
            if args_cli.entropy_coef is None:
                args_cli.entropy_coef = float(s1b["entropy_coef"])
            if args_cli.amp_coef is None:
                args_cli.amp_coef = float(s1b["amp_coef"])
            # Start from the good standing checkpoint unless an explicit one is given.
            if args_cli.checkpoint is None and not args_cli.resume:
                args_cli.checkpoint = str(GYM_REFERENCE_CKPT)
            if args_cli.no_load_optimizer is False and not args_cli.resume:
                args_cli.no_load_optimizer = True
            if not args_cli.resume and not args_cli.reset_iteration:
                args_cli.reset_iteration = True

        if args_cli.finetune_stand:
            apply_finetune_stand_overrides(env_cfg)
            ft = FINETUNE_STAND_TRAIN_OVERRIDES
            if args_cli.styles is None:
                # AMP reward/loss disabled (amp_coef=0); keep one style so motion buffers load.
                env_cfg.amp.styles = ["leftstep"]
            if args_cli.checkpoint is None and not args_cli.resume:
                args_cli.checkpoint = str(GYM_REFERENCE_CKPT)
            if args_cli.amp_coef is None:
                args_cli.amp_coef = float(ft["amp_coef"])
            if args_cli.learning_rate is None:
                args_cli.learning_rate = float(ft["learning_rate"])
            if args_cli.entropy_coef is None:
                args_cli.entropy_coef = float(ft["entropy_coef"])
            if args_cli.max_iterations is None:
                args_cli.max_iterations = int(ft["max_iterations"])
            if args_cli.save_interval is None:
                args_cli.save_interval = int(ft["save_interval"])
            if args_cli.experiment_name is None:
                args_cli.experiment_name = "goalkeeper_finetune_stand"
            if args_cli.no_load_optimizer is False and not args_cli.resume:
                args_cli.no_load_optimizer = True
            if not args_cli.resume and not args_cli.reset_iteration:
                args_cli.reset_iteration = True

        if args_cli.catchstep_init is not None:
            env_cfg.catchstep_init = args_cli.catchstep_init
        if args_cli.ball_spawn_delay_steps is not None:
            env_cfg.ball_spawn_delay_steps = args_cli.ball_spawn_delay_steps
        if args_cli.episode_length_s is not None:
            env_cfg.episode_length_s = args_cli.episode_length_s
        if args_cli.keeper_lock_s is not None:
            env_cfg.keeper_lock_s = args_cli.keeper_lock_s
        if args_cli.keeper_ball_trigger_s is not None:
            env_cfg.keeper_ball_trigger_s = args_cli.keeper_ball_trigger_s
        if args_cli.ball_trajectory_file is not None:
            # Same stand point as play_recorded_balls.py: keeper on the goal
            # line, so the serve distance matches the cosoccer recording.
            apply_recorded_ball_setup(
                env_cfg,
                args_cli.ball_trajectory_file,
                start_x=args_cli.recorded_ball_start_x,
                lateral_shift=float(args_cli.recorded_ball_lateral_shift or 0.0),
            )
            if args_cli.keeper_at_origin:
                # Override the median-catch placement so the keeper stands on the
                # goal plane (keeper-local x=0) instead of the z=catch_height
                # descending crossing (which for high-vz lofted kicks lies behind
                # the goal). Landing classification then uses keeper_xy=(0,0).
                env_cfg.recorded_ball_place_keeper = False
            # Recorded balls are tagged per-trajectory by landing point, so any of
            # the six regions can appear. Warn if only a subset of AMP styles is
            # loaded: those regions' balls will still be served but the policy has
            # no discriminator to imitate the matching motion.
            if args_cli.styles is not None:
                loaded = {s.strip() for s in args_cli.styles.split(",") if s.strip()}
                missing = [s for s in AMP_STYLE_KEYS if s not in loaded]
                if missing:
                    print(
                        f"[WARN] Recorded balls can land in any style, but --styles "
                        f"only loads {sorted(loaded)}. Regions {missing} have no AMP "
                        f"discriminator; consider --styles={','.join(AMP_STYLE_KEYS)}."
                    )
        if args_cli.penalize_knee_height_threshold is not None:
            env_cfg.penalize_knee_height_threshold = float(args_cli.penalize_knee_height_threshold)
        if args_cli.eereach_scale is not None:
            env_cfg.rew_scales["eereach"] = float(args_cli.eereach_scale)
        if args_cli.success_scale is not None:
            env_cfg.rew_scales["success"] = float(args_cli.success_scale)
        if args_cli.stopball_scale is not None:
            env_cfg.rew_scales["stopball"] = float(args_cli.stopball_scale)
        if args_cli.dof_vel_limits_scale is not None:
            env_cfg.rew_scales["dof_vel_limits"] = float(args_cli.dof_vel_limits_scale)
        if args_cli.no_terminate_on_fall:
            env_cfg.terminate_on_fall = False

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

        if args_cli.finetune_stand or args_cli.stage1b:
            ft = FINETUNE_STAND_TRAIN_OVERRIDES if args_cli.finetune_stand else STAGE1B_TRAIN_OVERRIDES
            train_cfg.algorithm.schedule = str(ft["schedule"])
            # Extra runner / policy knobs (not on the configclass; injected into to_dict()).
            train_cfg_dict = train_cfg.to_dict()
            train_cfg_dict["policy"]["max_noise_std"] = float(ft["max_noise_std"])
            train_cfg_dict["runner"]["freeze_noise_std_iters"] = int(ft["freeze_noise_std_iters"])
            if args_cli.finetune_stand:
                train_cfg_dict["runner"]["early_stop_length_ratio"] = float(ft["early_stop_length_ratio"])
                train_cfg_dict["runner"]["early_stop_patience"] = int(ft["early_stop_patience"])
                train_cfg_dict["runner"]["early_stop_min_iters"] = int(ft["early_stop_min_iters"])
        else:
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
            "finetune_stand": bool(args_cli.finetune_stand),
            "stage1b": bool(args_cli.stage1b),
            "stage2": bool(args_cli.stage2),
            "styles": list(env_cfg.amp.styles),
            "num_envs": env.num_envs,
            "seed": args_cli.seed,
            "learning_rate": train_cfg.algorithm.learning_rate,
            "amp_coef": train_cfg.amp.amp_coef,
            "entropy_coef": train_cfg.algorithm.entropy_coef,
            "schedule": train_cfg.algorithm.schedule,
            "max_iterations": train_cfg.runner.max_iterations,
            "max_ball_vel": getattr(env_cfg, "max_ball_vel", None),
            "catchstep_init": getattr(env_cfg, "catchstep_init", None),
            "keeper_lock_s": getattr(env.unwrapped.cfg, "keeper_lock_s", None),
            "keeper_ball_trigger_s": getattr(env.unwrapped.cfg, "keeper_ball_trigger_s", None),
            "episode_length_s": getattr(env.unwrapped.cfg, "episode_length_s", None),
            "ball_spawn_delay_steps": getattr(env.unwrapped.cfg, "ball_spawn_delay_steps", None),
            "soft_dof_vel_limit": getattr(env_cfg, "soft_dof_vel_limit", None),
            "ball_trajectory_file": getattr(env_cfg, "ball_trajectory_file", None),
            "recorded_ball_start_x": getattr(env_cfg, "recorded_ball_start_x", None),
            "recorded_ball_lateral_shift": getattr(env_cfg, "recorded_ball_lateral_shift", None),
            "recorded_ball_kinematic": getattr(env_cfg, "recorded_ball_kinematic", None),
            "recorded_ball_vel_scale": getattr(env_cfg, "recorded_ball_vel_scale", None),
            "penalize_knee_height_threshold": getattr(env_cfg, "penalize_knee_height_threshold", None),
            "rew_scales": dict(env_cfg.rew_scales),
            "max_contact_force": env_cfg.max_contact_force,
            "max_noise_std": train_cfg_dict["policy"].get("max_noise_std"),
            "freeze_noise_std_iters": train_cfg_dict["runner"].get("freeze_noise_std_iters"),
            "early_stop": {
                "length_ratio": train_cfg_dict["runner"].get("early_stop_length_ratio"),
                "patience": train_cfg_dict["runner"].get("early_stop_patience"),
                "min_iters": train_cfg_dict["runner"].get("early_stop_min_iters"),
            },
        }
        with open(os.path.join(log_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(run_meta, f, indent=2)

        runner = HIMOnPolicyRunner(env, train_cfg_dict, log_dir=log_dir, device=str(env.device))
        # Allow either --resume or a direct --checkpoint path (e.g. author goalkeeper.pt).
        if args_cli.resume or args_cli.checkpoint is not None:
            ckpt = _find_checkpoint(log_root, args_cli.load_run, args_cli.checkpoint)
            if ckpt is None:
                raise FileNotFoundError("Checkpoint load requested but no file found.")
            print(f"[INFO] Loading checkpoint: {ckpt}")
            runner.load(ckpt, load_optimizer=not args_cli.no_load_optimizer)
            if args_cli.reset_iteration:
                runner.current_learning_iteration = 0
                print("[INFO] Reset learning iteration counter to 0.")

        print(f"[INFO] Logging to: {log_dir}")
        print(
            f"[INFO] Envs={env.num_envs} reward_preset={args_cli.reward_preset} "
            f"lr={train_cfg.algorithm.learning_rate} amp_coef={train_cfg.amp.amp_coef} "
            f"entropy={train_cfg.algorithm.entropy_coef} schedule={train_cfg.algorithm.schedule}"
        )
        if args_cli.finetune_stand:
            print(
                f"[INFO] Finetune-stand v3: max_ball_vel={env_cfg.max_ball_vel} "
                f"catchstep_init={env_cfg.catchstep_init} "
                f"alive={env_cfg.rew_scales.get('alive')} "
                f"termination={env_cfg.rew_scales.get('termination')} "
                f"dof_vel_limits={env_cfg.rew_scales.get('dof_vel_limits')} "
                f"max_noise_std={train_cfg_dict['policy'].get('max_noise_std')} "
                f"freeze_std_iters={train_cfg_dict['runner'].get('freeze_noise_std_iters')} "
                f"episode={env_cfg.episode_length_s}s"
            )
        if args_cli.stage1b:
            print(
                f"[INFO] Stage-1b: vel_scale={env_cfg.recorded_ball_vel_scale} "
                f"eereach={env_cfg.rew_scales.get('eereach')} "
                f"alive={env_cfg.rew_scales.get('alive')} "
                f"dof_vel_limits={env_cfg.rew_scales.get('dof_vel_limits')} "
                f"ang_vel_yaw={env_cfg.rew_scales.get('ang_vel_yaw')} "
                f"faceforward={env_cfg.rew_scales.get('faceforward')} "
                f"amp_coef={train_cfg.amp.amp_coef} "
                f"terminate_on_fall={env_cfg.terminate_on_fall}"
            )
        print(f"[INFO] AMP styles={list(env_cfg.amp.styles)} motions={list(env.motions.keys())}")
        print(f"[INFO] Key reward scales: stopball={env_cfg.rew_scales.get('stopball')} "
              f"sharpcontact={env_cfg.rew_scales.get('penalize_sharpcontact')} "
              f"max_contact_force={env_cfg.max_contact_force}")
        runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)
        env.close()


if __name__ == "__main__":
    main()
