# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward / training presets for Isaac Lab retuning vs the Isaac Gym baseline.

``gym`` keeps the paper/G129Cfg scales. ``lab`` is the default for Isaac Sim 6 +
RTX 5060 (8 GB): same task math, but contact-sensitive terms and parallel-env
count are softened for PhysX / VRAM differences called out in the migration plan.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

# Exact G129Cfg.rewards.scales (Isaac Gym reference).
GYM_REW_SCALES: dict[str, float] = {
    "eereach": 10.0,
    "success": 5.0,
    "stopball": 100.0,
    # Dense per-step penalty on the ball's lateral (y) speed while the effector
    # is in contact range. Teaches the keeper to absorb/hold the ball instead
    # of deflecting it sideways (the failure mode stopball's x-only changevel
    # gate can't catch). Fires only in the engage window, 0 elsewhere.
    "ball_lateral_vel": -2.0,
    "stayonline": -2.0,
    "noretreat": -2.0,
    "successland": 4.0,
    "feetorientaion": 3.0,
    "penalize_sharpcontact": -100.0,
    "penalize_kneeheight": -100.0,
    # Pelvis-low penalty: same scale as knee-height. Breaks the hip-flex
    # squat-and-freeze local optimum (knees stay up, pelvis drops) that
    # knee-height can't catch on ground balls.
    "penalize_pelvislow": -100.0,
    "feet_slippage": 3.0,
    "postorientation": 3.0,
    "postangvel": 3.0,
    "postupperdofpos": 1.0,
    "postwaistdofpos": 1.0,
    "postlinvel": 1.0,
    "ang_vel_xy": -0.1,
    "ang_vel_yaw": -0.5,
    "faceforward": -0.5,
    "dof_acc": -2.5e-7,
    "smoothness": -0.1,
    "torques": -1e-5,
    "dof_vel": -5e-4,
    "dof_pos_limits": -3.0,
    "dof_vel_limits": -2.0,
    "torque_limits": -3.0,
    "deviation_waist_pitch_joint": -0.001,
}

# Isaac Sim retune (validated vs Gym goalkeeper.pt on RTX 5060 Laptop):
# - ContactReport is feet-only → soften sharp-contact / knee / land terms.
# - stopball slightly reduced; raise toward 100 once catching is stable.
# - dof_vel_limits softened: Sim joint velocities spike higher than Gym PhysX.
# - success raised 5→10 (step-only ground balls: signal too sparse at 5, but 15
#   spikes the value function; 10 balances signal strength and critic stability).
LAB_REW_SCALES: dict[str, float] = {
    **GYM_REW_SCALES,
    "success": 10.0,
    "stopball": 80.0,
    "penalize_sharpcontact": -50.0,
    "penalize_kneeheight": -50.0,
    "penalize_pelvislow": -50.0,
    "successland": 3.0,
    "feet_slippage": 2.0,
    "dof_vel_limits": -1.0,
    "torque_limits": -2.0,
}

REWARD_PRESETS: dict[str, dict[str, float]] = {
    "gym": GYM_REW_SCALES,
    "lab": LAB_REW_SCALES,
}

# Runner / algo knobs that differ from Gym defaults for Lab + 8 GB 5060.
LAB_TRAIN_OVERRIDES: dict[str, Any] = {
    "num_envs": 1024,  # Gym used 6144; 8 GB laptop needs a smaller batch
    "learning_rate": 5.0e-4,  # slightly lower with fewer envs / adaptive KL
    "num_mini_batches": 4,
    "amp_coef": 0.35,  # start a bit task-heavier; raise to 0.4 once catching works
    "entropy_coef": 0.01,
    "max_contact_force": 1500.0,  # Sim foot forces often read higher than Gym
    "save_interval": 100,
}


def get_reward_scales(preset: str = "lab") -> dict[str, float]:
    """Return a copy of the named reward-scale preset."""
    key = preset.lower()
    if key not in REWARD_PRESETS:
        raise ValueError(f"Unknown reward preset '{preset}'. Choose from {sorted(REWARD_PRESETS)}.")
    return deepcopy(REWARD_PRESETS[key])


def apply_reward_preset(env_cfg, preset: str = "lab") -> None:
    """Mutate ``env_cfg.rew_scales`` and contact threshold for the named preset."""
    key = preset.lower()
    env_cfg.rew_scales = get_reward_scales(key)
    if key == "lab":
        env_cfg.max_contact_force = float(LAB_TRAIN_OVERRIDES["max_contact_force"])
    else:
        env_cfg.max_contact_force = 1000.0
    if hasattr(env_cfg, "reward_preset"):
        env_cfg.reward_preset = key


# Play-only stability knobs (Isaac Sim contact / Gym ckpt mismatch).
PLAY_STABILITY_OVERRIDES: dict[str, Any] = {
    "episode_length_s": 5.0,
    "max_contact_force": 2500.0,
    "max_ball_vel": 0.0,
    "termination_gravity_xy": 0.92,
    "termination_knee_height": 0.05,
    "termination_sharp_contact_mult": 2.5,
}

# Finetune stage-1 (v3): standing must be net-positive. v2's alive=2.0 became
# ~0.04/step after ×dt, so PPO learned to fall sooner and stop accumulating
# dof_vel_limits. Catch terms stay off; ball is parked.
FINETUNE_STAND_OVERRIDES: dict[str, Any] = {
    "episode_length_s": 6.0,
    "push_robots": False,
    "randomize_initial_joint_pos": False,
    "continue_keep": False,
    "max_ball_vel": 0.0,
    # Keep timing near Gym defaults; prolong catch window only after stand is stable.
    "catchstep_init": 50,
    "startstep_offset_min": 3,
    "startstep_offset_max": 10,
    "ball_spawn_delay_steps": 0,
    "ball_flight_time_min": 0.9,
    "ball_flight_time_max": 1.4,
    # Sim joint-vel spikes dominate Lab rewards; soften the soft-limit threshold.
    "soft_dof_vel_limit": 1.05,
}

# Multipliers on the active reward preset (lab/gym). 0.0 disables the term.
FINETUNE_STAND_REW_SCALE_MULT: dict[str, float] = {
    "eereach": 0.0,
    "success": 0.0,
    "stopball": 0.0,
    "stayonline": 0.0,
    "noretreat": 0.0,
    "successland": 0.0,
    # Ball-behind-gated; a parked ball never pays these, so they only add noise.
    "postorientation": 0.0,
    "postangvel": 0.0,
    "postupperdofpos": 0.0,
    "postwaistdofpos": 0.0,
    "postlinvel": 0.0,
    "feetorientaion": 1.5,
    "ang_vel_xy": 1.0,
    "smoothness": 1.0,
    # Dominant negative in v1/v2; taught "die faster". Off until stand is stable.
    "dof_vel_limits": 0.0,
    "torque_limits": 0.25,
    "penalize_sharpcontact": 0.5,
}

# Absolute scales inserted/overwritten for stand-only terms.
# ``alive`` is still ×dt in the env (~+4.0/step at 200). ``termination`` is not.
FINETUNE_STAND_REW_SCALE_ABS: dict[str, float] = {
    "alive": 200.0,
    "termination": -25.0,
}

# Runner / algo knobs for stage-1 (applied by train_himppo --finetune_stand).
FINETUNE_STAND_TRAIN_OVERRIDES: dict[str, Any] = {
    "learning_rate": 1.0e-4,
    "entropy_coef": 1.0e-3,
    "amp_coef": 0.0,
    "max_iterations": 500,
    "save_interval": 50,
    "schedule": "fixed",  # avoid adaptive LR jumps to 1e-2 that blew up std
    "max_noise_std": 0.85,  # clamp actor std after each PPO update
    "freeze_noise_std_iters": 100,  # hold loaded std for the first N iters
    "early_stop_length_ratio": 0.85,
    "early_stop_patience": 100,
    "early_stop_min_iters": 50,
}


def apply_play_overrides(env_cfg) -> None:
    """Stable playback / eval settings aligned with Isaac Gym ``play.py``.

    Training keeps domain randomization; play disables perturbations that destabilize
    Gym-trained checkpoints on Isaac Sim (obs noise, push, random init pose, etc.).
    """
    env_cfg.play = True
    env_cfg.add_noise = False
    env_cfg.push_robots = False
    env_cfg.randomize_initial_joint_pos = False
    env_cfg.randomize_joint_injection = False
    env_cfg.randomize_actuation_offset = False
    env_cfg.randomize_kp = False
    env_cfg.randomize_kd = False
    # Avoid copying joint state from other envs that may be mid-fall.
    env_cfg.continue_keep = False
    for key, value in PLAY_STABILITY_OVERRIDES.items():
        if hasattr(env_cfg, key):
            setattr(env_cfg, key, value)


def apply_finetune_stand_overrides(env_cfg) -> None:
    """Stage-1 Lab finetune: parked ball, dense alive, fall penalty, catch terms off."""
    for key, value in FINETUNE_STAND_OVERRIDES.items():
        if hasattr(env_cfg, key):
            setattr(env_cfg, key, value)
    if getattr(env_cfg, "rew_scales", None):
        for key, mult in FINETUNE_STAND_REW_SCALE_MULT.items():
            if key in env_cfg.rew_scales:
                env_cfg.rew_scales[key] = float(env_cfg.rew_scales[key]) * mult
        for key, value in FINETUNE_STAND_REW_SCALE_ABS.items():
            env_cfg.rew_scales[key] = float(value)


# Stage-2 (catch training, recorded balls): disable the aggressive domain
# randomization that stage-1 never trained against. The stage-1 policy only
# learned to stand from the default joint pose with no pushes / obs noise, so
# leaving these ON (the env defaults) makes it fall on step 1 after every reset.
# Keep the ball flying, AMP, and full catch rewards -- only the randomization
# knobs are turned off here. Re-enable them (gradually) once the policy can
# reliably catch and stand.
STAGE2_OVERRIDES: dict[str, Any] = {
    "push_robots": False,
    "randomize_initial_joint_pos": False,
    "randomize_joint_injection": False,
    "randomize_actuation_offset": False,
    "randomize_kp": False,
    "randomize_kd": False,
    "add_noise": False,
    "continue_keep": False,
    # Isaac Sim joint velocities spike higher than Gym; soften the soft-limit
    # threshold in stage-2 so aggressive saves are not immediately crushed by
    # dof_vel_limits penalties.
    "soft_dof_vel_limit": 1.05,
}


# Reward scales for stage-2.
# ``alive`` at 100 was ~+2/step and ~300/episode, about 92% of the return, so
# a tiptoe tuck never had to reach. 20 keeps a stand bonus (~+0.4/step) without
# drowning the hand term. ``feetorientaion`` at 15 makes flat feet worth more
# than rising onto the toes. ``postupperdofpos`` paid the elbows back to the
# bent default after every shot, which pulls the hands in; off in this stage.
# ``eereach`` stays dense. ``stopball`` / ``success`` are one-shot (not ×dt).
# ``dof_vel_limits`` stays off so a fast arm swing is not taxed.
STAGE2_REW_SCALE_ADJUST: dict[str, float] = {
    "alive": 20.0,
    "termination": -25.0,
    "dof_vel_limits": 0.0,
    # Flight is ~30 of 149 steps. 80 makes a hand on the ball during that
    # window worth more than standing for the rest of the episode.
    "eereach": 80.0,
    "feetorientaion": 15.0,
    "postupperdofpos": 0.0,
    "stopball": 40.0,
    "success": 15.0,
}

def apply_stage2_overrides(env_cfg) -> None:
    """Stage-2: disable domain randomization (stage-1 policy never trained with it)."""
    for key, value in STAGE2_OVERRIDES.items():
        if hasattr(env_cfg, key):
            setattr(env_cfg, key, value)
    if getattr(env_cfg, "rew_scales", None):
        for key, value in STAGE2_REW_SCALE_ADJUST.items():
            env_cfg.rew_scales[key] = float(value)


# Stage-1b curriculum: transitional "slow-ball" stage between finetune_stand
# (stage-1, standing pre-training) and stage-2 (full-speed recorded balls).
# Builds on stage-2 (no domain randomization) and switches the recorded ball
# to KINEMATIC slow-motion replay: the ball follows the exact recorded spatial
# path at a stretched clock (vel_scale < 1) so the keeper gets more reaction
# time, while flight path / landing / region tags are preserved. Anneal
# vel_scale from ~0.3 up to 1.0; at 1.0 it matches real-time and you can move to
# stage-2. Reward weighting favours stable landing over ball-stopping while the
# policy is learning to intercept. Requires --ball_trajectory_file.
STAGE1B_REW_SCALE_ADJUST: dict[str, float] = {
    # 20261015_113345 collapsed in ~60 iters: eereach + AMP yanked the loaded
    # stand policy into a squat, then dof_vel_limits (~-80 to -170/step) made
    # staying up net-negative so PPO learned to fall at step 28. Keep reach
    # weak, standing dense, and the vel-limit term off until stance is stable.
    # Off until stance is locked. phase1 of _reward_eereach rewards lowering
    # the torso toward ground-ball landing height (clip(end_z, 0.3, 1.2)),
    # which is a kneel; binary knee/pelvis penalties then have no stand-up
    # gradient, so 072507 went kneel -> fall. Turn back on (1.0) only after
    # knees/pelvis stay near 0 at vel_scale=0.3.
    #
    # 20261109: kinematic replay makes stopball a dead signal (ball velocity is
    # overwritten from recorded frames, so changevel never triggers). Disable it
    # in stage-1b and instead push eereach so the policy learns robust reach.
    "eereach": 3.0,            # was 0.0: reach is the only learnable signal here
    "stopball": 0.0,           # dead signal in kinematic stage-1b
    "successland": 6.0,         # 3 -> 6: reward stable landings more
    "postorientation": 6.0,    # 3 -> 6
    "postangvel": 6.0,         # 3 -> 6
    "feetorientaion": 6.0,      # 3 -> 6
    "postupperdofpos": 1.0,    # stage-2 turns this off; keep it for stage-1b
    "dof_vel_limits": 0.0,     # lab -1.0 dominated the return; same off-switch as finetune_stand
    # 20261019_140648 stood but spun (yaw Episode~-9.3 at scale -0.5). A 4x
    # jump of ang_vel_yaw to -2.0 on 20261019_162011 did not cut the physical
    # spin; the policy killed yaw by squatting. Keep the RATE penalty at -1.0
    # and raise the POSE penalty: 121354/499 stands but stays ~30 deg off +x
    # (faceforward Episode~-0.30 at scale -1). A held rotation has ~0 yaw
    # rate, so ang_vel_yaw alone cannot fix it.
    "ang_vel_yaw": -1.0,       # lab -0.5; do not go back to -2.0
    "faceforward": -1.5,       # lab -0.5; -1.0 left a ~30 deg held yaw
    # Active standing reward. finetune_stand used 200; 50 was too small vs the
    # squat/vel-limit stack on 20261015_113345. 100 keeps reaching worth trying.
    "alive": 100.0,
    # One-shot fall penalty (only fires if terminate_on_fall is later turned on).
    # Do not raise this: a bigger spike still loses to accumulated per-step
    # penalties and teaches die-faster when terminate_on_fall is on.
    "termination": -25.0,
}

STAGE1B_OVERRIDES: dict[str, Any] = {
    # Kinematic slow-motion replay knobs (read by the env).
    "recorded_ball_kinematic": True,
    # Default time-stretch; override per-run with --recorded_ball_vel_scale.
    # Slower than before: give the keeper even more reaction time so it does
    # not need to lunge hard (which is what breaks balance).
    "recorded_ball_vel_scale": 0.15,
    # Give the keeper a moment to settle before the (slow) ball arrives.
    "catchstep_init": 50,
    "ball_spawn_delay_steps": 0,
    # Keep the global default: fallen keepers play out the episode instead of
    # resetting immediately. Turn on later with a cfg override if squat-and-freeze
    # returns.
    "terminate_on_fall": False,
}


def apply_stage1b_overrides(env_cfg) -> None:
    """Stage-1b: stage-2 base + kinematic slow-ball replay + landing-favoured rewards."""
    apply_stage2_overrides(env_cfg)
    for key, value in STAGE1B_OVERRIDES.items():
        if hasattr(env_cfg, key):
            setattr(env_cfg, key, value)
    if getattr(env_cfg, "rew_scales", None):
        # Absolute assignment (not relative): values are target scales, and
        # ``alive``/``termination`` are not in the default rew_scales so they must
        # be inserted, not just adjusted. Mirrors FINETUNE_STAND_REW_SCALE_ABS.
        for key, value in STAGE1B_REW_SCALE_ADJUST.items():
            env_cfg.rew_scales[key] = float(value)


# Runner / algo knobs for stage-1b: stabilize PPO so noise_std does not blow up
# (the 10/14 stage1b run diverged to noise_std=1.16). Mirrors the knobs that
# let finetune_stand converge (noise_std 0.63 -> 0.39). AMP starts near-off so
# dive/jump clips cannot overwrite the loaded stand policy.
STAGE1B_TRAIN_OVERRIDES: dict[str, Any] = {
    "learning_rate": 1.0e-5,        # 1e-4 -> 1e-5: smaller updates, less destabilization
    "entropy_coef": 1.0e-3,       # 1e-2 -> 1e-3: less random kick
    "amp_coef": 0.05,             # 0.1 -> 0.05: step/jump clips turn the keeper during the wait
    "schedule": "fixed",            # avoid adaptive-LR jumps to 1e-2
    "max_noise_std": 0.85,         # clamp actor std after each PPO update
    "freeze_noise_std_iters": 100,  # hold loaded std for the first N iters
}


# Runner / algo knobs for stage-2. 1e-5 left the loaded tiptoe/tuck pose
# unchanged over 500 iters (noise std 0.177 -> 0.193, success stayed 0).
# 5e-5 is still fixed-schedule. AMP is now an additive bonus on the flight
# only (see HIMOnPolicyRunner), so 1.0 means a reference-like save frame adds
# up to +0.5 on top of the task instead of replacing it. 0.65 in the old
# convex mix left the imitation score flat at ~11/75.
STAGE2_TRAIN_OVERRIDES: dict[str, Any] = {
    "learning_rate": 5.0e-5,
    "entropy_coef": 5.0e-3,
    "amp_coef": 1.0,
    "schedule": "fixed",
    "max_noise_std": 0.85,
    "freeze_noise_std_iters": 100,
}
