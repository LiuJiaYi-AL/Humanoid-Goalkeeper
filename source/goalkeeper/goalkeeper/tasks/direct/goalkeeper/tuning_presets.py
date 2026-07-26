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
    "stayonline": -2.0,
    "noretreat": -2.0,
    "successland": 4.0,
    "feetorientaion": 3.0,
    "penalize_sharpcontact": -100.0,
    "penalize_kneeheight": -100.0,
    "feet_slippage": 3.0,
    "postorientation": 3.0,
    "postangvel": 3.0,
    "postupperdofpos": 1.0,
    "postwaistdofpos": 1.0,
    "postlinvel": 1.0,
    "ang_vel_xy": -0.1,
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
LAB_REW_SCALES: dict[str, float] = {
    **GYM_REW_SCALES,
    "stopball": 80.0,
    "penalize_sharpcontact": -50.0,
    "penalize_kneeheight": -50.0,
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
