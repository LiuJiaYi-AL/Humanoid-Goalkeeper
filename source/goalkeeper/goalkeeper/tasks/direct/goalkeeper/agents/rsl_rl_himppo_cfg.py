# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""HIMPPO + 6-discriminator AMP runner config (ported from G129CfgPPO).

Defaults follow ``tuning_presets.LAB_TRAIN_OVERRIDES`` for Isaac Sim + 8 GB 5060.
Use ``--reward_preset gym`` / higher ``--num_envs`` to match the original Gym setup.
"""

from __future__ import annotations

from dataclasses import field

from isaaclab.utils.configclass import configclass

from goalkeeper.tasks.direct.goalkeeper.tuning_presets import LAB_TRAIN_OVERRIDES


@configclass
class HimPpoPolicyCfg:
    init_noise_std: float = 1.0
    actor_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 256])
    critic_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 256])
    activation: str = "elu"


@configclass
class HimPpoAlgorithmCfg:
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = float(LAB_TRAIN_OVERRIDES["entropy_coef"])
    num_learning_epochs: int = 5
    num_mini_batches: int = int(LAB_TRAIN_OVERRIDES["num_mini_batches"])
    learning_rate: float = float(LAB_TRAIN_OVERRIDES["learning_rate"])
    # Fixed: adaptive KL was flooring LR at 1e-5 and spiking to 1e-2, which grew actor std.
    schedule: str = "fixed"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    value_smoothness_coef: float = 0.1
    smoothness_upper_bound: float = 1.0
    smoothness_lower_bound: float = 0.1


@configclass
class HimPpoRunnerCfg:
    policy_class_name: str = "ActorCritic"
    algorithm_class_name: str = "HIMPPO"
    num_steps_per_env: int = 100
    max_iterations: int = 200000
    save_interval: int = int(LAB_TRAIN_OVERRIDES["save_interval"])
    experiment_name: str = "goalkeeper_himppo"
    run_name: str = "goalkeeper"
    logger: str = "tensorboard"
    wandb_project: str = "goalkeeper"
    resume: bool = False
    load_run: int = -1
    checkpoint: int = -1
    resume_path: str | None = None


@configclass
class HimPpoAmpCfg:
    obs_type: str = "dof"
    num_obs: int = 29 * 2
    amp_coef: float = float(LAB_TRAIN_OVERRIDES["amp_coef"])
    num_steps: int = 2


@configclass
class HIMPPORunnerCfg:
    """Top-level train config consumed by ``HIMOnPolicyRunner`` (dict-like sections)."""

    seed: int = 1
    policy: HimPpoPolicyCfg = HimPpoPolicyCfg()
    algorithm: HimPpoAlgorithmCfg = HimPpoAlgorithmCfg()
    runner: HimPpoRunnerCfg = HimPpoRunnerCfg()
    amp: HimPpoAmpCfg = HimPpoAmpCfg()

    def to_dict(self) -> dict:
        """Convert nested configclasses into the dict layout expected by the runner."""
        return {
            "seed": self.seed,
            "policy": {
                "init_noise_std": self.policy.init_noise_std,
                "actor_hidden_dims": list(self.policy.actor_hidden_dims),
                "critic_hidden_dims": list(self.policy.critic_hidden_dims),
                "activation": self.policy.activation,
            },
            "algorithm": {
                "value_loss_coef": self.algorithm.value_loss_coef,
                "use_clipped_value_loss": self.algorithm.use_clipped_value_loss,
                "clip_param": self.algorithm.clip_param,
                "entropy_coef": self.algorithm.entropy_coef,
                "num_learning_epochs": self.algorithm.num_learning_epochs,
                "num_mini_batches": self.algorithm.num_mini_batches,
                "learning_rate": self.algorithm.learning_rate,
                "schedule": self.algorithm.schedule,
                "gamma": self.algorithm.gamma,
                "lam": self.algorithm.lam,
                "desired_kl": self.algorithm.desired_kl,
                "max_grad_norm": self.algorithm.max_grad_norm,
                "value_smoothness_coef": self.algorithm.value_smoothness_coef,
                "smoothness_upper_bound": self.algorithm.smoothness_upper_bound,
                "smoothness_lower_bound": self.algorithm.smoothness_lower_bound,
            },
            "runner": {
                "policy_class_name": self.runner.policy_class_name,
                "algorithm_class_name": self.runner.algorithm_class_name,
                "num_steps_per_env": self.runner.num_steps_per_env,
                "max_iterations": self.runner.max_iterations,
                "save_interval": self.runner.save_interval,
                "experiment_name": self.runner.experiment_name,
                "run_name": self.runner.run_name,
                "logger": self.runner.logger,
                "wandb_project": self.runner.wandb_project,
                "resume": self.runner.resume,
                "load_run": self.runner.load_run,
                "checkpoint": self.runner.checkpoint,
                "resume_path": self.runner.resume_path,
            },
            "amp": {
                "obs_type": self.amp.obs_type,
                "num_obs": self.amp.num_obs,
                "amp_coef": self.amp.amp_coef,
                "num_steps": self.amp.num_steps,
            },
        }
