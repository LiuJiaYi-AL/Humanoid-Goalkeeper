# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional Weights & Biases summary writer for HIMOnPolicyRunner."""

from __future__ import annotations

import os
from dataclasses import asdict, is_dataclass

from torch.utils.tensorboard import SummaryWriter

try:
    import wandb
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("Wandb is required to log to Weights and Biases.") from exc


def _to_dict(obj):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return {"value": str(obj)}


class WandbSummaryWriter(SummaryWriter):
    """Summary writer that mirrors scalars to Weights and Biases."""

    def __init__(self, log_dir: str, flush_secs: int, cfg):
        super().__init__(log_dir, flush_secs)

        try:
            project = cfg["wandb_project"]
        except KeyError as exc:
            raise KeyError("Please specify wandb_project in the runner config.") from exc

        entity = os.environ.get("WANDB_USERNAME")
        wandb.init(project=project, entity=entity)
        wandb.run.name = log_dir.split("/")[-1]
        self.name_map = {
            "Train/mean_reward/time": "Train/mean_reward_time",
            "Train/mean_episode_length/time": "Train/mean_episode_length_time",
        }
        wandb.log({"log_dir": os.path.split(log_dir)[-1]})

    def store_config(self, env_cfg, runner_cfg, alg_cfg, policy_cfg):
        wandb.config.update({"runner_cfg": runner_cfg})
        wandb.config.update({"policy_cfg": policy_cfg})
        wandb.config.update({"alg_cfg": alg_cfg})
        wandb.config.update({"env_cfg": _to_dict(env_cfg)})

    def _map_path(self, path):
        return self.name_map.get(path, path)

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False):
        super().add_scalar(
            tag,
            scalar_value,
            global_step=global_step + 1 if global_step is not None else None,
            walltime=walltime,
            new_style=new_style,
        )
        step = global_step + 1 if global_step is not None else None
        wandb.log({self._map_path(tag): scalar_value}, step=step)

    def stop(self):
        wandb.finish()

    def log_config(self, env_cfg, runner_cfg, alg_cfg, policy_cfg):
        self.store_config(env_cfg, runner_cfg, alg_cfg, policy_cfg)

    def save_model(self, model_path, iter):
        wandb.save(model_path, base_path=os.path.dirname(model_path))

    def save_file(self, path):
        wandb.save(path)
