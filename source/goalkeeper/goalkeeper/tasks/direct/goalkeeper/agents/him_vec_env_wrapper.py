# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adapt Isaac Lab DirectRLEnv to the Gym-era HIMOnPolicyRunner 7-tuple contract."""

from __future__ import annotations

from typing import Any

import torch

from goalkeeper.rl.env import VecEnv


def _episode_log_from_extras(extras: dict) -> dict:
    """Map Isaac Lab ``extras['log']`` onto the HIM runner's ``infos['episode']``.

    ``GoalkeeperEnv`` writes per-term means as ``Episode_Reward/<name>``. The
    runner logs ``Episode/<key>``, so the prefix is stripped.
    """
    episode: dict = {}
    existing = extras.get("episode")
    if isinstance(existing, dict):
        episode.update(existing)
    log = extras.get("log")
    if isinstance(log, dict):
        for key, value in log.items():
            name = key[len("Episode_Reward/") :] if key.startswith("Episode_Reward/") else key
            episode[name] = value
    return episode


class HimVecEnvWrapper(VecEnv):
    """Wrap ``GoalkeeperEnv`` for multi-discriminator AMP + HIMPPO.

    ``step`` returns::

        (obs, privileged_obs, rewards, dones, extras, termination_ids, termination_priv_obs)

    matching the Isaac Gym ``LeggedRobot.step`` used by ``HIMOnPolicyRunner``.
    """

    def __init__(self, env):
        self.env = env
        unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env
        self.unwrapped = unwrapped

        self.num_envs = unwrapped.num_envs
        self.num_obs = unwrapped.num_obs
        self.num_privileged_obs = unwrapped.num_privileged_obs
        self.num_actions = unwrapped.num_actions
        self.num_one_step_obs = unwrapped.num_one_step_obs
        self.actor_history_length = unwrapped.actor_history_length
        self.num_amp_obs = unwrapped.num_amp_obs
        self.max_episode_length = unwrapped.max_episode_length
        self.device = unwrapped.device
        self.cfg = unwrapped.cfg
        self.motions = unwrapped.motions

        self.obs_buf = unwrapped.obs_buf
        self.privileged_obs_buf = unwrapped.privileged_obs_buf
        self.episode_length_buf = unwrapped.episode_length_buf

    def get_observations(self) -> torch.Tensor:
        return self.unwrapped.get_observations()

    def get_privileged_observations(self) -> torch.Tensor:
        return self.unwrapped.get_privileged_observations()

    def get_amp_observations(self) -> torch.Tensor:
        return self.unwrapped.get_amp_observations()

    def get_visual_observations(self) -> torch.Tensor:
        raise NotImplementedError("Visual observations are not used for goalkeeper HIMPPO.")

    def reset(self, env_ids=None) -> tuple[torch.Tensor, dict]:
        obs, extras = self.env.reset()
        if isinstance(obs, dict):
            policy = obs["policy"]
            critic = obs.get("critic")
            if critic is not None:
                self.unwrapped.obs_buf[:] = policy
                self.unwrapped.privileged_obs_buf[:] = critic
            return policy, extras
        return obs, extras

    def step(self, actions: torch.Tensor):
        obs, rewards, terminated, truncated, extras = self.env.step(actions)

        if isinstance(obs, dict):
            policy_obs = obs["policy"]
            privileged_obs = obs["critic"]
        else:
            policy_obs = obs
            privileged_obs = self.unwrapped.get_privileged_observations()

        dones = (terminated | truncated).to(dtype=torch.long)
        extras = dict(extras) if extras is not None else {}
        extras["time_outs"] = truncated.to(dtype=torch.bool)
        episode = _episode_log_from_extras(extras)
        if episode:
            extras["episode"] = episode

        termination_ids = self.unwrapped._termination_ids
        termination_privileged_obs = self.unwrapped._termination_privileged_obs

        # Flatten rewards to (num_envs,) for HIM runner bookkeeping.
        if rewards.ndim > 1:
            rewards = rewards.view(self.num_envs, -1)[:, 0]

        return (
            policy_obs,
            privileged_obs,
            rewards,
            dones,
            extras,
            termination_ids,
            termination_privileged_obs,
        )

    def close(self):
        return self.env.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)
