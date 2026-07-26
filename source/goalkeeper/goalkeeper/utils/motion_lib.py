# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Motion library and imitation dataset loader for multi-style AMP.

Ported from ``legged_gym/envs/g1/g1_utils.py``. The goalkeeper AMP path uses
``amp_obs_type='dof'`` (2-frame joint positions, 58-D), so keyframe geometry is
not required and Isaac Gym quaternion helpers are omitted.
"""

from __future__ import annotations

import math
import os
import random

import torch
from tqdm import tqdm


def load_imitation_dataset(folder: str, mapping: str = "joint_id.txt", suffix: str = ".pt"):
    """Load ``*.pt`` motion clips and a joint-name → mocap-index mapping."""
    filenames = [name for name in os.listdir(folder) if name.endswith(suffix)]

    multidataset: dict[str, list] = {}
    for filename in tqdm(filenames, desc="Loading AMP motions"):
        try:
            path = os.path.join(folder, filename)
            try:
                data = torch.load(path, map_location="cpu", weights_only=False)
            except TypeError:
                data = torch.load(path, map_location="cpu")
            dataset_list = [data]
            random.shuffle(dataset_list)
            multidataset[filename[: -len(suffix)]] = dataset_list
        except Exception as exc:
            print(f"{filename} load failed!!! Error: {exc}")
            continue

    with open(mapping, "r", encoding="utf-8") as file:
        lines = file.readlines()

    lines = [line.strip().split(" ") for line in lines if line.strip()]
    joint_id_dict = {k: int(v) for v, k in lines}
    return multidataset, joint_id_dict


class MotionLib:
    """Concatenated motion clips with random 2-frame DoF expert sampling."""

    def __init__(
        self,
        datasets,
        mapping,
        dof_names,
        keyframe_names=None,  # unused for dof AMP; kept for Gym API parity
        fps: int = 30,
        min_dt: float = 0.1,
        device: str = "cpu",
        amp_obs_type: str = "dof",
        num_steps: int = 2,
        env_fps: float = 50.0,
    ):
        del keyframe_names  # not used for dof observations
        self.device = device
        self.fps = fps
        self.env_fps = env_fps
        self.num_steps = num_steps
        self.amp_obs_type = amp_obs_type

        get_len = lambda x: list(x.values())[0].shape[0]
        datasets = [data for data in datasets if get_len(data) > max(math.ceil(min_dt * fps), 3)]
        if len(datasets) == 0:
            raise RuntimeError("MotionLib received no trajectories longer than min_dt.")

        self.motion_len = torch.tensor([get_len(data) for data in datasets], dtype=torch.long, device=device)
        self.num_motion = self.motion_len.shape[0]
        self.tot_len = int(self.motion_len.sum().item())
        self.motion_sampling_prob = torch.ones(self.num_motion, dtype=torch.float, device=device)

        self.motion_end_ids = torch.cumsum(self.motion_len, dim=0)
        self.motion_start_ids = torch.nn.functional.pad(self.motion_end_ids, (1, -1), "constant", 0)

        self.motion_dof_pos = torch.zeros(self.tot_len, len(dof_names), dtype=torch.float, device=device)
        self.motion_dof_vel = torch.zeros(self.tot_len, len(dof_names), dtype=torch.float, device=device)

        for i, traj in enumerate(tqdm(datasets, desc="Building MotionLib", leave=False)):
            start, end = int(self.motion_start_ids[i]), int(self.motion_end_ids[i])
            dof_pos = torch.as_tensor(traj["joint_position"], dtype=torch.float, device=device)
            dof_vel = torch.as_tensor(traj["joint_velocity"], dtype=torch.float, device=device)
            for j, name in enumerate(dof_names):
                if name in mapping:
                    self.motion_dof_pos[start:end, j] = dof_pos[:, mapping[name]]
                    self.motion_dof_vel[start:end, j] = dof_vel[:, mapping[name]]

    @staticmethod
    def calc_blend(motion, time0, time1, w0, w1):
        motion0, motion1 = motion[time0], motion[time1]
        new_w0 = w0.reshape(w0.shape + (1,) * (motion0.dim() - w0.dim()))
        new_w1 = w1.reshape(w1.shape + (1,) * (motion1.dim() - w1.dim()))
        return new_w0 * motion0 + new_w1 * motion1

    def get_expert_obs(self, batch_size: int) -> torch.Tensor:
        """Sample blended ``num_steps`` DoF frames → ``(batch, num_dofs * num_steps)``."""
        motion_ids = torch.randint(0, self.num_motion, (batch_size,), device=self.device)
        start_ids = self.motion_start_ids[motion_ids]
        end_ids = self.motion_end_ids[motion_ids]
        motion_len = self.motion_len[motion_ids]

        time_in_proportion = torch.rand(batch_size, device=self.device)
        clip_tail_proportion = self.num_steps / motion_len
        min_val = torch.zeros_like(clip_tail_proportion)
        time_in_proportion = time_in_proportion.clamp(min_val, 1 - clip_tail_proportion)

        motion_ids = start_ids + torch.floor(time_in_proportion * (end_ids - start_ids)).long()
        motion_dof = self.motion_dof_pos[motion_ids].view(batch_size, -1)

        ratio = self.fps / self.env_fps
        ratio *= torch.rand(batch_size, device=self.device) * 1.0 + 0.25

        for i in range(1, self.num_steps):
            next_pos = motion_ids + i * ratio
            floor = torch.floor(next_pos).long()
            ceil = floor + 1
            max_idx = self.motion_dof_pos.shape[0] - 1
            floor = torch.clamp(floor, 0, max_idx)
            ceil = torch.clamp(ceil, 0, max_idx)
            linear_ratio = (next_pos - floor).unsqueeze(-1)
            motion_dof_next = self.motion_dof_pos[floor] * (1 - linear_ratio) + self.motion_dof_pos[ceil] * linear_ratio
            motion_dof = torch.cat([motion_dof, motion_dof_next], dim=-1).view(batch_size, -1)

        return motion_dof
