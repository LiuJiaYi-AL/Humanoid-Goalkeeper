# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import time
import os
from collections import deque
import statistics

from torch.utils.tensorboard import SummaryWriter as TensorboardSummaryWriter

import torch

import goalkeeper.rl as goalkeeper_rl
from goalkeeper.rl.algorithms import HIMPPO
from goalkeeper.rl.modules import AMP, ActorCritic
from goalkeeper.rl.env import VecEnv
from goalkeeper.rl.utils import store_code_state
from goalkeeper.rl.utils.utils import Normalizer
from goalkeeper.tasks.direct.goalkeeper.goalkeeper_env_cfg import AMP_STYLE_TO_REGION
from copy import copy, deepcopy
import warnings

class HIMOnPolicyRunner:

    def __init__(self,
                 env: VecEnv,
                 train_cfg,
                 log_dir=None,
                 device='cpu'):

        self.cfg=train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs
        else:
            num_critic_obs = self.env.num_one_step_obs
        
        self.num_actor_obs = self.env.num_obs
        
        self.num_critic_obs = num_critic_obs
        self.actor_history_length = self.env.actor_history_length
        
        actor_critic_class = eval(self.cfg["policy_class_name"]) # ActorCritic
        # max_noise_std is a runner/finetune knob, not an ActorCritic ctor arg.
        policy_kwargs = dict(self.policy_cfg)
        max_noise_std = policy_kwargs.pop("max_noise_std", None)
        actor_critic: ActorCritic = actor_critic_class( 
                                                        self.num_actor_obs,
                                                        self.num_critic_obs,
                                                        self.env.num_one_step_obs,
                                                        self.actor_history_length,
                                                        self.env.num_actions,
                                                        **policy_kwargs).to(self.device)
        if max_noise_std is not None:
            actor_critic.max_noise_std = float(max_noise_std)
            actor_critic.clamp_std()

        self.amp_cfg = train_cfg["amp"]
        self.amp_coef = self.amp_cfg['amp_coef']
        amp = AMP(self.amp_cfg['num_obs'], self.amp_cfg['amp_coef'], device=self.device).to(self.device)
        amp_normalizer = Normalizer(self.amp_cfg['num_obs'])


        alg_class = eval(self.cfg["algorithm_class_name"]) # HIMPPO
        self.alg: HIMPPO = alg_class(actor_critic,  amp=amp, amp_normalizer=amp_normalizer,motion_buffer=self.env.motions, device=self.device, **self.alg_cfg)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        # init storage and model
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [self.env.num_obs], [self.env.num_privileged_obs], [self.env.num_actions],  [self.env.num_amp_obs])

        # Log
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [goalkeeper_rl.__file__]

        _, _ = self.env.reset()



    
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.logger_type = self.cfg.get("logger", "wandb")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "wandb":
                try:
                    from goalkeeper.rl.utils.wandb_utils import WandbSummaryWriter

                    self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                    self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
                except Exception as exc:
                    warnings.warn(f"Wandb logger unavailable ({exc}); falling back to tensorboard.")
                    self.logger_type = "tensorboard"
                    self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)
            elif self.logger_type == "tensorboard":
                self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise AssertionError("logger type not found")
            
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
        obs = self.env.get_observations()
        amp_state = self.env.get_amp_observations().to(self.device)
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.alg.actor_critic.train() # switch to train mode (for dropout for example)

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        raw_rewbuffer = deque(maxlen=100)
        amp_rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_raw_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_amp_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        early_ratio = self.cfg.get("early_stop_length_ratio")
        early_patience = int(self.cfg.get("early_stop_patience", 0) or 0)
        early_min_iters = int(self.cfg.get("early_stop_min_iters", 0) or 0)
        freeze_std_iters = int(self.cfg.get("freeze_noise_std_iters", 0) or 0)
        frozen_std = None
        if freeze_std_iters > 0:
            frozen_std = self.alg.actor_critic.std.detach().clone()
            print(f"[INFO] Freezing actor std for first {freeze_std_iters} iters (mean={frozen_std.mean().item():.4f})")
        baseline_length = None
        bad_length_iters = 0
        for it in range(start_iter, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    old_amp_state = amp_state
                    obs, privileged_obs, raw_rewards, dones, infos, termination_ids, termination_privileged_obs = self.env.step(actions)

                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs, critic_obs, raw_rewards, dones = obs.to(self.device), critic_obs.to(self.device), raw_rewards.to(self.device), dones.to(self.device)
                    termination_ids = termination_ids.to(self.device)
                    termination_privileged_obs = termination_privileged_obs.to(self.device)

                    amp_state = self.env.get_amp_observations().to(self.device)
                    amp_state_ = torch.cat([old_amp_state, amp_state], dim=1).to(self.device)
                    self.alg.process_amp_state(amp_state_)

                    num_envs = obs.shape[0]
                    amp_reward = torch.zeros(num_envs, device=obs.device)

                    if self.amp_coef > 0.0 and self.alg.amp:
                        motion_ids = 3 * critic_obs[:, self.alg.actor_critic.num_one_step_obs + 3]
                        for motion_key, disc in self.alg.amp.items():
                            mask = motion_ids == AMP_STYLE_TO_REGION[motion_key]
                            if mask.any():
                                rew = disc.predict_reward(
                                    amp_state_[mask], normalizer=self.alg.amp_normalizer
                                ).squeeze(1) * 0.5
                                amp_reward[mask] = rew
                        # Reference clips are the save. Drop the standing frames so
                        # "not currently diving" is not scored as a failed imitation.
                        amp_env = getattr(self.env, "unwrapped", None)
                        if amp_env is not None and hasattr(amp_env, "get_amp_reward_mask"):
                            amp_reward = amp_reward * amp_env.get_amp_reward_mask()

                    next_critic_obs = critic_obs.clone().detach()
                    next_critic_obs[termination_ids] = termination_privileged_obs.clone().detach()

                    # Bonus on top of the task, not a mix that shrinks the task
                    # when the pose is not yet the reference. A convex mix with
                    # a near-zero AMP reward just taxes standing and never pulls
                    # the arms, which is why raising the coefficient did nothing.
                    rewards = raw_rewards + amp_reward * self.amp_coef
                    
                    self.alg.process_env_step(rewards, dones, infos, next_critic_obs)
                
                    if self.log_dir is not None:
                        # Book keeping
                        if 'episode' in infos:
                            ep_infos.append(infos['episode'])
                        cur_reward_sum += rewards
                        cur_raw_reward_sum += raw_rewards
                        cur_amp_reward_sum += amp_reward
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        raw_rewbuffer.extend(cur_raw_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        amp_rewbuffer.extend(cur_amp_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_raw_reward_sum[new_ids] = 0
                        cur_amp_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(critic_obs)

            mean_value_loss, mean_surrogate_loss, mean_est_loss, mean_region_loss, amp_loss, expert_loss, policy_loss = self.alg.update()
            if frozen_std is not None and (it - start_iter) < freeze_std_iters:
                with torch.no_grad():
                    self.alg.actor_critic.std.copy_(frozen_std)
            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it)))
            ep_infos.clear()
            if it == start_iter:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type == "wandb" and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)
            self.current_learning_iteration = it

            # Early-stop: mean episode length collapsed vs baseline (stand finetune).
            if (
                early_ratio is not None
                and early_patience > 0
                and len(lenbuffer) > 0
            ):
                mean_len = statistics.mean(lenbuffer)
                if baseline_length is None:
                    baseline_length = mean_len
                    print(f"[INFO] Early-stop baseline mean_episode_length={baseline_length:.2f}")
                elif (it - start_iter) >= early_min_iters and mean_len < baseline_length * float(early_ratio):
                    bad_length_iters += 1
                    if bad_length_iters >= early_patience:
                        print(
                            f"[WARN] Early-stop at iter {it}: mean_episode_length={mean_len:.2f} "
                            f"< {float(early_ratio):.2f}× baseline {baseline_length:.2f} "
                            f"for {bad_length_iters} iters."
                        )
                        break
                else:
                    bad_length_iters = 0
        
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration)))

    def log(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']

        ep_string = f''
        if locs['ep_infos']:
            for key in locs['ep_infos'][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs['ep_infos']:
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar('Episode/' + key, value, locs['it'])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        mean_std = self.alg.actor_critic.std[0:10].mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))

        self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
        self.writer.add_scalar('Loss/surrogate', locs['mean_surrogate_loss'], locs['it'])
        self.writer.add_scalar('Loss/estball', locs['mean_est_loss'], locs['it'])
        self.writer.add_scalar('Loss/region', locs['mean_region_loss'], locs['it'])

        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
        self.writer.add_scalar('Loss/amp_loss', locs['amp_loss'], locs['it'])
        self.writer.add_scalar('Loss/amp_expert_loss', locs['expert_loss'], locs['it'])
        self.writer.add_scalar('Loss/amp_policy_loss', locs['policy_loss'], locs['it'])
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])
        if len(locs['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_raw_reward', statistics.mean(locs['raw_rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_amp_reward', statistics.mean(locs['amp_rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
                self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs['rewbuffer']) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Estimate ball loss:':>{pad}} {locs['mean_est_loss']:.4f}\n"""
                          f"""{'Region loss:':>{pad}} {locs['mean_region_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")
        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Estimate ball loss:':>{pad}} {locs['mean_est_loss']:.4f}\n"""
                          f"""{'Region loss:':>{pad}} {locs['mean_region_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n""")

        log_string += ep_string
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               locs['num_learning_iterations'] - locs['it']):.1f}s\n""")
        print(log_string)



    def log_vision(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']

        ep_string = f''
        if locs['ep_infos']:
            for key in locs['ep_infos'][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs['ep_infos']:
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar('Episode/' + key, value, locs['it'])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        mean_std = self.alg.actor_critic.std[0:10].mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))

        self.writer.add_scalar('Loss/action_loss, ', locs['action_loss'], locs['it'])
        self.writer.add_scalar('Loss/est_loss', locs['est_loss'], locs['it'])
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])
        if len(locs['raw_rewbuffer']) > 0:

            self.writer.add_scalar('Train/mean_raw_reward', statistics.mean(locs['raw_rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar('Train/mean_raw_reward/time', statistics.mean(locs['raw_rewbuffer']), self.tot_time)
                self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs['raw_rewbuffer']) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Action loss:':>{pad}} {locs['action_loss']:.4f}\n"""
                          f"""{'Est loss:':>{pad}} {locs['est_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean raw_reward':>{pad}} {statistics.mean(locs['raw_rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")
        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Action loss:':>{pad}} {locs['action_loss']:.4f}\n"""
                          f"""{'Est loss:':>{pad}} {locs['est_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n""")

        log_string += ep_string
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               locs['num_learning_iterations'] - locs['it']):.1f}s\n""")
        print(log_string)


        
    def save(self, path, infos=None):
        state_dict = {
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "amp_state_dict": (
                {key: disc.state_dict() for key, disc in self.alg.amp.items()} if self.alg.amp is not None else {}
            ),
            "amp_normalizer": self.alg.amp_normalizer,
            "iter": self.current_learning_iteration + 1,
            "infos": infos,
        }
        torch.save(state_dict, path)

    def load(self, path, load_optimizer=True):
        try:
            loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            loaded_dict = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        self.alg.actor_critic.clamp_std()
        if "amp_state_dict" in loaded_dict:
            for key, disc_state in loaded_dict["amp_state_dict"].items():
                if key in self.alg.amp:
                    self.alg.amp[key].load_state_dict(disc_state)
        if "amp_normalizer" in loaded_dict and loaded_dict["amp_normalizer"] is not None:
            self.alg.amp_normalizer = loaded_dict["amp_normalizer"]

        if load_optimizer and "optimizer_state_dict" in loaded_dict:
            try:
                self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            except (ValueError, RuntimeError) as exc:
                # Common when finetuning author Gym ckpt / fewer AMP styles than the save.
                print(f"[WARN] Skipping optimizer load ({exc}). Policy weights are still loaded.")
        if "iter" in loaded_dict and loaded_dict["iter"] is not None:
            self.current_learning_iteration = int(loaded_dict["iter"])
        return loaded_dict.get("infos")

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference

    def get_critic_policy(self, device = None):
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.evaluate

    def train_mode(self):
        self.alg.actor_critic.train()

    def eval_mode(self):
        self.alg.actor_critic.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)