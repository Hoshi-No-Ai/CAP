# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The CAP Authors (CAP modifications).
# Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2021 ETH Zurich, Nikita Rudin
# Adapted from rsl_rl. See rsl_rl/LICENSE for the full license and NOTICE for provenance.

import math
import time
import os
import io
from collections import deque
import statistics

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import torch
import torch.distributed as dist

from rsl_rl.algorithms import CAPPPO


from rsl_rl.modules import CAPActorCritic, ProprioceptiveVAE
from rsl_rl.env import VecEnv
from rsl_rl.utils import snapshot_run_configs
from rsl_rl.utils.muon import configure_muon

from dreamer.models import WorldModel
import ruamel.yaml as yaml
import argparse
import pathlib
from dreamer import tools

from copy import copy

class CAPOnPolicyRunner:

    def __init__(self,
                 env: VecEnv,
                 train_cfg,
                 log_dir=None,
                 device='cpu',
                 history_length=5,
                 ):

        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        # Allow runner cfg to override the trajectory-history length used by
        self.history_length = self.cfg.get("history_length", history_length)
        self.wm_update_interval = self.env.cfg.depth.update_interval

        # Distributed training setup
        self.distributed = dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1

        if self.env.num_one_step_privileged_obs is not None:
            num_critic_obs = self.env.num_one_step_privileged_obs
        else:
            num_critic_obs = self.env.num_one_step_obs
        if self.env.if_use_obs_history:
            num_actor_obs = self.env.num_one_step_obs * self.env.obs_history_length
        else:
            num_actor_obs = self.env.num_one_step_obs


        # build world model
        self._build_world_model()

        estimator = ProprioceptiveVAE(
            history_length=self.history_length,
            num_one_step_obs=self.env.num_one_step_obs - 3,
            latent_dim=self.policy_cfg["vae_latent_dim"],
        ).to(self.device)

        self.history_dim = self.history_length * (self.env.num_one_step_obs - 3) #exclude command
        # Runner-side frozen dropout curriculum (not network-side)
        self.wm_feature_dropout_prob = self.cfg.get("wm_feature_dropout_prob", 0.0)
        self.wm_dropout_warmup_start = self.cfg.get("wm_dropout_warmup_start", 0)
        self.wm_dropout_warmup_end   = self.cfg.get("wm_dropout_warmup_end",   0)
        self.wm_dropout_corruption_ratios = self.cfg.get("wm_dropout_corruption_ratios", [1.0, 0.0, 0.0])
        self.wm_dropout_noise_std = self.cfg.get("wm_dropout_noise_std", 1.0)
        self.wm_dropout_adaptive = getattr(self.env, 'use_adaptive_noise_curriculum', False)
        actor_critic = CAPActorCritic(
            num_actor_obs=num_actor_obs,
            num_critic_obs=num_critic_obs,
            num_actions=self.env.num_actions,
            history_dim=self.history_dim,
            wm_feature_dim=self.wm_feature_dim,
            estimator=estimator,
            **self.policy_cfg,
        ).to(self.device)

        min_std = None
        if self.cfg["min_normalized_std"] is not None:
            min_std = torch.tensor(self.cfg["min_normalized_std"], device=self.device)
            min_std = min_std * torch.abs(self.env.dof_pos_limits[:, 1] - self.env.dof_pos_limits[:, 0])
        self.alg = CAPPPO(
            actor_critic, device=self.device, min_std=min_std,
            critic_lin_vel_slice=self.env.critic_lin_vel_slice, **self.alg_cfg,
        )
        configure_muon(self)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.print_interval = self.cfg.get("print_interval", 1)

        # Broadcast model parameters from rank 0 to all ranks
        if self.distributed:
            for param in self.alg.actor_critic.parameters():
                dist.broadcast(param.data, src=0)
            for param in self._world_model.parameters():
                dist.broadcast(param.data, src=0)

        # init storage and model
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [num_actor_obs],
                              [self.env.num_one_step_privileged_obs], [self.env.num_actions], self.history_dim, self.wm_feature_dim)

        # Log — only rank 0 writes logs and saves checkpoints
        self.log_dir = log_dir if self.rank == 0 else None
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        _, _ = self.env.reset()


    def _build_world_model(self):
        # world model
        print('Begin construct world model')

        yaml_config = yaml.YAML(typ='safe', pure=True)
        config_path = pathlib.Path(__file__).resolve().parents[3] / "dreamer/dreamer/configs.yaml"
        configs = yaml_config.load(config_path.read_text())

        def recursive_update(base, update):
            for key, value in update.items():
                if isinstance(value, dict) and key in base:
                    recursive_update(base[key], value)
                else:
                    base[key] = value

        name_list = ["defaults"]
        defaults = {}
        for name in name_list:
            recursive_update(defaults, configs[name])
        parser = argparse.ArgumentParser()
        parser.add_argument("--wm_device", default='None')
        for key, value in sorted(defaults.items(), key=lambda x: x[0]):
            arg_type = tools.args_type(value)
            parser.add_argument(f"--{key}", type=arg_type, default=arg_type(value))
        self.wm_config, _ = parser.parse_known_args()
        # allow world model and rl env on different device
        if (self.wm_config.wm_device != 'None'):
            self.wm_config.device = self.wm_config.wm_device
        elif self.distributed:
            self.wm_config.device = f"cuda:{self.rank}"
        self.wm_config.num_actions = self.env.num_actions * self.env.cfg.depth.update_interval
        prop_dim = (self.env.num_one_step_obs - self.env.num_actions) * self.wm_config.obs_history_length
        image_shape = (self.env.cfg.depth.resized[1], self.env.cfg.depth.resized[0], 1)
        obs_shape = {'prop': (prop_dim,), 'image': image_shape,}

        self._world_model = WorldModel(self.wm_config, obs_shape, use_camera=self.env.cfg.depth.use_camera)
        self._world_model = self._world_model.to(self._world_model.device)
        print('Finish construct world model')
        self.wm_feature_mode = self.policy_cfg["wm_feature_mode"]
        if (self.wm_feature_mode == "deter"):
            self.wm_feature_dim = self.wm_config.dyn_deter
        elif (self.wm_feature_mode == "stoch"):
            self.wm_feature_dim = self.wm_config.dyn_stoch * self.wm_config.dyn_discrete
        elif (self.wm_feature_mode == "both"):
            self.wm_feature_dim = self.wm_config.dyn_deter + self.wm_config.dyn_stoch * self.wm_config.dyn_discrete
        # Max entropy for normalizing WM confidence signal: stoch_vars × ln(discrete_categories)
        self.wm_max_entropy = self.wm_config.dyn_stoch * math.log(self.wm_config.dyn_discrete)


    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf,
                                                             high=int(self.env.max_episode_length))
        obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs= obs.to(self.device), critic_obs.to(self.device)
        self.alg.actor_critic.train()  # switch to train mode (for dropout for example)

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations
        self.start_learning_iteration = copy(self.current_learning_iteration)

        # process trajectory history
        self.trajectory_history = torch.zeros(size=(self.env.num_envs, self.history_length, self.env.num_one_step_obs - 3),
                                              device=self.device)
        obs_without_command = torch.concat((obs[:, 3:],), dim=1)
        self.trajectory_history = torch.concat((obs_without_command.unsqueeze(1), self.trajectory_history[:, :-1]), dim=1)

        # init world model input
        sum_wm_dataset_size = 0
        wm_latent = wm_action = None
        wm_is_first = torch.ones(self.env.num_envs, device=self._world_model.device)
        wm_obs = {
            "prop": obs[:, :-self.env.num_actions].to(self._world_model.device),
            "is_first": wm_is_first,
        }

        if(self.env.cfg.depth.use_camera):
            wm_obs["image"] = torch.zeros((self.env.num_envs, self.env.cfg.depth.resized[1], self.env.cfg.depth.resized[0], 1),
                                          device=self._world_model.device)
            wm_obs["image_target"] = torch.zeros((self.env.num_envs, self.env.cfg.depth.resized[1], self.env.cfg.depth.resized[0], 1),
                                          device=self._world_model.device)


        wm_metrics = None
        self.wm_update_interval = self.env.cfg.depth.update_interval
        wm_action_history = torch.zeros(size=(self.env.num_envs, self.wm_update_interval, self.env.num_actions),
                                        device=self._world_model.device)
        wm_prop_history = torch.zeros(size=(self.env.num_envs, self.wm_config.obs_history_length, self.env.num_one_step_obs - self.env.num_actions),
                                     device=self._world_model.device)
        wm_reward = torch.zeros(self.env.num_envs, device=self._world_model.device)
        wm_feature = torch.zeros((self.env.num_envs, self.wm_feature_dim), device=self._world_model.device)
        wm_entropy = torch.zeros((self.env.num_envs, 1), device=self._world_model.device)
        # Cached dropout results: refreshed only when WM updates (synced to WM frequency)
        wm_feature_actor_cached = wm_feature.clone().to(self.env.device)
        wm_entropy_actor_cached = wm_entropy.clone().to(self.env.device)

        self.init_wm_dataset()

        # Catch up noise curriculum to current iteration when resuming
        if self.current_learning_iteration > 0:
            if self.rank == 0:
                print(f"[Resume] Catching up noise curriculum for {self.current_learning_iteration} iterations...")
            for _ in range(self.current_learning_iteration):
                self.env.update_noise_curriculum(_)
            if self.rank == 0:
                print(f"[Resume] Noise curriculum catch-up complete.")

        sum_time_rollout = 0
        sum_time_wm_dataset = 0
        sum_time_wm_buffer = 0
        sum_time_other = 0
        for it in range(self.current_learning_iteration, tot_iter):
            self.current_learning_iteration = it
            self.env.update_noise_curriculum(it)
            should_print_iter = (it % self.print_interval == 0) and (self.rank == 0)
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):

                    start_time_rollout = time.time()

                    if (self.env.common_step_counter % self.wm_update_interval == 0):
                        # --- Actor WM inference (noisy depth) ---
                        wm_embed = self._world_model.encoder(wm_obs)
                        wm_latent, _ = self._world_model.dynamics.obs_step(wm_latent, wm_action, wm_embed,
                                                                           wm_obs["is_first"])
                        if (self.wm_feature_mode == "deter"):
                            wm_feature = self._world_model.dynamics.get_deter_feat(wm_latent)
                        elif (self.wm_feature_mode == "stoch"):
                            wm_feature = self._world_model.dynamics.get_stoch_feat(wm_latent)
                        elif (self.wm_feature_mode == "both"):
                            wm_feature = self._world_model.dynamics.get_feat(wm_latent)
                        # Extract WM stochastic state entropy as confidence signal, normalized to ~[0, 1]
                        wm_dist = self._world_model.dynamics.get_dist(wm_latent)
                        wm_entropy = (wm_dist.entropy() / self.wm_max_entropy).unsqueeze(-1)  # [num_envs, 1]

                        # Decoder needs the full RSSM feat (deter+stoch), not just
                        # whatever wm_feature_mode selects.


                        wm_is_first[:] = 0

                    history = self.trajectory_history.flatten(1).to(self.device)


                    # --- Frozen WM Dropout (curriculum, synced to WM update freq) ---
                    # Recompute dropout mask only when WM updates; reuse cached result otherwise
                    if (self.env.common_step_counter % self.wm_update_interval == 0):
                        wm_feature_actor_cached = wm_feature.to(self.env.device).clone()
                        wm_entropy_actor_cached = wm_entropy.to(self.env.device).clone()

                        if self.wm_dropout_adaptive and self.wm_feature_dropout_prob > 0:
                            # Adaptive: per-env dropout prob proportional to noise_level
                            _noise_progress = self.env.noise_levels.float() / max(self.env.max_noise_level, 1)
                            _per_env_dropout = (_noise_progress * self.wm_feature_dropout_prob).clamp(max=1.0 - 1e-6)
                            _drop_mask = (torch.rand(self.env.num_envs, device=self.env.device) < _per_env_dropout)
                            _dropout_prob = _per_env_dropout.mean().item()
                        else:
                            # Linear warmup over global training iterations.
                            _dropout_prob = 0.0
                            if self.wm_feature_dropout_prob > 0 and it >= self.wm_dropout_warmup_start:
                                _warmup_range = max(self.wm_dropout_warmup_end - self.wm_dropout_warmup_start, 1)
                                _progress = min((it - self.wm_dropout_warmup_start) / _warmup_range, 1.0)
                                _dropout_prob = _progress * self.wm_feature_dropout_prob
                            _dropout_prob = min(_dropout_prob, 1.0 - 1e-6)
                            _drop_mask = (torch.rand(self.env.num_envs, device=self.env.device) < _dropout_prob)

                        _dropped_idx = _drop_mask.nonzero(as_tuple=True)[0]
                        _kept_idx = (~_drop_mask).nonzero(as_tuple=True)[0]

                        if len(_dropped_idx) > 0 and len(_kept_idx) > 0:
                            # Assign each dropped env to a corruption type: 0=zero, 1=noise, 2=shuffle
                            _ratios = self.wm_dropout_corruption_ratios
                            _cum = torch.tensor([_ratios[0], _ratios[0] + _ratios[1], 1.0], device=self.env.device)
                            _rand = torch.rand(len(_dropped_idx), device=self.env.device)
                            _type = (_rand.unsqueeze(1) >= _cum.unsqueeze(0)).sum(dim=1)  # 0, 1, or 2

                            # Zero corruption
                            _zero_idx = _dropped_idx[_type == 0]
                            if len(_zero_idx) > 0:
                                wm_feature_actor_cached[_zero_idx] = 0.0

                            # Gaussian noise corruption
                            _noise_idx = _dropped_idx[_type == 1]
                            if len(_noise_idx) > 0:
                                _feat_std = wm_feature_actor_cached[_kept_idx].std(dim=0, keepdim=True).clamp(min=1e-6)
                                _noise = torch.randn_like(wm_feature_actor_cached[_noise_idx]) * _feat_std * self.wm_dropout_noise_std
                                wm_feature_actor_cached[_noise_idx] = wm_feature_actor_cached[_noise_idx] + _noise

                            # Shuffle corruption: replace with random kept env's feature
                            _shuffle_idx = _dropped_idx[_type == 2]
                            if len(_shuffle_idx) > 0:
                                _donor_idx = _kept_idx[torch.randint(len(_kept_idx), (len(_shuffle_idx),), device=self.env.device)]
                                wm_feature_actor_cached[_shuffle_idx] = wm_feature_actor_cached[_donor_idx]

                            # Force entropy to 0 for all dropped envs (simulate false overconfidence)
                            wm_entropy_actor_cached[_dropped_idx] = 0.0
                        elif len(_dropped_idx) > 0:
                            # Edge case: all envs dropped, fallback to zero
                            wm_feature_actor_cached[_dropped_idx] = 0.0
                            wm_entropy_actor_cached[_dropped_idx] = 0.0
                    # --- End Frozen WM Dropout ---


                    actions = self.alg.act(obs, critic_obs, history, wm_feature_actor_cached, wm_entropy_actor_cached)
                    obs, privileged_obs, rewards, dones, infos, reset_env_ids, termination_privileged_obs = self.env.step(actions)

                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs, critic_obs, rewards, dones = obs.to(self.device), critic_obs.to(
                        self.device), rewards.to(self.device), dones.to(self.device)
                    termination_ids = reset_env_ids.to(self.device)
                    termination_privileged_obs = termination_privileged_obs.to(self.device)

                    next_critic_obs = critic_obs.clone().detach()
                    next_critic_obs[termination_ids] = termination_privileged_obs.clone().detach()

                    wm_action_history = torch.concat(
                        (actions.unsqueeze(1).to(self._world_model.device), wm_action_history[:, :-1]), dim=1)

                    reset_env_ids = reset_env_ids.to(self._world_model.device)
                    if (len(reset_env_ids) > 0):
                        wm_prop_history[reset_env_ids, :] = 0
                        wm_action_history[reset_env_ids, :] = 0
                        wm_feature[reset_env_ids] = 0
                        wm_entropy[reset_env_ids] = 0
                        wm_is_first[reset_env_ids] = 1

                    # update world model input
                    wm_prop_history = torch.concat(
                        (obs[:, :-self.env.num_actions].unsqueeze(1).to(self._world_model.device), wm_prop_history[:, :-1]), dim=1)
                    wm_prop = wm_prop_history.flatten(1)
                    wm_obs = {
                        # "prop": obs[:, :-self.env.num_actions].to(self._world_model.device),
                        "prop": wm_prop,
                        "is_first": wm_is_first,
                    }

                    wm_action = wm_action_history.flatten(1)
                    wm_reward += rewards.to(self._world_model.device)

                    end_time_rollout = time.time()
                    sum_time_rollout += end_time_rollout - start_time_rollout
                    if should_print_iter and i == self.num_steps_per_env - 1:
                        print(f"Rollout step took {sum_time_rollout:.4f} seconds")
                        sum_time_rollout = 0

                    start_time_wm_dataset = time.time()

                    if (self.env.common_step_counter % self.wm_update_interval == 0):
                        if (self.env.cfg.depth.use_camera):
                            wm_obs["image"] = self.env.get_depth_buffer().permute(0, 2, 3, 1).to(self._world_model.device)
                            # Use the configured clean target; mirror input only
                            # when a separate target buffer is unavailable.
                            _tgt_buf = self.env.get_depth_buffer_target() if getattr(self.env.cfg.depth, 'use_camera_target', False) else None
                            if _tgt_buf is not None:
                                wm_obs["image_target"] = _tgt_buf.permute(0, 2, 3, 1).to(self._world_model.device)
                            else:
                                wm_obs["image_target"] = wm_obs["image"]
                        self._append_wm_dataset(wm_obs, wm_action, wm_reward)
                        wm_reward[:] = 0

                    end_time_wm_dataset = time.time()
                    sum_time_wm_dataset += end_time_wm_dataset - start_time_wm_dataset
                    if should_print_iter and i == self.num_steps_per_env - 1:
                        print(f"World model dataset update took {sum_time_wm_dataset:.4f} seconds")
                        sum_time_wm_dataset = 0

                    start_time_other = time.time()
                    self.alg.process_env_step(rewards, dones, infos, next_critic_obs)
                    if len(termination_ids) > 0:
                        # The transition still references these tensors until it is stored.
                        actor_reset_ids = termination_ids.to(wm_feature_actor_cached.device)
                        wm_feature_actor_cached[actor_reset_ids] = 0
                        wm_entropy_actor_cached[actor_reset_ids] = 0
                    if (it > self.env.cfg.env.reset_buffer_start_iter):
                        self.env.reset_buffer(dones)

                    # process trajectory history
                    env_ids = dones.nonzero(as_tuple=False).flatten()
                    self.trajectory_history[env_ids] = 0
                    obs_without_command = torch.concat((obs[:, 3:],),dim=1)
                    self.trajectory_history = torch.concat((obs_without_command.unsqueeze(1), self.trajectory_history[:, :-1]), dim=1)

                    if self.log_dir is not None:
                        # Book keeping
                        if 'episode' in infos:
                            ep_infos.append(infos['episode'])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                    end_time_other = time.time()
                    sum_time_other += end_time_other - start_time_other
                    if should_print_iter and i == self.num_steps_per_env - 1:
                        print(f"Other processing took {sum_time_other:.4f} seconds")
                        sum_time_other = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                history = self.trajectory_history.flatten(1).to(self.device)
                _cr_wm_feature = wm_feature.to(self.env.device)
                _cr_wm_entropy = wm_entropy.to(self.env.device)
                self.alg.compute_returns(critic_obs, _cr_wm_feature, wm_entropy=_cr_wm_entropy, observations=obs, history=history,)

            update_result = self.alg.update()
            mean_value_loss, mean_surrogate_loss, mean_vel_predict_loss, mean_vae_recons_loss, mean_vae_kld_loss = update_result[:5]

            start_time = time.time()
            if ((it-self.start_learning_iteration) * self.num_steps_per_env > self.wm_config.sample_episode_length * self.wm_update_interval):
                # Train World Model
                wm_metrics = self.train_world_model()
                if self.log_dir is not None:
                    for name, values in wm_metrics.items():
                        self.writer.add_scalar('World_model/' + name, float(np.mean(values)), it)
            if should_print_iter:
                print(f'World model training took {time.time() - start_time:.4f} seconds')

            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            if self.log_dir is not None and (
                (it-self.start_learning_iteration < 5000 and it % self.save_interval == 0) or
                (it-self.start_learning_iteration < 20000 and it % (2*self.save_interval) == 0) or
                (it-self.start_learning_iteration >= 20000 and it % (5*self.save_interval) == 0) or
                (it-self.start_learning_iteration >= 50000 and it % (10*self.save_interval) == 0)):
                    self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it)))
            ep_infos.clear()

            if (it-self.start_learning_iteration) == 0 and self.log_dir is not None:
                import dreamer as _dreamer_pkg
                dreamer_yaml = os.path.join(os.path.dirname(_dreamer_pkg.__file__), "configs.yaml")
                snapshot_run_configs(
                    self.env, self.log_dir, self.cfg,
                    extra_files=[dreamer_yaml],
                )

        self.current_learning_iteration = tot_iter
        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration)))

    def init_wm_dataset(self):
        self.wm_dataset = {
            "prop": torch.zeros((self.env.num_envs, self.wm_config.sample_episode_length,
                                 (self.env.num_one_step_obs - self.env.num_actions) * self.wm_config.obs_history_length), device=self._world_model.device),
            "action": torch.zeros((self.env.num_envs, self.wm_config.sample_episode_length,
                                   self.env.num_actions * self.wm_update_interval), device=self._world_model.device),
            "reward": torch.zeros((self.env.num_envs, self.wm_config.sample_episode_length), device=self._world_model.device),
            "is_first": torch.zeros((self.env.num_envs, self.wm_config.sample_episode_length), device=self._world_model.device),
        }
        if(self.env.cfg.depth.use_camera):
            self.wm_dataset["image"] = torch.zeros((self.env.num_envs, self.wm_config.sample_episode_length,
                                                    self.env.cfg.depth.resized[1], self.env.cfg.depth.resized[0], 1), device=self._world_model.device)
            self.wm_dataset["image_target"] = torch.zeros((self.env.num_envs, self.wm_config.sample_episode_length,
                                                    self.env.cfg.depth.resized[1], self.env.cfg.depth.resized[0], 1), device=self._world_model.device)

        self.wm_dataset_size = torch.full(
            (self.env.num_envs,), self.wm_config.sample_episode_length,
            dtype=torch.long, device=self._world_model.device,
        )
        # Unwritten slots are the original zero-padded prefix.
        self._wm_write_slot = 0

    def _append_wm_dataset(self, obs, action, reward):
        slot = self._wm_write_slot
        for key, value in obs.items():
            self.wm_dataset[key][:, slot].copy_(value)
        self.wm_dataset["action"][:, slot].copy_(action)
        self.wm_dataset["reward"][:, slot].copy_(reward)
        self._wm_write_slot = (slot + 1) % self.wm_config.sample_episode_length

    def _sample_wm_dataset(self, env_ids, end_indices, length):
        """Read chronological windows relative to the oldest slot."""
        starts = end_indices.to(env_ids.device).reshape(-1, 1) - length
        offsets = torch.arange(length, device=env_ids.device)
        slots = (self._wm_write_slot + starts + offsets) % self.wm_config.sample_episode_length
        return {key: storage[env_ids[:, None], slots] for key, storage in self.wm_dataset.items()}

    def train_world_model(self):
        wm_metrics = {}
        mets = {}

        p = self.wm_dataset_size.float()
        p = p / p.sum()

        for _ in range(self.wm_config.train_steps_per_iter):
            batch_idx = torch.multinomial(p, self.wm_config.batch_size, replacement=True)
            batch_lengths = self.wm_dataset_size[batch_idx].tolist()
            batch_length = min(min(batch_lengths), self.wm_config.batch_length)
            if (batch_length <= 1):
                continue  # an error occur about the predict loss if batch_length < 1
            batch_end_idx = torch.stack([
                torch.randint(low=batch_length, high=length + 1, size=(1,))
                for length in batch_lengths
            ])
            batch_data = self._sample_wm_dataset(batch_idx, batch_end_idx, batch_length)
            batch_data["is_first"][:, 0] = 1
            post, context, mets = self._world_model._train(batch_data)
        wm_metrics.update(mets)
        return wm_metrics

    def log(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs * self.world_size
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
        mean_std = self.alg.actor_critic.std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))

        self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
        self.writer.add_scalar('Loss/surrogate', locs['mean_surrogate_loss'], locs['it'])
        self.writer.add_scalar('Loss/vel_predict', locs['mean_vel_predict_loss'], locs['it'])
        self.writer.add_scalar('Loss/vae_reconstruction', locs['mean_vae_recons_loss'], locs['it'])
        self.writer.add_scalar('Loss/vae_kl', locs['mean_vae_kld_loss'], locs['it'])
        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
        if 'wm_entropy' in locs:
            self.writer.add_scalar('World_model/wm_entropy_mean', locs['wm_entropy'].mean().item(), locs['it'])
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])
        if len(locs['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)

        # Log adaptive curriculum metrics
        if getattr(self.env, 'use_adaptive_noise_curriculum', False):
            self.writer.add_scalar('Curriculum/wm_dropout_prob', locs.get('_dropout_prob', 0.0), locs['it'])
            # Log failure bin heatmaps every 500 iterations
            # failure_bin shape: (terrain_type, terrain_difficulty, noise_level)
            if locs['it'] % 500 == 0:
                total = self.env.failure_bin_total   # (T, D, N)
                success = self.env.failure_bin_success

                def _make_heatmap(rate_2d, xlabel, ylabel, title):
                    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                    im = ax.imshow(rate_2d, aspect='auto', origin='lower', vmin=0, vmax=1, cmap='RdYlGn')
                    ax.set_xlabel(xlabel)
                    ax.set_ylabel(ylabel)
                    ax.set_title(title)
                    fig.colorbar(im)
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', bbox_inches='tight')
                    buf.seek(0)
                    from PIL import Image
                    image = Image.open(buf)
                    tensor = torch.tensor(np.array(image)[:, :, :3]).permute(2, 0, 1).float() / 255.0
                    plt.close(fig)
                    return tensor

                # View 1: terrain_type x noise_level (sum over difficulty)
                total_tn = total.sum(dim=1)   # (T, N)
                success_tn = success.sum(dim=1)
                rate_tn = torch.where(total_tn > 0, success_tn / total_tn, torch.zeros_like(total_tn)).cpu().numpy()
                img = _make_heatmap(rate_tn, 'Noise Level', 'Terrain Type',
                                    f'Success Rate: Type x Noise (iter {locs["it"]})')
                self.writer.add_image('Curriculum/success_terrain_type_x_noise', img, locs['it'])

                # View 2: terrain_difficulty x noise_level (sum over type)
                total_dn = total.sum(dim=0)   # (D, N)
                success_dn = success.sum(dim=0)
                rate_dn = torch.where(total_dn > 0, success_dn / total_dn, torch.zeros_like(total_dn)).cpu().numpy()
                img = _make_heatmap(rate_dn, 'Noise Level', 'Terrain Difficulty',
                                    f'Success Rate: Difficulty x Noise (iter {locs["it"]})')
                self.writer.add_image('Curriculum/success_terrain_difficulty_x_noise', img, locs['it'])

                # Reset bins for next window
                self.env.failure_bin_total.zero_()
                self.env.failure_bin_success.zero_()

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs['rewbuffer']) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                              'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Vel predict loss:':>{pad}} {locs['mean_vel_predict_loss']:.4f}\n"""
                          f"""{'VAE reconstruction loss:':>{pad}} {locs['mean_vae_recons_loss']:.4f}\n"""
                          f"""{'VAE KL loss:':>{pad}} {locs['mean_vae_kld_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")
        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                              'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n""")
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")

        if locs['it'] % self.print_interval == 0:
            curr_it = locs['it'] - self.start_learning_iteration
            eta = self.tot_time / (curr_it + 1) * (locs['num_learning_iterations'] - curr_it)
            mins = eta // 60
            secs = eta % 60
            log_string += ep_string
            log_string += (f"""{'-' * width}\n"""
                           f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                           f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                           f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                           f"""{'ETA:':>{pad}} {mins:.0f} mins {secs:.1f} s\n""")
            print(log_string)

    def save(self, path, infos=None, save_optimizer=False, save_wm_optimizer=False):
        if self.distributed and self.rank != 0:
            return
        save_dict = {
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'world_model_dict': self._world_model.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
        }
        if save_optimizer:
            save_dict['optimizer_state_dict'] = self.alg.optimizer.state_dict()
        if save_wm_optimizer:
            save_dict['wm_optimizer_state_dict'] = self._world_model._model_opt._opt.state_dict()

        torch.save(save_dict, path)

    def load(self, path, load_optimizer=False, load_wm_optimizer=False):
        loaded_dict = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'], strict=False)
        self._world_model.load_state_dict(loaded_dict['world_model_dict'], strict=False)
        if(load_wm_optimizer):
            self._world_model._model_opt._opt.load_state_dict(loaded_dict['wm_optimizer_state_dict'])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
        self.current_learning_iteration = loaded_dict['iter']
        return loaded_dict['infos']

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
