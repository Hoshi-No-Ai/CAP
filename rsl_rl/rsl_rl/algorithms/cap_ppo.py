# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The CAP Authors (CAP modifications).
# Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2021 ETH Zurich, Nikita Rudin
# Adapted from rsl_rl. See rsl_rl/LICENSE for the full license and NOTICE for provenance.

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import CAPActorCritic
from rsl_rl.storage import CAPRolloutStorage
from rsl_rl.utils import reduce_packed_gradients, sync_adaptive_lr


class CAPPPO:
    actor_critic: CAPActorCritic

    def __init__(self,
                 actor_critic,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 vel_predict_coef=1.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 min_std=None,
                 nan_check=False,
                 critic_lin_vel_slice=None,
                 ):

        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.min_std = min_std

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None  # initialized later

        # Optimizer for policy
        params = [
            {'params': self.actor_critic.parameters(), 'name': 'actor_critic'},]
        self.optimizer = optim.Adam(params, lr=learning_rate)
        self.transition = CAPRolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.vel_predict_coef = vel_predict_coef
        self.critic_lin_vel_slice = critic_lin_vel_slice
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.nan_check = nan_check

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape,
                     history_dim, wm_feature_dim):
        velocity = self.critic_lin_vel_slice
        if self.vel_predict_coef != 0 and (
            velocity is None or velocity.start < 0 or velocity.stop - velocity.start != 3
            or velocity.stop > critic_obs_shape[-1]
        ):
            raise ValueError("CAP velocity prediction requires three critic observation columns for linear velocity")
        self.storage = CAPRolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape,
                                      action_shape, history_dim=history_dim,
                                      wm_feature_dim=wm_feature_dim,
                                      device=self.device)


    def act(self, obs, critic_obs, history, wm_feature, wm_entropy=None,
            wm_feature_critic=None, wm_entropy_critic=None):

        # Fallback: if no separate critic WM feature, reuse actor's
        _wm_feature_critic = wm_feature_critic if wm_feature_critic is not None else wm_feature
        _wm_entropy_critic = wm_entropy_critic if wm_entropy_critic is not None else wm_entropy

        # Compute the actions and values
        self.transition.history = history
        self.transition.wm_feature = wm_feature.detach()
        self.transition.wm_entropy = wm_entropy.detach() if wm_entropy is not None else None
        self.transition.wm_feature_critic = _wm_feature_critic.detach()
        self.transition.wm_entropy_critic = _wm_entropy_critic.detach() if _wm_entropy_critic is not None else None
        aug_obs, aug_critic_obs = obs.detach(), critic_obs.detach()
        self.transition.actions = self.actor_critic.act(aug_obs, history, wm_feature, wm_entropy=wm_entropy,).detach()
        self.transition.values = self.actor_critic.evaluate(aug_critic_obs, _wm_feature_critic, observations=aug_obs, history=history, wm_entropy=_wm_entropy_critic,).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos, next_critic_obs):
        self.transition.next_critic_observations = next_critic_obs.clone()
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        not_done_idxs = (dones == False).nonzero().squeeze()

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs, wm_feature, wm_entropy=None, **kwargs):
        aug_last_critic_obs = last_critic_obs.detach()
        last_values = self.actor_critic.evaluate(aug_last_critic_obs, wm_feature, wm_entropy=wm_entropy, **kwargs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def _velocity_prediction_loss(self, obs, critic_obs, history):
        if self.vel_predict_coef == 0:
            return obs.new_zeros(())
        predicted = self.actor_critic.get_linear_vel(obs, history)
        measured = critic_obs[:, self.critic_lin_vel_slice]
        return (predicted - measured).square().mean()

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_vel_predict_loss = 0
        mean_vae_recons_loss = 0
        mean_vae_kld_loss = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # --- NaN/Inf guard: check model parameters once per update() ---
        if self.nan_check:
            _bad_params = [n for n, p in self.actor_critic.named_parameters()
                           if not torch.isfinite(p).all()]
            if _bad_params:
                print(f"[NaN@update/{self.device}] non-finite params: {_bad_params[:5]}"
                      f"{' ...' if len(_bad_params) > 5 else ''} (total={len(_bad_params)})")

        for sample in generator:

            (
             obs_batch, critic_obs_batch, actions_batch, history_batch, wm_feature_batch,
             wm_entropy_batch, wm_feature_critic_batch, wm_entropy_critic_batch,
             next_critic_obs_batch, target_values_batch, advantages_batch, returns_batch,
             old_actions_log_prob_batch, old_mu_batch, old_sigma_batch,
             hid_states_batch, masks_batch,
            ) = sample
            aug_obs_batch = obs_batch.detach()

            # --- NaN/Inf guard: inputs to actor/critic + rollout stats ---
            if self.nan_check:
                _inputs_to_check = {
                    "obs": aug_obs_batch, "history": history_batch,
                    "wm_feature": wm_feature_batch, "wm_entropy": wm_entropy_batch,
                    "critic_obs": critic_obs_batch,
                    "wm_feature_critic": wm_feature_critic_batch,
                    "wm_entropy_critic": wm_entropy_critic_batch,
                    "actions": actions_batch,
                    "target_values": target_values_batch, "advantages": advantages_batch,
                    "returns": returns_batch, "old_log_prob": old_actions_log_prob_batch,
                    "old_mu": old_mu_batch, "old_sigma": old_sigma_batch,
                    "std_param": self.actor_critic.std,
                }
                _bad = {k: (~torch.isfinite(v)).sum().item() for k, v in _inputs_to_check.items()
                        if v is not None and not torch.isfinite(v).all()}
                if _bad:
                    print(f"[NaN@update/{self.device}] non-finite inputs: {_bad}")

            self.actor_critic.act(aug_obs_batch, history_batch, wm_feature_batch, masks=masks_batch,
                                  hidden_states=hid_states_batch[0], wm_entropy=wm_entropy_batch,)
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            aug_critic_obs_batch = critic_obs_batch.detach()
            value_batch = self.actor_critic.evaluate(aug_critic_obs_batch, wm_feature_critic_batch, masks=masks_batch,
                                                     hidden_states=hid_states_batch[1], observations=aug_obs_batch, history=history_batch, wm_entropy=wm_entropy_critic_batch,)
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            # --- NaN/Inf guard: post-forward (mean/sigma/value) ---
            if self.nan_check:
                _post = {"mu": mu_batch, "sigma": sigma_batch, "value": value_batch,
                         "new_log_prob": actions_log_prob_batch}
                _bad_post = {k: (~torch.isfinite(v)).sum().item() for k, v in _post.items()
                             if not torch.isfinite(v).all()}
                if _bad_post:
                    print(f"[NaN@update/{self.device}] non-finite post-forward: {_bad_post}")

            # KL
            if self.desired_kl != None and self.schedule == 'adaptive':
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (
                                    torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (
                                    2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                    kl_mean = torch.mean(kl)

                    self.learning_rate = sync_adaptive_lr(
                        kl_mean, self.learning_rate, self.desired_kl, self.device)

                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.learning_rate

            #Estimator Update
            if self.actor_critic.use_proprioceptive_vae and self.actor_critic.estimator is not None:
                latent_loss, recons_loss, kld_loss = self.actor_critic.estimator.update(history_batch, next_critic_obs_batch, lr=self.learning_rate)

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                               1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            vel_predict_loss = self._velocity_prediction_loss(aug_obs_batch, aug_critic_obs_batch, history_batch)

            # Compute total loss.
            loss = (
                    surrogate_loss +
                    self.vel_predict_coef * vel_predict_loss +
                    self.value_loss_coef * value_loss -
                    self.entropy_coef * entropy_batch.mean())

            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            # Multi-GPU gradient synchronization (packed single all_reduce)
            reduce_packed_gradients(list(self.actor_critic.parameters()))
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            if not self.actor_critic.fixed_std and self.min_std is not None:
                self.actor_critic.std.data = self.actor_critic.std.data.clamp(min=self.min_std)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_vel_predict_loss += vel_predict_loss.mean().item()
            if self.actor_critic.use_proprioceptive_vae and self.actor_critic.estimator is not None:
                mean_vae_recons_loss += recons_loss
                mean_vae_kld_loss += kld_loss


        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_vel_predict_loss /= num_updates
        mean_vae_recons_loss /= num_updates
        mean_vae_kld_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_vel_predict_loss, mean_vae_recons_loss, mean_vae_kld_loss
