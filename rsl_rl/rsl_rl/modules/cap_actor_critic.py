# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The CAP Authors (CAP modifications).
# Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2021 ETH Zurich, Nikita Rudin
# Adapted from rsl_rl. See rsl_rl/LICENSE for the full license and NOTICE for provenance.

import torch
import torch.nn as nn
from torch.distributions import Normal


class CAPActorCritic(nn.Module):
    is_recurrent = False

    def __init__(self, num_actor_obs,
                 num_critic_obs,
                 num_actions,
                 history_encoder_hidden_dims = [256, 128],
                 wm_encoder_hidden_dims = [64, 32],
                 priv_obs_encoder_hidden_dims = [256, 128],
                 height_encoder_hidden_dims = [64, 32],
                 actor_hidden_dims=[256, 256, 256],
                 critic_hidden_dims=[256, 256, 256],
                 activation='elu',
                 init_noise_std=1.0,
                 fixed_std=False,
                 history_latent_dim = 32,
                 obs_dim = 45,
                 history_dim = 42*5,
                 wm_feature_dim = 1536,
                 wm_latent_dim = 16,
                 priv_obs_dim = 51,
                 height_dim = 187,
                 priv_latent_dim = 32,
                 height_latent_dim = 16,
                 use_proprioceptive_vae = False,
                 estimator= None,
                 vae_latent_dim = 16,
                 use_wm_entropy = False,
                 wm_entropy_mode = "concat",
                 wm_entropy_scale_k = 5.0,
                 wm_entropy_scale_threshold = 0.5,
                 num_experts = 4,
                 gate_hidden_dim = 128,
                 **kwargs):
        self.use_moe_parallel = kwargs.pop("use_moe_parallel", False)
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str(
                [key for key in kwargs.keys()]))
        super(CAPActorCritic, self).__init__()

        activation = get_activation(activation)

        self.obs_dim = obs_dim
        self.history_dim = history_dim
        self.wm_feature_dim = wm_feature_dim
        self.history_latent_dim = history_latent_dim
        self.wm_latent_dim = wm_latent_dim
        self.use_wm_entropy = use_wm_entropy
        self.wm_entropy_mode = wm_entropy_mode
        self.wm_entropy_scale_k = wm_entropy_scale_k
        self.wm_entropy_scale_threshold = wm_entropy_scale_threshold
        self.num_experts = num_experts

        self.priv_obs_dim = priv_obs_dim
        self.height_dim = height_dim
        self.priv_latent_dim = priv_latent_dim
        self.height_latent_dim = height_latent_dim

        # The actor uses encoded observation history and WM features; the critic also uses privileged observations.
        mlp_input_dim_a = history_latent_dim + 3 + wm_latent_dim # latent vector + command + wm_latent
        # height-map channel, so we drop the height_latent contribution.
        mlp_input_dim_c = priv_latent_dim + wm_latent_dim
        if height_dim > 0:
            mlp_input_dim_c += height_latent_dim

        if use_proprioceptive_vae:
            mlp_input_dim_a += vae_latent_dim
            mlp_input_dim_c += vae_latent_dim

        if use_wm_entropy and wm_entropy_mode == "concat":
            mlp_input_dim_a += 1
            mlp_input_dim_c += 1

        # History Encoder
        history_encoder_layers = []
        history_encoder_layers.append(nn.Linear(history_dim, history_encoder_hidden_dims[0]))
        history_encoder_layers.append(activation)
        for l in range(len(history_encoder_hidden_dims)):
            if l == len(history_encoder_hidden_dims) - 1:
                history_encoder_layers.append(nn.Linear(history_encoder_hidden_dims[l], history_latent_dim))
            else:
                history_encoder_layers.append(nn.Linear(history_encoder_hidden_dims[l], history_encoder_hidden_dims[l + 1]))
                history_encoder_layers.append(activation)
        self.history_encoder = nn.Sequential(*history_encoder_layers)

        # World Model Feature Encoder
        wm_encoder_layers = []
        wm_encoder_layers.append(nn.Linear(wm_feature_dim, wm_encoder_hidden_dims[0]))
        wm_encoder_layers.append(activation)
        for l in range(len(wm_encoder_hidden_dims)):
            if l == len(wm_encoder_hidden_dims) - 1:
                wm_encoder_layers.append(nn.Linear(wm_encoder_hidden_dims[l], wm_latent_dim))
            else:
                wm_encoder_layers.append(nn.Linear(wm_encoder_hidden_dims[l], wm_encoder_hidden_dims[l + 1]))
                wm_encoder_layers.append(activation)
        self.wm_feature_encoder = nn.Sequential(*wm_encoder_layers)

        self.use_proprioceptive_vae = use_proprioceptive_vae
        if self.use_proprioceptive_vae:
            self.estimator = estimator
        else:
            self.estimator = None

        # Critic Obs Encoder
        critic_obs_encoder_layers = []
        critic_obs_encoder_layers.append(nn.Linear(priv_obs_dim, priv_obs_encoder_hidden_dims[0]))
        critic_obs_encoder_layers.append(activation)
        for l in range(len(priv_obs_encoder_hidden_dims)):
            if l == len(priv_obs_encoder_hidden_dims) - 1:
                critic_obs_encoder_layers.append(nn.Linear(priv_obs_encoder_hidden_dims[l], priv_latent_dim))
            else:
                critic_obs_encoder_layers.append(nn.Linear(priv_obs_encoder_hidden_dims[l], priv_obs_encoder_hidden_dims[l + 1]))
                critic_obs_encoder_layers.append(activation)
        self.critic_obs_encoder = nn.Sequential(*critic_obs_encoder_layers)

        # Critic height encoder, when height inputs are configured.
        if height_dim > 0:
            critic_height_encoder_layers = []
            critic_height_encoder_layers.append(nn.Linear(height_dim, height_encoder_hidden_dims[0]))
            critic_height_encoder_layers.append(activation)
            for l in range(len(height_encoder_hidden_dims)):
                if l == len(height_encoder_hidden_dims) - 1:
                    critic_height_encoder_layers.append(nn.Linear(height_encoder_hidden_dims[l], height_latent_dim))
                else:
                    critic_height_encoder_layers.append(nn.Linear(height_encoder_hidden_dims[l], height_encoder_hidden_dims[l + 1]))
                    critic_height_encoder_layers.append(activation)
            self.critic_height_encoder = nn.Sequential(*critic_height_encoder_layers)
        else:
            self.critic_height_encoder = None

        # Critic World Model Feature Encoder
        critic_wm_encoder_layers = []
        critic_wm_encoder_layers.append(nn.Linear(wm_feature_dim, wm_encoder_hidden_dims[0]))
        critic_wm_encoder_layers.append(activation)
        for l in range(len(wm_encoder_hidden_dims)):
            if l == len(wm_encoder_hidden_dims) - 1:
                critic_wm_encoder_layers.append(nn.Linear(wm_encoder_hidden_dims[l], wm_latent_dim))
            else:
                critic_wm_encoder_layers.append(nn.Linear(wm_encoder_hidden_dims[l], wm_encoder_hidden_dims[l + 1]))
                critic_wm_encoder_layers.append(activation)
        self.critic_wm_feature_encoder = nn.Sequential(*critic_wm_encoder_layers)

        # Gate Network
        self.gating_network = nn.Sequential(
            nn.Linear(mlp_input_dim_a, gate_hidden_dim),
            activation,
            nn.Linear(gate_hidden_dim, num_experts),
            nn.Softmax(dim=-1)
        )

        # Actor Experts
        self.actor = ActorMoE(mlp_input_dim_a, num_actions, actor_hidden_dims, activation, num_experts)
        # NOTE: Using ActorMoEParallel actually slows down training and negatively impacts performance.

        # Critic Experts
        self.critic = CriticMoE(mlp_input_dim_c, critic_hidden_dims, activation, num_experts)

        if self.use_moe_parallel:
            self.origin_model = self.actor
            self.parallel_model = ActorMoEParallel(mlp_input_dim_a, num_actions, actor_hidden_dims, activation, num_experts)
            print("Use ActorMoEParallel for inference")

        print(f"Number of experts: {num_experts}")
        print(f"Actor MoE with {num_experts} experts")
        print(f"Critic MoE with {num_experts} experts")
        if type(self.actor).__name__ == "ActorMoE":
            print(f"Actor MLP: {self.actor.actor_experts[0]}")
        if type(self.critic).__name__ == "CriticMoE":
            print(f"Critic MLP: {self.critic.critic_experts[0]}")

        # Action noise
        self.fixed_std = fixed_std
        std = init_noise_std * torch.ones(num_actions)
        self.std = torch.tensor(std) if fixed_std else nn.Parameter(std)
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

        # seems that we get better performance without init


    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        gating_weights = self.gating_network(observations)

        mean = self.actor(observations, gating_weights)
        std = self.std.to(mean.device)
        self.distribution = Normal(mean, mean * 0. + std)


    def _apply_wm_entropy(self, wm_latent_vector, wm_entropy):
        if not self.use_wm_entropy or wm_entropy is None:
            return wm_latent_vector, None
        if self.wm_entropy_mode == "scale":
            alpha = torch.sigmoid(self.wm_entropy_scale_k * (wm_entropy - self.wm_entropy_scale_threshold))
            wm_latent_vector = wm_latent_vector * alpha
            return wm_latent_vector, None
        elif self.wm_entropy_mode == "concat":
            return wm_latent_vector, wm_entropy
        return wm_latent_vector, None

    def act(self, observations, history, wm_feature, **kwargs):
        wm_entropy = kwargs.get('wm_entropy', None)
        latent_vector = self.history_encoder(history)
        command = observations[:, :3]
        wm_latent_vector = self.wm_feature_encoder(wm_feature)
        wm_latent_vector, entropy_feat = self._apply_wm_entropy(wm_latent_vector, wm_entropy)
        concat_observations = torch.concat((latent_vector, command, wm_latent_vector),
                                           dim=-1)
        if self.use_proprioceptive_vae and self.estimator is not None:
            vae_latent_vector = self.estimator(history)
            concat_observations = torch.concat((concat_observations, vae_latent_vector),
                                               dim=-1)
        if entropy_feat is not None:
            concat_observations = torch.concat((concat_observations, entropy_feat), dim=-1)
        self.update_distribution(concat_observations)
        return self.distribution.sample()


    def get_linear_vel(self, observations, history, **kwargs):
        # Predict linear velocity.
        latent_vector = self.history_encoder(history)
        linear_vel = latent_vector[:,-3:]
        return linear_vel

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, history, wm_feature, wm_entropy=None):
        latent_vector = self.history_encoder(history)
        command = observations[:, :3]
        wm_latent_vector = self.wm_feature_encoder(wm_feature)
        wm_latent_vector, entropy_feat = self._apply_wm_entropy(wm_latent_vector, wm_entropy)
        concat_observations = torch.concat((latent_vector, command, wm_latent_vector),
                                           dim=-1)
        if self.use_proprioceptive_vae and self.estimator is not None:
            vae_latent_vector = self.estimator(history)
            concat_observations = torch.concat((concat_observations, vae_latent_vector),
                                               dim=-1)
        if entropy_feat is not None:
            concat_observations = torch.concat((concat_observations, entropy_feat), dim=-1)

        gating_weights = self.gating_network(concat_observations)

        actions_mean = self.actor(concat_observations, gating_weights)
        return actions_mean

    def evaluate(self, critic_observations, wm_feature,  **kwargs):
        if 'observations' not in kwargs or 'history' not in kwargs:
            raise ValueError("For MoE critic, 'observations' and 'history' must be provided in evaluate()")
        history = kwargs['history']
        observations = kwargs['observations']
        wm_entropy = kwargs.get('wm_entropy', None)

        latent_vector = self.history_encoder(history)
        command = observations[:, :3]
        wm_latent_vector = self.wm_feature_encoder(wm_feature)
        wm_latent_vector, entropy_feat = self._apply_wm_entropy(wm_latent_vector, wm_entropy)
        if self.height_dim > 0:
            priv_obs = critic_observations[:, :-self.height_dim]
            height = critic_observations[:, -self.height_dim:]
            critic_priv_latent_vector = self.critic_obs_encoder(priv_obs)
            critic_height_latent_vector = self.critic_height_encoder(height)
        else:
            critic_priv_latent_vector = self.critic_obs_encoder(critic_observations)
            critic_height_latent_vector = None
        critic_wm_latent_vector = self.critic_wm_feature_encoder(wm_feature)
        critic_wm_latent_vector, critic_entropy_feat = self._apply_wm_entropy(critic_wm_latent_vector, wm_entropy)
        concat_actor_observations = torch.concat((latent_vector, command, wm_latent_vector),
                                           dim=-1)
        if critic_height_latent_vector is not None:
            concat_critic_observations = torch.concat(
                (critic_priv_latent_vector, critic_height_latent_vector, critic_wm_latent_vector),
                dim=-1)
        else:
            concat_critic_observations = torch.concat(
                (critic_priv_latent_vector, critic_wm_latent_vector), dim=-1)
        if self.use_proprioceptive_vae and self.estimator is not None:
            vae_latent_vector = self.estimator(history)
            concat_actor_observations = torch.concat((concat_actor_observations, vae_latent_vector),
                                               dim=-1)
            concat_critic_observations = torch.concat((concat_critic_observations, vae_latent_vector),
                                               dim=-1)
        if entropy_feat is not None:
            concat_actor_observations = torch.concat((concat_actor_observations, entropy_feat), dim=-1)
        if critic_entropy_feat is not None:
            concat_critic_observations = torch.concat((concat_critic_observations, critic_entropy_feat), dim=-1)

        gating_weights = self.gating_network(concat_actor_observations).detach()

        value = self.critic(concat_critic_observations, gating_weights)
        return value

    def copy_weights_to_parallel_model(self):
        copy_weights(self.origin_model, self.parallel_model)
        self.actor = self.parallel_model

class ActorMoE(nn.Module):
    def __init__(self, mlp_input_dim_a,
                 num_actions,
                 actor_hidden_dims=[256, 256, 256],
                 activation=None,
                 num_experts=4):
        super(ActorMoE, self).__init__()

        activation = activation

        self.actor_experts = nn.ModuleList()
        for _ in range(num_experts):
            layers = []
            layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
            layers.append(activation)
            for l in range(len(actor_hidden_dims)):
                if l == len(actor_hidden_dims) - 1:
                    layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
                else:
                    layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                    layers.append(activation)
            self.actor_experts.append(nn.Sequential(*layers))

    def forward(self, observations, gating_weights):
        expert_outputs = []
        for expert in self.actor_experts:
            expert_outputs.append(expert(observations))
        expert_outputs = torch.stack(expert_outputs, dim=1)

        actions_mean = torch.sum(expert_outputs * gating_weights.unsqueeze(-1), dim=1)
        return actions_mean

class CriticMoE(nn.Module):
    def __init__(self, mlp_input_dim_c,
                 critic_hidden_dims=[256, 256, 256],
                 activation=None,
                 num_experts=4):
        super(CriticMoE, self).__init__()

        activation = activation

        self.critic_experts = nn.ModuleList()
        for _ in range(num_experts):
            layers = []
            layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
            layers.append(activation)
            for l in range(len(critic_hidden_dims)):
                if l == len(critic_hidden_dims) - 1:
                    layers.append(nn.Linear(critic_hidden_dims[l], 1))
                else:
                    layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                    layers.append(activation)
            self.critic_experts.append(nn.Sequential(*layers))

    def forward(self, critic_observations, gating_weights):
        expert_outputs = []
        for expert in self.critic_experts:
            expert_outputs.append(expert(critic_observations))
        expert_outputs = torch.stack(expert_outputs, dim=1)

        value = torch.sum(expert_outputs * gating_weights.unsqueeze(-1), dim=1)
        return value


class ActorMoEParallel(nn.Module):
    def __init__(self, mlp_input_dim_a,
                 num_actions,
                 actor_hidden_dims=[256, 256, 256],
                 activation=None,
                 num_experts=4):
        super(ActorMoEParallel, self).__init__()
        self.num_experts = num_experts
        self.activation = activation if activation is not None else nn.ReLU()

        self.expert_weights = nn.ParameterList()
        self.expert_biases = nn.ParameterList()

        self.expert_weights.append(nn.Parameter(torch.zeros(num_experts, actor_hidden_dims[0], mlp_input_dim_a)))
        self.expert_biases.append(nn.Parameter(torch.zeros(num_experts, actor_hidden_dims[0])))

        for i in range(1, len(actor_hidden_dims)):
            self.expert_weights.append(
                nn.Parameter(torch.zeros(num_experts, actor_hidden_dims[i], actor_hidden_dims[i-1]))
            )
            self.expert_biases.append(
                nn.Parameter(torch.zeros(num_experts, actor_hidden_dims[i]))
            )

        self.expert_weights.append(nn.Parameter(torch.zeros(num_experts, num_actions, actor_hidden_dims[-1])))
        self.expert_biases.append(nn.Parameter(torch.zeros(num_experts, num_actions)))

        for w_list in self.expert_weights:
            for i in range(num_experts):
                nn.init.kaiming_uniform_(w_list[i], nonlinearity='relu')
        for b_list in self.expert_biases:
            nn.init.zeros_(b_list)

    def forward(self, observations, gating_weights):
        x = observations.unsqueeze(1)  # [batch, 1, input_dim]

        for i in range(len(self.expert_weights) - 1):
            # Parallel matrix multiplication for all experts [batch, experts, output_dim]
            x = torch.einsum('eoi,bei->beo', self.expert_weights[i], x) + self.expert_biases[i].unsqueeze(0)
            x = self.activation(x)

        expert_outputs = torch.einsum('eoi,bei->beo', self.expert_weights[-1], x) + self.expert_biases[-1].unsqueeze(0)

        actions_mean = torch.sum(expert_outputs * gating_weights.unsqueeze(-1), dim=1)
        return actions_mean


def copy_weights(origin_model, parallel_model):
    with torch.no_grad():
        for expert_idx, expert in enumerate(origin_model.actor_experts):
            linear_idx = 0
            for layer in expert:
                if isinstance(layer, nn.Linear):
                    w = layer.weight.data
                    b = layer.bias.data
                    pw = parallel_model.expert_weights[linear_idx][expert_idx]
                    pb = parallel_model.expert_biases[linear_idx][expert_idx]
                    pw.copy_(w)
                    pb.copy_(b)
                    linear_idx += 1

def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
