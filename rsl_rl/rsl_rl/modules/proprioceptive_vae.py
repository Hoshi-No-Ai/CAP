import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from rsl_rl.utils import reduce_packed_gradients


class ProprioceptiveVAE(nn.Module):
    def __init__(self,
                 history_length,
                 num_one_step_obs,
                 prop_enc_hidden_dims=[128, 32],
                 dec_hidden_dims=[32, 128],
                 latent_dim = 8,
                 activation='elu',
                 learning_rate=1e-3,
                 max_grad_norm=10.0,
                 kld_weight=0.005,
                 **kwargs):
        if kwargs:
            print("Estimator_CL.__init__ got unexpected arguments, which will be ignored: " + str(
                [key for key in kwargs.keys()]))

        super(ProprioceptiveVAE, self).__init__()
        activation = get_activation(activation)

        self.history_length = history_length
        self.num_one_step_obs = num_one_step_obs
        self.max_grad_norm = max_grad_norm
        self.kld_weight = kld_weight

        self.num_prop_obs = self.history_length * self.num_one_step_obs

        self.latent_dim = latent_dim

        # Proprioceptive MLP Encoder
        prop_enc_input_dim = self.num_prop_obs
        prop_enc_layers = []
        for l in range(len(prop_enc_hidden_dims)):
            prop_enc_layers += [nn.Linear(prop_enc_input_dim, prop_enc_hidden_dims[l]), activation]
            prop_enc_input_dim = prop_enc_hidden_dims[l]
        self.encoder = nn.Sequential(*prop_enc_layers)

        self.fc_mu = nn.Linear(prop_enc_input_dim, latent_dim) # \mu
        self.fc_var = nn.Linear(prop_enc_input_dim, latent_dim) # 2*log(\sigma)

        # Decoder
        dec_input_dim = latent_dim
        dec_output_dim = self.num_one_step_obs
        dec_layers = []
        for l in range(len(dec_hidden_dims)):
            dec_layers += [nn.Linear(dec_input_dim, dec_hidden_dims[l]), activation]
            dec_input_dim = dec_hidden_dims[l]
        dec_layers += [nn.Linear(dec_input_dim, dec_output_dim)]
        self.decoder = nn.Sequential(*dec_layers)

        print(f'Estimator Encoder MLP: {self.encoder}')
        print(f'Estimator Decoder MLP: {self.decoder}')

        # Optimizer
        self.learning_rate = learning_rate
        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

    def get_latent(self, obs_history):
        z, mu, log_var = self.encode(obs_history)
        return z.detach()

    def forward(self, obs_history):
        # Always return the deterministic mu for the actor's input. Reparameterization
        # noise belongs to the VAE auxiliary training loop only (see `encode` /
        # `update`), not to the actor's policy I/O. Sampling fresh ε every forward
        # would make z_rollout != z_update for the same observation, polluting PPO's
        # importance ratio and KL with non-policy variation.
        result = self.encoder(obs_history.detach())
        mu = self.fc_mu(result)
        return mu.detach()

    def encode(self, obs_history):
        result = self.encoder(obs_history.detach())
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        if self.training:
            z = self.reparameterize(mu, log_var)
        else:
            z = mu
        return z, mu, log_var

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def update(self, obs_history, next_critic_obs, lr=None):
        if lr is not None:
            self.learning_rate = lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.learning_rate

        next_obs = next_critic_obs[:, 3:self.num_one_step_obs+3].detach()

        z, mu, log_var = self.encode(obs_history)
        pred_next_obs = self.decoder(z)

        recons_loss = F.mse_loss(pred_next_obs, next_obs)
        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)
        vae_loss = recons_loss + self.kld_weight * kld_loss

        losses = vae_loss

        self.optimizer.zero_grad()
        losses.backward()
        # Multi-GPU gradient synchronization (packed single all_reduce)
        reduce_packed_gradients(list(self.parameters()))
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return vae_loss.item(), recons_loss.item(), kld_loss.item()

def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "silu":
        return nn.SiLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
