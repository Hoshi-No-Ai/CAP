# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The CAP Authors

"""Hybrid Muon and Adam for the CAP parameter groups."""

import math

import torch
from torch import nn


def orthogonalize(update):
    """Five Newton–Schulz steps, with the smaller Gram matrix on the left."""
    dtype = torch.bfloat16 if update.is_cuda else torch.float32
    x = update.to(dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.mT
    x = x / x.norm().clamp_min(1e-7)
    for _ in range(5):
        gram = x @ x.mT
        x = 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x
    return x.mT if transposed else x


class MuonAdam(torch.optim.Optimizer):
    """Expose both groups to the original LR scheduler and AMP GradScaler."""

    def __init__(self, adam_group, muon_params, clear_only=()):
        adam_group = dict(adam_group, algorithm="adam")
        muon_group = dict(params=list(muon_params), algorithm="muon",
                          lr=adam_group["lr"], momentum=0.95, weight_decay=0.0)
        if not muon_group["params"] or not adam_group["params"]:
            raise ValueError("Both optimizer groups must contain parameters")
        if any(p.ndim != 2 or p.dtype != torch.float32 for p in muon_group["params"]):
            raise ValueError("Muon requires FP32 parameter matrices")
        super().__init__([adam_group, muon_group], dict(lr=adam_group["lr"]))
        self._adam = torch.optim.Adam([self.param_groups[0]], lr=adam_group["lr"])
        self._adam.state = self.state
        self._clear_only = tuple(clear_only)

    def zero_grad(self, set_to_none=False):
        super().zero_grad(set_to_none=set_to_none)
        # Keep the VAE gradients out of PPO gradient synchronization and clipping.
        for param in self._clear_only:
            param.grad = None

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._adam.param_groups = [self.param_groups[0]]
        self._adam.state = self.state

    @torch.no_grad()
    def step(self, closure=None):
        loss = self._adam.step(closure)
        group = self.param_groups[1]
        momentum = group["momentum"]
        for param in group["params"]:
            grad = param.grad
            if grad is None:
                continue
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(param)
            buffer = state["momentum_buffer"]
            buffer.lerp_(grad, 1.0 - momentum)
            update = orthogonalize(grad.lerp(buffer, momentum))
            scale = 0.2 * math.sqrt(max(param.shape))  # match_rms_adamw
            param.add_(update, alpha=-group["lr"] * scale)
        return loss


def intermediate_weights(module):
    """Select only Linear weights between the first and last of a stack."""
    return {
        id(layer.weight)
        for stack in module.modules()
        if isinstance(stack, nn.Sequential)
        for layer in [m for m in stack if isinstance(m, nn.Linear)][1:-1]
    }


def vae_weights(vae):
    # The encoder's latent heads are separate modules, so its final Linear
    # still produces a hidden feature. The decoder contains its own endpoint.
    encoder = [layer for layer in vae.encoder if isinstance(layer, nn.Linear)]
    return intermediate_weights(vae.decoder) | {id(layer.weight) for layer in encoder[1:]}


def wm_weights(wm):
    # These one-Linear stacks are internal RSSM projections; their output
    # heads are separate. Preserve convolution, recurrence and output heads.
    ids = intermediate_weights(wm)
    for name in ("_img_in_layers", "_img_out_layers", "_obs_out_layers"):
        stack = getattr(wm.dynamics, name)
        ids.update(id(layer.weight) for layer in stack if isinstance(layer, nn.Linear))
    # Dreamer's MLP output heads are separate from its hidden-only stack.
    for module in wm.modules():
        layers = getattr(module, "layers", None)
        if isinstance(layers, nn.Sequential) and hasattr(module, "mean_layer"):
            linear = [layer for layer in layers if isinstance(layer, nn.Linear)]
            ids.update(id(layer.weight) for layer in linear[1:])
    return ids


def swap_adam(old, chosen, clear_only=()):
    if type(old) is not torch.optim.Adam or old.state or len(old.param_groups) != 1:
        raise ValueError("Expected a fresh one-group Adam")
    group = old.param_groups[0]
    if group["weight_decay"] != 0.0:
        raise ValueError("Muon requires zero Adam weight decay")
    clear_only = tuple(clear_only)
    excluded = {id(p) for p in clear_only}
    muon = [p for p in group["params"] if id(p) in chosen]
    adam = [p for p in group["params"] if id(p) not in chosen and id(p) not in excluded]
    if {id(p) for p in muon} != chosen or chosen & excluded:
        raise ValueError("Incorrect Muon parameter selection")
    return MuonAdam(dict(group, params=adam), muon, clear_only)


def configure_muon(runner):
    """Use Muon for selected hidden matrices and Adam for other parameters."""
    alg = runner.alg
    policy = alg.actor_critic
    vae = policy.estimator
    wm = runner._world_model
    wrapper = wm._model_opt
    if wrapper._wd != 0.0:
        raise ValueError("CAP Muon requires zero world-model weight decay")

    actor = intermediate_weights(policy.actor)
    critic = intermediate_weights(policy.critic)
    if not actor or not critic or actor & critic:
        raise ValueError("CAP Muon requires distinct actor and critic hidden matrices")

    ppo = swap_adam(alg.optimizer, actor | critic, clear_only=vae.parameters())
    world_model = swap_adam(wrapper._opt, wm_weights(wm))
    vae_optimizer = swap_adam(vae.optimizer, vae_weights(vae))
    alg.optimizer = ppo
    wrapper._opt = world_model
    vae.optimizer = vae_optimizer
