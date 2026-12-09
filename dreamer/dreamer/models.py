# MIT License

# Copyright (c) 2023 NM512

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import torch
from torch import nn

from . import tools
from . import networks

to_np = lambda x: x.detach().cpu().numpy()

class WorldModel(nn.Module):
    def __init__(self, config, obs_shape, use_camera):
        super(WorldModel, self).__init__()
        self._use_amp = True if config.precision == 16 else False
        self._config = config
        self._use_camera = use_camera
        self.device = self._config.device

        self.encoder = networks.MultiEncoder(obs_shape, **config.encoder, use_camera=use_camera)
        self.embed_size = self.encoder.outdim
        self.dynamics = networks.RSSM(
            config.dyn_stoch,
            config.dyn_deter,
            config.dyn_hidden,
            config.dyn_rec_depth,
            config.dyn_discrete,
            config.act,
            config.norm,
            config.dyn_mean_act,
            config.dyn_std_act,
            config.dyn_min_std,
            config.unimix_ratio,
            config.initial,
            config.num_actions,
            self.embed_size,
            config.device,
            config.embed_gate,
        )
        self.heads = nn.ModuleDict()
        if config.dyn_discrete:
            feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter
        else:
            feat_size = config.dyn_stoch + config.dyn_deter
        self.heads["decoder"] = networks.MultiDecoder(
            feat_size, obs_shape, **config.decoder, use_camera=use_camera
        )
        self.heads["reward"] = networks.MLP(
            feat_size,
            (255,) if config.reward_head["dist"] == "symlog_disc" else (),
            config.reward_head["layers"],
            config.units,
            config.act,
            config.norm,
            dist=config.reward_head["dist"],
            outscale=config.reward_head["outscale"],
            device=config.device,
            name="Reward",
        )
        for name in config.grad_heads:
            assert name in self.heads, name
        if config.harmony:
            self.harmony_s1 = torch.nn.Parameter(-torch.log(torch.tensor(1.0)))  # reward
            self.harmony_s2 = torch.nn.Parameter(-torch.log(torch.tensor(1.0)))  # image
            self.harmony_s3 = torch.nn.Parameter(-torch.log(torch.tensor(1.0)))  # prop
            self.harmony_s4 = torch.nn.Parameter(-torch.log(torch.tensor(1.0)))  # kl
        self._model_opt = tools.Optimizer(
            "model",
            self.parameters(),
            config.model_lr,
            config.opt_eps,
            config.grad_clip,
            config.weight_decay,
            use_amp=self._use_amp,
        )
        print(
            f"Optimizer model_opt has {sum(param.numel() for param in self.parameters())} variables."
        )
        # other losses are scaled by 1.0.
        # can set different scale for terms in decoder here
        self._scales = dict(
            reward=config.reward_head["loss_scale"],
            image = 1.0,
        )

    def _train(self, data):
        # action (batch_size, batch_length, act_dim)
        # image (batch_size, batch_length, h, w, ch)
        # reward (batch_size, batch_length)
        # discount (batch_size, batch_length)
        data = self.preprocess(data)

        with tools.RequiresGrad(self):
            with torch.cuda.amp.autocast(self._use_amp):
                embed = self.encoder(data)
                post, prior = self.dynamics.observe(
                    embed, data["action"], data["is_first"]
                )
                kl_free = self._config.kl_free
                dyn_scale = self._config.dyn_scale
                rep_scale = self._config.rep_scale
                kl_loss, kl_value, dyn_loss, rep_loss = self.dynamics.kl_loss(
                    post, prior, kl_free, dyn_scale, rep_scale
                )
                assert kl_loss.shape == embed.shape[:2], kl_loss.shape
                preds = {}
                for name, head in self.heads.items():
                    grad_head = name in self._config.grad_heads
                    feat = self.dynamics.get_feat(post)
                    feat = feat if grad_head else feat.detach()
                    pred = head(feat)
                    if type(pred) is dict:
                        preds.update(pred)
                    else:
                        preds[name] = pred
                losses = {}
                for name, pred in preds.items():
                    if name == "image":
                        # CAP reconstructs clean depth rendered with stabilized rotation.
                        gt_data = data["image_target"]
                    else:
                        gt_data = data[name]
                    loss = -pred.log_prob(gt_data)
                    assert loss.shape == embed.shape[:2], (name, loss.shape)
                    losses[name] = loss
                if self._config.harmony:
                    model_loss = []
                    for key in ['reward', 'image', 'prop']:
                        if key not in losses.keys():
                            continue
                        if key == "reward":
                            model_loss.append(losses[key] / (torch.exp(self.harmony_s1)))
                            model_loss.append(torch.log(torch.exp(self.harmony_s1) + 1))
                        elif key == "image":
                            model_loss.append(losses[key] / (torch.exp(self.harmony_s2)))
                            model_loss.append(torch.log(torch.exp(self.harmony_s2) + 1))
                        elif key == "prop":
                            model_loss.append(losses[key] / (torch.exp(self.harmony_s3)))
                            model_loss.append(torch.log(torch.exp(self.harmony_s3) + 1))
                    model_loss.append(kl_loss / (torch.exp(self.harmony_s4)))
                    model_loss.append(torch.log(torch.exp(self.harmony_s4) + 1))
                    model_loss = sum(model_loss)
                else:
                    scaled = {
                        key: value * self._scales.get(key, 1.0)
                        for key, value in losses.items()
                    }
                    model_loss = sum(scaled.values()) + kl_loss
            metrics = self._model_opt(torch.mean(model_loss), self.parameters())

        metrics.update({f"{name}_loss": to_np(loss) for name, loss in losses.items()})
        metrics["kl_free"] = kl_free
        metrics["dyn_scale"] = dyn_scale
        metrics["rep_scale"] = rep_scale
        metrics["dyn_loss"] = to_np(dyn_loss)
        metrics["rep_loss"] = to_np(rep_loss)
        metrics["kl"] = to_np(torch.mean(kl_value))
        with torch.cuda.amp.autocast(self._use_amp):
            metrics["prior_ent"] = to_np(
                torch.mean(self.dynamics.get_dist(prior).entropy())
            )
            metrics["post_ent"] = to_np(
                torch.mean(self.dynamics.get_dist(post).entropy())
            )
            context = dict(
                embed=embed,
                feat=self.dynamics.get_feat(post),
                kl=kl_value,
                postent=self.dynamics.get_dist(post).entropy(),
            )
        if self._config.harmony:
            for num, s in ((1, self.harmony_s1), (2, self.harmony_s2), (3, self.harmony_s3), (4, self.harmony_s4)):
                metrics["harmony_s" + str(num)] = s.item()
                metrics["coeff" + str(num)] = (1 / (torch.exp(s))).item()
                metrics["sigma" + str(num)] = torch.exp(s * 0.5).item()
                metrics["harmony_base" + str(num)] = torch.log(torch.exp(s) + 1).item()
        post = {k: v.detach() for k, v in post.items()}
        return post, context, metrics

    # this function is called during both rollout and training
    def preprocess(self, obs):
        # 'is_first' resets the recurrent state at episode boundaries.
        assert "is_first" in obs
        obs = {k: torch.Tensor(v).to(self._config.device) for k, v in obs.items()}
        return obs
