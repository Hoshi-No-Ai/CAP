import os
import copy
import torch

import warnings


def export_policy_as_jit(actor_critic, path):
    CAPPolicyExporter(actor_critic).export_jit(path)


def export_policy_as_onnx(actor_critic, path, dynamic_dim=False):
    CAPPolicyExporter(actor_critic).export_onnx(path, dynamic_dim=dynamic_dim)


def export_wm_as_onnx(world_model, path, use_wm_entropy=False, wm_max_entropy=1.0, dynamic_dim=False):
    world_model.eval()
    exporter = WorldModelExporter(world_model, use_wm_entropy=use_wm_entropy, wm_max_entropy=wm_max_entropy)
    exporter.export_onnx(path, dynamic_dim=dynamic_dim)

class CAPPolicyExporter(torch.nn.Module):
    def __init__(self, actor_critic, device='cuda:0'):
        super().__init__()
        self.device = device
        self.obs_dim = actor_critic.obs_dim
        self.history_dim = actor_critic.history_dim
        self.wm_feature_dim = actor_critic.wm_feature_dim
        self.use_proprioceptive_vae = actor_critic.use_proprioceptive_vae
        self.use_wm_entropy = actor_critic.use_wm_entropy
        self.wm_entropy_mode = actor_critic.wm_entropy_mode
        self.wm_entropy_scale_k = actor_critic.wm_entropy_scale_k
        self.wm_entropy_scale_threshold = actor_critic.wm_entropy_scale_threshold
        self.history_encoder = copy.deepcopy(actor_critic.history_encoder)
        self.wm_feature_encoder = copy.deepcopy(actor_critic.wm_feature_encoder)
        if self.use_proprioceptive_vae:
            self.estimator = copy.deepcopy(actor_critic.estimator)
        else:
            self.estimator = None
        self.gating_network = copy.deepcopy(actor_critic.gating_network)
        self.actor_moe = copy.deepcopy(actor_critic.actor)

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

    def forward(self, obs, history, wm_feat, wm_entropy=None):
        latent_vector = self.history_encoder(history)
        command = obs[:, :3]
        wm_latent_vector = self.wm_feature_encoder(wm_feat)
        wm_latent_vector, entropy_feat = self._apply_wm_entropy(wm_latent_vector, wm_entropy)
        concat_observations = torch.concat((latent_vector, command, wm_latent_vector), dim=-1)
        if self.use_proprioceptive_vae and self.estimator is not None:
            vae_latent_vector = self.estimator(history)
            concat_observations = torch.concat((concat_observations, vae_latent_vector), dim=-1)
        if entropy_feat is not None:
            concat_observations = torch.concat((concat_observations, entropy_feat), dim=-1)

        gating_weights = self.gating_network(concat_observations)

        return self.actor_moe(concat_observations, gating_weights)

    def export_jit(self, path):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'cap_policy.pt')
        self.to(self.device)
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)

    def export_onnx(self, path, dynamic_dim=False):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'cap_policy.onnx')
        self.to(self.device)

        print(f"[INFO] obs_dim: {self.obs_dim}")
        print(f"[INFO] history_dim: {self.history_dim}")
        print(f"[INFO] wm_feature_dim: {self.wm_feature_dim}")
        print(f"[INFO] use_wm_entropy: {self.use_wm_entropy}")
        print(f"[INFO] dynamic_dim: {dynamic_dim}")

        example_obs = torch.randn(1, self.obs_dim).to(self.device)
        example_history = torch.randn(1, self.history_dim).to(self.device)
        example_wm_feat = torch.randn(1, self.wm_feature_dim).to(self.device)

        if self.use_wm_entropy:
            example_wm_entropy = torch.randn(1, 1).to(self.device)
            input_names = ['obs', 'history', 'wm_feat', 'wm_entropy']
            export_inputs = (example_obs, example_history, example_wm_feat, example_wm_entropy)
        else:
            input_names = ['obs', 'history', 'wm_feat']
            export_inputs = (example_obs, example_history, example_wm_feat)

        output_names = ['action']
        dynamic_axes = None
        if dynamic_dim:
            dynamic_axes = {name: {0: 'batch_size'} for name in input_names + output_names}

        torch.onnx.export(self,
                          export_inputs,
                          path,
                          input_names=input_names,
                          output_names=output_names,
                          opset_version=17,
                          do_constant_folding=True,
                          dynamic_axes=dynamic_axes,
        )

class WorldModelExporter(torch.nn.Module):
    def __init__(self, world_model, device='cuda:0', use_wm_entropy=False, wm_max_entropy=1.0):
        super().__init__()
        self.device = device
        self.use_wm_entropy = use_wm_entropy
        self.wm_max_entropy = wm_max_entropy
        self.encoder = copy.deepcopy(world_model.encoder)
        self.dynamics = copy.deepcopy(world_model.dynamics)

    def forward(self, prop, image, is_first, wm_action, wm_latent_stoch_in, wm_latent_deter_in):
        wm_obs = {
            "prop": prop,
            "image": image,
            "is_first": is_first,
        }
        wm_latent = {
            "stoch": wm_latent_stoch_in,
            "deter": wm_latent_deter_in,
        }
        wm_embed = self.encoder(wm_obs)
        wm_latent, _ = self.dynamics.obs_step_infer(wm_latent, wm_action, wm_embed, wm_obs["is_first"], sample=False)
        if self.use_wm_entropy:
            wm_dist = self.dynamics.get_dist(wm_latent)
            wm_entropy = (wm_dist.entropy() / self.wm_max_entropy).unsqueeze(-1)
            return wm_latent["deter"], wm_latent["stoch"], wm_entropy
        return wm_latent["deter"], wm_latent["stoch"]


    def export_onnx(self, path, dynamic_dim=False):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'world_model.onnx')
        self.to(self.device)

        print(f"[INFO] dynamic_dim: {dynamic_dim}")
        print(f"[INFO] MLP input shape (prop):", self.encoder.mlp_shapes["prop"])
        print(f"[INFO] CNN input shape (image):", self.encoder.cnn_shapes["image"])
        print(f"[INFO] Number of actions:", self.dynamics._num_actions)
        print(f"[INFO] _stoch:", self.dynamics._stoch)
        print(f"[INFO] _discrete:", self.dynamics._discrete)
        print(f"[INFO] _deter:", self.dynamics._deter)

        prop_shape = self.encoder.mlp_shapes["prop"]
        image_shape = self.encoder.cnn_shapes["image"]
        example_prop = torch.randn(1, *prop_shape).to(self.device)
        example_image = torch.randn(1, *image_shape).to(self.device)
        example_is_first = torch.randint(0, 2, (1,), dtype=torch.float32).to(self.device)
        example_wm_action = torch.randn(1, self.dynamics._num_actions).to(self.device)
        example_wm_latent_stoch = torch.randn(1, self.dynamics._stoch, self.dynamics._discrete).to(self.device)
        example_wm_latent_deter = torch.randn(1, self.dynamics._deter).to(self.device)

        input_names = ["prop", "image", "is_first", "wm_action", "wm_latent_stoch_in", "wm_latent_deter_in"]
        if self.use_wm_entropy:
            output_names = ["wm_latent_deter_out", "wm_latent_stoch_out", "wm_entropy_out"]
            print(f"[INFO] use_wm_entropy: True — wm_entropy_out added to WM outputs")
        else:
            output_names = ["wm_latent_deter_out", "wm_latent_stoch_out"]

        dynamic_axes = None
        if dynamic_dim:
            dynamic_axes = {name: {0: 'batch_size'} for name in input_names + output_names}

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)

            torch.onnx.export(
                self,
                (example_prop, example_image, example_is_first, example_wm_action,
                 example_wm_latent_stoch, example_wm_latent_deter),
                path,
                input_names=input_names,
                output_names=output_names,
                opset_version=17,
                do_constant_folding=True,
                dynamic_axes=dynamic_axes,
            )
