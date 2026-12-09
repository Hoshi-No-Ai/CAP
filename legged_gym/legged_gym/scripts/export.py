from legged_gym import LEGGED_GYM_ROOT_DIR
import os

import isaacgym
import legged_gym.envs
from rsl_rl.modules import CAPActorCritic
from legged_gym.utils import get_args, task_registry
from legged_gym.utils import export_policy_as_jit, export_policy_as_onnx, export_wm_as_onnx

import numpy as np
import torch
import onnx
import onnxruntime as ort
from onnxruntime.transformers.optimizer import optimize_model


def sanitize_onnx_opset_imports(onnx_path):
    """Remove unused opset imports to keep optimized models compatible with older ORT.

    The ORT optimizer may stamp extra domains (e.g. ai.onnx.ml=5) even if the
    graph does not use them. Older ONNX Runtime versions can fail at load time
    when they see an unsupported stamped opset, so we keep only domains that are
    actually used by nodes in the graph.
    """
    model = onnx.load(onnx_path)

    old_imports = [(op.domain or 'ai.onnx', op.version) for op in model.opset_import]

    used_domains = {node.domain for node in model.graph.node}
    used_domains.add('')  # default ai.onnx domain

    core_version = next((op.version for op in model.opset_import if op.domain == ''), 17)
    kept_imports = {}
    for op in model.opset_import:
        if op.domain in used_domains and op.domain not in kept_imports:
            kept_imports[op.domain] = op.version

    for domain in used_domains:
        if domain not in kept_imports:
            kept_imports[domain] = core_version if domain == '' else 1

    del model.opset_import[:]
    ordered_domains = [''] + sorted(domain for domain in kept_imports if domain != '')
    for domain in ordered_domains:
        op = model.opset_import.add()
        op.domain = domain
        op.version = int(kept_imports[domain])

    onnx.save(model, onnx_path)

    new_imports = [(op.domain or 'ai.onnx', op.version) for op in model.opset_import]
    removed = [item for item in old_imports if item not in new_imports]
    if removed:
        print(f"[ONNX sanitize] Removed unused opset imports: {removed}")
    print(f"[ONNX sanitize] Final opset imports: {new_imports}")


def optimize_onnx_model(src_path, dst_path, use_gpu=False):
    """Run ORT transformer optimizer (graph fusion + constant folding) on an ONNX model.

    Set use_gpu=True when the optimized model will be served by a GPU execution provider
    (CUDA/TensorRT). This enables GPU-only fusion patterns (e.g. fused LayerNorm kernels).
    """
    opt = optimize_model(
        src_path,
        model_type='bert',
        num_heads=0,
        hidden_size=0,
        opt_level=99,
        use_gpu=use_gpu,
        only_onnxruntime=False,
    )
    opt.save_model_to_file(dst_path)
    sanitize_onnx_opset_imports(dst_path)
    print(f"[ORT optimize] {src_path} -> {dst_path} (use_gpu={use_gpu})")

def test_policy_onnx_model(onnx_path, obs_dim, history_dim, wm_feature_dim, policy, device='cuda:0', use_wm_entropy=False, providers=None, batch_size_override=None, seed=0):
    import onnxruntime as ort

    print(f"Testing ONNX policy model at: {onnx_path}")
    if providers is None:
        available = ort.get_available_providers()
        if 'CUDAExecutionProvider' in available:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)

    print("Model input names:")
    for i, input_meta in enumerate(session.get_inputs()):
        print(f"  Input {i}: name = {input_meta.name}, shape = {input_meta.shape}, type = {input_meta.type}")
    print(f"Providers: {session.get_providers()}")

    if batch_size_override is not None:
        batch_size = batch_size_override
    else:
        # Keep policy parity check comparable between dynamic/static exports.
        first_dim = session.get_inputs()[0].shape[0]
        if isinstance(first_dim, int) and first_dim > 0:
            batch_size = first_dim
        else:
            batch_size = 1

    rng = np.random.default_rng(seed)

    obs = rng.standard_normal((batch_size, obs_dim)).astype(np.float32)
    history = rng.standard_normal((batch_size, history_dim)).astype(np.float32)
    wm_feat = rng.standard_normal((batch_size, wm_feature_dim)).astype(np.float32)

    obs_t = torch.tensor(obs, device=device)
    history_t = torch.tensor(history, device=device)
    wm_feat_t = torch.tensor(wm_feat, device=device)

    if use_wm_entropy:
        wm_entropy = rng.standard_normal((batch_size, 1)).astype(np.float32)
        inputs = {'obs': obs, 'history': history, 'wm_feat': wm_feat, 'wm_entropy': wm_entropy}
        wm_entropy_t = torch.tensor(wm_entropy, device=device)
        with torch.no_grad():
            action_torch = policy(obs_t, history_t, wm_feat_t, wm_entropy_t).cpu().numpy()
    else:
        inputs = {'obs': obs, 'history': history, 'wm_feat': wm_feat}
        with torch.no_grad():
            action_torch = policy(obs_t, history_t, wm_feat_t).cpu().numpy()

    # === Run ONNX model ===
    outputs = session.run(None, inputs)
    action_onnx = outputs[0]
    print(f"[ONNX] Action shape: {action_onnx.shape}")
    print(f"[Torch] Action shape: {action_torch.shape}")

    # === Compare ===
    diff = np.abs(action_onnx - action_torch)
    rel_diff = diff / (np.abs(action_torch) + 1e-8)
    print("Policy output difference between Torch and ONNX:")
    print(f"  Max diff: {diff.max():.6f}")
    print(f"  Mean diff: {diff.mean():.6f}")
    print(f"  Max rel diff: {rel_diff.max():.6f}")


def test_wm_onnx_model(onnx_path, prop_shape, image_shape, num_actions, num_stoch, num_discrete, num_deter, world_model, device='cuda:0', use_wm_entropy=False, wm_max_entropy=1.0, providers=None):
    print(f"Testing ONNX model at: {onnx_path}")
    if providers is None:
        providers = ['CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)

    print("Model input names:")
    for i, input_meta in enumerate(session.get_inputs()):
        print(f"  Input {i}: name = {input_meta.name}, shape = {input_meta.shape}, type = {input_meta.type}")
    print(f"Providers: {session.get_providers()}")

    # Keep test inputs compatible with both static-batch and dynamic-batch exports.
    first_dim = session.get_inputs()[0].shape[0]
    if isinstance(first_dim, int) and first_dim > 0:
        batch_size = first_dim
    else:
        batch_size = 100

    prop = np.random.randn(batch_size, *prop_shape).astype(np.float32)
    image = np.random.randn(batch_size, *image_shape).astype(np.float32)
    is_first = np.random.randint(0, 2, size=(batch_size,)).astype(np.float32)
    wm_action = np.random.randn(batch_size, num_actions).astype(np.float32)
    wm_latent_stoch = np.random.randn(batch_size, num_stoch, num_discrete).astype(np.float32)
    wm_latent_deter = np.random.randn(batch_size, num_deter).astype(np.float32)

    # === Run ONNX model ===
    inputs = {
        'prop': prop,
        'image': image,
        'is_first': is_first,
        'wm_action': wm_action,
        'wm_latent_stoch_in': wm_latent_stoch,
        'wm_latent_deter_in': wm_latent_deter,
    }

    outputs = session.run(None, inputs)
    wm_deter_onnx = outputs[0]
    wm_stoch_onnx = outputs[1]
    print(f"[ONNX] wm_latent_deter shape: {wm_deter_onnx.shape}")
    print(f"[ONNX] wm_latent_stoch shape: {wm_stoch_onnx.shape}")
    if use_wm_entropy:
        wm_entropy_onnx = outputs[2]
        print(f"[ONNX] wm_entropy shape: {wm_entropy_onnx.shape}")

    # === Run original PyTorch model ===
    prop_t = torch.tensor(prop, device=device)
    image_t = torch.tensor(image, device=device)
    is_first_t = torch.tensor(is_first, device=device)
    wm_action_t = torch.tensor(wm_action, device=device)
    wm_latent_stoch_t = torch.tensor(wm_latent_stoch, device=device)
    wm_latent_deter_t = torch.tensor(wm_latent_deter, device=device)

    wm_obs = {
        "prop": prop_t,
        "image": image_t,
        "is_first": is_first_t
    }

    wm_latent = {
        "logit": torch.zeros_like(wm_latent_stoch_t),
        "stoch": wm_latent_stoch_t,
        "deter": wm_latent_deter_t
    }

    with torch.no_grad():
        wm_embed = world_model.encoder(wm_obs)
        wm_latent, _ = world_model.dynamics.obs_step_infer(wm_latent, wm_action_t, wm_embed, is_first_t, sample=False)
        wm_deter_torch = wm_latent["deter"].cpu().numpy()
        wm_stoch_torch = wm_latent["stoch"].cpu().numpy()

    print(f"[Torch] wm_latent_deter shape: {wm_deter_torch.shape}")
    print(f"[Torch] wm_latent_stoch shape: {wm_stoch_torch.shape}")

    # === Compare outputs ===
    diff_deter = np.abs(wm_deter_onnx - wm_deter_torch)
    diff_stoch = np.abs(wm_stoch_onnx - wm_stoch_torch)
    print(f"World model deter output difference between Torch and ONNX:")
    print(f"  Max diff: {diff_deter.max():.6f}")
    print(f"  Mean diff: {diff_deter.mean():.6f}")
    print(f"World model stoch output difference between Torch and ONNX:")
    print(f"  Max diff: {diff_stoch.max():.6f}")
    print(f"  Mean diff: {diff_stoch.mean():.6f}")

    if use_wm_entropy:
        with torch.no_grad():
            wm_dist = world_model.dynamics.get_dist(wm_latent)
            wm_entropy_torch = (wm_dist.entropy() / wm_max_entropy).unsqueeze(-1).cpu().numpy()
        diff_entropy = np.abs(wm_entropy_onnx - wm_entropy_torch)
        print(f"World model entropy output difference between Torch and ONNX:")
        print(f"  Max diff: {diff_entropy.max():.6f}")
        print(f"  Mean diff: {diff_entropy.mean():.6f}")


def export(args, headless=True):
    args.headless = headless

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)
    env_cfg.terrain.num_rows = 10
    env_cfg.terrain.num_cols = 1
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)

    # load policy
    train_cfg.runner.resume = True
    train_cfg.policy.use_moe_parallel = USE_MOE_PARALLEL
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    if USE_MOE_PARALLEL and isinstance(ppo_runner.alg.actor_critic, CAPActorCritic):
        ppo_runner.alg.actor_critic.copy_weights_to_parallel_model()
    policy = ppo_runner.get_inference_policy(device=env.device)

    if EXPORT_POLICY_ONNX:
        use_wm_entropy = ppo_runner.alg.actor_critic.use_wm_entropy
        wm_max_entropy = ppo_runner.wm_max_entropy

        print("\n" + "="*30 + " EXPORT WORLD MODEL ONNX " + "="*30)
        wm_export_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'onnx')
        export_wm_as_onnx(ppo_runner._world_model, wm_export_path, use_wm_entropy=use_wm_entropy, wm_max_entropy=wm_max_entropy, dynamic_dim=DYNAMIC_DIM)
        print('Exported world model as ONNX to: ', wm_export_path)

        prop_shape = ppo_runner._world_model.encoder.mlp_shapes["prop"]
        image_shape = ppo_runner._world_model.encoder.cnn_shapes["image"]
        num_actions = ppo_runner._world_model.dynamics._num_actions
        num_stoch = ppo_runner._world_model.dynamics._stoch
        num_discrete = ppo_runner._world_model.dynamics._discrete
        num_deter = ppo_runner._world_model.dynamics._deter

        onnx_file_path = os.path.join(wm_export_path, 'world_model.onnx')
        test_wm_onnx_model(
            onnx_file_path,
            prop_shape,
            image_shape,
            num_actions,
            num_stoch,
            num_discrete,
            num_deter,
            ppo_runner._world_model,
            device=env.device,
            use_wm_entropy=use_wm_entropy,
            wm_max_entropy=wm_max_entropy,
            providers=['CPUExecutionProvider'],
        )

        wm_optimized_path = os.path.join(wm_export_path, 'world_model_optimized.onnx')
        optimize_onnx_model(onnx_file_path, wm_optimized_path, use_gpu=OPTIMIZE_USE_GPU)

        wm_test_providers = ['CPUExecutionProvider']
        if OPTIMIZE_USE_GPU:
            wm_test_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        test_wm_onnx_model(
            wm_optimized_path,
            prop_shape,
            image_shape,
            num_actions,
            num_stoch,
            num_discrete,
            num_deter,
            ppo_runner._world_model,
            device=env.device,
            use_wm_entropy=use_wm_entropy,
            wm_max_entropy=wm_max_entropy,
            providers=wm_test_providers,
        )

        print("\n" + "="*30 + " EXPORT POLICY ONNX " + "="*30)
        policy_export_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'onnx')
        export_policy_as_onnx(ppo_runner.alg.actor_critic, policy_export_path, dynamic_dim=DYNAMIC_DIM)
        print('Exported policy as ONNX to: ', policy_export_path)

        obs_dim = ppo_runner.alg.actor_critic.obs_dim
        history_dim = ppo_runner.alg.actor_critic.history_dim
        wm_feature_dim = ppo_runner.alg.actor_critic.wm_feature_dim

        policy_path = os.path.join(policy_export_path, 'cap_policy.onnx')

        policy_test_providers = ['CPUExecutionProvider']
        if OPTIMIZE_USE_GPU:
            policy_test_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        test_policy_onnx_model(
            policy_path,
            obs_dim,
            history_dim,
            wm_feature_dim,
            policy,
            device=env.device,
            use_wm_entropy=use_wm_entropy,
            providers=policy_test_providers,
        )

        policy_optimized_path = policy_path.replace('.onnx', '_optimized.onnx')
        optimize_onnx_model(policy_path, policy_optimized_path, use_gpu=OPTIMIZE_USE_GPU)
        test_policy_onnx_model(
            policy_optimized_path,
            obs_dim,
            history_dim,
            wm_feature_dim,
            policy,
            device=env.device,
            use_wm_entropy=use_wm_entropy,
            providers=policy_test_providers,
        )

    else:
        policy_export_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'jlt')
        export_policy_as_jit(ppo_runner.alg.actor_critic, policy_export_path)
        print('Exported policy as jit script to: ', policy_export_path)

if __name__ == '__main__':
    EXPORT_POLICY_ONNX = True
    USE_MOE_PARALLEL = True
    OPTIMIZE_USE_GPU = False  # Set True after installing and verifying ONNX Runtime's CUDA provider.
    DYNAMIC_DIM = False  # set True to enable dynamic batch axis in exported ONNX models
    args = get_args()
    export(args, headless=True)
