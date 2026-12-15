"""CPU tests for CAP policy training, depth corruption and export."""
import ast
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'rsl_rl'), str(ROOT / 'dreamer'), str(ROOT / 'legged_gym')]
import torch
from rsl_rl.modules import CAPActorCritic, ProprioceptiveVAE
from rsl_rl.algorithms import CAPPPO

torch.set_num_threads(1)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_environment_config():
    import inspect
    namespace = {'inspect': inspect}
    names = ['envs/base/base_config.py', 'envs/base/legged_robot_config.py',
             'envs/base/humanoid_config.py', 'envs/g1/g1_cap_config.py',
             'envs/go2w/go2w_cap_config.py']
    for name in names:
        tree = ast.parse((ROOT/'legged_gym/legged_gym'/name).read_text())
        tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        exec(compile(tree, name, 'exec'), namespace)
    return namespace, namespace['G1CAPCfg']()


def make_model(parallel=False):
    torch.manual_seed(701)
    with contextlib.redirect_stdout(io.StringIO()):
        vae = ProprioceptiveVAE(history_length=5, num_one_step_obs=42, latent_dim=16)
        return CAPActorCritic(
            num_actor_obs=45, num_critic_obs=238, num_actions=12,
            history_encoder_hidden_dims=[256, 128], wm_encoder_hidden_dims=[64, 64],
            priv_obs_encoder_hidden_dims=[256, 128], height_encoder_hidden_dims=[64, 64],
            actor_hidden_dims=[256, 128, 64], critic_hidden_dims=[512, 256, 128],
            history_dim=210, wm_feature_dim=512, history_latent_dim=35,
            wm_latent_dim=32, priv_obs_dim=51, height_dim=187,
            priv_latent_dim=64, height_latent_dim=32, estimator=vae,
            use_moe_parallel=parallel, use_proprioceptive_vae=True, vae_latent_dim=16,
        )


def inputs():
    torch.manual_seed(702)
    return torch.randn(8, 45), torch.randn(8, 238), torch.randn(8, 210), torch.randn(8, 512)


def ppo_update(model, world_model=None):
    alg = CAPPPO(model, device='cpu', num_learning_epochs=2, num_mini_batches=2,
                schedule='adaptive', desired_kl=0.01, entropy_coef=0.01,
                vel_predict_coef=1.0, min_std=torch.full((12,), 0.01),
                critic_lin_vel_slice=slice(45, 48))
    alg.init_storage(8, 4, [45], [238], [12], 210, 512)
    if world_model is not None:
        from rsl_rl.utils.muon import configure_muon
        configure_muon(types.SimpleNamespace(alg=alg, _world_model=world_model))
    torch.manual_seed(703)
    for index in range(4):
        obs, critic, history, features = inputs()
        # Exercise both actor and critic world-model feature channels.
        critic_features = features + 0.03
        with torch.no_grad():
            alg.act(obs, critic, history, features,
                    wm_feature_critic=critic_features)
        rewards = torch.linspace(-0.2, 1.0, 8) + index * 0.01
        dones = torch.tensor([False, index == 2, False, False, False, False, False, False])
        alg.process_env_step(rewards, dones, {}, critic + 0.01)
    with torch.no_grad():
        alg.compute_returns(critic, critic_features, observations=obs, history=history)
    torch.manual_seed(704)
    return alg, alg.update()


class CAPTests(unittest.TestCase):
    def test_world_model_ring_matches_shifted_history_across_wraparound(self):
        path = ROOT / 'rsl_rl/rsl_rl/runners/cap_on_policy_runner.py'
        tree = ast.parse(path.read_text())
        methods = {'_append_wm_dataset', '_sample_wm_dataset'}
        tree.body = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in methods]
        namespace = {'torch': torch}
        exec(compile(tree, str(path), 'exec'), namespace)
        ring = types.SimpleNamespace(
            wm_config=types.SimpleNamespace(sample_episode_length=5), _wm_write_slot=0,
            wm_dataset={k: torch.zeros(3, 5, *s) for k, s in
                        {'image': (2, 3, 1), 'is_first': (), 'action': (2,), 'reward': ()}.items()},
        )
        expected = {k: v.clone() for k, v in ring.wm_dataset.items()}
        ids, ends = torch.tensor([2, 0, 2]), torch.tensor([5, 3, 4])
        for step in range(13):
            data = {k: torch.full_like(v[:, 0], step + 1) for k, v in expected.items()}
            data['is_first'] = (torch.arange(3) == step % 3).float()
            namespace['_append_wm_dataset'](
                ring, {k: data[k] for k in ('image', 'is_first')}, data['action'], data['reward'])
            for k, v in expected.items():
                expected[k] = torch.cat((v[:, 1:], data[k].unsqueeze(1)), dim=1)
            actual = namespace['_sample_wm_dataset'](ring, ids, ends, 3)
            for k, v in expected.items():
                reference = torch.stack([v[index, end - 3:end] for index, end in zip(ids, ends)])
                torch.testing.assert_close(actual[k], reference, rtol=0, atol=0)

    def test_cropped_rays_match_full_image_and_refresh_cached_intrinsics(self):
        path = ROOT / 'raytracing/renderer.py'
        tree = ast.parse(path.read_text())
        names = {'CameraProjectionCache', 'get_rays', '_camera_directions'}
        tree.body = [node for node in tree.body if getattr(node, 'name', '') in names]
        from collections import OrderedDict
        namespace = {'torch': torch, 'OrderedDict': OrderedDict}
        exec(compile(tree, str(path), 'exec'), namespace)
        rays = namespace['get_rays']
        cache = namespace['CameraProjectionCache']()
        poses = torch.eye(4).repeat(2, 1, 1)
        intrinsics = tuple(torch.tensor(x) for x in ((38., 40.), (42., 36.), (40., 42.), (30., 28.)))
        window = (6, 54, 8, 72)
        with torch.no_grad():
            for step in range(3):
                if step == 1:
                    poses[:, 0, 3] = 2.
                if step == 2:
                    intrinsics[0].add_(1.)
                full = rays(poses, intrinsics, 60, 80, use_parallel_intrinsics=True)
                cropped = rays(poses, intrinsics, 60, 80, use_parallel_intrinsics=True,
                               pixel_window=window, projection_cache=cache)
                for key in ('rays_o', 'rays_d'):
                    expected = full[key].reshape(2, 60, 80, 3)[:, 6:54, 8:72]
                    torch.testing.assert_close(cropped[key].reshape(2, 48, 64, 3), expected,
                                               rtol=0, atol=0)

    def test_draw_feet_uses_the_viewed_environment_for_both_feet(self):
        path = ROOT / 'legged_gym/legged_gym/envs/base/humanoid.py'
        tree = ast.parse(path.read_text())
        tree.body = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_draw_feet']
        drawn = []
        namespace = {
            'gymapi': types.SimpleNamespace(Vec3=lambda *xyz: tuple(float(x) for x in xyz),
                                           Transform=lambda position, r: position),
            'gymutil': types.SimpleNamespace(WireframeSphereGeometry=lambda *args, color: color,
                                            draw_lines=lambda geometry, gym, viewer, env, pose: drawn.append((env, geometry, pose))),
        }
        exec(compile(tree, str(path), 'exec'), namespace)
        for num_envs, env_id in ((1, 0), (3, 2)):
            with self.subTest(num_envs=num_envs, env_id=env_id):
                drawn.clear()
                poses = torch.zeros(num_envs, 2, 13)
                poses[env_id, :, 0] = torch.tensor([1.0, 2.0])
                state = types.SimpleNamespace(
                    gym=None, viewer=None, num_envs=num_envs, num_bodies=2,
                    envs=list(range(num_envs)), lookat_id=env_id,
                    feet_indices=torch.arange(2), rigid_body_states=poses,
                    feet_at_edge=torch.tensor([[False, True]] * num_envs),
                )
                namespace['_draw_feet'](state)
                self.assertEqual(drawn, [(env_id, (0, 1, 0), (1, 0, 0)),
                                         (env_id, (1, 0, 0), (2, 0, 0))])

    def test_terrain_progress_uses_each_step_command_and_excludes_failed_promotions(self):
        path = ROOT / 'legged_gym/legged_gym/envs/base/legged_robot.py'
        methods = {'_record_terrain_progress', '_terrain_level_changes'}
        tree = ast.parse(path.read_text())
        robot = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'LeggedRobot')
        tree.body = [node for node in robot.body if isinstance(node, ast.FunctionDef) and node.name in methods]
        namespace = {'torch': torch}
        exec(compile(tree, str(path), 'exec'), namespace)
        state = types.SimpleNamespace(
            cfg=types.SimpleNamespace(
                terrain=types.SimpleNamespace(curriculum=True),
                commands=types.SimpleNamespace(heading_command=True),
            ),
            dt=10.0, commands=torch.zeros(4, 4),
            root_states=torch.zeros(4, 13), terrain_previous_xy=torch.zeros(4, 2),
            terrain_target_distance=torch.zeros(4), terrain_forward_progress=torch.zeros(4),
            time_out_buf=torch.tensor([True, True, True, True]),
            terrain_termination_failure=torch.tensor([False, False, False, True]),
        )
        for speed, motion in (([0.9, 0.3, 0.0, 0.9], [4.0, 3.0, 1.0, 9.0]),
                              ([0.3, 0.9, 0.0, 0.3], [2.0, 3.0, 1.0, 3.0])):
            state.commands[:, 0] = torch.tensor(speed)
            state.root_states[:, 0] += torch.tensor(motion)
            namespace['_record_terrain_progress'](state)
        state.commands[:, 0] = 1.0  # A command sampled after the final physical step.
        torch.testing.assert_close(state.terrain_target_distance, torch.tensor([12.0, 12.0, 0.0, 12.0]))
        torch.testing.assert_close(state.terrain_forward_progress, torch.tensor([6.0, 6.0, 0.0, 12.0]))
        up, down = namespace['_terrain_level_changes'](state, torch.arange(4))
        self.assertFalse(up.any())
        self.assertFalse(down.any())
        state.terrain_termination_failure[3] = False
        up, _ = namespace['_terrain_level_changes'](state, torch.arange(4))
        self.assertEqual(up.tolist(), [False, False, False, True])

    def test_velocity_supervision_uses_measured_velocity(self):
        command = torch.tensor([[1.0, 0.0, 0.3]])
        measured = torch.tensor([[0.2, -0.1, 0.0]])
        critic_obs = torch.zeros(1, 238)
        critic_obs[:, :3] = command
        critic_obs[:, 45:48] = measured
        alg = types.SimpleNamespace(
            vel_predict_coef=1.0, critic_lin_vel_slice=slice(45, 48),
            actor_critic=types.SimpleNamespace(get_linear_vel=lambda *_: measured),
        )
        self.assertEqual(CAPPPO._velocity_prediction_loss(alg, command, critic_obs, None).item(), 0.0)

    def test_environment_reward_callbacks(self):
        _, cfg = load_environment_config()
        available = set()
        for name in ['base_task.py', 'legged_robot.py', 'humanoid.py']:
            tree = ast.parse((ROOT/'legged_gym/legged_gym/envs/base'/name).read_text())
            available.update(n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        for name in dir(cfg.rewards.scales):
            if not name.startswith('_') and getattr(cfg.rewards.scales, name) != 0:
                self.assertIn('_reward_' + name, available)

    def test_depth_noise_at_multiple_severities(self):
        import numpy as np
        transform_utils = load_file('_cap_transforms', ROOT/'legged_gym/legged_gym/utils/transform_utils.py')
        namespace, cfg = load_environment_config()
        namespace.update(torch=torch, np=np)
        namespace.update({name: getattr(transform_utils, name) for name in
                          ['euler_zyx_to_quaternion', 'euler_from_quaternion',
                           'quaternion_to_rotation_matrix', 'pos_quat_to_homogeneous_matrix']})
        # Isaac Gym's uniform tensor helper, without loading the simulator.
        namespace['torch_rand_float'] = lambda lower, upper, shape, device: (
            (upper-lower) * torch.rand(*shape, device=device) + lower)
        path = ROOT/'legged_gym/legged_gym/envs/base/depth_noise_generator.py'
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        exec(compile(tree, str(path), 'exec'), namespace)
        nominal = namespace['G1CAPNominalCfg']()
        self.assertEqual(cfg.depth.noise.noise_type_probs, [0.5, 0.3, 0.2])
        self.assertEqual(nominal.depth.noise.noise_type_probs, [1.0, 0.0, 0.0])
        self.assertEqual(namespace['G1CAPCfgPPO']().runner.experiment_name, 'cap_g1')
        self.assertEqual(namespace['G1CAPNominalCfgPPO']().runner.experiment_name, 'cap_g1_nominal')
        torch.manual_seed(730)
        nominal_generator = namespace['DepthNoiseGenerator'](nominal.depth, torch.arange(24) % 21, 1000, 'cpu')
        generator = namespace['DepthNoiseGenerator'](cfg.depth, torch.arange(24) % 21, 1000, 'cpu')
        torch.manual_seed(731)
        for level in [0, 5, 10]:
            with self.subTest(level=level):
                ids = torch.arange(24)
                noise_levels = torch.full((24,), level)
                nominal_generator.sample_noise_type(ids, noise_levels)
                self.assertTrue((nominal_generator.noise_type == nominal_generator.NoiseType.NOMINAL).all())
                self.assertTrue((nominal_generator.full_failure_time_ratio == 0).all())
                generator.sample_noise_type(ids, noise_levels)
                self.assertTrue(torch.isfinite(generator.get_noise_parameters()).all())
                for step in [0, 300, 700]:
                    image = generator.add_noise_to_depth_image(torch.ones(24, 48, 64), torch.full((24,), step))
                    self.assertEqual(tuple(image.shape), (24, 48, 64))
                    self.assertTrue(torch.isfinite(image).all())

    def test_policy_and_vae_contract(self):
        model = make_model().eval()
        obs, critic, history, features = inputs()
        with torch.no_grad():
            actions = model.act_inference(obs, history, features)
            values = model.evaluate(critic, features, observations=obs, history=history)
            latent = model.estimator(history)
        self.assertEqual(tuple(actions.shape), (8, 12))
        self.assertEqual(tuple(values.shape), (8, 1))
        self.assertEqual(tuple(latent.shape), (8, 16))
        for tensor in [actions, values, latent]:
            self.assertTrue(torch.isfinite(tensor).all())

    def test_ppo_and_vae_update(self):
        model = make_model()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        alg, metrics = ppo_update(model)
        self.assertTrue(torch.isfinite(torch.tensor(metrics)).all())
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in model.state_dict().items() if k.startswith('actor.')))
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in model.state_dict().items() if k.startswith('estimator.')))
        self.assertEqual(alg.storage.step, 0)

    def test_world_model_update(self):
        """Exercise encoder, RSSM, clean-depth/reward heads and optimizer on CPU."""
        import argparse
        import copy
        import numpy as np
        from unittest import mock
        from ruamel.yaml import YAML
        from dreamer.models import WorldModel
        from dreamer import networks
        config = YAML(typ='safe').load((ROOT/'dreamer/dreamer/configs.yaml').read_text())['defaults']
        config.update(device='cpu', precision=32, dyn_hidden=32, dyn_deter=32,
                      dyn_stoch=4, dyn_discrete=4, units=32, num_actions=60)
        for key in ['encoder', 'decoder']:
            config[key].update(cnn_depth=4, mlp_layers=2, mlp_units=32)
        shape = {'prop': (33,), 'image': (48, 64, 1)}

        def build(cls, network_module):
            # Upstream encoder/decoder MLPs default to CUDA independently of
            # config.device. Override that allocation default only in this CPU test.
            original_init = network_module.MLP.__init__
            def cpu_init(module, *args, **kwargs):
                kwargs['device'] = 'cpu'
                original_init(module, *args, **kwargs)
            with mock.patch.object(network_module.MLP, '__init__', cpu_init):
                with contextlib.redirect_stdout(io.StringIO()):
                    return cls(argparse.Namespace(**copy.deepcopy(config)), shape, use_camera=True)

        torch.manual_seed(720)
        model = build(WorldModel, networks)
        torch.manual_seed(721)
        data = dict(prop=torch.randn(2, 3, 33), image=torch.randn(2, 3, 48, 64, 1),
                    image_target=torch.randn(2, 3, 48, 64, 1), action=torch.randn(2, 3, 60),
                    reward=torch.randn(2, 3), is_first=torch.zeros(2, 3))
        data['is_first'][:, 0] = 1
        before = {k: v.clone() for k, v in model.state_dict().items()}
        policy = make_model()
        alg, ppo_losses = ppo_update(policy, world_model=model)
        self.assertTrue(all(np.isfinite(v) for v in ppo_losses))
        torch.manual_seed(722)
        post, _, metrics = model._train(data)
        self.assertTrue(all(torch.isfinite(v).all() for v in post.values()))
        self.assertTrue(all(np.isfinite(v).all() for v in metrics.values()))
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in model.state_dict().items()))
        for optimizer in (alg.optimizer, policy.estimator.optimizer, model._model_opt._opt):
            adam, muon = optimizer.param_groups
            self.assertTrue(adam['params'] and muon['params'])
            self.assertTrue(any('exp_avg' in optimizer.state[p] for p in adam['params']))
            self.assertTrue(all('momentum_buffer' in optimizer.state[p] for p in muon['params']))
            optimizer.load_state_dict(optimizer.state_dict())
            self.assertIs(optimizer._adam.state, optimizer.state)

        # Exercise the real playback tick through the encoder, recurrent state
        # and reconstruction heads without constructing an Isaac Gym environment.
        path = ROOT/'legged_gym/legged_gym/scripts/_play_utils.py'
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ['_init_wm_state', '_wm_update_tick']]
        helpers = {'torch': torch}
        exec(compile(tree, str(path), 'exec'), helpers)
        env = types.SimpleNamespace(
            num_envs=2, num_one_step_obs=45, num_actions=12, device='cpu', lookat_id=0,
            cfg=types.SimpleNamespace(depth=types.SimpleNamespace(use_camera=True, update_interval=5)),
            save_net_pred=mock.Mock())
        runner = types.SimpleNamespace(history_length=5, _world_model=model, wm_feature_dim=32,
                                       wm_feature_mode='deter', wm_max_entropy=4*np.log(4))
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            state = helpers['_init_wm_state'](env, runner, torch.zeros(2, 45))
            helpers['_wm_update_tick'](env, runner, state, torch.zeros(2, 45), torch.zeros(2, 1, 48, 64))
        self.assertEqual(tuple(state['wm_feature'].shape), (2, 32))
        self.assertTrue(torch.isfinite(state['wm_feature']).all())
        self.assertTrue(torch.equal(state['wm_is_first'], torch.zeros(2)))
        self.assertEqual(tuple(env.save_net_pred.call_args[0][2].shape), (2, 1, 48, 64))

    def test_policy_export(self):
        import tempfile
        import numpy as np
        import onnxruntime as ort
        exporter_module = load_file('_cap_exporter', ROOT/'legged_gym/legged_gym/utils/policy_exporter.py')
        obs, _, history, features = inputs()
        for parallel in [False, True]:
            with self.subTest(parallel=parallel):
                model = make_model(parallel=parallel).eval()
                with torch.no_grad():
                    expected = model.act_inference(obs, history, features)
                    if parallel:
                        model.copy_weights_to_parallel_model()
                        torch.testing.assert_close(model.act_inference(obs, history, features),
                                                   expected, rtol=1e-5, atol=1e-6)
                exporter = exporter_module.CAPPolicyExporter(model, device='cpu').eval()
                with torch.no_grad():
                    torch.testing.assert_close(exporter(obs, history, features),
                                               expected, rtol=1e-5, atol=1e-6)
                with tempfile.TemporaryDirectory(prefix='cap-export-test-') as directory:
                    with contextlib.redirect_stdout(io.StringIO()):
                        exporter.export_onnx(directory, dynamic_dim=True)
                    session = ort.InferenceSession(str(Path(directory)/'cap_policy.onnx'),
                                                  providers=['CPUExecutionProvider'])
                    actual = session.run(None, {'obs': obs.numpy(), 'history': history.numpy(),
                                              'wm_feat': features.numpy()})[0]
                    np.testing.assert_allclose(actual, expected.detach().numpy(), rtol=1e-5, atol=1e-6)

    def test_resource_closure(self):
        import xml.etree.ElementTree as ET
        namespace, g1 = load_environment_config()
        for cfg, mesh_count in [(g1, 35), (namespace['Go2WCAPCfg'](), 0)]:
            urdf = Path(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=ROOT / 'legged_gym'))
            with self.subTest(urdf=urdf):
                robot = ET.parse(urdf).getroot()
                names = {e.attrib['filename'] for e in robot.iter('mesh')}
                self.assertEqual(len(names), mesh_count)
                for name in names:
                    self.assertTrue((urdf.parent / name).is_file(), name)
                joints = {j.get('name') for j in robot.findall('joint') if j.get('type') != 'fixed'}
                self.assertEqual(joints, set(cfg.init_state.default_joint_angles))

    def test_gap_opening_and_default_grid_behavior(self):
        import numpy as np
        utils = load_file('_cap_parkour', ROOT / 'legged_gym/legged_gym/utils/parkour_terrain_utils.py')
        terrain = types.SimpleNamespace(width=200, length=40, horizontal_scale=0.05,
                                        vertical_scale=0.005, height_field_raw=np.zeros((200, 40)))
        # A gap of N grid cells between the top lips has N - 1 lowered vertices.
        # The default G1 path keeps its original symmetric slice.
        for width, opening, lowered in [(0.15, True, 2), (0.90, True, 17), (0.90, False, 18)]:
            with self.subTest(width=width, opening=opening):
                terrain.height_field_raw.fill(0)
                utils.parkour_gap_terrain(terrain, num_gaps=1, gap_size=width,
                                          gap_size_is_opening=opening, pad_height=0)
                self.assertEqual(np.count_nonzero(terrain.height_field_raw[:, 20] < 0), lowered)

    def test_go2w_control_and_observations(self):
        namespace, g1 = load_environment_config()
        cfg = namespace['Go2WCAPCfg']()
        train = namespace['Go2WCAPCfgPPO']()
        self.assertEqual(cfg.env.num_one_step_observations, 9 + 3 * cfg.env.num_actions)
        self.assertEqual(cfg.env.num_one_step_privileged_obs,
                         train.policy.priv_obs_dim + train.policy.height_dim)
        self.assertIsNone(train.runner.min_normalized_std)
        self.assertAlmostEqual(sum(cfg.terrain.terrain_proportions), 1.0)
        self.assertEqual(cfg.terrain.terrain_dict['parkour_step_up'], 0.125)
        self.assertEqual(g1.terrain.terrain_dict['parkour_step_up'], 0.05)

        # Exercise the tensor operations on CPU without importing Isaac Gym.
        path = ROOT / 'legged_gym/legged_gym/envs/go2w/go2w_cap.py'
        tree = ast.parse(path.read_text())
        methods = {'_compute_torques', '_zero_wheel_position_slots'}
        tree.body = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in methods]
        ops = {'torch': torch}
        exec(compile(tree, str(path), 'exec'), ops)
        wheels = torch.tensor([3, 7, 11, 15])
        legs = torch.tensor([i for i in range(16) if i not in wheels])
        cfg.domain_rand.randomize_motor = False
        state = types.SimpleNamespace(
            cfg=cfg, wheel_indices=wheels, leg_indices=legs,
            default_dof_pos=torch.zeros(1, 16), dof_pos=torch.zeros(2, 16),
            dof_vel=torch.zeros(2, 16), p_gains=torch.full((16,), 40.),
            d_gains=torch.ones(16), torque_limits=torch.full((16,), 30.))
        state.dof_pos[:, wheels] = 100.
        state.dof_vel[:, wheels] = 2.
        state.d_gains[wheels] = 0.5
        torques = ops['_compute_torques'](state, torch.ones(2, 16))
        torch.testing.assert_close(torques[:, legs], torch.full((2, 12), 10.))
        torch.testing.assert_close(torques[:, wheels], torch.full((2, 4), 4.))
        for width, steps in [(57, 6), (250, 1)]:
            obs = torch.ones(2, steps * width)
            ops['_zero_wheel_position_slots'](state, obs, width)
            self.assertTrue((obs.view(2, steps, width)[:, :, 9 + wheels] == 0).all())
            self.assertEqual((obs == 0).sum().item(), 2 * steps * 4)


if __name__ == '__main__':
    unittest.main()
