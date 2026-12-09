"""Shared CAP playback, world-model updates and rollout logging."""

import isaacgym  # noqa: F401  (must import before torch)
import torch

from rsl_rl.modules import CAPActorCritic
import legged_gym.envs  # noqa: F401  (registers tasks; must precede legged_gym.utils.task_registry)
from legged_gym.utils import Logger, task_registry


def setup_play(args, env_cfg, train_cfg, *, use_moe_parallel=False):
    """Build the CAP environment, runner and inference policy.

    Returns: (env, ppo_runner, train_cfg, policy).
    """

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    env.dt = round(env.dt, 2)

    train_cfg.runner.resume = True
    if use_moe_parallel:
        train_cfg.policy.use_moe_parallel = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env, name=args.task, args=args, train_cfg=train_cfg, log_root=args.log_root)
    if use_moe_parallel and isinstance(ppo_runner.alg.actor_critic, CAPActorCritic):
        ppo_runner.alg.actor_critic.copy_weights_to_parallel_model()

    policy = ppo_runner.get_inference_policy(device=env.device)

    return env, ppo_runner, train_cfg, policy


def _init_wm_state(env, ppo_runner, obs):
    history_length = ppo_runner.history_length
    trajectory_history = torch.zeros(
        (env.num_envs, history_length, env.num_one_step_obs - 3),
        device=env.device)
    obs_wo_cmd = torch.concat((obs[:, 3:],), dim=1)
    trajectory_history = torch.concat(
        (obs_wo_cmd.unsqueeze(1), trajectory_history[:, :-1]), dim=1)

    world_model = ppo_runner._world_model.to(env.device)
    wm_update_interval = env.cfg.depth.update_interval
    wm_is_first = torch.ones(env.num_envs, device=env.device)
    wm_action_history = torch.zeros(
        (env.num_envs, wm_update_interval, env.num_actions), device=env.device)
    wm_feature = torch.zeros((env.num_envs, ppo_runner.wm_feature_dim), device=env.device)
    wm_entropy = torch.zeros((env.num_envs, 1), device=env.device)

    wm_latent = world_model.dynamics.initial(env.num_envs)
    wm_latent = {k: v.to(env.device) for k, v in wm_latent.items()}
    wm_action = torch.zeros(
        (env.num_envs, world_model.dynamics._num_actions), device=env.device)

    return {
        "world_model": world_model,
        "trajectory_history": trajectory_history,
        "wm_is_first": wm_is_first,
        "wm_update_interval": wm_update_interval,
        "wm_action_history": wm_action_history,
        "wm_feature": wm_feature,
        "wm_entropy": wm_entropy,
        "wm_latent": wm_latent,
        "wm_action": wm_action,
    }


def _wm_update_tick(env, ppo_runner, ws, obs, image):
    """One WM update tick. Mutates `ws` (wm state dict) in place."""
    world_model = ws["world_model"]
    wm_obs = {
        "prop": obs[:, :-env.num_actions],
        "is_first": ws["wm_is_first"],
        "image": image.permute(0, 2, 3, 1) if env.cfg.depth.use_camera else None,
    }
    wm_embed = world_model.encoder(wm_obs)
    ws["wm_latent"], _ = world_model.dynamics.obs_step_infer(
        ws["wm_latent"], ws["wm_action"], wm_embed, wm_obs["is_first"], sample=True)

    mode = ppo_runner.wm_feature_mode
    if mode == "deter":
        ws["wm_feature"] = world_model.dynamics.get_deter_feat(ws["wm_latent"])
    elif mode == "stoch":
        ws["wm_feature"] = world_model.dynamics.get_stoch_feat(ws["wm_latent"])
    elif mode == "both":
        ws["wm_feature"] = world_model.dynamics.get_feat(ws["wm_latent"])

    wm_dist = world_model.dynamics.get_dist(ws["wm_latent"])
    ws["wm_entropy"] = (wm_dist.entropy() / ppo_runner.wm_max_entropy).unsqueeze(-1)
    ws["wm_is_first"][:] = 0

    wm_dec_input = world_model.dynamics.get_feat(ws["wm_latent"]).unsqueeze(1)
    decoder_output = world_model.heads["decoder"](wm_dec_input)
    pred_next_obs = (
        decoder_output["prop"].mode().squeeze(1)
        if "prop" in decoder_output else None
    )
    pred_image_target = (
        decoder_output["image"].mode().squeeze(1).permute(0, 3, 1, 2)
        if "image" in decoder_output else None
    )
    env.save_net_pred(pred_next_obs, None, pred_image_target)


def _select_action(policy, obs, ws):
    history = ws["trajectory_history"].flatten(1)
    return policy(obs.detach(), history.detach(),
                  ws["wm_feature"].detach(), ws["wm_entropy"].detach())


def _post_step_wm_update(env, ws, actions, obs, dones, reset_env_ids):
    """Update WM state after env.step (history shift, reset bookkeeping)."""
    ws["wm_action_history"] = torch.cat(
        (actions.unsqueeze(1), ws["wm_action_history"][:, :-1]), dim=1)

    reset_env_ids = reset_env_ids.to(ws["wm_feature"].device)
    if len(reset_env_ids) > 0:
        ws["wm_action_history"][reset_env_ids, :] = 0
        ws["wm_feature"][reset_env_ids] = 0
        ws["wm_entropy"][reset_env_ids] = 0
        ws["wm_is_first"][reset_env_ids] = 1

    ws["wm_action"] = ws["wm_action_history"].flatten(1)

    env_ids = dones.nonzero(as_tuple=False).flatten()
    ws["trajectory_history"][env_ids] = 0
    obs_wo_cmd = torch.concat((obs[:, 3:],), dim=1)
    ws["trajectory_history"] = torch.cat(
        (obs_wo_cmd.unsqueeze(1), ws["trajectory_history"][:, :-1]), dim=1)


def _log_step(env, logger, i, *,
              robot_index, joint_index, stop_state_log, stop_rew_log, infos, actions):
    if i < stop_state_log:
        logger.log_states({
            'dof_pos_target': actions[robot_index, joint_index].item() * env.cfg.control.action_scale + env.default_dof_pos[robot_index, joint_index].item(),
            'dof_pos': env.dof_pos[robot_index, joint_index].item(),
            'dof_vel': env.dof_vel[robot_index, joint_index].item(),
            'dof_torque': env.torques[robot_index, joint_index].item(),
            'command_x': env.commands[robot_index, 0].item(),
            'command_y': env.commands[robot_index, 1].item(),
            'command_yaw': env.commands[robot_index, 2].item(),
            'base_vel_x': env.base_lin_vel[robot_index, 0].item(),
            'base_vel_y': env.base_lin_vel[robot_index, 1].item(),
            'base_vel_z': env.base_lin_vel[robot_index, 2].item(),
            'base_vel_yaw': env.base_ang_vel[robot_index, 2].item(),
            'contact_forces_z': env.contact_forces[robot_index, env.feet_indices, 2].cpu().numpy(),
        })
    elif i == stop_state_log:
        logger.plot_states()

    if 0 < i < stop_rew_log:
        if infos["episode"]:
            num_episodes = torch.sum(env.reset_buf).item()
            if num_episodes > 0:
                logger.log_rewards(infos["episode"], num_episodes)
    elif i == stop_rew_log:
        logger.print_rewards()

    if env.episode_length_buf[env.lookat_id].item() * env.dt % 0.5 == 0.0:
        time_val = env.episode_length_buf[env.lookat_id].item() * env.dt
        print(
            f"time: {time_val:.3f}",
            f"cmd_vx {env.commands[env.lookat_id, 0].item():.3f}",
            f"cmd_angvel {env.commands[env.lookat_id, 2].item():.3f}",
            f"actual_vx {env.base_lin_vel[env.lookat_id, 0].item():.3f}",
            f"actual_vy {env.base_lin_vel[env.lookat_id, 1].item():.3f}",
            f"actual_angvel {env.base_ang_vel[env.lookat_id, 2].item():.3f}",
            f"base_height {env.base_heights[env.lookat_id].item():.3f}",
        )


def run_rollout(env, ppo_runner, policy, *, num_steps=None, stop_state_log=100):
    """Run the CAP playback loop."""
    obs = env.get_observations()

    logger = Logger(env.dt)
    robot_index = 0
    joint_index = 1
    stop_rew_log = env.max_episode_length + 1
    ws = _init_wm_state(env, ppo_runner, obs)
    if num_steps is None:
        num_steps = 10 * int(env.max_episode_length)

    with torch.inference_mode():
        for i in range(num_steps):
            if env.common_step_counter % ws["wm_update_interval"] == 0:
                image = env.get_depth_buffer()
                _wm_update_tick(env, ppo_runner, ws, obs, image)

            actions = _select_action(policy, obs, ws)

            obs, _, _, dones, infos, reset_env_ids, _ = env.step(actions.detach())
            env.reset_buffer(dones)
            ppo_runner.alg.actor_critic.reset(dones)

            _post_step_wm_update(env, ws, actions, obs, dones,
                                 reset_env_ids)

            _log_step(env, logger, i,
                      robot_index=robot_index, joint_index=joint_index,
                      stop_state_log=stop_state_log, stop_rew_log=stop_rew_log,
                      infos=infos, actions=actions)
