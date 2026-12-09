# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR
import numpy as np
import os
import copy

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch


from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.utils.transform_utils import euler_zyx_to_quaternion, euler_from_quaternion
from legged_gym.utils.humanoid_terrain import Terrain
from legged_gym.utils.math import wrap_to_pi
from .humanoid_config import HumanoidCfg

import raytracing
import cv2
import time
from tqdm import tqdm
import trimesh

class Humanoid(LeggedRobot):
    def __init__(self, cfg: HumanoidCfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.if_use_obs_history = self.cfg.env.if_use_obs_history
        self.num_actor_obs_steps = self.cfg.env.num_actor_obs_steps
        self.use_camera_target = self.cfg.depth.use_camera_target

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)

        self.delayed_actions = self.actions.clone().view(self.num_envs, 1, self.num_actions).repeat(1, self.cfg.control.decimation, 1)
        delay_steps = torch.randint(0, self.cfg.control.decimation, (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.delay:
            for i in range(self.cfg.control.decimation):
                self.delayed_actions[:, i] = self.last_actions + (self.actions - self.last_actions) * (i >= delay_steps)
        # step physics and render each frame
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.delayed_actions[:, _]).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        termination_ids, termination_priveleged_obs = self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)

        if self.cfg.env.if_use_obs_history:
            return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras, termination_ids, termination_priveleged_obs
        else:
            return self.obs_buf[:, :self.num_one_step_obs], self.privileged_obs_buf[:, :self.num_one_step_privileged_obs], \
                self.rew_buf, self.reset_buf, self.extras, termination_ids, termination_priveleged_obs[:, :self.num_one_step_privileged_obs]

    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations
            calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # Record the command used by this step before replacing it in the callback.
        self._record_terrain_progress()
        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_pos[:] = self.root_states[:, 0:3]
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.roll, self.pitch, self.yaw = euler_from_quaternion(self.base_quat)

        self.camera_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.camera_indices, 0:3]
        self.camera_quat = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.camera_indices, 3:7]
        self.camera_pos_fixed = self.camera_pos.clone()
        self.camera_quat_fixed = self.camera_quat.clone()
        self.camera_pos_target = self.camera_pos.clone()
        self.camera_quat_target = self.camera_quat.clone()
        # domain random for camera
        if self.use_camera and self.depth_noise_generator is None:
            self.camera_pos += self.camera_pos_offset
            self.camera_quat = quat_mul(self.camera_quat_offset, self.camera_quat)
        elif self.use_camera and self.depth_noise_generator is not None:
            self.camera_pos += self.depth_noise_generator.camera_pos_offset
            self.camera_quat = quat_mul(self.depth_noise_generator.camera_quat_offset, self.camera_quat)

        self.feet_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 7:10]

        self.left_foot_sample_points_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.left_foot_sample_points_indices, 0:3]
        self.right_foot_sample_points_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.right_foot_sample_points_indices, 0:3]

        self.contact = torch.norm(self.contact_forces[:, self.feet_indices], dim=-1) > 2.
        self.contact_filt = torch.logical_or(self.contact, self.last_contacts)
        self.last_contacts = self.contact

        self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        self.adaptive_bootstrapping()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        termination_privileged_obs = self.compute_termination_observations(env_ids)
        self.reset_idx(env_ids)

        self.update_depth_buffer()
        self.update_depth_buffer_from_mesh()
        self.update_depth_buffer_target_from_mesh()


        self.compute_observations() # in some cases a simulation step might be required to refresh some obs (for example body positions)

        self.disturbance[:, :, :] = 0.0
        self.base_disturbance[:, :] = 0.0
        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_torques[:] = self.torques[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self.gym.clear_lines(self.viewer)
            self._draw_height_samples()
            self._draw_pred_height_samples()
            self._draw_feet()
            self._draw_pred_image_target()

        return env_ids, termination_privileged_obs

    def check_termination(self):
        """ Check if environments need to be reset
        """

        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        if_not_crawl = self.env_class[:] != 12
        self.reset_buf &= if_not_crawl
        roll_cutoff = torch.abs(self.roll) > 1.0
        pitch_cutoff = torch.abs(self.pitch) > 1.0
        # make the height cutoff reasonable and only apply it in specific parkour environments (e.g., gaps)
        height_cutoff = self.root_states[:, 2] < 0.5
        if_gap = self.env_class[:] == 5
        height_cutoff &= if_gap

        if self.cfg.terrain.curriculum:
            self.terrain_termination_failure = self.reset_buf | roll_cutoff | pitch_cutoff | height_cutoff
        self.time_out_buf = self.episode_length_buf > self.max_episode_length # no terminal reward for time-outs

        self.reset_buf |= self.time_out_buf
        self.reset_buf |= roll_cutoff
        self.reset_buf |= pitch_cutoff
        self.reset_buf |= height_cutoff

    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return

        # Record 3D failure bins BEFORE updating curriculum
        self._update_failure_bins(env_ids)

        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        self._update_noise_level_curriculum(env_ids)
        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length==0):
            self.update_command_curriculum(env_ids)

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        if self.cfg.terrain.curriculum:
            self.terrain_previous_xy[env_ids] = self.root_states[env_ids, :2]
            self.terrain_target_distance[env_ids] = 0
            self.terrain_forward_progress[env_ids] = 0

        self._resample_commands(env_ids)

        # reset buffers
        self.last_actions[env_ids] = 0.
        self.last_last_actions[env_ids] = 0.
        self.last_torques[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.last_contacts[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.reset_buf[env_ids] = 1

        # update height measurements
        self.feet_heights = self._get_feet_heights()
        self.left_foot_sample_heights, self.right_foot_sample_heights = self._get_feet_sample_heights()
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()

         #reset randomized prop
        if self.cfg.domain_rand.randomize_kp:
            self.Kp_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.kp_range[0], self.cfg.domain_rand.kp_range[1], (len(env_ids), 1), device=self.device)
        if self.cfg.domain_rand.randomize_kd:
            self.Kd_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.kd_range[0], self.cfg.domain_rand.kd_range[1], (len(env_ids), 1), device=self.device)
        self.refresh_actor_rigid_shape_props(env_ids)

        if self.cfg.domain_rand.random_motor_offset:
            self.motor_offsets[env_ids] = torch_rand_float(self.cfg.domain_rand.motor_offset_range[0], self.cfg.domain_rand.motor_offset_range[1], (len(env_ids), self.num_dof), device=self.device)

        # reset depth randomized prop
        if self.cfg.depth.use_camera and self.cfg.depth.use_depth_noise_generator:
            noise_levels = self.noise_levels[env_ids] if self.use_adaptive_noise_curriculum else None
            self.depth_noise_generator.sample_noise_type(env_ids, noise_levels=noise_levels)
            self._update_camera_intrinsics()

        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids] / torch.clip(self.episode_length_buf[env_ids], min=1) / self.dt)
            self.episode_sums[key][env_ids] = 0.
        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_easy_terrain_command_x"] = self.easy_terrain_command_ranges["lin_vel_x"][1]
            self.extras["episode"]["max_hard_terrain_command_x"] = self.hard_terrain_command_ranges["lin_vel_x"][1]
        if self.use_adaptive_noise_curriculum:
            self.extras["episode"]["noise_level"] = torch.mean(self.noise_levels.float())
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        self.episode_length_buf[env_ids] = 0

    def reset_buffer(self,env_ids):
        if self.cfg.depth.use_camera_target:
            self.depth_buffer_target[env_ids,:,:,:] = 0
        super().reset_buffer(env_ids)

    def _mesh_depth_window(self):
        return 6, self.cfg.depth.H - 6, 8, self.cfg.depth.W - 8

    def crop_depth_image(self, depth_image):
        top, bottom, left, right = self._mesh_depth_window()
        return depth_image[:, top:bottom, left:right]

    def crop_depth_image_gym(self, depth_image):
        # crop 30 pixels from the left and right and and 20 pixels from bottom and return croped image
        return depth_image[6:-6, 8:-8]

    def update_depth_buffer_from_mesh(self):
        if not self.cfg.depth.use_camera or self.common_step_counter % self.cfg.depth.update_interval != 0:
            return

        # render depth from mesh
        intrinsics = self.fx, self.fy, self.cx, self.cy
        window = self._mesh_depth_window()
        depth = self.render_depth_image(self.camera_pos, self.camera_quat, intrinsics,
                                        self.cfg.depth.fix_camera_rotation, pixel_window=window)
        depth = self.convert_distance_to_z(depth, intrinsics, pixel_window=window)
        # process depth image
        depth = self.process_depth_image(depth, self.cfg.depth.if_add_noise, already_cropped=True)

        # depth_buffer size is (num_envs, buffer_len, H, W)
        # episode_length_buf need to be broadcasted to (num_envs, 1, 1, 1)
        self.depth_buffer = torch.where(self.episode_length_buf[:, None, None, None] < self.cfg.depth.update_interval, torch.stack([depth] * self.cfg.depth.buffer_len, dim=1)  ,
                                        torch.cat([depth.to(self.device).unsqueeze(1), self.depth_buffer[:, :-1]], dim=1))

        if not self.headless and self.debug_viz:
            depth_show = depth[self.lookat_id]
            depth_show = depth_show.cpu().numpy() + 0.5
            window_name = "Depth Image"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow("Depth Image", depth_show)
            cv2.waitKey(1)

    def render_depth_image(self, camera_pos, camera_quat, intrinsics, fix_camera_rotation=False, *, pixel_window=None):
        if fix_camera_rotation:
            camera_quat_origin = torch.tensor([-0.6599, 0.6599, -0.2546, 0.2546], device=self.device).repeat(self.num_envs, 1)
            camera_roll, camera_pitch, camera_yaw = euler_from_quaternion(camera_quat)
            camera_roll_origin, camera_pitch_origin, camera_yaw_origin = euler_from_quaternion(camera_quat_origin)
            camera_roll = camera_roll_origin
            camera_pitch = camera_pitch_origin
            camera_rpy = torch.stack([camera_roll, camera_pitch, camera_yaw], dim=-1)
            camera_quat = euler_zyx_to_quaternion(camera_rpy)
        return super().render_depth_image(camera_pos, camera_quat, intrinsics, pixel_window=pixel_window)


    def update_depth_buffer_target_from_mesh(self):
        if not self.cfg.depth.use_camera_target or self.common_step_counter % self.cfg.depth.update_interval != 0:
            return

        # render depth from mesh
        intrinsics = self.fx_origin, self.fy_origin, self.cx_origin, self.cy_origin
        window = self._mesh_depth_window()
        depth = self.render_depth_image(self.camera_pos_target, self.camera_quat_target, intrinsics,
                                        self.cfg.depth.fix_camera_target_rotation, pixel_window=window)
        depth = self.convert_distance_to_z(depth, intrinsics, pixel_window=window)
        # process depth image
        depth = self.process_depth_image(depth, already_cropped=True)

        # depth_buffer size is (num_envs, buffer_len, H, W)
        # episode_length_buf need to be broadcasted to (num_envs, 1, 1, 1)
        self.depth_buffer_target = torch.where(self.episode_length_buf[:, None, None, None] < self.cfg.depth.update_interval, torch.stack([depth] * self.cfg.depth.buffer_len, dim=1)  ,
                                        torch.cat([depth.to(self.device).unsqueeze(1), self.depth_buffer_target[:, :-1]], dim=1))

        if not self.headless and self.debug_viz:
            depth_show = depth[self.lookat_id]
            depth_show = depth_show.cpu().numpy() + 0.5
            window_name = "Depth Image Target"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow("Depth Image Target", depth_show)
            cv2.waitKey(1)


    def get_depth_buffer_target(self):
        if hasattr(self, 'depth_buffer_target') and self.depth_buffer_target is not None:
            if self.depth_buffer_target.shape[1] >= 2:
                return self.depth_buffer_target[:, 0].unsqueeze(1)
            else:
                return self.depth_buffer_target[:, 0].unsqueeze(1) if self.depth_buffer_target.shape[1] > 0 else None
        return None

    def _draw_pred_image_target(self):
        if hasattr(self, 'pred_image_target'):
            if not self.cfg.depth.use_camera_target or self.common_step_counter % self.cfg.depth.update_interval != 0:
                return
            if self.pred_image_target is not None:
                depth_show = self.pred_image_target[self.lookat_id, 0]
                depth_show = depth_show.cpu().numpy() + 0.5
                window_name = "Pred Depth Image Target"
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.imshow("Pred Depth Image Target", depth_show)
                cv2.waitKey(1)


    def adaptive_bootstrapping(self):
        if self.common_step_counter < 15000 * 24:
            self.boot_buf[:] = False
        else:
            # sample for computing Coefficient of Variation(CV)
            indices = torch.randint(0, self.num_envs, (self.num_sample_envs,), device=self.device)
            sample_rews = self.rew_buf[indices]

            rews_mean = sample_rews.mean().clamp(min=1e-5)
            rews_std = sample_rews.std()
            rews_cv = (rews_std / rews_mean)
            boot_prob = 1.0 - torch.tanh(rews_cv)

            # Sample a bootstrap decision independently for each environment.
            random_values = torch.rand(self.num_envs, device=self.device)
            self.boot_buf[:] = (random_values < boot_prob).bool()


        self.extras["ada_boot"] = self.boot_buf

    @property
    def critic_lin_vel_slice(self):
        # The newest critic frame appends scaled base velocity after the actor frame.
        return slice(self.num_one_step_obs, self.num_one_step_obs + 3)

    def compute_observations(self):
        """ Computes observations
        """
        current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                    self.base_ang_vel  * self.obs_scales.ang_vel,
                                    self.projected_gravity,
                                    (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                    self.dof_vel * self.obs_scales.dof_vel,
                                    self.actions,
                                    # sin_phase,
                                    # cos_phase
                                    ),dim=-1)
        current_obs_priv = current_obs.clone()
        if self.cfg.domain_rand.random_motor_offset:
            current_obs[:,9:9+self.num_dof] -= self.motor_offsets * self.obs_scales.dof_pos
        # add noise if needed
        if self.add_noise:
            current_obs += (2 * torch.rand_like(current_obs) - 1) * self.noise_scale_vec[0:(9 + 3 * self.num_actions)]

        # add perceptive inputs if not blind
        current_obs_priv = torch.cat((current_obs_priv, self.base_lin_vel * self.obs_scales.lin_vel), dim=-1)
        if self.cfg.env.use_detailed_privileged_obs:
            current_obs_priv = torch.cat((current_obs_priv, self.base_heights.view(-1,1) * self.obs_scales.base_height, self.feet_pos_base.view(-1,12) * self.obs_scales.feet_pos_base), dim=-1)
        current_obs_priv = torch.cat((current_obs_priv, self.base_disturbance), dim=-1)
        if self.use_camera and self.cfg.depth.use_privileged_depth_noise_parameters and self.cfg.depth.use_depth_noise_generator:
            depth_noise_parameters = self.depth_noise_generator.get_noise_parameters()
            current_obs_priv = torch.cat((current_obs_priv, depth_noise_parameters), dim=-1)
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements
            current_obs_priv = torch.cat((current_obs_priv, heights), dim=-1)

        # After resetting, the buffer needs to be refreshed.
        self.obs_buf = torch.where(self.episode_length_buf[:, None] < 1, torch.cat([current_obs[:, :self.num_one_step_obs]] * self.obs_history_length, dim=-1)  ,
                                        torch.cat((current_obs[:, :self.num_one_step_obs], self.obs_buf[:, :-self.num_one_step_obs]), dim=-1))
        self.privileged_obs_buf = torch.where(self.episode_length_buf[:, None] < 1, torch.cat([current_obs_priv[:, :self.num_one_step_privileged_obs]] * self.priv_obs_history_length, dim=-1)  ,
                                        torch.cat((current_obs_priv[:, :self.num_one_step_privileged_obs], self.privileged_obs_buf[:, :-self.num_one_step_privileged_obs]), dim=-1))

    def get_observations(self):
        if self.cfg.env.if_use_obs_history:
            return self.obs_buf
        else:
            return self.obs_buf[:, :self.num_one_step_obs]

    def get_privileged_observations(self):
        if self.cfg.env.if_use_obs_history:
            return self.privileged_obs_buf
        else:
            return self.privileged_obs_buf[:, :self.num_one_step_privileged_obs]

    def compute_termination_observations(self, env_ids):
        """ Computes observations
        """
        current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                    self.base_ang_vel  * self.obs_scales.ang_vel,
                                    self.projected_gravity,
                                    (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                    self.dof_vel * self.obs_scales.dof_vel,
                                    self.actions,
                                    # sin_phase,
                                    # cos_phase
                                    ),dim=-1)
        current_obs_priv = current_obs.clone()
        if self.cfg.domain_rand.random_motor_offset:
            current_obs[:,9:9+self.num_dof] -= self.motor_offsets * self.obs_scales.dof_pos
        # add noise if needed
        if self.add_noise:
            current_obs += (2 * torch.rand_like(current_obs) - 1) * self.noise_scale_vec[0:(9 + 3 * self.num_actions)]

        # add perceptive inputs if not blind
        current_obs_priv = torch.cat((current_obs_priv, self.base_lin_vel * self.obs_scales.lin_vel), dim=-1)
        if self.cfg.env.use_detailed_privileged_obs:
            current_obs_priv = torch.cat((current_obs_priv, self.base_heights.view(-1,1) * self.obs_scales.base_height, self.feet_pos_base.view(-1,12) * self.obs_scales.feet_pos_base), dim=-1)
        current_obs_priv = torch.cat((current_obs_priv, self.base_disturbance), dim=-1)
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements
            current_obs_priv = torch.cat((current_obs_priv, heights), dim=-1)
        if self.use_camera and self.cfg.depth.use_privileged_depth_noise_parameters and self.cfg.depth.use_depth_noise_generator:
            depth_noise_parameters = self.depth_noise_generator.get_noise_parameters()
            current_obs_priv = torch.cat((current_obs_priv, depth_noise_parameters), dim=-1)

        return torch.cat((current_obs_priv[:, :self.num_one_step_privileged_obs], self.privileged_obs_buf[:, :-self.num_one_step_privileged_obs]), dim=-1)[env_ids]

    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2 # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        start =  time.time()
        print("*"*80)
        print("Start creating ground...")
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
            self.mesh = trimesh.Trimesh(vertices=self.terrain.vertices, faces=self.terrain.triangles)
            self.mesh.vertices[:, :2] -= self.cfg.terrain.border_size
            self.mesh.vertices /= self.cfg.mesh.resolution
            # prepare raytracer
            self.RT = raytracing.RayTracer(self.mesh.vertices, self.mesh.faces)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        print("Finished creating ground. Time taken {:.2f} s".format(time.time() - start))
        print("*"*80)
        self._create_envs()

    #------------- Callbacks --------------
    def _process_rigid_body_props(self, props, env_id):
        # randomize base mass
        if self.cfg.domain_rand.randomize_payload_mass:
            props[self.torso_body_index].mass = self.default_rigid_body_mass[self.torso_body_index] + self.payload[env_id, 0]

        if self.cfg.domain_rand.randomize_com_displacement:
            props[0].com = self.default_com + gymapi.Vec3(self.com_displacement[env_id, 0], self.com_displacement[env_id, 1], self.com_displacement[env_id, 2])
        if self.cfg.domain_rand.randomize_body_displacement:
            props[self.torso_body_index].com = self.default_body_com + gymapi.Vec3(self.body_displacement[env_id, 0], self.body_displacement[env_id, 1], self.body_displacement[env_id, 2])

        if self.cfg.domain_rand.randomize_link_mass:
            rng = self.cfg.domain_rand.link_mass_range
            for i in range(1, len(props)):
                scale = np.random.uniform(rng[0], rng[1])
                props[i].mass = scale * self.default_rigid_body_mass[i]

        return props

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            self.heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - self.heading), -1., 1.)

        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        for i in range(len(self.feet_indices)):
            self.feet_pos_base[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            self.feet_vel_base[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])

        self.base_heights = self._get_base_heights()
        self.feet_heights = self._get_feet_heights()
        self.left_foot_sample_heights, self.right_foot_sample_heights = self._get_feet_sample_heights()
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()
        if self.cfg.domain_rand.disturbance and (self.common_step_counter % self.cfg.domain_rand.disturbance_interval == 0):
            self._disturbance_robots()


    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        #pd controller
        actions_scaled = actions * self.cfg.control.action_scale
        self.joint_pos_target = self.default_dof_pos + actions_scaled
        if self.cfg.domain_rand.random_motor_offset:
            self.joint_pos_target += self.motor_offsets

        control_type = self.cfg.control.control_type
        if control_type=="P":
            torques = self.p_gains * self.Kp_factors * (self.joint_pos_target - self.dof_pos) - self.d_gains * self.Kd_factors * self.dof_vel
        elif control_type=="V":
            torques = self.p_gains*(actions_scaled - self.dof_vel) - self.d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-0.2, 0.2, (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        if self.cfg.terrain.measure_heights:
            noise_vec = torch.zeros(9 + 3*self.num_actions + 2 + 187, device=self.device)
        else:
            noise_vec = torch.zeros(9 + 3*self.num_actions + 2, device=self.device)
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[0:3] = 0. # commands
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:(9 + self.num_actions)] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[(9 + self.num_actions):(9 + 2 * self.num_actions)] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[(9 + 2 * self.num_actions):(9 + 3 * self.num_actions)] = 0. # previous actions
        # noise_vec[(9 + 3 * self.num_actions):(9 + 3 * self.num_actions + 2)] = 0. # sin/cos phase
        if self.cfg.terrain.measure_heights:
            noise_vec[(9 + 3 * self.num_actions):(9 + 3 * self.num_actions + 187)] = noise_scales.height_measurements* noise_level * self.obs_scales.height_measurements
        return noise_vec

    #----------------------------------------
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_pos = self.root_states[:, 0:3]
        self.base_quat = self.root_states[:, 3:7]
        self.camera_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.camera_indices, 0:3]
        self.camera_quat = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.camera_indices, 3:7]
        self.camera_pos_fixed = self.camera_pos.clone()
        self.camera_quat_fixed = self.camera_quat.clone()
        self.camera_quat_target = self.camera_quat.clone()
        self.camera_pos_target = self.camera_pos.clone()
        self.feet_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 7:10]
        self.left_foot_sample_points_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.left_foot_sample_points_indices, 0:3]
        self.right_foot_sample_points_pos = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.right_foot_sample_points_indices, 0:3]

        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis

        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_torques = torch.zeros_like(self.torques)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False) # x vel, y vel, yaw vel, heading
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,)
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
            self.measured_heights = self._get_heights()
        self.base_heights = torch.zeros(self.num_envs, device=self.device, requires_grad=False)
        self.feet_heights = self._get_feet_heights()
        self.left_foot_sample_heights, self.right_foot_sample_heights = self._get_feet_sample_heights()
        self.feet_pos_base = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device, requires_grad=False)
        self.feet_vel_base = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device, requires_grad=False)

        if self.cfg.depth.use_camera:
            self.depth_buffer = torch.zeros(self.num_envs,  self.cfg.depth.buffer_len, self.cfg.depth.resized[1], self.cfg.depth.resized[0]).to(self.device)
            # randomize camera pos and rot
            self.camera_pos_offset = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
            self.camera_rpy_offset = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
            self.camera_quat_offset = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
            lower_pos_bound = -torch.tensor(self.cfg.depth.position_random, device=self.device, requires_grad=False)
            upper_pos_bound = torch.tensor(self.cfg.depth.position_random, device=self.device, requires_grad=False)
            lower_rpy_bound = -torch.tensor(np.radians(self.cfg.depth.angle_random), device=self.device, requires_grad=False)
            upper_rpy_bound = torch.tensor(np.radians(self.cfg.depth.angle_random), device=self.device, requires_grad=False)
            self.camera_pos_offset = torch.rand(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False) * (upper_pos_bound - lower_pos_bound) + lower_pos_bound
            self.camera_rpy_offset = torch.rand(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False) * (upper_rpy_bound - lower_rpy_bound) + lower_rpy_bound
            self.camera_quat_offset = euler_zyx_to_quaternion(self.camera_rpy_offset)
            # randomize camera focal length and center
            self.fx_factors = torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            self.fy_factors = torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            self.cx_offset_factors = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            self.cy_offset_factors = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            if self.cfg.depth.randomize_camera_intrinsics:
                self.fx_factors = torch_rand_float(self.cfg.depth.fx_range[0], self.cfg.depth.fx_range[1], (self.num_envs, 1), device=self.device).squeeze(-1)
                self.fy_factors = torch_rand_float(self.cfg.depth.fy_range[0], self.cfg.depth.fy_range[1], (self.num_envs, 1), device=self.device).squeeze(-1)
                self.cx_offset_factors = torch_rand_float(self.cfg.depth.cx_offset_range[0], self.cfg.depth.cx_offset_range[1], (self.num_envs, 1), device=self.device).squeeze(-1)
                self.cy_offset_factors = torch_rand_float(self.cfg.depth.cy_offset_range[0], self.cfg.depth.cy_offset_range[1], (self.num_envs, 1), device=self.device).squeeze(-1)
        self._init_camera_intrinsics()


        if self.cfg.depth.use_camera_target:
            self.depth_buffer_target = torch.zeros(self.num_envs,  self.cfg.depth.buffer_len, self.cfg.depth.resized[1], self.cfg.depth.resized[0]).to(self.device)


        if self.cfg.depth.use_camera_gym:
            self.depth_buffer_gym = torch.zeros(self.num_envs,  self.cfg.depth.buffer_len, self.cfg.depth.resized[1], self.cfg.depth.resized[0]).to(self.device)

        self.boot_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device, requires_grad=False)

        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.default_stand_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            stand_angle = self.cfg.init_state.default_stand_joint_angles[name]
            print(f"Setting default joint angle for {name} to {angle}")
            self.default_dof_pos[i] = angle
            self.default_stand_dof_pos[i] = stand_angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
        self.default_stand_dof_pos = self.default_stand_dof_pos.unsqueeze(0)

        self.motor_offsets = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        if self.cfg.domain_rand.random_motor_offset:
            self.motor_offsets = torch_rand_float(self.cfg.domain_rand.motor_offset_range[0], self.cfg.domain_rand.motor_offset_range[1], (self.num_envs, self.num_dof), device=self.device)

        #randomize kp, kd, motor strength
        self.Kp_factors = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.Kd_factors = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.disturbance = torch.zeros(self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.base_disturbance = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)

        if self.cfg.domain_rand.randomize_kp:
            self.Kp_factors = torch_rand_float(self.cfg.domain_rand.kp_range[0], self.cfg.domain_rand.kp_range[1], (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.randomize_kd:
            self.Kd_factors = torch_rand_float(self.cfg.domain_rand.kd_range[0], self.cfg.domain_rand.kd_range[1], (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.randomize_payload_mass:
            self.payload = torch_rand_float(self.cfg.domain_rand.payload_mass_range[0], self.cfg.domain_rand.payload_mass_range[1], (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.randomize_com_displacement:
            self.com_displacement = torch_rand_float(self.cfg.domain_rand.com_displacement_range[0], self.cfg.domain_rand.com_displacement_range[1], (self.num_envs, 3), device=self.device)
        if self.cfg.domain_rand.randomize_body_displacement:
            self.body_displacement = torch_rand_float(self.cfg.domain_rand.body_displacement_range[0], self.cfg.domain_rand.body_displacement_range[1], (self.num_envs, 3), device=self.device)

        #store friction and restitution
        self.friction_coeffs = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.restitution_coeffs = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment,
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names from the asset
        self.body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(self.body_names)
        self.num_dofs = len(self.dof_names)
        head_names = [s for s in self.body_names if self.cfg.asset.head_name in s]
        feet_names = [s for s in self.body_names if self.cfg.asset.foot_name in s]
        hip_roll_joint_names = [s for s in self.dof_names if self.cfg.asset.hip_roll_joint_name in s]
        hip_yaw_joint_names = [s for s in self.dof_names if self.cfg.asset.hip_yaw_joint_name in s]
        left_foot_sample_points_names = [s for s in self.body_names if self.cfg.asset.left_foot_sample_point_name in s]
        right_foot_sample_points_names = [s for s in self.body_names if self.cfg.asset.right_foot_sample_point_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in self.body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in self.body_names if name in s])

        waist_joint_names = [s for s in self.dof_names if self.cfg.asset.waist_joint_name in s]
        arm_joint_names = []
        for name in self.cfg.asset.arm_joint_name:
            arm_joint_names.extend([s for s in self.dof_names if name in s])

        self.default_rigid_body_mass = torch.zeros(self.num_bodies, dtype=torch.float, device=self.device, requires_grad=False)

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        self.cam_handles = []

        self.payload = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.com_displacement = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.body_displacement = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        if self.cfg.domain_rand.randomize_payload_mass:
            self.payload = torch_rand_float(self.cfg.domain_rand.payload_mass_range[0], self.cfg.domain_rand.payload_mass_range[1], (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.randomize_com_displacement:
            self.com_displacement = torch_rand_float(self.cfg.domain_rand.com_displacement_range[0], self.cfg.domain_rand.com_displacement_range[1], (self.num_envs, 3), device=self.device)
        if self.cfg.domain_rand.randomize_body_displacement:
            self.body_displacement = torch_rand_float(self.cfg.domain_rand.body_displacement_range[0], self.cfg.domain_rand.body_displacement_range[1], (self.num_envs, 3), device=self.device)

        print("Creating env...")
        self.torso_body_index = self.body_names.index(self.cfg.asset.torso_body_name)
        for i in tqdm(range(self.num_envs)):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)

            if i == 0:
                self.default_com = copy.deepcopy(body_props[0].com)
                self.default_body_com = copy.deepcopy(body_props[self.torso_body_index].com)
                for j in range(len(body_props)):
                    self.default_rigid_body_mass[j] = body_props[j].mass

            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

            self.attach_camera(i, env_handle, actor_handle)

        self.camera_indices = torch.zeros(1, dtype=torch.long, device=self.device, requires_grad=False)
        self.camera_indices = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], self.cfg.depth.camera_name)


        self.head_indices = torch.zeros(len(head_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(head_names)):
            self.head_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], head_names[i])

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

        self.hip_roll_indices = torch.zeros(len(hip_roll_joint_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(hip_roll_joint_names):
            self.hip_roll_indices[i] = self.dof_names.index(name)
        self.hip_yaw_indices = torch.zeros(len(hip_yaw_joint_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(hip_yaw_joint_names):
            self.hip_yaw_indices[i] = self.dof_names.index(name)

        self.waist_indices = torch.zeros(len(waist_joint_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(waist_joint_names):
            self.waist_indices[i] = self.dof_names.index(name)
        self.arm_indices = torch.zeros(len(arm_joint_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(arm_joint_names):
            self.arm_indices[i] = self.dof_names.index(name)

        self.left_foot_sample_points_indices = torch.zeros(len(left_foot_sample_points_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(left_foot_sample_points_names)):
            self.left_foot_sample_points_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], left_foot_sample_points_names[i])
        self.right_foot_sample_points_indices = torch.zeros(len(right_foot_sample_points_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(right_foot_sample_points_names)):
            self.right_foot_sample_points_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], right_foot_sample_points_names[i])

    def _draw_feet(self):
        if hasattr(self, 'feet_at_edge'):
            # green for non-edge, red for edge
            non_edge_geom = gymutil.WireframeSphereGeometry(0.02, 16, 16, None, color=(0, 1, 0))
            edge_geom = gymutil.WireframeSphereGeometry(0.02, 16, 16, None, color=(1, 0, 0))

            env_id = self.lookat_id
            viewer_env = self.envs[env_id]
            body_states = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)
            feet_pos = body_states[env_id, self.feet_indices, :3]
            for foot_id, position in enumerate(feet_pos):
                pose = gymapi.Transform(gymapi.Vec3(*position), r=None)
                geometry = edge_geom if self.feet_at_edge[env_id, foot_id] else non_edge_geom
                gymutil.draw_lines(geometry, self.gym, self.viewer, viewer_env, pose)

    def _get_base_heights(self, env_ids=None):
        contact_sum = torch.sum(self.contact_filt, dim=1)
        measured_heights = torch.where(contact_sum > 0, torch.sum(self.feet_pos[..., 2] * self.contact_filt, dim=1) / torch.sum(self.contact_filt, dim=1),
                                       torch.mean(self.feet_pos[..., 2], dim=1))
        base_height = self.root_states[:, 2] - (measured_heights - self.cfg.rewards.foot_height)
        return base_height

    def _get_feet_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return self.feet_pos[:, :, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = self.feet_pos[env_ids].clone()
        else:
            points = self.feet_pos.clone()

        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = (heights1 + heights2 + heights3) / 3

        heights = heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

        feet_height =  self.feet_pos[:, :, 2] - heights

        return feet_height

    def _get_feet_sample_heights(self, env_ids=None):
        if self.cfg.terrain.mesh_type == 'plane':
            return self.left_foot_sample_points_pos[:, :, 2].clone(), self.right_foot_sample_points_pos[:, :, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            left_points = self.left_foot_sample_points_pos[env_ids].clone()
            right_points = self.right_foot_sample_points_pos[env_ids].clone()
        else:
            left_points = self.left_foot_sample_points_pos.clone()
            right_points = self.right_foot_sample_points_pos.clone()

        left_points += self.terrain.cfg.border_size
        left_points = (left_points/self.terrain.cfg.horizontal_scale).long()
        right_points += self.terrain.cfg.border_size
        right_points = (right_points/self.terrain.cfg.horizontal_scale).long()

        left_px = left_points[:, :, 0].view(-1)
        left_py = left_points[:, :, 1].view(-1)
        left_px = torch.clip(left_px, 0, self.height_samples.shape[0]-2)
        left_py = torch.clip(left_py, 0, self.height_samples.shape[1]-2)
        right_px = right_points[:, :, 0].view(-1)
        right_py = right_points[:, :, 1].view(-1)
        right_px = torch.clip(right_px, 0, self.height_samples.shape[0]-2)
        right_py = torch.clip(right_py, 0, self.height_samples.shape[1]-2)

        left_heights1 = self.height_samples[left_px, left_py]
        left_heights2 = self.height_samples[left_px+1, left_py]
        left_heights3 = self.height_samples[left_px, left_py+1]
        left_heights = (left_heights1 + left_heights2 + left_heights3) / 3

        right_heights1 = self.height_samples[right_px, right_py]
        right_heights2 = self.height_samples[right_px+1, right_py]
        right_heights3 = self.height_samples[right_px, right_py+1]
        right_heights = (right_heights1 + right_heights2 + right_heights3) / 3

        left_heights = left_heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
        right_heights = right_heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

        left_foot_sample_height =  self.left_foot_sample_points_pos[:, :, 2] - left_heights
        right_foot_sample_height = self.right_foot_sample_points_pos[:, :, 2] - right_heights

        return left_foot_sample_height, right_foot_sample_height


    #------------ reward functions----------------
    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        rew = torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
        high_command_speed_mask = (torch.norm(self.commands[:, :2], dim=1) >= 0.2)
        rew[high_command_speed_mask] = 0
        return rew


    def _reward_tracking_global_lin_vel(self):
        # Tracking of linear velocity commands (x axes)
        target_heading = torch.where(self.commands[:, 0:1] > 0, self.commands[:, 3:4], torch.pi + self.commands[:, 3:4])
        target_vec_norm = torch.cat((torch.cos(target_heading), torch.sin(target_heading)), dim=-1)
        cur_vel = self.root_states[:, 7:9]
        cur_vel_projected = torch.clamp(torch.sum(target_vec_norm * cur_vel, dim=-1), min=0.0)
        target_vel_projected = torch.abs(self.commands[:, 0])
        vel_projected_diff = target_vel_projected - cur_vel_projected
        diff_penalty = torch.where(vel_projected_diff > 0, 1.0 * vel_projected_diff, 0.5 * torch.abs(vel_projected_diff))
        rew = torch.clamp(target_vel_projected - diff_penalty, min=0.0) / (target_vel_projected + 1e-5)
        low_command_speed_mask = (torch.norm(self.commands[:, :2], dim=1) < 0.2)
        rew[low_command_speed_mask] = 0
        return rew

    def _reward_tracking_global_lin_vel_perpendicular(self):
        # Tracking of linear velocity commands (y axes)
        target_heading = torch.where(self.commands[:, 0:1] > 0, self.commands[:, 3:4], torch.pi + self.commands[:, 3:4])
        target_perpendicular_vec_norm = torch.cat((-torch.sin(target_heading), torch.cos(target_heading)), dim=-1)
        cur_vel = self.root_states[:, 7:9]
        cur_vel_perpendicular = torch.sum(target_perpendicular_vec_norm * cur_vel, dim=-1)
        rew = torch.square(cur_vel_perpendicular) * min(self.common_step_counter / (5000 * 24), 1.0)
        return rew

    def _reward_tracking_yaw(self):
        rew = torch.exp(-torch.abs(wrap_to_pi(self.commands[:, 3] - self.heading)))
        return rew

    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        rew = torch.square(self.base_lin_vel[:, 2])
        return rew

    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        # Penalize non flat base orientation
        rew = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        return rew

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)


    def _reward_base_height(self):
        # Penalize base height away from target
        return torch.square(self.base_heights - self.cfg.rewards.base_height_target)


    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)


    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)


    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)


    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)

    def _reward_collision_crawl(self):
        use_no_rew_collision_crawl = (self.env_class != 12)
        rew = torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 10), dim=1)
        rew[use_no_rew_collision_crawl] = 0.
        return rew

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        first_contact = (self.feet_air_time > 0.) * self.contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1) # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
        self.feet_air_time *= ~self.contact_filt
        return rew_airTime

    def _reward_feet_stumble(self):
        # Penalize feet hitting vertical surfaces
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             3 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)


    def _reward_feet_edge(self):
        # penalize feet on the edge of the terrain
        feet_pos_xy = ((self.feet_pos + self.terrain.cfg.border_size) / self.cfg.terrain.horizontal_scale).round().long()  # (num_envs, 4, 2)
        feet_pos_xy[..., 0] = torch.clip(feet_pos_xy[..., 0], 0, self.edge_mask.shape[0]-1)
        feet_pos_xy[..., 1] = torch.clip(feet_pos_xy[..., 1], 0, self.edge_mask.shape[1]-1)
        feet_at_edge = self.edge_mask[feet_pos_xy[..., 0], feet_pos_xy[..., 1]]

        self.feet_at_edge = self.contact_filt & feet_at_edge
        rew = (self.terrain_levels > 3) * torch.sum(self.feet_at_edge, dim=-1)
        return rew

    def _reward_hip_dof_error(self):
        rew_hip_roll = torch.sum(torch.square(self.dof_pos[:, self.hip_roll_indices] - self.default_dof_pos[:, self.hip_roll_indices]), dim=1)
        rew_hip_yaw = torch.sum(torch.square(self.dof_pos[:, self.hip_yaw_indices] - self.default_dof_pos[:, self.hip_yaw_indices]), dim=1)
        return rew_hip_roll + rew_hip_yaw


    def _reward_stand_dof_error(self):
        rew =  torch.sum(torch.square(self.dof_pos - self.default_stand_dof_pos), dim=1)
        high_command_speed_mask = (torch.norm(self.commands[:, :2], dim=1) >= 0.2)
        rew[high_command_speed_mask] = 0
        return rew

    def _reward_stand_orientation(self):
        # Penalize non flat base orientation
        rew = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        high_command_speed_mask = (torch.norm(self.commands[:, :2], dim=1) >= 0.2)
        rew[high_command_speed_mask] = 0
        return rew


    def _reward_feet_lateral_distance(self):
        lateral_diff = torch.abs(self.feet_pos_base[:, 0, 1] - self.feet_pos_base[:, 1, 1])
        d_min = self.cfg.rewards.min_feet_dist
        d_max = self.cfg.rewards.max_feet_dist
        diff_min = torch.clamp(lateral_diff - d_min, -0.2, 0.)
        diff_max = torch.clamp(lateral_diff - d_max, 0, 0.2)
        return (torch.exp(-torch.abs(diff_min) * 100) + torch.exp(-torch.abs(diff_max) * 100)) / 2


    def _reward_feet_ground_parallel(self):
        # Penalize the variance of terrain heights sampled under each foot.
        return torch.var(self.left_foot_sample_heights, dim=-1) + torch.var(self.right_foot_sample_heights, dim=-1)
