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

import numpy as np

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch, torchvision


from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.math import quat_apply_yaw
from legged_gym.utils.helpers import class_to_dict
from legged_gym.utils.transform_utils import *
from .legged_robot_config import LeggedRobotCfg
from .depth_noise_generator import DepthNoiseGenerator

import renderer
import cv2
import time

class LeggedRobot(BaseTask):
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self._mesh_projection_cache = renderer.CameraProjectionCache()
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = True
        self.init_done = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)
        self.num_sample_envs = self.cfg.env.num_sample_envs
        self.num_one_step_obs = self.cfg.env.num_one_step_observations
        self.num_one_step_privileged_obs = self.cfg.env.num_one_step_privileged_obs
        self.obs_history_length = int(self.num_obs / self.num_one_step_obs)
        self.priv_obs_history_length = int(self.num_privileged_obs / self.num_one_step_privileged_obs)
        self.num_scan_dots = len(self.cfg.terrain.measured_points_x) * len(self.cfg.terrain.measured_points_y)

        self.use_camera = self.cfg.depth.use_camera
        self.depth_buffer_len = self.cfg.depth.buffer_len
        self.depth_height = self.cfg.depth.resized[1]
        self.depth_width = self.cfg.depth.resized[0]

        self.resize_transform = torchvision.transforms.Resize((self.cfg.depth.resized[1], self.cfg.depth.resized[0]),
                                                              interpolation=torchvision.transforms.InterpolationMode.BICUBIC)

        if self.use_camera and self.cfg.depth.use_depth_noise_generator:
            self.depth_noise_generator = DepthNoiseGenerator(cfg=self.cfg.depth, terrain_class=self.env_class, max_episode_length=self.max_episode_length, device=self.device)
        else:
            self.depth_noise_generator = None

        # --- Adaptive per-env noise curriculum ---
        self.use_adaptive_noise_curriculum = getattr(self.cfg.depth.noise, 'use_adaptive_noise_curriculum', False)
        if self.use_adaptive_noise_curriculum:
            self.max_noise_level = self.cfg.depth.noise.max_noise_level
            max_init = getattr(self.cfg.depth.noise, 'max_init_noise_level', 0)
            self.noise_levels = torch.randint(0, max_init + 1, (self.num_envs,), device=self.device)
            self.noise_curriculum_up_threshold = self.cfg.depth.noise.noise_curriculum_up_threshold
            self.noise_curriculum_down_threshold = self.cfg.depth.noise.noise_curriculum_down_threshold
            # 3D failure bin: (terrain_type x terrain_difficulty x noise_level) tracking success/total counts
            self.num_terrain_types = len(self.cfg.terrain.terrain_proportions)
            terrain_difficulty_bins = self.cfg.terrain.num_rows
            noise_bins = self.max_noise_level + 1
            self.failure_bin_total = torch.zeros(self.num_terrain_types, terrain_difficulty_bins, noise_bins, device=self.device)
            self.failure_bin_success = torch.zeros(self.num_terrain_types, terrain_difficulty_bins, noise_bins, device=self.device)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        if cfg.terrain.curriculum:
            self.terrain_previous_xy = self.root_states[:, :2].clone()
            self.terrain_target_distance = torch.zeros_like(self.root_states[:, 0])
            self.terrain_forward_progress = torch.zeros_like(self.terrain_target_distance)
            self.terrain_termination_failure = torch.zeros_like(self.time_out_buf)
        self._prepare_reward_function()
        self.init_done = True


    def reset_buffer(self,env_ids):
        self.privileged_obs_buf[env_ids,:]= 0
        self.obs_buf[env_ids,:] = 0
        if self.cfg.depth.use_camera:
            self.depth_buffer[env_ids,:,:,:] = 0
        if self.cfg.depth.use_camera_gym:
            self.depth_buffer_gym[env_ids,:,:,:] = 0
        self.last_last_actions[env_ids,:] = 0
        self.last_actions[env_ids,:] = 0
        self.last_torques[env_ids,:] = 0
        self.last_dof_vel[env_ids,:] = 0
        self.last_root_vel[env_ids,:] = 0
        self.last_contacts[env_ids,:] = 0

    def normalize_depth_image(self, depth_image):
        depth_image = torch.clip(depth_image, self.cfg.depth.near_clip, self.cfg.depth.far_clip)
        depth_image = (depth_image - self.cfg.depth.near_clip) / (self.cfg.depth.far_clip - self.cfg.depth.near_clip)  - 0.5
        return depth_image

    def normalize_depth_image_gym(self, depth_image):
        depth_image = depth_image * -1
        depth_image = torch.clip(depth_image, self.cfg.depth.near_clip, self.cfg.depth.far_clip)
        depth_image = (depth_image - self.cfg.depth.near_clip) / (self.cfg.depth.far_clip - self.cfg.depth.near_clip)  - 0.5
        return depth_image

    def add_noise_to_depth_image(self, depth_image):
        guass_noise = self.cfg.depth.guass_noise_std * torch.randn_like(depth_image)
        depth_image += guass_noise
        salt_mask = torch.rand_like(depth_image) < self.cfg.depth.salt_nosie_prob
        depth_image[salt_mask] = self.cfg.depth.far_clip
        pepper_mask = torch.rand_like(depth_image) < self.cfg.depth.pepper_noise_prob
        depth_image[pepper_mask] = self.cfg.depth.near_clip
        return depth_image

    def render_depth_image(self, camera_pos, camera_quat, intrinsics, *, pixel_window=None):
        H, W = self.cfg.depth.H, self.cfg.depth.W
        # Convert out of place so camera positions stored by the environment
        # remain in world coordinates for subsequent renders.
        camera_pos = camera_pos / self.cfg.mesh.resolution
        T = pos_quat_to_homogeneous_matrix(camera_pos ,camera_quat)
        rays = renderer.get_rays(T, intrinsics, H, W, use_parallel_intrinsics=True,
                                 pixel_window=pixel_window, projection_cache=self._mesh_projection_cache)
        rays_o = rays['rays_o'].contiguous().view(-1, 3)
        rays_d = rays['rays_d'].contiguous().view(-1, 3)
        _, _, depth = self.RT.trace(rays_o, rays_d, inplace=False)
        if pixel_window is not None:
            top, bottom, left, right = pixel_window
            H, W = bottom - top, right - left
        depth = depth.reshape(-1 ,H, W)
        depth *= self.cfg.mesh.resolution
        return depth

    def process_depth_image(self, depth_image, if_add_noise=False, *, already_cropped=False):
        # These operations are replicated on the hardware
        if not already_cropped:
            depth_image = self.crop_depth_image(depth_image)
        if if_add_noise and self.depth_noise_generator is None:
            depth_image = self.add_noise_to_depth_image(depth_image)
        elif if_add_noise and self.depth_noise_generator is not None:
            depth_image = self.depth_noise_generator.add_noise_to_depth_image(depth_image, self.episode_length_buf)
        # Warning: Torchvision.transforms.Resize doesn't support batched inputs
        depth_image = self.normalize_depth_image(depth_image)
        return depth_image

    def process_depth_image_gym(self, depth_image, env_id):
        # These operations are replicated on the hardware
        depth_image = self.crop_depth_image_gym(depth_image)
        depth_image = self.normalize_depth_image_gym(depth_image)
        return depth_image

    def convert_distance_to_z(self, D_map, intrinsics, *, pixel_window=None):
        """
        Convert 3D Euclidean distance (D) to perpendicular distance (Z) to camera plane
        Args:
            D_map: [N, H, W] Input 3D Euclidean distance map (distance to camera center)
            fx: Horizontal focal length
            fy: Vertical focal length
            cx: Horizontal optical center
            cy: Vertical optical center
        Returns:
            Z_map: [N, H, W] Converted perpendicular distance to image plane
        """
        _, H, W = D_map.shape
        top, left = (0, 0) if pixel_window is None else (pixel_window[0], pixel_window[2])

        def calculate_scale():
            fx, fy, cx, cy = (value[:, None, None] for value in intrinsics)
            # Keep the integer pixel convention of the original conversion.
            u, v = torch.meshgrid(torch.arange(left, left + W, device=D_map.device),
                                  torch.arange(top, top + H, device=D_map.device), indexing='xy')
            return torch.sqrt(((u.float() - cx) / fx) ** 2 + ((v.float() - cy) / fy) ** 2 + 1.0)

        key = ("scale", D_map.shape, D_map.device, top, left)
        return D_map / self._mesh_projection_cache.get(key, intrinsics, calculate_scale)


    def update_depth_buffer(self):
        if not self.cfg.depth.use_camera_gym:
            return

        if self.common_step_counter % self.cfg.depth.update_interval != 0:
            return
        self.gym.step_graphics(self.sim) # required to render in headless mode
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)

        for i in range(self.num_envs):
            depth_image_ = self.gym.get_camera_image_gpu_tensor(self.sim,
                                                                self.envs[i],
                                                                self.cam_handles[i],
                                                                gymapi.IMAGE_DEPTH)

            depth_image = gymtorch.wrap_tensor(depth_image_)
            depth_image = self.process_depth_image_gym(depth_image, i)

            init_flag = self.episode_length_buf < self.cfg.depth.update_interval
            if init_flag[i]:
                self.depth_buffer_gym[i] = torch.stack([depth_image] * self.cfg.depth.buffer_len, dim=0)
            else:
                self.depth_buffer_gym[i] = torch.cat([depth_image.to(self.device).unsqueeze(0), self.depth_buffer_gym[i, :-1]], dim=0)

        self.gym.end_access_image_tensors(self.sim)
        if not self.headless and self.debug_viz:
            depth_show = self.depth_buffer_gym[self.lookat_id, 0]
            depth_show = depth_show.cpu().numpy() + 0.5
            window_name = "Depth Image Gym"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow("Depth Image Gym", depth_show)
            cv2.waitKey(1)


    def get_depth_buffer(self):
        if hasattr(self, 'depth_buffer') and self.depth_buffer is not None:
            if self.depth_buffer.shape[1] >= 2:
                return self.depth_buffer[:, 0].unsqueeze(1)
            else:
                return self.depth_buffer[:, 0].unsqueeze(1) if self.depth_buffer.shape[1] > 0 else None
        return None


    def get_depth_buffer_gym(self):
        if hasattr(self, 'depth_buffer_gym') and self.depth_buffer_gym is not None:
            if self.depth_buffer_gym.shape[1] >= 2:
                return self.depth_buffer_gym[:, 0].unsqueeze(1)
            else:
                return self.depth_buffer_gym[:, 0].unsqueeze(1) if self.depth_buffer_gym.shape[1] > 0 else None
        return None

    def save_net_pred(self, pred_next_obs, pred_scan_dots, pred_image_target=None):
        self.pred_next_obs = pred_next_obs
        self.pred_scan_height = pred_scan_dots
        self.pred_image_target = pred_image_target

    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew


    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    #------------- Callbacks --------------
    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        if self.cfg.domain_rand.randomize_friction:
            if env_id==0:
                # prepare friction randomization
                friction_range = self.cfg.domain_rand.friction_range
                self.friction_coeffs = torch_rand_float(friction_range[0], friction_range[1], (self.num_envs,1), device=self.device)

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]

        if self.cfg.domain_rand.randomize_restitution:
            if env_id==0:
                # prepare restitution randomization
                restitution_range = self.cfg.domain_rand.restitution_range
                self.restitution_coeffs = torch_rand_float(restitution_range[0], restitution_range[1], (self.num_envs,1), device=self.device)

            for s in range(len(props)):
                props[s].restitution = self.restitution_coeffs[env_id]

        return props

    def refresh_actor_rigid_shape_props(self, env_ids):
        if self.cfg.domain_rand.randomize_friction:
            self.friction_coeffs[env_ids] = torch_rand_float(self.cfg.domain_rand.friction_range[0], self.cfg.domain_rand.friction_range[1], (len(env_ids), 1), device=self.device)
        if self.cfg.domain_rand.randomize_restitution:
            self.restitution_coeffs[env_ids] = torch_rand_float(self.cfg.domain_rand.restitution_range[0], self.cfg.domain_rand.restitution_range[1], (len(env_ids), 1), device=self.device)

        for env_id in env_ids:
            rigid_shape_props = self.gym.get_actor_rigid_shape_properties(self.envs[env_id], 0)

            for i in range(len(rigid_shape_props)):
                rigid_shape_props[i].friction = self.friction_coeffs[env_id, 0]
                rigid_shape_props[i].restitution = self.restitution_coeffs[env_id, 0]

            self.gym.set_actor_rigid_shape_properties(self.envs[env_id], 0, rigid_shape_props)

    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        return props


    def _resample_commands(self, env_ids):
        """ Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        easy_env_ids = (env_ids < (self.num_envs * self.cfg.terrain.easy_terrain))
        easy_env_ids = env_ids[easy_env_ids.nonzero(as_tuple=True)]
        hard_env_ids = (env_ids >= (self.num_envs * self.cfg.terrain.easy_terrain))
        hard_env_ids = env_ids[hard_env_ids.nonzero(as_tuple=True)]

        self.commands[easy_env_ids, 0] = torch_rand_float(self.easy_terrain_command_ranges["lin_vel_x"][0], self.easy_terrain_command_ranges["lin_vel_x"][1], (len(easy_env_ids), 1), device=self.device).squeeze(1)
        self.commands[easy_env_ids, 1] = torch_rand_float(self.easy_terrain_command_ranges["lin_vel_y"][0], self.easy_terrain_command_ranges["lin_vel_y"][1], (len(easy_env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[easy_env_ids, 3] = torch_rand_float(self.easy_terrain_command_ranges["heading"][0], self.easy_terrain_command_ranges["heading"][1], (len(easy_env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[easy_env_ids, 2] = torch_rand_float(self.easy_terrain_command_ranges["ang_vel_yaw"][0], self.easy_terrain_command_ranges["ang_vel_yaw"][1], (len(easy_env_ids), 1), device=self.device).squeeze(1)

        self.commands[hard_env_ids, 0] = torch_rand_float(self.hard_terrain_command_ranges["lin_vel_x"][0], self.hard_terrain_command_ranges["lin_vel_x"][1], (len(hard_env_ids), 1), device=self.device).squeeze(1)
        self.commands[hard_env_ids, 1] = torch_rand_float(self.hard_terrain_command_ranges["lin_vel_y"][0], self.hard_terrain_command_ranges["lin_vel_y"][1], (len(hard_env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[hard_env_ids, 3] = torch_rand_float(self.hard_terrain_command_ranges["heading"][0], self.hard_terrain_command_ranges["heading"][1], (len(hard_env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[hard_env_ids, 2] = torch_rand_float(self.hard_terrain_command_ranges["ang_vel_yaw"][0], self.hard_terrain_command_ranges["ang_vel_yaw"][1], (len(hard_env_ids), 1), device=self.device).squeeze(1)

        # set y commands of high vel envs to zero

        # set small commands to zero
        self.commands[easy_env_ids, :2] *= (torch.norm(self.commands[easy_env_ids, :2], dim=1) > 0.2).unsqueeze(1)
        self.commands[hard_env_ids, :2] *= (torch.norm(self.commands[hard_env_ids, :2], dim=1) > 0.2).unsqueeze(1)


    def _reset_dofs(self, env_ids):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        dof_upper = self.dof_pos_limits[:, 1].view(1, -1)
        dof_lower = self.dof_pos_limits[:, 0].view(1, -1)
        if self.cfg.domain_rand.randomize_initial_joint_pos:
            init_dos_pos = self.default_dof_pos * torch_rand_float(self.cfg.domain_rand.initial_joint_pos_scale[0], self.cfg.domain_rand.initial_joint_pos_scale[1], (len(env_ids), self.num_dof), device=self.device)
            init_dos_pos += torch_rand_float(self.cfg.domain_rand.initial_joint_pos_offset[0], self.cfg.domain_rand.initial_joint_pos_offset[1], (len(env_ids), self.num_dof), device=self.device)
            self.dof_pos[env_ids] = torch.clip(init_dos_pos, dof_lower, dof_upper)
        else:
            self.dof_pos[env_ids] = self.default_dof_pos * torch.ones((len(env_ids), self.num_dof), device=self.device)

        self.dof_vel[env_ids] = 0.

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity.
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[:, 7:9] += torch_rand_float(-max_vel, max_vel, (self.num_envs, 2), device=self.device) # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _disturbance_robots(self):
        """ Random add disturbance force to the robots.
        """
        disturbance = torch_rand_float(self.cfg.domain_rand.disturbance_range[0], self.cfg.domain_rand.disturbance_range[1], (self.num_envs, 3), device=self.device)
        self.disturbance[:, 0, :] = disturbance
        self.base_disturbance = disturbance
        self.gym.apply_rigid_body_force_tensors(self.sim, forceTensor=gymtorch.unwrap_tensor(self.disturbance), space=gymapi.CoordinateSpace.LOCAL_SPACE)

    def _record_terrain_progress(self):
        """Accumulate the motion and command of the physical step just completed."""
        if not self.cfg.terrain.curriculum:
            return
        if self.cfg.commands.heading_command:
            heading = self.commands[:, 3]
            direction = torch.stack((heading.cos(), heading.sin()), dim=-1)
            direction *= self.commands[:, 0:1].sign()
            speed = self.commands[:, 0].abs()
        else:
            command_xy = self.commands[:, :2]
            command_xyz = torch.cat((command_xy, torch.zeros_like(command_xy[:, :1])), dim=-1)
            world_xy = quat_apply_yaw(self.base_quat, command_xyz)[:, :2]
            speed = torch.linalg.vector_norm(command_xy, dim=-1)
            direction = world_xy / speed.clamp_min(1e-6).unsqueeze(-1)

        xy = self.root_states[:, :2]
        required = speed * self.dt
        traveled = ((xy - self.terrain_previous_xy) * direction).sum(dim=-1)
        self.terrain_target_distance += required
        self.terrain_forward_progress += torch.where(speed > 0, torch.minimum(traveled, required), 0.0)
        self.terrain_previous_xy.copy_(xy)

    def _terrain_level_changes(self, env_ids):
        target = self.terrain_target_distance[env_ids]
        progress = self.terrain_forward_progress[env_ids]
        attempted = target > 0
        completed = self.time_out_buf[env_ids] & ~self.terrain_termination_failure[env_ids]
        return (attempted & completed & (progress > 0.8 * target),
                attempted & (progress < 0.4 * target))

    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        move_up, move_down = self._terrain_level_changes(env_ids)
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids], 0)) # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
        self.env_class[env_ids] = self.terrain_class[self.terrain_levels[env_ids], self.terrain_types[env_ids]]

    def update_command_curriculum(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        easy_env_ids = (env_ids < (self.num_envs * self.cfg.terrain.easy_terrain))
        easy_env_ids = env_ids[easy_env_ids.nonzero(as_tuple=True)]
        hard_env_ids = (env_ids >= (self.num_envs * self.cfg.terrain.easy_terrain))
        hard_env_ids = env_ids[hard_env_ids.nonzero(as_tuple=True)]
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if (torch.mean(self.episode_sums["tracking_lin_vel"][easy_env_ids]) / self.max_episode_length > 0.85 * self.reward_scales["tracking_lin_vel"]) \
                and (torch.mean(self.episode_sums["tracking_lin_vel"][hard_env_ids]) / self.max_episode_length > 0.85 * self.reward_scales["tracking_lin_vel"]):
            self.easy_terrain_command_ranges["lin_vel_x"][1] = np.clip(self.easy_terrain_command_ranges["lin_vel_x"][1] + 0.1, 0., self.cfg.commands.max_easy_terrain_curriculum)
            self.hard_terrain_command_ranges["lin_vel_x"][1] = np.clip(self.hard_terrain_command_ranges["lin_vel_x"][1] + 0.1, 0., self.cfg.commands.max_hard_terrain_curriculum)

    def update_noise_curriculum(self, iter):
        if self.use_adaptive_noise_curriculum:
            # Adaptive noise curriculum is driven per-env in _update_noise_level_curriculum,
            # called from reset_idx. No global iteration-based update needed.
            return
        if self.depth_noise_generator is not None:
            self.depth_noise_generator.update_noise_curriculum()

    def _update_noise_level_curriculum(self, env_ids):
        """Per-env noise curriculum based on survival time.
        Anti fast-fail: noise_level only goes DOWN on short survival, never resets on terrain failure.
        """
        if not self.use_adaptive_noise_curriculum:
            return
        if not self.init_done:
            return

        survival_ratio = self.episode_length_buf[env_ids].float() / self.max_episode_length

        move_up = survival_ratio > self.noise_curriculum_up_threshold
        move_down = survival_ratio < self.noise_curriculum_down_threshold
        self.noise_levels[env_ids] += 1 * move_up - 1 * move_down
        self.noise_levels[env_ids] = torch.clip(self.noise_levels[env_ids], 0, self.max_noise_level)

    def _update_failure_bins(self, env_ids):
        """Track 3D failure bin: (terrain_type x terrain_difficulty x noise_level) for diagnostics."""
        if not self.use_adaptive_noise_curriculum:
            return
        if not self.init_done:
            return

        t_types = self.env_class[env_ids].long()    # terrain type (e.g., gap=5, hurdle=8, ...)
        t_levels = self.terrain_levels[env_ids].long()  # terrain difficulty (row in curriculum)
        n_levels = self.noise_levels[env_ids].long()
        survival_ratio = self.episode_length_buf[env_ids].float() / self.max_episode_length
        success = (survival_ratio > self.noise_curriculum_up_threshold).float()

        max_tt = self.failure_bin_total.shape[0]  # num_terrain_types
        max_td = self.failure_bin_total.shape[1]  # terrain_difficulty_bins
        max_n  = self.failure_bin_total.shape[2]  # noise_bins
        valid = (t_types >= 0) & (t_types < max_tt) & \
                (t_levels >= 0) & (t_levels < max_td) & \
                (n_levels >= 0) & (n_levels < max_n)
        tt_valid = t_types[valid]
        td_valid = t_levels[valid]
        n_valid = n_levels[valid]
        s_valid = success[valid]

        idx = tt_valid * (max_td * max_n) + td_valid * max_n + n_valid
        self.failure_bin_total.view(-1).scatter_add_(0, idx, torch.ones_like(s_valid))
        self.failure_bin_success.view(-1).scatter_add_(0, idx, s_valid)


    def _init_camera_intrinsics(self):
        self.cfg.depth.H, self.cfg.depth.W = self.cfg.depth.original[1], self.cfg.depth.original[0]
        self.cfg.depth.fx = self.cfg.depth.W / (2 * np.tan(np.radians(self.cfg.depth.horizontal_fov) / 2))
        self.cfg.depth.fy = self.cfg.depth.H / (2 * np.tan(np.radians(self.cfg.depth.vertical_fov) / 2))
        self.cfg.depth.cx = self.cfg.depth.W // 2
        self.cfg.depth.cy = self.cfg.depth.H // 2

        self.fx_origin = torch.full((self.num_envs,), self.cfg.depth.fx, device=self.device)
        self.fy_origin = torch.full((self.num_envs,), self.cfg.depth.fy, device=self.device)
        self.cx_origin = torch.full((self.num_envs,), self.cfg.depth.cx, device=self.device)
        self.cy_origin = torch.full((self.num_envs,), self.cfg.depth.cy, device=self.device)
        if self.use_camera and self.depth_noise_generator is None:
            self.fx = self.fx_factors * self.cfg.depth.fx
            self.fy = self.fy_factors * self.cfg.depth.fy
            self.cx = self.cfg.depth.cx + self.cx_offset_factors * self.cfg.depth.cx
            self.cy = self.cfg.depth.cy + self.cy_offset_factors * self.cfg.depth.cy
        elif self.use_camera and self.depth_noise_generator is not None:
            self.fx = self.depth_noise_generator.fx_factors * self.cfg.depth.fx
            self.fy = self.depth_noise_generator.fy_factors * self.cfg.depth.fy
            self.cx = self.cfg.depth.cx + self.depth_noise_generator.cx_offset_factors * self.cfg.depth.cx
            self.cy = self.cfg.depth.cy + self.depth_noise_generator.cy_offset_factors * self.cfg.depth.cy
        else:
            self.fx = self.fx_origin
            self.fy = self.fy_origin
            self.cx = self.cx_origin
            self.cy = self.cy_origin

    def _update_camera_intrinsics(self):
        if self.use_camera and self.depth_noise_generator is not None:
            self.fx = self.depth_noise_generator.fx_factors * self.cfg.depth.fx
            self.fy = self.depth_noise_generator.fy_factors * self.cfg.depth.fy
            self.cx = self.cfg.depth.cx + self.depth_noise_generator.cx_offset_factors * self.cfg.depth.cx
            self.cy = self.cfg.depth.cy + self.depth_noise_generator.cy_offset_factors * self.cfg.depth.cy

    #----------------------------------------

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.terrain.cfg.horizontal_scale
        hf_params.row_scale = self.terrain.cfg.horizontal_scale
        hf_params.vertical_scale = self.terrain.cfg.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows
        hf_params.transform.p.x = -self.terrain.cfg.border_size
        hf_params.transform.p.y = -self.terrain.cfg.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_trimesh(self):
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        # """
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)
        self.edge_mask = torch.tensor(self.terrain.edge_mask).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def attach_camera(self, i, env_handle, actor_handle):
        if self.cfg.depth.use_camera_gym:
            if i == 0:
                self.camera_gym_indices = torch.zeros(1, dtype=torch.long, device=self.device, requires_grad=False)
                self.camera_gym_indices = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], self.cfg.depth.camera_gym_name)
            config = self.cfg.depth
            camera_props = gymapi.CameraProperties()
            camera_props.width = self.cfg.depth.original[0]
            camera_props.height = self.cfg.depth.original[1]
            camera_props.enable_tensors = True
            camera_horizontal_fov = self.cfg.depth.horizontal_fov
            camera_props.horizontal_fov = camera_horizontal_fov

            camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
            self.cam_handles.append(camera_handle)

            local_transform = gymapi.Transform()


            local_transform.p = gymapi.Vec3(0, 0, 0)
            local_transform.r = gymapi.Quat.from_euler_zyx(0, 0, 0)
            body_handle = self.gym.get_actor_rigid_body_handle(env_handle, actor_handle, self.camera_gym_indices)

            # gymapi.FOLLOW_TRANSFORM makes the camera attached to a rigid body follow its transformations (position and orientation)
            self.gym.attach_camera_to_body(camera_handle, env_handle, body_handle, local_transform, gymapi.FOLLOW_TRANSFORM)


    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            self.env_class = torch.zeros(self.num_envs, device=self.device, requires_grad=False)
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum: max_init_level = self.cfg.terrain.num_rows - 1
            self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), (self.num_envs/self.cfg.terrain.num_cols), rounding_mode='floor').to(torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
            self.terrain_class = torch.from_numpy(self.terrain.terrain_type).to(self.device).to(torch.float)
            self.env_class[:] = self.terrain_class[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        self.easy_terrain_command_ranges = class_to_dict(self.cfg.commands.easy_terrain_ranges)
        self.hard_terrain_command_ranges = class_to_dict(self.cfg.commands.hard_terrain_ranges)

        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.measured_heights[i].cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)

    def _draw_height_samples(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights or self.cfg.depth.use_camera_gym:
            return
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(0, 0, 1))
        i = self.lookat_id
        base_pos = (self.root_states[i, :3]).cpu().numpy()
        heights = self.measured_heights[i].cpu().numpy()
        height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
        for j in range(heights.shape[0]):
            x = height_points[j, 0] + base_pos[0]
            y = height_points[j, 1] + base_pos[1]
            z = heights[j] + 0.1
            sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)

    def _draw_pred_height_samples(self):
        if hasattr(self, 'pred_scan_height'):
            if not self.terrain.cfg.measure_heights or self.pred_scan_height is None:
                return
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
            i = self.lookat_id
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            pred_heights = (self.root_states[i, 2] - 0.5 - self.pred_scan_height[i]/self.obs_scales.height_measurements).cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(pred_heights.shape[0]), self.height_points[i]).cpu().numpy()
            for j in range(pred_heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = pred_heights[j] + 0.1
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)


    def _draw_edges(self):
        if hasattr(self, 'edge_mask'):
            half_range = int(1.0 // self.cfg.terrain.horizontal_scale)
            i = self.lookat_id
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            base_pos_x_id = int((base_pos[0] + self.cfg.terrain.border_size)// self.cfg.terrain.horizontal_scale)
            base_pos_y_id = int((base_pos[1] + self.cfg.terrain.border_size)// self.cfg.terrain.horizontal_scale)
            edge_geom = gymutil.WireframeSphereGeometry(0.02, 16, 16, None, color=(1, 0, 0))
            for i in range(base_pos_x_id - half_range, base_pos_x_id + half_range):
                for j in range(base_pos_y_id - half_range, base_pos_y_id + half_range):
                    if self.edge_mask[i, j]:
                        x = i * self.cfg.terrain.horizontal_scale - self.terrain.cfg.border_size
                        y = j * self.cfg.terrain.horizontal_scale - self.terrain.cfg.border_size
                        z = self.height_samples[i,j] * self.cfg.terrain.vertical_scale
                        pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                        gymutil.draw_lines(edge_geom, self.gym, self.viewer, self.envs[self.lookat_id], pose)

    def _init_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _init_base_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_base_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_base_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_base_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_base_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_base_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _get_heights(self, env_ids=None):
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
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (self.root_states[:, :3]).unsqueeze(1)


        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
