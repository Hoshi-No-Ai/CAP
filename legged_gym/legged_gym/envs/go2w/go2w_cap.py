"""Go2W model/control/proprioception adapter with CAP's lifecycle and learning APIs."""
import numpy as np
import torch
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_from_euler_xyz, quat_mul, quat_rotate, torch_rand_float

from legged_gym.envs.base.humanoid import Humanoid
from legged_gym.utils.transform_utils import euler_from_quaternion, euler_zyx_to_quaternion


class Go2WCAP(Humanoid):
    @staticmethod
    def _camera_local_quaternions(pitch_degrees):
        """CV (right, down, forward) camera -> Go2W (forward, left, up) base."""
        zeros = torch.zeros_like(pitch_degrees)
        pitch = quat_from_euler_xyz(zeros, torch.deg2rad(pitch_degrees), zeros)
        optical = torch.tensor([-.5, .5, -.5, .5], device=pitch.device,
                               dtype=pitch.dtype).expand_as(pitch)
        return quat_mul(pitch, optical)

    def _init_buffers(self):
        cfg = self.cfg.depth
        self.camera_mount_pitch = torch.empty(self.num_envs, device=self.device).uniform_(*cfg.angle)
        self.camera_local_quats = self._camera_local_quaternions(self.camera_mount_pitch)
        nominal = torch.full((self.num_envs,), cfg.target_pitch, device=self.device)
        self.camera_nominal_quats = self._camera_local_quaternions(nominal)
        self.camera_nominal_rpy = torch.stack(euler_from_quaternion(self.camera_nominal_quats), dim=-1)
        self.camera_local_positions = torch.empty(self.num_envs, 3, device=self.device)
        self._resample_camera_mount_positions(torch.arange(self.num_envs, device=self.device))
        super()._init_buffers()
        # These parameters describe the properties already assigned to actors.
        # Humanoid initializes its own bookkeeping after actor creation.
        self.payload = self._creation_body_params[:, :1].clone()
        self.body_displacement = self._creation_body_params[:, 1:].clone()
        self.friction_coeffs = self._creation_friction.to(self.device).clone()
        low, high = self.cfg.domain_rand.motor_strength_range
        self.motor_strength = (high - low) * torch.rand(
            2, self.num_envs, self.num_actions, device=self.device) + low
        self.Kp_factors, self.Kd_factors = self.motor_strength[0], self.motor_strength[1]

    def _resample_camera_mount_positions(self, env_ids):
        if env_ids.numel() == 0:
            return
        cfg = self.cfg.depth
        base = torch.tensor(cfg.position, dtype=torch.float32, device=self.device)
        self.camera_local_positions[env_ids] = base
        if cfg.randomize_camera_position and cfg.camera_position_radius > 0:
            direction = torch.randn(len(env_ids), 3, device=self.device)
            direction /= direction.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            radius = torch.rand(len(env_ids), 1, device=self.device).pow(1. / 3.) * cfg.camera_position_radius
            self.camera_local_positions[env_ids] += direction * radius

    def _update_camera_poses(self, apply_noise=True):
        body_quat = self.root_states[:, 3:7]
        self.camera_pos = self.root_states[:, :3] + quat_rotate(body_quat, self.camera_local_positions)
        self.camera_quat = quat_mul(body_quat, self.camera_local_quats)
        self.camera_pos_fixed = self.camera_pos.clone()
        self.camera_quat_fixed = self.camera_quat.clone()
        self.camera_pos_target = self.camera_pos.clone()
        self.camera_quat_target = self.camera_quat.clone()
        if apply_noise and self.use_camera:
            source = self.depth_noise_generator if self.depth_noise_generator is not None else self
            self.camera_pos = self.camera_pos + source.camera_pos_offset
            self.camera_quat = quat_mul(source.camera_quat_offset, self.camera_quat)

    def _stabilize_camera_quaternion(self, camera_quat):
        # Keep CAP's current-camera-yaw convention; replace only nominal roll/pitch.
        _, _, yaw = euler_from_quaternion(camera_quat)
        return euler_zyx_to_quaternion(torch.stack(
            (self.camera_nominal_rpy[:, 0], self.camera_nominal_rpy[:, 1], yaw), dim=-1))

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if len(env_ids) == 0:
            return
        if self.cfg.depth.resample_camera_position_on_reset:
            self._resample_camera_mount_positions(env_ids)
        # Rendering follows reset in CAP's loop: derive both views from the new root pose.
        self._update_camera_poses()

    def _create_envs(self):
        self._creation_body_params = torch.zeros(self.num_envs, 4, device=self.device)
        super()._create_envs()
        if self.num_dof != 16 or set(self.dof_names) != set(self.cfg.init_state.default_joint_angles):
            raise ValueError("Go2W requires the configured 16 named actuated joints")
        self.wheel_indices = torch.tensor(
            [self.dof_names.index(name) for name in self.cfg.asset.wheel_joint_names],
            device=self.device, dtype=torch.long)
        wheel_set = set(self.wheel_indices.tolist())
        self.leg_indices = torch.tensor([i for i in range(self.num_dof) if i not in wheel_set],
                                        device=self.device, dtype=torch.long)
        if len(self.feet_indices) != 4 or torch.any(self.feet_indices < 0) or self.camera_indices < 0:
            raise ValueError("Go2W must resolve all four wheel bodies and its camera body")
        if self.left_foot_sample_points_indices.numel() or self.right_foot_sample_points_indices.numel():
            raise ValueError("Go2W must not load the G1 sole sampling links")

    def _process_rigid_body_props(self, props, env_id):
        cfg = self.cfg.domain_rand
        mass = np.random.uniform(*cfg.added_mass_range, size=(1,)) if cfg.randomize_base_mass else np.zeros(1)
        com = np.random.uniform(*cfg.added_com_range, size=(3,)) if cfg.randomize_base_com else np.zeros(3)
        props[self.torso_body_index].mass += float(mass[0])
        props[self.torso_body_index].com += gymapi.Vec3(*com)
        self._creation_body_params[env_id] = torch.tensor(
            np.concatenate((mass, com)), dtype=torch.float32, device=self.device)
        return props

    def _process_rigid_shape_props(self, props, env_id):
        if env_id == 0:
            if self.cfg.domain_rand.randomize_friction:
                bucket_ids = torch.randint(0, 64, (self.num_envs, 1))
                low, high = self.cfg.domain_rand.friction_range
                buckets = torch_rand_float(low, high, (64, 1), device='cpu')
                self._creation_friction = buckets[bucket_ids].squeeze(-1)
            else:
                self._creation_friction = torch.full((self.num_envs, 1), float(props[0].friction))
        if self.cfg.domain_rand.randomize_friction:
            for shape in props:
                shape.friction = float(self._creation_friction[env_id].item())
        return props

    def refresh_actor_rigid_shape_props(self, env_ids):
        # Friction is sampled once per actor at creation.
        return

    def _compute_torques(self, actions):
        if self.cfg.control.control_type != "P":
            raise ValueError("Go2W CAP currently supports the leg-PD/wheel-velocity mixed controller")
        dof_err = self.default_dof_pos - self.dof_pos
        if self.cfg.domain_rand.random_motor_offset:
            dof_err = dof_err + self.motor_offsets
        dof_err[:, self.wheel_indices] = 0.0
        actions_scaled = actions * self.cfg.control.action_scale
        actions_scaled[:, self.wheel_indices] = 0.0
        vel_ref = torch.zeros_like(actions)
        vel_ref[:, self.wheel_indices] = actions[:, self.wheel_indices] * self.cfg.control.vel_scale
        self.joint_pos_target = self.default_dof_pos + actions_scaled
        if self.cfg.domain_rand.random_motor_offset:
            self.joint_pos_target[:, self.leg_indices] += self.motor_offsets[:, self.leg_indices]
        kp_factor = self.motor_strength[0] if self.cfg.domain_rand.randomize_motor else 1.0
        kd_factor = self.motor_strength[1] if self.cfg.domain_rand.randomize_motor else 1.0
        torques = (kp_factor * self.p_gains * (actions_scaled + dof_err)
                   + kd_factor * self.d_gains * (vel_ref - self.dof_vel))
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _process_dof_props(self, props, env_id):
        if env_id == 0:
            limit_scale = float(self.cfg.control.urdf_limit_scale)
            if limit_scale <= 0:
                raise ValueError("urdf_limit_scale must be positive")
            props["velocity"] *= limit_scale
            props["effort"] *= limit_scale
            if "armature" in props.dtype.names:
                for name in self.cfg.asset.wheel_joint_names:
                    props["armature"][self.dof_names.index(name)] += self.cfg.asset.wheel_armature_add
        return super()._process_dof_props(props, env_id)

    def _reset_dofs(self, env_ids):
        # Multiplicative reset keeps the wheel positions at zero.
        factors = torch.empty(len(env_ids), self.num_dof, device=self.device).uniform_(.75, 1.25)
        self.dof_pos[env_ids] = self.default_dof_pos * factors
        self.dof_vel[env_ids] = 0.0
        ids = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state),
                                             gymtorch.unwrap_tensor(ids), len(ids))

    def _zero_wheel_position_slots(self, observations, one_step_width):
        steps = observations.shape[1] // one_step_width
        observations.reshape(observations.shape[0], steps, one_step_width)[
            :, :, 9 + self.wheel_indices] = 0.0
        return observations

    def compute_observations(self):
        super().compute_observations()
        self._zero_wheel_position_slots(self.obs_buf, self.num_one_step_obs)
        self._zero_wheel_position_slots(self.privileged_obs_buf, self.num_one_step_privileged_obs)

    def compute_termination_observations(self, env_ids):
        observations = super().compute_termination_observations(env_ids)
        return self._zero_wheel_position_slots(observations, self.num_one_step_privileged_obs)

    def _get_noise_scale_vec(self, cfg):
        noise = super()._get_noise_scale_vec(cfg)
        noise[9 + self.wheel_indices] = 0.0
        return noise

    def _reward_dof_acc(self):
        acceleration = (self.last_dof_vel[:, self.leg_indices] - self.dof_vel[:, self.leg_indices]) / self.dt
        return torch.sum(torch.square(acceleration), dim=1)

    def _reward_wheel_acc(self):
        acceleration = (self.last_dof_vel[:, self.wheel_indices] - self.dof_vel[:, self.wheel_indices]) / self.dt
        return torch.sum(torch.square(acceleration), dim=1)

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.dof_vel[:, self.leg_indices]), dim=1)

    def _reward_stand_dof_error(self):
        error = self.dof_pos[:, self.leg_indices] - self.default_stand_dof_pos[:, self.leg_indices]
        reward = torch.sum(torch.square(error), dim=1)
        return torch.where(torch.norm(self.commands[:, :2], dim=1) < 0.2, reward, torch.zeros_like(reward))

    def _reward_terrain_mask(self, terrain_ids):
        mask = torch.zeros_like(self.env_class, dtype=torch.bool)
        for terrain_id in terrain_ids:
            mask |= self.env_class == terrain_id
        return mask

    def _reward_feet_stumble(self):
        reward = super()._reward_feet_stumble()
        return reward & ~self._reward_terrain_mask(self.cfg.rewards.stumble_disabled_terrain_ids)

    def _reward_orientation(self):
        reward = super()._reward_orientation()
        return reward.masked_fill(self._reward_terrain_mask(self.cfg.rewards.orientation_disabled_terrain_ids), 0)

    def _reward_feet_edge(self):
        reward = super()._reward_feet_edge()
        return reward.masked_fill(self._reward_terrain_mask(self.cfg.rewards.edge_disabled_terrain_ids), 0)

    def _get_feet_sample_heights(self, env_ids=None):
        # Empty compatibility tensors avoid all G1 sole height-field queries.
        empty = torch.empty(self.num_envs, 0, device=self.device)
        return empty, empty.clone()
