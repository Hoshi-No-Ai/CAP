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

from legged_gym.envs.base.humanoid_config import HumanoidCfg, HumanoidCfgPPO

class G1CAPCfg( HumanoidCfg ):
    class env( HumanoidCfg.env ):
        num_sample_envs = 512
        if_use_obs_history = False
        use_detailed_privileged_obs = False
        num_actor_obs_steps = 1
        num_one_step_privileged_obs = 45 + 3 + 3 + 187  # additional: base_lin_vel, external_forces, scan_dots
        num_privileged_obs = num_one_step_privileged_obs * 1 # if not None a priviledge_obs_buf will be returned by step() (critic obs for assymetric training). None is returned otherwise

    class depth( HumanoidCfg.depth ):
        use_camera = True
        fix_camera_rotation = False


        use_camera_target = True
        fix_camera_target_rotation = True


        camera_name = "d435_link"

        # Camera pose randomization ranges.
        position_random = [0.02, 0.02, 0.02] # x,y,z
        angle_random = [1, 2, 1] # roll, pitch, yaw

        update_interval = 5 # the update frequency of policy is 50Hz, the update frequency of the depth camera is 10Hz

        original = (80, 60) # (72, 48)
        resized = (64, 48)


        horizontal_fov = 87
        vertical_fov = 58

        near_clip = 0
        far_clip = 2

        use_camera_gym = False
        camera_gym_name = "d435_gym_link"

        randomize_camera_intrinsics = True
        fx_range = [0.9, 1.15]
        fy_range = [0.85, 1.1]
        cx_offset_range = [-0.05, 0.05]
        cy_offset_range = [-0.05, 0.05]

        if_add_noise = True
        guass_noise_std = 0.05
        salt_nosie_prob = 0.01
        pepper_noise_prob = 0.01

        use_depth_noise_generator = True
        use_privileged_depth_noise_parameters = False # NOTE: Needs to be synchronized with num_one_step_privileged_obs.
        class noise:
            use_depth_noise_curriculum = True
            noise_type_probs = [0.5, 0.3, 0.2]

            # Toggle individual noise effects
            enable_gaussian_noise = True
            enable_salt_pepper_noise = True
            enable_full_failure = True
            enable_block_mask = True
            enable_edge_occlusion = True
            enable_distance_dropout = False

            # Adaptive per-env noise curriculum (overrides iteration-based when enabled)
            use_adaptive_noise_curriculum = True  # set True to enable
            max_noise_level = 10
            max_init_noise_level = 0
            noise_curriculum_up_threshold = 0.8
            noise_curriculum_down_threshold = 0.3
            guass_noise_std_pe_nominal = [0.005, 0.025]
            guass_noise_std_ps_nominal = [0.01, 0.05]
            guass_noise_std_pe_offset = [0.05, 0.4]
            guass_noise_std_ps_offset = [0.05, 0.4]
            guass_noise_std_pe_noisy = [0.05, 0.4]
            guass_noise_std_ps_noisy = [0.05, 0.4]
            guass_noise_curriculum_degree_nominal = 0.0001 # 16096 steps
            guass_noise_curriculum_degree_offset = 0.00005 # 41590 steps
            guass_noise_curriculum_degree_noisy = 0.00005 # 41590 steps

            # salt pepper noise params
            # NOTE: salt_noise_prob_pe and pepper_noise_prob_pe not work
            salt_pepper_noise_prob_pe_nominal = [0.0, 0.0]
            salt_pepper_noise_prob_ps_nominal = [0.01, 0.02]
            salt_pepper_noise_prob_pe_offset = [0.0, 0.0]
            salt_pepper_noise_prob_ps_offset = [0.1, 0.6]
            salt_pepper_noise_prob_pe_noisy = [0.0, 0.0]
            salt_pepper_noise_prob_ps_noisy = [0.1, 0.6]
            salt_pepper_noise_curriculum_degree_nominal = 0.00005 # 16096 steps
            salt_pepper_noise_curriculum_degree_offset = 0.00005 # 41590 steps
            salt_pepper_noise_curriculum_degree_noisy = 0.00005 # 41590 steps

            # full failure params
            full_failure_time_ratio_nominal = [0.0, 0.0]
            full_failure_time_ratio_offset = [0.05, 0.4]
            full_failure_time_ratio_noisy = [0.2, 1.0]
            full_failure_curriculum_degree_nominal = 0.00005 # 16096 steps
            full_failure_curriculum_degree_offset = 0.00005 # 41590 steps
            full_failure_curriculum_degree_noisy = 0.00005 # 41590 steps

            # mask noise params
            # NOTE: mask_noise_prob_pe not work
            max_mask_num = 6
            max_mask_size_nominal = [10, 15]
            mask_noise_prob_pe_nominal = [0.0, 0.0]
            mask_noise_prob_ps_nominal = [0.05, 0.1]
            max_mask_size_offset = [20, 30]
            mask_noise_prob_pe_offset = [0.0, 0.0]
            mask_noise_prob_ps_offset = [0.15, 0.3]
            max_mask_size_noisy = [20, 30]
            mask_noise_prob_pe_noisy = [0.0, 0.0]
            mask_noise_prob_ps_noisy = [0.15, 0.3]
            mask_noise_curriculum_degree_nominal = 0.00005 # 16096 steps
            mask_noise_curriculum_degree_offset = 0.00005 # 41590 steps
            mask_noise_curriculum_degree_noisy = 0.00005 # 41590 steps

            # --- Edge occlusion params ---
            edge_occlusion_prob_nominal = [0.01, 0.05]
            edge_occlusion_prob_offset = [0.05, 0.3]
            edge_occlusion_prob_noisy = [0.15, 0.4]
            edge_occlusion_depth_ratio_nominal = [0.05, 0.15]
            edge_occlusion_depth_ratio_offset = [0.15, 0.6]
            edge_occlusion_depth_ratio_noisy = [0.25, 0.75]
            edge_occlusion_curriculum_degree_nominal = 0.00005
            edge_occlusion_curriculum_degree_offset = 0.00005
            edge_occlusion_curriculum_degree_noisy = 0.00005
            edge_occlusion_persist_steps_nominal = [5, 15]
            edge_occlusion_persist_steps_offset = [15, 40]
            edge_occlusion_persist_steps_noisy = [20, 50]
            edge_occlusion_persistent_ratio = 0.5

            # --- Distance-dependent dropout params (D435i) ---
            distance_dropout_prob_nominal = [0.01, 0.03]
            distance_dropout_prob_offset = [0.03, 0.10]
            distance_dropout_prob_noisy = [0.08, 0.25]
            distance_dropout_range_ratio_nominal = [0.8, 1.0]
            distance_dropout_range_ratio_offset = [0.6, 0.85]
            distance_dropout_range_ratio_noisy = [0.4, 0.8]
            distance_dropout_sharpness = 8.0
            distance_dropout_curriculum_degree_nominal = 0.00005
            distance_dropout_curriculum_degree_offset = 0.00005
            distance_dropout_curriculum_degree_noisy = 0.00005

            # camera offset noise params
            camera_pos_offset_range_nominal = [0.02, 0.02, 0.02]
            camera_rpy_offset_range_nominal = [1, 2, 1] # degree
            camera_pos_offset_range_offset = [0.02, 0.02, 0.02]
            camera_rpy_offset_range_offset = [1, 2, 1]
            camera_pos_offset_range_noisy = [0.02, 0.02, 0.02]
            camera_rpy_offset_range_noisy = [1, 2, 1]

            fx_range_nominal = [0.9, 1.15]
            fy_range_nominal = [0.85, 1.1]
            cx_offset_range_nominal = [-0.05, 0.05]
            cy_offset_range_nominal = [-0.05, 0.05]
            fx_range_offset = [0.9, 1.15]
            fy_range_offset = [0.85, 1.1]
            cx_offset_range_offset = [-0.05, 0.05]
            cy_offset_range_offset = [-0.05, 0.05]
            fx_range_noisy = [0.9, 1.15]
            fy_range_noisy = [0.85, 1.1]
            cx_offset_range_noisy = [-0.05, 0.05]
            cy_offset_range_noisy = [-0.05, 0.05]

    class init_state( HumanoidCfg.init_state ):
        pos = [0.0, 0.0, 0.8] # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0
           'left_hip_yaw_joint' : 0.,
           'left_hip_roll_joint' : 0.,
           'left_hip_pitch_joint' : -0.1,
           'left_knee_joint' : 0.3,
           'left_ankle_pitch_joint' : -0.2,
           'left_ankle_roll_joint' : 0.,

           'right_hip_yaw_joint' : 0.,
           'right_hip_roll_joint' : 0.,
           'right_hip_pitch_joint' : -0.1,
           'right_knee_joint' : 0.3,
           'right_ankle_pitch_joint': -0.2,
           'right_ankle_roll_joint' : 0.,
        }
        default_stand_joint_angles = {
            'left_hip_yaw_joint' : 0.,
            'left_hip_roll_joint' : 0.,
            'left_hip_pitch_joint' : -0.312,
            'left_knee_joint' : 0.669,
            'left_ankle_pitch_joint' : -0.33,
            'left_ankle_roll_joint' : 0.,
            'right_hip_yaw_joint' : 0.,
            'right_hip_roll_joint' : 0.,
            'right_hip_pitch_joint' : -0.312,
            'right_knee_joint' : 0.669,
            'right_ankle_pitch_joint': -0.33,
            'right_ankle_roll_joint' : 0.,
        }

    class control( HumanoidCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'hip_yaw': 100,
                     'hip_roll': 100,
                     'hip_pitch': 100,
                     'knee': 150,
                     'ankle': 40,
                     }  # [N*m/rad]
        damping = {  'hip_yaw': 2,
                     'hip_roll': 2,
                     'hip_pitch': 2,
                     'knee': 4,
                     'ankle': 2,
                     }  # [N*m/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        hip_reduction = 1.0

    class commands( HumanoidCfg.commands ):
            curriculum = False
            max_easy_terrain_curriculum = 1.0
            max_hard_terrain_curriculum = 1.0
            num_commands = 4 # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
            resampling_time = 10. # time before command are changed[s]
            heading_command = True # if true: compute ang vel command from heading error
            class easy_terrain_ranges( HumanoidCfg.commands.easy_terrain_ranges):
                lin_vel_x = [0.0, 1.0] # min max [m/s]
                lin_vel_y = [0.0, 0.0]   # min max [m/s]
                ang_vel_yaw = [-1, 1]    # min max [rad/s]
                heading = [-1.6, 1.6]
            class hard_terrain_ranges( HumanoidCfg.commands.hard_terrain_ranges):
                lin_vel_x = [0.3, 1.0] # min max [m/s]
                lin_vel_y = [0.0, 0.0]   # min max [m/s]
                ang_vel_yaw = [0.0, 0.0]    # min max [rad/s]
                heading = [0.0, 0.0]

    class asset( HumanoidCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/g1/g1_12dof/g1_12dof_rev_1_0_modify_collision.urdf'
        name = "g1"
        torso_body_name = "pelvis"
        head_name = "head"
        foot_name = "ankle_roll"
        hip_roll_joint_name = "hip_roll"
        hip_yaw_joint_name = "hip_yaw"
        penalize_contacts_on = ["hip", "knee"]
        terminate_after_contacts_on = ["pelvis"]
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments = False # Some .obj meshes must be flipped from y-up to z-up

    class rewards( HumanoidCfg.rewards ):
        class scales:
            tracking_lin_vel = 2.0 # for low speed
            tracking_global_lin_vel = 2.0 # for high speed
            tracking_yaw = 2.0
            tracking_global_lin_vel_perpendicular = -2.0
            lin_vel_z = -1.0 # -2.0
            ang_vel_xy = -0.05
            orientation = -2.0 # -1.0
            base_height = -12.0 # -15.0

            feet_stumble = -1.0
            collision = -15.0 # 0.0
            feet_lateral_distance = 0.1 # 0.8
            feet_air_time = 1.0
            feet_ground_parallel = -0.02
            feet_edge = -1.0
            collision_crawl = -10.0


            hip_dof_error = -0.5
            stand_dof_error = -0.2
            stand_orientation = -3.0

            dof_acc = -2.5e-7
            dof_vel = -5.0e-4
            torques = -1.0e-5
            action_rate = -0.3 # -0.01
            dof_pos_limits = -2.0
            dof_vel_limits = -1.0
            torque_limits = -1.0

        only_positive_rewards = False # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 0.9 # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 0.72 # 0.75
        max_contact_force = 600. # forces above this value are penalized

        foot_height = 0.035
        min_feet_dist = 0.18
        max_feet_dist = 0.24 # 0.30
        max_foot_sample_heights = 0.4

class G1CAPCfgPPO( HumanoidCfgPPO ):
    class policy(HumanoidCfgPPO.policy):
        use_proprioceptive_vae = True
        wm_feature_mode = "deter" # "deter" or "stoch" or "both"
        history_encoder_hidden_dims = [256, 128]
        wm_encoder_hidden_dims = [64, 64]
        priv_obs_encoder_hidden_dims = [256, 128]
        height_encoder_hidden_dims = [64, 64]
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [512, 256, 128]
        history_latent_dim = 32 + 3
        wm_latent_dim = 32
        priv_obs_dim = 51
        priv_latent_dim = 64
        height_latent_dim = 32
        vae_latent_dim = 16
        use_wm_entropy = False
        wm_entropy_mode = "concat"  # "concat" or "scale"
        wm_entropy_scale_k = 5.0
        wm_entropy_scale_threshold = 0.5
    class algorithm( HumanoidCfgPPO.algorithm ):
        num_learning_epochs = 5
        num_mini_batches = 4
        entropy_coef = 0.01
        nan_check = False
        vel_predict_coef = 1.0
    class runner( HumanoidCfgPPO.runner ):
        max_iterations = 50000
        num_steps_per_env = 24

        save_interval = 500
        print_interval = 20
        # Length of the proprio trajectory buffer fed into the actor's
        history_length = 5
        # Frozen WM dropout (runner-side, not network-side)
        # Probability of dropping wm_feature for an env (target value after warmup)
        wm_feature_dropout_prob = 0.2
        # Linear warmup: dropout ramps from 0 → wm_feature_dropout_prob over [start, end] iterations
        wm_dropout_warmup_start = 10000
        wm_dropout_warmup_end = 30000
        # Mixed corruption ratios for dropped envs [zero, noise, shuffle] (must sum to 1.0)
        wm_dropout_corruption_ratios = [0.34, 0.33, 0.33]
        # Gaussian noise std for "noise" corruption mode (relative to per-dim std of wm_feature)
        wm_dropout_noise_std = 1.0

        run_name = 'cap'

        experiment_name = 'cap_g1'

        # Per-joint lower bounds for normalized action standard deviations.
        min_normalized_std = [0.01] * 12


class G1CAPNominalCfg(G1CAPCfg):
    class depth(G1CAPCfg.depth):
        class noise(G1CAPCfg.depth.noise):
            noise_type_probs = [1.0, 0.0, 0.0]


class G1CAPNominalCfgPPO(G1CAPCfgPPO):
    class runner(G1CAPCfgPPO.runner):
        experiment_name = "cap_g1_nominal"
