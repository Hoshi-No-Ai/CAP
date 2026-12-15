"""Go2W interfaces and physical randomization, retaining CAP vision/commands/learning."""
from legged_gym.envs.g1.g1_cap_config import G1CAPCfg, G1CAPCfgPPO


class Go2WCAPCfg(G1CAPCfg):
    class env(G1CAPCfg.env):
        num_actions = 16
        # Commands, angular velocity, projected gravity, positions, velocities and actions.
        num_one_step_observations = 57
        num_observations = num_one_step_observations * 6
        num_one_step_privileged_obs = 57 + 3 + 3 + 187
        num_privileged_obs = num_one_step_privileged_obs
        use_detailed_privileged_obs = False
        # Roll and pitch limits in radians.
        termination_roll_threshold = 1.5
        termination_pitch_threshold = 1.5
        # World-frame base z, only for pure gap (class 5); nominal platforms are z=0.
        termination_gap_base_z = -0.05

    class terrain(G1CAPCfg.terrain):
        parkour_gap_opening_range = (0.15, 0.90)
        parkour_step_height_range = (0.10, 0.80)
        # Keep the terrain IDs stable and allocate a quarter of the columns to steps.
        terrain_dict = dict(G1CAPCfg.terrain.terrain_dict, parkour_step_up=0.125,
                            parkour_step_down=0.125, parkour_hurdle=0.0,
                            mixed_precise=0.0, mixed_dynamic=0.0, mixed_steady=0.0)
        terrain_proportions = list(terrain_dict.values())

    class init_state(G1CAPCfg.init_state):
        pos = [0.0, 0.0, 0.5]
        default_joint_angles = {
            "FL_hip_joint": 0.0, "FR_hip_joint": 0.0,
            "RL_hip_joint": 0.0, "RR_hip_joint": 0.0,
            "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8,
            "RL_thigh_joint": 0.8, "RR_thigh_joint": 0.8,
            "FL_calf_joint": -1.5, "FR_calf_joint": -1.5,
            "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
            "FL_foot_joint": 0.0, "FR_foot_joint": 0.0,
            "RL_foot_joint": 0.0, "RR_foot_joint": 0.0,
        }
        default_stand_joint_angles = default_joint_angles.copy()

    class control(G1CAPCfg.control):
        control_type = "P"  # mixed controller: leg positions and wheel velocities
        stiffness = {"hip_joint": 40., "thigh_joint": 40., "calf_joint": 40., "foot_joint": 0.}
        damping = {"hip_joint": 1., "thigh_joint": 1., "calf_joint": 1., "foot_joint": 0.5}
        action_scale = 0.25
        vel_scale = 10.0
        urdf_limit_scale = 1.0
        decimation = 4

    class asset(G1CAPCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/go2w_30_unitree/urdf/go2w.urdf"
        name = "go2w"
        torso_body_name = "base"
        head_name = "Head"
        foot_name = "foot"
        foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        wheel_joint_names = ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"]
        hip_roll_joint_name = "hip_joint"
        hip_yaw_joint_name = "__no_go2w_hip_yaw__"
        waist_joint_name = "__no_go2w_waist__"
        arm_joint_name = []
        left_foot_sample_point_name = "__no_go2w_sole_samples_left__"
        right_foot_sample_point_name = "__no_go2w_sole_samples_right__"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        wheel_armature_add = 0.001
        collapse_fixed_joints = True
        replace_cylinder_with_capsule = False
        flip_visual_attachments = True
        self_collisions = 0

    class normalization(G1CAPCfg.normalization):
        clip_actions = 20.0  # Before conversion to position and velocity targets.

    class domain_rand(G1CAPCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.125, 1.5]
        randomize_base_mass = True
        added_mass_range = [0.0, 3.0]
        randomize_base_com = True
        added_com_range = [-0.05, 0.05]
        randomize_motor = True
        motor_strength_range = [0.8, 1.2]
        push_robots = True
        push_interval_s = 16
        max_push_vel_xy = 0.75
        # Disable CAP's additional/duplicate physical perturbations. Go2W hooks
        # implement mass/COM/motor/friction above, instead of CAP's reset samplers.
        randomize_payload_mass = False
        randomize_com_displacement = False
        randomize_body_displacement = False
        randomize_link_mass = False
        randomize_restitution = False
        randomize_kp = False
        randomize_kd = False
        random_motor_offset = False
        disturbance = False
        delay = True

    class depth(G1CAPCfg.depth):
        use_camera = True
        use_camera_target = True
        camera_name = "cam_body_link"
        # Virtual optical camera relative to the base frame.
        position = [0.31, 0.0, 0.09]
        angle = [8.0, 12.0]  # sampled pitch-down installation angle in degrees
        target_pitch = 10.0  # nominal pitch-down angle for stabilized supervision
        randomize_camera_position = True
        camera_position_radius = 0.002
        resample_camera_position_on_reset = True
        fix_camera_rotation = False
        fix_camera_target_rotation = True

    class rewards(G1CAPCfg.rewards):
        base_height_target = 0.42
        foot_height = 0.086  # Go2W wheel collision radius; converts wheel centers to support height.
        stumble_disabled_terrain_ids = (5, 6, 7)  # CAP pure gap and both step directions.
        edge_disabled_terrain_ids = (2, 3, 6, 7, 9, 10, 11, 12)  # CAP steps and all pure stairs.
        orientation_disabled_terrain_ids = (2, 3, 5, 6, 7, 9, 10, 11, 12)

        class scales(G1CAPCfg.rewards.scales):
            feet_lateral_distance = 0.0
            feet_ground_parallel = 0.0
            stand_orientation = 0.0
            hip_dof_error = 0.0
            feet_air_time = 0.0
            collision = -5.0
            collision_crawl = 0.0
            dof_acc = -2.5e-7  # Legs only; the four wheels are accounted for separately.
            wheel_acc = -2.5e-7
            dof_vel = -1.e-5  # Legs only.
            torques = -2.e-4  # All 16 motors.


class Go2WCAPCfgPPO(G1CAPCfgPPO):
    class policy(G1CAPCfgPPO.policy):
        obs_dim = 57
        priv_obs_dim = 63
        height_dim = 187
        init_noise_std = 1.0

    class runner(G1CAPCfgPPO.runner):
        experiment_name = "cap_go2w"
        run_name = "go2w"
        # Wheel velocities have no meaningful position range for scaling a floor.
        min_normalized_std = None
