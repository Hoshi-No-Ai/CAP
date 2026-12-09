import torch

from isaacgym.torch_utils import *
from legged_gym.utils.transform_utils import *
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg

class DepthNoiseGenerator:
    class NoiseType:
        NOMINAL = 0
        OFFSET = 1
        NOISY = 2

    def __init__(self, cfg: LeggedRobotCfg.depth, terrain_class, max_episode_length, device):
        self.cfg = cfg.noise
        self.num_envs = terrain_class.shape[0]
        self.terrain_class = terrain_class
        self.max_episode_length = max_episode_length
        self.device = device

        self.use_noise_curriculum = self.cfg.use_depth_noise_curriculum
        self.near_clip = cfg.near_clip
        self.far_clip = cfg.far_clip

        # Per-noise-type enable flags
        self.enable_gaussian_noise = getattr(self.cfg, 'enable_gaussian_noise', True)
        self.enable_salt_pepper_noise = getattr(self.cfg, 'enable_salt_pepper_noise', True)
        self.enable_full_failure = getattr(self.cfg, 'enable_full_failure', True)
        self.enable_block_mask = getattr(self.cfg, 'enable_block_mask', True)
        self.enable_edge_occlusion = getattr(self.cfg, 'enable_edge_occlusion', True)
        self.enable_distance_dropout = getattr(self.cfg, 'enable_distance_dropout', True)

        self.noise_type_probs = torch.tensor(
            self.cfg.noise_type_probs,
            device=device,
            dtype=torch.float32
        )

        self.max_mask_num = self.cfg.max_mask_num

        self.noise_type = torch.zeros(self.num_envs, dtype=torch.int32, device=device)
        self._define_noise_type_params()
        self._init_noise_parameters()

    def _define_noise_type_params(self):
        # guass noise params: (per_episode_std, per_step_std)
        self.guass_params = {
            self.NoiseType.NOMINAL: {
                "per_episode_std": self.cfg.guass_noise_std_pe_nominal[0],
                "per_step_std": self.cfg.guass_noise_std_ps_nominal[0],
                "curriculum_degree": self.cfg.guass_noise_curriculum_degree_nominal,
            },
            self.NoiseType.OFFSET: {
                "per_episode_std": self.cfg.guass_noise_std_pe_offset[0],
                "per_step_std": self.cfg.guass_noise_std_ps_offset[0],
                "curriculum_degree": self.cfg.guass_noise_curriculum_degree_offset,
            },
            self.NoiseType.NOISY: {
                "per_episode_std": self.cfg.guass_noise_std_pe_noisy[0],
                "per_step_std": self.cfg.guass_noise_std_ps_noisy[0],
                "curriculum_degree": self.cfg.guass_noise_curriculum_degree_noisy,
            }
        }
        self.guass_param_bounds = {
            self.NoiseType.NOMINAL: {
                "per_episode_std": self.cfg.guass_noise_std_pe_nominal,
                "per_step_std": self.cfg.guass_noise_std_ps_nominal,
            },
            self.NoiseType.OFFSET: {
                "per_episode_std": self.cfg.guass_noise_std_pe_offset,
                "per_step_std": self.cfg.guass_noise_std_ps_offset,
            },
            self.NoiseType.NOISY: {
                "per_episode_std": self.cfg.guass_noise_std_pe_noisy,
                "per_step_std": self.cfg.guass_noise_std_ps_noisy,
            }
        }

        # salt pepper noise params: (salt_episode_prob, salt_step_prob, pepper_episode_prob, pepper_step_prob)
        self.salt_pepper_params = {
            self.NoiseType.NOMINAL: {
                "salt_pepper_episode_prob": self.cfg.salt_pepper_noise_prob_pe_nominal[0],
                "salt_pepper_step_prob": self.cfg.salt_pepper_noise_prob_ps_nominal[0],
                "curriculum_degree": self.cfg.salt_pepper_noise_curriculum_degree_nominal,
            },
            self.NoiseType.OFFSET: {
                "salt_pepper_episode_prob": self.cfg.salt_pepper_noise_prob_pe_offset[0],
                "salt_pepper_step_prob": self.cfg.salt_pepper_noise_prob_ps_offset[0],
                "curriculum_degree": self.cfg.salt_pepper_noise_curriculum_degree_offset,
            },
            self.NoiseType.NOISY: {
                "salt_pepper_episode_prob": self.cfg.salt_pepper_noise_prob_pe_noisy[0],
                "salt_pepper_step_prob": self.cfg.salt_pepper_noise_prob_ps_noisy[0],
                "curriculum_degree": self.cfg.salt_pepper_noise_curriculum_degree_noisy,
            }
        }
        self.salt_pepper_param_bounds = {
            self.NoiseType.NOMINAL: {
                "salt_pepper_episode_prob": self.cfg.salt_pepper_noise_prob_pe_nominal,
                "salt_pepper_step_prob": self.cfg.salt_pepper_noise_prob_ps_nominal,
            },
            self.NoiseType.OFFSET: {
                "salt_pepper_episode_prob": self.cfg.salt_pepper_noise_prob_pe_offset,
                "salt_pepper_step_prob": self.cfg.salt_pepper_noise_prob_ps_offset,
            },
            self.NoiseType.NOISY: {
                "salt_pepper_episode_prob": self.cfg.salt_pepper_noise_prob_pe_noisy,
                "salt_pepper_step_prob": self.cfg.salt_pepper_noise_prob_ps_noisy,
            }
        }

        # full failure params: (full_failure_time_ratio)
        self.full_failure_params = {
            self.NoiseType.NOMINAL: {
                "full_failure_time_ratio": self.cfg.full_failure_time_ratio_nominal[0],
                "curriculum_degree": self.cfg.full_failure_curriculum_degree_nominal,
            },
            self.NoiseType.OFFSET: {
                "full_failure_time_ratio": self.cfg.full_failure_time_ratio_offset[0],
                "curriculum_degree": self.cfg.full_failure_curriculum_degree_offset,
            },
            self.NoiseType.NOISY: {
                "full_failure_time_ratio": self.cfg.full_failure_time_ratio_noisy[0],
                "curriculum_degree": self.cfg.full_failure_curriculum_degree_noisy,
            }
        }
        self.full_failure_param_bounds = {
            self.NoiseType.NOMINAL: {
                "full_failure_time_ratio": self.cfg.full_failure_time_ratio_nominal,
            },
            self.NoiseType.OFFSET: {
                "full_failure_time_ratio": self.cfg.full_failure_time_ratio_offset,
            },
            self.NoiseType.NOISY: {
                "full_failure_time_ratio": self.cfg.full_failure_time_ratio_noisy,
            }
        }

        self.mask_params = {
            self.NoiseType.NOMINAL: {
                "max_mask_size": self.cfg.max_mask_size_nominal[0],
                "mask_episode_prob": self.cfg.mask_noise_prob_pe_nominal[0],
                "mask_step_prob": self.cfg.mask_noise_prob_ps_nominal[0],
                "curriculum_degree": self.cfg.mask_noise_curriculum_degree_nominal,
            },
            self.NoiseType.OFFSET: {
                "max_mask_size": self.cfg.max_mask_size_offset[0],
                "mask_episode_prob": self.cfg.mask_noise_prob_pe_offset[0],
                "mask_step_prob": self.cfg.mask_noise_prob_ps_offset[0],
                "curriculum_degree": self.cfg.mask_noise_curriculum_degree_offset,
            },
            self.NoiseType.NOISY: {
                "max_mask_size": self.cfg.max_mask_size_noisy[0],
                "mask_episode_prob": self.cfg.mask_noise_prob_pe_noisy[0],
                "mask_step_prob": self.cfg.mask_noise_prob_ps_noisy[0],
                "curriculum_degree": self.cfg.mask_noise_curriculum_degree_noisy,
            }
        }
        self.mask_param_bounds = {
            self.NoiseType.NOMINAL: {
                "mask_episode_prob": self.cfg.mask_noise_prob_pe_nominal,
                "mask_step_prob": self.cfg.mask_noise_prob_ps_nominal,
            },
            self.NoiseType.OFFSET: {
                "mask_episode_prob": self.cfg.mask_noise_prob_pe_offset,
                "mask_step_prob": self.cfg.mask_noise_prob_ps_offset,
            },
            self.NoiseType.NOISY: {
                "mask_episode_prob": self.cfg.mask_noise_prob_pe_noisy,
                "mask_step_prob": self.cfg.mask_noise_prob_ps_noisy,
            }
        }

        # --- Edge occlusion params ---
        self.edge_occlusion_params = {
            self.NoiseType.NOMINAL: {
                "prob": self.cfg.edge_occlusion_prob_nominal[0],
                "depth_ratio": self.cfg.edge_occlusion_depth_ratio_nominal[0],
                "curriculum_degree": self.cfg.edge_occlusion_curriculum_degree_nominal,
            },
            self.NoiseType.OFFSET: {
                "prob": self.cfg.edge_occlusion_prob_offset[0],
                "depth_ratio": self.cfg.edge_occlusion_depth_ratio_offset[0],
                "curriculum_degree": self.cfg.edge_occlusion_curriculum_degree_offset,
            },
            self.NoiseType.NOISY: {
                "prob": self.cfg.edge_occlusion_prob_noisy[0],
                "depth_ratio": self.cfg.edge_occlusion_depth_ratio_noisy[0],
                "curriculum_degree": self.cfg.edge_occlusion_curriculum_degree_noisy,
            }
        }
        self.edge_occlusion_param_bounds = {
            self.NoiseType.NOMINAL: {
                "prob": self.cfg.edge_occlusion_prob_nominal,
                "depth_ratio": self.cfg.edge_occlusion_depth_ratio_nominal,
            },
            self.NoiseType.OFFSET: {
                "prob": self.cfg.edge_occlusion_prob_offset,
                "depth_ratio": self.cfg.edge_occlusion_depth_ratio_offset,
            },
            self.NoiseType.NOISY: {
                "prob": self.cfg.edge_occlusion_prob_noisy,
                "depth_ratio": self.cfg.edge_occlusion_depth_ratio_noisy,
            }
        }
        self.edge_occlusion_persist_steps = {
            self.NoiseType.NOMINAL: self.cfg.edge_occlusion_persist_steps_nominal,
            self.NoiseType.OFFSET: self.cfg.edge_occlusion_persist_steps_offset,
            self.NoiseType.NOISY: self.cfg.edge_occlusion_persist_steps_noisy,
        }
        self.edge_occlusion_persistent_ratio = getattr(self.cfg, 'edge_occlusion_persistent_ratio', 0.5)

        # --- Distance-dependent dropout params ---
        # NOTE: range_ratio has INVERTED curriculum direction — bounds[0] is the
        # hardest (smallest effective range), bounds[1] is the easiest (largest).
        # Curriculum starts at bounds[1] and shrinks toward bounds[0].
        self.distance_dropout_params = {
            self.NoiseType.NOMINAL: {
                "prob": self.cfg.distance_dropout_prob_nominal[0],
                "range_ratio": self.cfg.distance_dropout_range_ratio_nominal[1],
                "curriculum_degree": self.cfg.distance_dropout_curriculum_degree_nominal,
            },
            self.NoiseType.OFFSET: {
                "prob": self.cfg.distance_dropout_prob_offset[0],
                "range_ratio": self.cfg.distance_dropout_range_ratio_offset[1],
                "curriculum_degree": self.cfg.distance_dropout_curriculum_degree_offset,
            },
            self.NoiseType.NOISY: {
                "prob": self.cfg.distance_dropout_prob_noisy[0],
                "range_ratio": self.cfg.distance_dropout_range_ratio_noisy[1],
                "curriculum_degree": self.cfg.distance_dropout_curriculum_degree_noisy,
            }
        }
        self.distance_dropout_param_bounds = {
            self.NoiseType.NOMINAL: {
                "prob": self.cfg.distance_dropout_prob_nominal,
                "range_ratio": self.cfg.distance_dropout_range_ratio_nominal,
            },
            self.NoiseType.OFFSET: {
                "prob": self.cfg.distance_dropout_prob_offset,
                "range_ratio": self.cfg.distance_dropout_range_ratio_offset,
            },
            self.NoiseType.NOISY: {
                "prob": self.cfg.distance_dropout_prob_noisy,
                "range_ratio": self.cfg.distance_dropout_range_ratio_noisy,
            }
        }
        self.distance_dropout_sharpness = self.cfg.distance_dropout_sharpness

        # camera offset noise params: (camera_pos_offset_range, camera_rpy_offset_range, fx_range, fy_range, cx_offset_range, cy_offset_range)
        self.camera_params = {
            self.NoiseType.NOMINAL: {
                "position_offset_range": self.cfg.camera_pos_offset_range_nominal,
                "rpy_offset_range": self.cfg.camera_rpy_offset_range_nominal,
                "fx_range": self.cfg.fx_range_nominal,
                "fy_range": self.cfg.fy_range_nominal,
                "cx_offset_range": self.cfg.cx_offset_range_nominal,
                "cy_offset_range": self.cfg.cy_offset_range_nominal,
            },
            self.NoiseType.OFFSET: {
                "position_offset_range": self.cfg.camera_pos_offset_range_offset,
                "rpy_offset_range": self.cfg.camera_rpy_offset_range_offset,
                "fx_range": self.cfg.fx_range_offset,
                "fy_range": self.cfg.fy_range_offset,
                "cx_offset_range": self.cfg.cx_offset_range_offset,
                "cy_offset_range": self.cfg.cy_offset_range_offset,
            },
            self.NoiseType.NOISY: {
                "position_offset_range": self.cfg.camera_pos_offset_range_noisy,
                "rpy_offset_range": self.cfg.camera_rpy_offset_range_noisy,
                "fx_range": self.cfg.fx_range_noisy,
                "fy_range": self.cfg.fy_range_noisy,
                "cx_offset_range": self.cfg.cx_offset_range_noisy,
                "cy_offset_range": self.cfg.cy_offset_range_noisy,
            }
        }

    def get_noise_parameters(self):
        return torch.cat([
            self.guass_noise_per_episode.unsqueeze(1),
            self.guass_noise_per_step_std.unsqueeze(1),

            self.salt_nosie_per_episode_prob.unsqueeze(1),
            self.salt_nosie_per_step_prob.unsqueeze(1),
            self.pepper_noise_per_episode_prob.unsqueeze(1),
            self.pepper_noise_per_step_prob.unsqueeze(1),
            self.random_value_noise_episode_prob.unsqueeze(1),
            self.random_value_noise_step_prob.unsqueeze(1),

            self.full_failure_time_ratio.unsqueeze(1),
            self.full_failure_start_step.unsqueeze(1).float(),
            self.full_failure_end_step.unsqueeze(1).float(),
            self.full_failure_type.unsqueeze(1).float(),

            self.max_mask_size.unsqueeze(1).float(),
            self.mask_noise_per_episode_prob.unsqueeze(1),
            self.mask_noise_per_step_prob.unsqueeze(1),

            self.camera_pos_offset,          # (num_envs, 3)
            self.camera_rpy_offset,          # (num_envs, 3)
            self.camera_quat_offset,         # (num_envs, 4)

            self.fx_factors.unsqueeze(1),
            self.fy_factors.unsqueeze(1),
            self.cx_offset_factors.unsqueeze(1),
            self.cy_offset_factors.unsqueeze(1),

            self.edge_occlusion_prob.unsqueeze(1),
            self.edge_occlusion_depth_ratio.unsqueeze(1),
            self.edge_occlusion_side.unsqueeze(1).float(),
            self.edge_occlusion_persistent.unsqueeze(1).float(),

            self.distance_dropout_prob.unsqueeze(1),
            self.distance_dropout_range.unsqueeze(1),
        ], dim=1)

    def _init_noise_parameters(self):
        # guass noise params
        self.guass_noise_per_episode = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.guass_noise_per_step_std = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)

        # salt pepper noise params
        self.salt_nosie_per_episode_prob = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.salt_nosie_per_step_prob = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.pepper_noise_per_episode_prob = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.pepper_noise_per_step_prob = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.random_value_noise_episode_prob = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.random_value_noise_step_prob = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)

        # full failure params
        self.full_failure_time_ratio = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.full_failure_start_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device, requires_grad=False)
        self.full_failure_end_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device, requires_grad=False)
        self.full_failure_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device, requires_grad=False)
        self.full_failure_type = torch.randint(0, 3, (self.num_envs,), device=self.device) # 0: near clip, 1: far clip, 2: random value
        self.full_failure_random_value = torch.rand(self.num_envs, device=self.device) * (self.far_clip - self.near_clip) + self.near_clip

        # mask noise params
        self.max_mask_size = torch.zeros(self.num_envs, dtype=torch.long, device=self.device, requires_grad=False)
        self.mask_noise_per_episode_prob = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.mask_noise_per_step_prob = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

        # camera offset noise params
        self.camera_pos_offset = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.camera_rpy_offset = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.camera_quat_offset = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.fx_factors = torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.fy_factors = torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.cx_offset_factors = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.cy_offset_factors = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

        # edge occlusion params (per-env, sampled per episode)
        self.edge_occlusion_prob = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.edge_occlusion_depth_ratio = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.edge_occlusion_side = torch.randint(0, 4, (self.num_envs,), device=self.device)  # 0=left,1=right,2=top,3=bottom
        # Per-env flag: True = persistent (whole-episode), False = transient (OCCLUDING/IDLE cycling)
        self.edge_occlusion_persistent = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # temporal persistence state (lazy-initialized on first depth image)
        self.edge_occlusion_persist_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Idle (non-occluding) persistence: after an occlusion block ends, envs stay clear
        # for a persist-sampled number of frames before rolling prob for a new activation.
        # This prevents "just-ended occlusion immediately rolls again" high-duty-cycle behavior.
        self.edge_occlusion_idle_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.edge_occlusion_persist_range = [5, 15]  # default, updated per noise type
        self._edge_occlusion_cache_initialized = False
        self._edge_occlusion_cached_mask = None  # (num_envs, H, W) bool, lazy init

        # distance dropout params (per-env, sampled per episode)
        self.distance_dropout_prob = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        self.distance_dropout_range = torch.ones(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False) * self.far_clip

        self.sample_noise_type_all()

    def sample_noise_type(self, env_ids, noise_levels=None):
        if len(env_ids) == 0:
            return

        probs = torch.rand(len(env_ids), device=self.device)
        cum_probs = torch.cumsum(self.noise_type_probs, dim=0)
        self.noise_type[env_ids] = torch.where(
            probs < cum_probs[0],
            self.NoiseType.NOMINAL,
            torch.where(
                probs < cum_probs[1],
                self.NoiseType.OFFSET,
                self.NoiseType.NOISY
            )
        ).to(torch.int32)

        # gap and parkour_step and hurdle
        self.noise_type[(torch.isin(self.terrain_class, torch.tensor([5, 6, 7, 8], device=self.device))) & (self.noise_type == self.NoiseType.NOISY)] = self.NoiseType.OFFSET
        # mixed terrain (mixed_precise, mixed_dynamic, mixed_steady, mixed_cross)
        self.noise_type[(torch.isin(self.terrain_class, torch.tensor([16, 17, 18, 19], device=self.device))) & (self.noise_type == self.NoiseType.NOISY)] = self.NoiseType.OFFSET

        self._set_params_for_envs(env_ids, noise_levels=noise_levels)

        # Cap full_failure for perception-critical terrains (gap, parkour_step, hurdle, mixed)
        perception_critical = torch.isin(
            self.terrain_class,
            torch.tensor([5, 6, 7, 8, 16, 17, 18, 19], device=self.device)
        )
        critical_ids = env_ids[perception_critical[env_ids]]
        if len(critical_ids) > 0:
            max_ratio = 0.05
            clamped = self.full_failure_time_ratio[critical_ids].clamp(max=max_ratio)
            self.full_failure_time_ratio[critical_ids] = clamped
            dur = (self.max_episode_length * clamped).long()
            max_start = (self.max_episode_length - dur).clamp(min=0).float()
            starts = (torch.rand(len(critical_ids), device=self.device) * max_start).long()
            self.full_failure_start_step[critical_ids] = starts
            self.full_failure_end_step[critical_ids] = starts + dur

            # Cap edge occlusion for perception-critical terrains
            self.edge_occlusion_depth_ratio[critical_ids] = self.edge_occlusion_depth_ratio[critical_ids].clamp(max=0.5)

            # Cap distance dropout — keep effective range high
            self.distance_dropout_range[critical_ids] = self.distance_dropout_range[critical_ids].clamp(min=self.far_clip * 0.7)

    def sample_noise_type_all(self):
        self.sample_noise_type(torch.arange(self.num_envs, device=self.device))

    def _interpolate_param(self, bounds, progress):
        """Interpolate a noise parameter between bounds[0] and bounds[1] based on progress (0~1)."""
        low, high = bounds[0], bounds[1]
        return low + progress * (high - low)

    def _set_params_for_envs(self, env_ids, noise_levels=None):
        if len(env_ids) == 0:
            return

        env_types = self.noise_type[env_ids]

        # Per-env noise progress (0.0~1.0) when adaptive curriculum is enabled
        use_adaptive = noise_levels is not None
        if use_adaptive:
            max_noise_level = getattr(self.cfg, 'max_noise_level', 10)
            noise_progress = noise_levels.float() / max(max_noise_level, 1)  # (n_envs,)

        n_envs = len(env_ids)

        # guass noise params
        guass_ep = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        guass_step_std = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)

        # salt pepper noise params
        salt_ep_prob = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        salt_step_prob = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        pepper_ep_prob = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        pepper_step_prob = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        random_value_ep_prob = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        random_value_step_prob = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)

        # full failure params
        full_failure_time_ratio = torch.zeros(n_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        full_failure_start_step = torch.zeros(n_envs, dtype=torch.long, device=self.device, requires_grad=False)
        full_failure_end_step = torch.zeros(n_envs, dtype=torch.long, device=self.device, requires_grad=False)
        full_failure_type = torch.randint(0, 3, (n_envs,), device=self.device)
        full_failure_random_value = torch.rand(n_envs, device=self.device) * (self.far_clip - self.near_clip) + self.near_clip

        # mask noise params
        max_mask_size = torch.zeros(n_envs, dtype=torch.long, device=self.device, requires_grad=False)
        mask_ep_prob = torch.zeros(n_envs, dtype=torch.float, device=self.device, requires_grad=False)
        mask_step_prob = torch.zeros(n_envs, dtype=torch.float, device=self.device, requires_grad=False)

        # camera offset noise params
        camera_pos_offset = torch.zeros(n_envs, 3, dtype=torch.float32, device=self.device, requires_grad=False)
        camera_rpy_offset = torch.zeros(n_envs, 3, dtype=torch.float32, device=self.device, requires_grad=False)
        camera_quat_offset = torch.zeros(n_envs, 4, dtype=torch.float32, device=self.device, requires_grad=False)
        fx_factors = torch.zeros(n_envs, device=self.device, requires_grad=False)
        fy_factors = torch.zeros(n_envs, device=self.device, requires_grad=False)
        cx_offset_factors = torch.zeros(n_envs, device=self.device, requires_grad=False)
        cy_offset_factors = torch.zeros(n_envs, device=self.device, requires_grad=False)

        # edge occlusion
        edge_occ_prob = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
        edge_occ_depth_ratio = torch.zeros(n_envs, dtype=torch.float32, device=self.device)

        # distance dropout
        dist_drop_prob = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
        dist_drop_range = torch.ones(n_envs, dtype=torch.float32, device=self.device) * self.far_clip

        # create masks for each noise type
        nominal_mask = env_types == self.NoiseType.NOMINAL
        offset_mask = env_types == self.NoiseType.OFFSET
        noisy_mask = env_types == self.NoiseType.NOISY

        # set noise params (vectorized operation)
        for mask, noise_type in [(nominal_mask, self.NoiseType.NOMINAL),
                                (offset_mask, self.NoiseType.OFFSET),
                                (noisy_mask, self.NoiseType.NOISY)]:
            if not torch.any(mask):
                continue

            idx = mask.nonzero(as_tuple=True)[0]

            if use_adaptive:
                # Per-env interpolation between bounds[0] (easy) and bounds[1] (hard)
                prog = noise_progress[idx]  # (n_idx,)

                bounds = self.guass_param_bounds[noise_type]
                ep_std = self._interpolate_param(bounds["per_episode_std"], prog)
                step_std = self._interpolate_param(bounds["per_step_std"], prog)
                guass_ep[idx] = torch.randn(len(idx), device=self.device) * ep_std
                guass_step_std[idx] = step_std

                bounds = self.salt_pepper_param_bounds[noise_type]
                sp_ep = self._interpolate_param(bounds["salt_pepper_episode_prob"], prog)
                sp_step = self._interpolate_param(bounds["salt_pepper_step_prob"], prog)
                salt_ep_prob[idx] = torch.rand(len(idx), device=self.device) * sp_ep
                salt_step_prob[idx] = torch.rand(len(idx), device=self.device) * sp_step
                pepper_ep_prob[idx] = torch.rand(len(idx), device=self.device) * sp_ep
                pepper_step_prob[idx] = torch.rand(len(idx), device=self.device) * sp_step
                random_value_ep_prob[idx] = torch.rand(len(idx), device=self.device) * sp_ep
                random_value_step_prob[idx] = torch.rand(len(idx), device=self.device) * sp_step

                bounds = self.full_failure_param_bounds[noise_type]
                ff_ratio = self._interpolate_param(bounds["full_failure_time_ratio"], prog)
                full_failure_time_ratio[idx] = ff_ratio
                dur = (self.max_episode_length * ff_ratio).long()
                max_start = (self.max_episode_length - dur).clamp(min=0).float()
                starts = (torch.rand(len(idx), device=self.device) * max_start).long()
                full_failure_start_step[idx] = starts
                full_failure_end_step[idx] = starts + dur

                bounds = self.mask_param_bounds[noise_type]
                mk_ep = self._interpolate_param(bounds["mask_episode_prob"], prog)
                mk_step = self._interpolate_param(bounds["mask_step_prob"], prog)
                # max_mask_size: interpolate between initial and max
                ms_bounds = [self.mask_params[noise_type]["max_mask_size"],
                             self.mask_param_bounds.get(noise_type, {}).get("max_mask_size",
                             [self.mask_params[noise_type]["max_mask_size"]] * 2)]
                # Use mask_params initial + bounds structure
                mask_size_low = self.mask_params[noise_type]["max_mask_size"]
                # mask_size bounds: use cfg directly
                if noise_type == self.NoiseType.NOMINAL:
                    mask_size_high = self.cfg.max_mask_size_nominal[1] if len(self.cfg.max_mask_size_nominal) > 1 else mask_size_low
                elif noise_type == self.NoiseType.OFFSET:
                    mask_size_high = self.cfg.max_mask_size_offset[1] if len(self.cfg.max_mask_size_offset) > 1 else mask_size_low
                else:
                    mask_size_high = self.cfg.max_mask_size_noisy[1] if len(self.cfg.max_mask_size_noisy) > 1 else mask_size_low
                max_mask_size[idx] = (mask_size_low + prog * (mask_size_high - mask_size_low)).long()
                mask_ep_prob[idx] = torch.rand(len(idx), device=self.device) * mk_ep
                mask_step_prob[idx] = torch.rand(len(idx), device=self.device) * mk_step

                # edge occlusion
                eo_bounds = self.edge_occlusion_param_bounds[noise_type]
                edge_occ_prob[idx] = self._interpolate_param(eo_bounds["prob"], prog)
                # depth_ratio: sample per-env uniformly in [bounds[0], cur_max].
                # bounds[0] is the easiest initial value (smallest occlusion),
                # cur_max is the curriculum current value. Never sample below bounds[0].
                eo_depth_floor = eo_bounds["depth_ratio"][0]
                eo_depth_cur_max = self._interpolate_param(eo_bounds["depth_ratio"], prog)  # (n_idx,)
                eo_span = (eo_depth_cur_max - eo_depth_floor).clamp(min=0)
                edge_occ_depth_ratio[idx] = eo_depth_floor + torch.rand(len(idx), device=self.device) * eo_span

                # distance dropout
                dd_bounds = self.distance_dropout_param_bounds[noise_type]
                dist_drop_prob[idx] = self._interpolate_param(dd_bounds["prob"], prog)
                # range_ratio: INVERTED curriculum — cur_min shrinks from bounds[1]
                # (easy) toward bounds[0] (hard). Per-env sample in [cur_min, bounds[1]].
                rr_low, rr_high = dd_bounds["range_ratio"][0], dd_bounds["range_ratio"][1]
                dd_cur_min = rr_high - prog * (rr_high - rr_low)  # (n,)
                rand_ratio = dd_cur_min + torch.rand(len(idx), device=self.device) * (rr_high - dd_cur_min)
                dist_drop_range[idx] = rand_ratio * self.far_clip
            else:
                # Use globally evolved curriculum bounds.
                params = self.guass_params[noise_type]
                guass_ep[idx] = torch.randn(len(idx), device=self.device) * params["per_episode_std"]
                guass_step_std[idx] = params["per_step_std"]

                params = self.salt_pepper_params[noise_type]
                salt_ep_prob[idx] = torch.rand(len(idx), device=self.device) * params["salt_pepper_episode_prob"]
                salt_step_prob[idx] = torch.rand(len(idx), device=self.device) * params["salt_pepper_step_prob"]
                pepper_ep_prob[idx] = torch.rand(len(idx), device=self.device) * params["salt_pepper_episode_prob"]
                pepper_step_prob[idx] = torch.rand(len(idx), device=self.device) * params["salt_pepper_step_prob"]
                random_value_ep_prob[idx] = torch.rand(len(idx), device=self.device) * params["salt_pepper_episode_prob"]
                random_value_step_prob[idx] = torch.rand(len(idx), device=self.device) * params["salt_pepper_step_prob"]

                params = self.full_failure_params[noise_type]
                failure_duration = int(self.max_episode_length * params["full_failure_time_ratio"])
                max_start_step = max(self.max_episode_length - failure_duration, 0)
                full_failure_time_ratio[idx] = params["full_failure_time_ratio"]
                full_failure_start_step[idx] = (torch.rand(len(idx), device=self.device) * float(max_start_step)).to(torch.long)
                full_failure_end_step[idx] = full_failure_start_step[idx] + failure_duration

                params = self.mask_params[noise_type]
                max_mask_size[idx] = params["max_mask_size"]
                mask_ep_prob[idx] = torch.rand(len(idx), device=self.device) * params["mask_episode_prob"]
                mask_step_prob[idx] = torch.rand(len(idx), device=self.device) * params["mask_step_prob"]

                # edge occlusion
                eo_params = self.edge_occlusion_params[noise_type]
                eo_bounds_ng = self.edge_occlusion_param_bounds[noise_type]
                edge_occ_prob[idx] = eo_params["prob"]
                # depth_ratio: sample per-env uniformly in [bounds[0], current_value].
                # bounds[0] is the easiest initial value (smallest occlusion).
                eo_floor = eo_bounds_ng["depth_ratio"][0]
                eo_cur = eo_params["depth_ratio"]
                eo_span = max(eo_cur - eo_floor, 0.0)
                edge_occ_depth_ratio[idx] = eo_floor + torch.rand(len(idx), device=self.device) * eo_span

                # distance dropout
                dd_params = self.distance_dropout_params[noise_type]
                dd_bounds_ng = self.distance_dropout_param_bounds[noise_type]
                dist_drop_prob[idx] = dd_params["prob"]
                # range_ratio: cur value shrinks from bounds[1] toward bounds[0] via curriculum.
                # Per-env sample uniformly in [cur, bounds[1]] for variety.
                rr_cur = dd_params["range_ratio"]
                rr_high = dd_bounds_ng["range_ratio"][1]
                rand_ratio = rr_cur + torch.rand(len(idx), device=self.device) * max(rr_high - rr_cur, 0.0)
                dist_drop_range[idx] = rand_ratio * self.far_clip

            camera_pos_offset[idx], camera_rpy_offset[idx], fx_factors[idx], fy_factors[idx], \
                cx_offset_factors[idx], cy_offset_factors[idx] = self._sample_camera_params(idx, noise_type)

        camera_quat_offset = euler_zyx_to_quaternion(camera_rpy_offset)

        # update the noise parameters
        self.guass_noise_per_episode[env_ids] = guass_ep
        self.guass_noise_per_step_std[env_ids] = guass_step_std

        self.salt_nosie_per_episode_prob[env_ids] = salt_ep_prob
        self.salt_nosie_per_step_prob[env_ids] = salt_step_prob
        self.pepper_noise_per_episode_prob[env_ids] = pepper_ep_prob
        self.pepper_noise_per_step_prob[env_ids] = pepper_step_prob
        self.random_value_noise_episode_prob[env_ids] = random_value_ep_prob
        self.random_value_noise_step_prob[env_ids] = random_value_step_prob

        self.full_failure_time_ratio[env_ids] = full_failure_time_ratio
        self.full_failure_start_step[env_ids] = full_failure_start_step
        self.full_failure_end_step[env_ids] = full_failure_end_step
        self.full_failure_type[env_ids] = full_failure_type
        self.full_failure_random_value[env_ids] = full_failure_random_value

        self.max_mask_size[env_ids] = max_mask_size
        self.mask_noise_per_episode_prob[env_ids] = mask_ep_prob
        self.mask_noise_per_step_prob[env_ids] = mask_step_prob

        self.camera_pos_offset[env_ids] = camera_pos_offset
        self.camera_rpy_offset[env_ids] = camera_rpy_offset
        self.camera_quat_offset[env_ids] = camera_quat_offset
        self.fx_factors[env_ids] = fx_factors
        self.fy_factors[env_ids] = fy_factors
        self.cx_offset_factors[env_ids] = cx_offset_factors
        self.cy_offset_factors[env_ids] = cy_offset_factors

        self.edge_occlusion_prob[env_ids] = edge_occ_prob
        self.edge_occlusion_depth_ratio[env_ids] = edge_occ_depth_ratio
        self.edge_occlusion_side[env_ids] = torch.randint(0, 4, (n_envs,), device=self.device)
        # Assign persistent (whole-episode) vs transient (cycling) mode per env
        self.edge_occlusion_persistent[env_ids] = (
            torch.rand(n_envs, device=self.device) < self.edge_occlusion_persistent_ratio
        )
        # Reset persistence counter on episode reset so new occlusion pattern is sampled
        self.edge_occlusion_persist_counter[env_ids] = 0
        self.edge_occlusion_idle_counter[env_ids] = 0
        if self._edge_occlusion_cached_mask is not None:
            self._edge_occlusion_cached_mask[env_ids] = False

        self.distance_dropout_prob[env_ids] = dist_drop_prob
        self.distance_dropout_range[env_ids] = dist_drop_range

    def _sample_camera_params(self, idx, noise_type):
        params = self.camera_params[noise_type]

        pos_range = params["position_offset_range"]
        lower_pos_bound = -torch.tensor(pos_range, dtype=torch.float32, device=self.device)
        upper_pos_bound = torch.tensor(pos_range, dtype=torch.float32, device=self.device)
        camera_pos_offset = torch.rand(len(idx), 3, device=self.device) * (upper_pos_bound - lower_pos_bound) + lower_pos_bound

        rpy_range = params["rpy_offset_range"]
        lower_rpy_bound = -torch.tensor(np.radians(rpy_range), dtype=torch.float32, device=self.device, requires_grad=False)
        upper_rpy_bound = torch.tensor(np.radians(rpy_range), dtype=torch.float32, device=self.device, requires_grad=False)
        camera_rpy_offset = torch.rand(len(idx), 3, device=self.device) * (upper_rpy_bound - lower_rpy_bound) + lower_rpy_bound

        fx_factors = torch_rand_float(params["fx_range"][0], params["fx_range"][1], (len(idx), 1), device=self.device).squeeze(-1)
        fy_factors = torch_rand_float(params["fy_range"][0], params["fy_range"][1], (len(idx), 1), device=self.device).squeeze(-1)
        cx_offset_factors = torch_rand_float(params["cx_offset_range"][0], params["cx_offset_range"][1], (len(idx), 1), device=self.device).squeeze(-1)
        cy_offset_factors = torch_rand_float(params["cy_offset_range"][0],params["cy_offset_range"][1], (len(idx), 1), device=self.device).squeeze(-1)

        return camera_pos_offset, camera_rpy_offset, fx_factors, fy_factors, cx_offset_factors, cy_offset_factors

    def add_noise_to_depth_image(self, depth_image, episode_length_buf):
        if depth_image.dim() == 4 and depth_image.shape[1] == 1:
            depth_image = depth_image.squeeze(1)

        batch_size, height, width = depth_image.shape

        if self.enable_gaussian_noise:

            guass_per_episode = self.guass_noise_per_episode
            guass_std_per_step = self.guass_noise_per_step_std

            if torch.any(guass_per_episode > 0):
                noise = torch.ones(batch_size, height, width, device=self.device)
                noise = noise * guass_per_episode.view(-1, 1, 1)
                depth_image += noise

            if torch.any(guass_std_per_step > 0):
                noise = torch.randn(batch_size, height, width, device=self.device)
                noise = noise * guass_std_per_step.view(-1, 1, 1)
                depth_image += noise


        # --- Salt & pepper noise ---
        if self.enable_salt_pepper_noise:
            salt_prob_per_step = self.salt_nosie_per_step_prob
            pepper_prob_per_step = self.pepper_noise_per_step_prob
            random_value_prob_per_step = self.random_value_noise_step_prob

            # Track which pixels sp touches (explicit union, not diff —
            # avoids the rare case where sp's replacement value happens to
            # equal the prior in-place value).

            if torch.any(salt_prob_per_step > 0):
                salt_rand = torch.rand(batch_size, height, width, device=self.device)
                salt_mask = salt_rand < salt_prob_per_step.view(-1, 1, 1)
                depth_image[salt_mask] = self.far_clip

            if torch.any(pepper_prob_per_step > 0):
                pepper_rand = torch.rand(batch_size, height, width, device=self.device)
                pepper_mask = pepper_rand < pepper_prob_per_step.view(-1, 1, 1)
                depth_image[pepper_mask] = self.near_clip

            if torch.any(random_value_prob_per_step > 0):
                random_values = torch.rand(batch_size, height, width, device=self.device) * (self.far_clip - self.near_clip) + self.near_clip
                random_value_rand = torch.rand(batch_size, height, width, device=self.device)
                random_value_mask = random_value_rand < random_value_prob_per_step.view(-1, 1, 1)
                depth_image[random_value_mask] = random_values[random_value_mask]


        # --- Full failure ---
        if self.enable_full_failure:
            full_failure_time_ratio = self.full_failure_time_ratio
            full_failure_start_step = self.full_failure_start_step
            full_failure_end_step = self.full_failure_end_step
            full_failure_type = self.full_failure_type
            full_failure_random_value = self.full_failure_random_value

            if torch.any(full_failure_time_ratio > 0):
                full_failure_mask = ((episode_length_buf >= full_failure_start_step) & (episode_length_buf <= full_failure_end_step))
                self.full_failure_mask = full_failure_mask
                if torch.any(full_failure_mask):
                    min_failure = full_failure_mask & (full_failure_type == 0)
                    if torch.any(min_failure):
                        depth_image[min_failure] = self.near_clip
                    max_failure = full_failure_mask & (full_failure_type == 1)
                    if torch.any(max_failure):
                        depth_image[max_failure] = self.far_clip
                    random_failure = full_failure_mask & (full_failure_type == 2)
                    if torch.any(random_failure):
                        depth_image[random_failure] = full_failure_random_value[random_failure].view(-1, 1, 1)


        if self.enable_block_mask:
            depth_image = self.apply_block_masks_parallel(depth_image)

        if self.enable_edge_occlusion:
            depth_image = self.apply_edge_occlusion(depth_image)

        if self.enable_distance_dropout:
            depth_image = self.apply_distance_dropout(depth_image)


        return depth_image

    def apply_block_masks_parallel(self, depth_image):
        device = depth_image.device
        num_envs, H, W = depth_image.shape
        far, near = self.far_clip, self.near_clip

        max_masks = self.max_mask_num
        max_mask_size = self.max_mask_size
        random_mask_prob = self.mask_noise_per_step_prob

        active_mask = (torch.rand((num_envs, max_masks), device=device) < random_mask_prob.view(-1, 1)).float()

        max_mask_size = torch.clamp(max_mask_size, min=1, max=min(H, W))

        rand_h = torch.rand((num_envs, max_masks), device=device)
        rand_w = torch.rand((num_envs, max_masks), device=device)
        mask_heights = (rand_h * (max_mask_size.unsqueeze(1) - 1) + 1).long().clamp(max=H)
        mask_widths  = (rand_w * (max_mask_size.unsqueeze(1) - 1) + 1).long().clamp(max=W)

        rand_top  = torch.rand((num_envs, max_masks), device=device)
        rand_left = torch.rand((num_envs, max_masks), device=device)
        top_positions  = (rand_top  * (H - mask_heights + 1).clamp(min=1)).long()
        left_positions = (rand_left * (W - mask_widths + 1).clamp(min=1)).long()

        # generate random fill values: white (far), black (near), or gray (random between near and far)
        fill_types = torch.randint(0, 3, (num_envs, max_masks), device=device)
        gray_vals = torch.rand((num_envs, max_masks), device=device) * (far - near) + near
        fill_vals = torch.where(
            fill_types == 0, torch.full_like(fill_types, far, dtype=torch.float32),
            torch.where(fill_types == 1, torch.full_like(fill_types, near, dtype=torch.float32), gray_vals)
        ) * active_mask

        yy = torch.arange(H, device=device).view(1, H, 1)
        xx = torch.arange(W, device=device).view(1, 1, W)

        # calculate which pixels fall within each mask region
        in_y = (yy >= top_positions.unsqueeze(-1).unsqueeze(-1)) & (yy < (top_positions + mask_heights).unsqueeze(-1).unsqueeze(-1))
        in_x = (xx >= left_positions.unsqueeze(-1).unsqueeze(-1)) & (xx < (left_positions + mask_widths).unsqueeze(-1).unsqueeze(-1))

        mask_region = (in_y & in_x).float() * active_mask.unsqueeze(-1).unsqueeze(-1)

        # calculate final fill values for each pixel (summing values from overlapping masks)
        mask_region_sum = mask_region.sum(1).clamp(max=1.0)
        fill_val_map = (mask_region * fill_vals.unsqueeze(-1).unsqueeze(-1)).sum(1)

        depth_image = torch.where(mask_region_sum > 0, fill_val_map, depth_image)
        return depth_image

    def _generate_edge_occlusion_mask(self, env_ids, H, W):
        """Generate edge occlusion pixel masks for given envs.

        Returns:
            pixel_mask: (len(env_ids), H, W) bool tensor
        """
        device = self.device
        n = len(env_ids)
        sides = self.edge_occlusion_side[env_ids]
        ratios = self.edge_occlusion_depth_ratio[env_ids]

        pixel_mask = torch.zeros(n, H, W, dtype=torch.bool, device=device)

        num_ctrl = 6
        ctrl_offsets = (torch.rand(n, num_ctrl, device=device) - 0.5) * 0.15

        for side_id in range(4):
            side_mask = sides == side_id
            if not torch.any(side_mask):
                continue

            local_idx = side_mask.nonzero(as_tuple=True)[0]
            r = ratios[local_idx]
            jitter = ctrl_offsets[local_idx]

            if side_id <= 1:  # left or right
                base_depth = (r.unsqueeze(1) * W).float()
                jitter_interp = torch.nn.functional.interpolate(
                    jitter.unsqueeze(1), size=H, mode='linear', align_corners=False
                ).squeeze(1)
                boundary = (base_depth * (1.0 + jitter_interp)).long().clamp(1, W - 1)

                col_idx = torch.arange(W, device=device).view(1, 1, W)
                if side_id == 0:
                    pixel_mask[local_idx] = col_idx < boundary.unsqueeze(2)
                else:
                    pixel_mask[local_idx] = col_idx >= (W - boundary).unsqueeze(2)
            else:  # top or bottom
                base_depth = (r.unsqueeze(1) * H).float()
                jitter_interp = torch.nn.functional.interpolate(
                    jitter.unsqueeze(1), size=W, mode='linear', align_corners=False
                ).squeeze(1)
                boundary = (base_depth * (1.0 + jitter_interp)).long().clamp(1, H - 1)

                row_idx = torch.arange(H, device=device).view(1, H, 1)
                if side_id == 2:
                    pixel_mask[local_idx] = row_idx < boundary.unsqueeze(1)
                else:
                    pixel_mask[local_idx] = row_idx >= (H - boundary).unsqueeze(1)

        return pixel_mask

    def _sample_edge_occlusion_persist(self, env_ids):
        """Sample a persist duration (in steps) per env from each env's noise-type range.

        Returns a long tensor of length len(env_ids) on self.device.
        """
        out = torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
        for noise_type in [self.NoiseType.NOMINAL, self.NoiseType.OFFSET, self.NoiseType.NOISY]:
            type_mask = self.noise_type[env_ids] == noise_type
            if not torch.any(type_mask):
                continue
            lo, hi = self.edge_occlusion_persist_steps[noise_type]
            n = int(type_mask.sum().item())
            out[type_mask] = torch.randint(lo, hi + 1, (n,), device=self.device)
        return out

    def apply_edge_occlusion(self, depth_image):
        """Apply edge-aligned occlusion with two modes per env:

        **Persistent mode** (edge_occlusion_persistent == True):
          Occlusion mask is applied for the entire episode once activated.
          The persist_counter never decrements, so the mask stays until episode reset.

        **Transient mode** (edge_occlusion_persistent == False):
          Original OCCLUDING/IDLE cycling behavior — occlusion comes and goes.

        Both modes share the same prob, depth_ratio, and curriculum parameters.
        The mode split is controlled by edge_occlusion_persistent_ratio (default 0.5).

        Args:
            depth_image: (N, H, W) raw depth tensor in [near_clip, far_clip]
        Returns:
            modified depth_image
        """
        N, H, W = depth_image.shape
        device = depth_image.device

        # Lazy-initialize cache on first call (H, W unknown at __init__)
        if not self._edge_occlusion_cache_initialized:
            # This cache is mutated on later episode resets, so it must stay a
            # normal tensor even if the first depth pass happens under
            # torch.inference_mode() during evaluation.
            with torch.inference_mode(False):
                self._edge_occlusion_cached_mask = torch.zeros(N, H, W, dtype=torch.bool, device=device)
            self._edge_occlusion_cache_initialized = True

        # --- Phase 1: Apply cached occlusion for envs currently in OCCLUDING state ---
        persisting = self.edge_occlusion_persist_counter > 0
        if torch.any(persisting):
            persist_ids = persisting.nonzero(as_tuple=True)[0]
            cached = self._edge_occlusion_cached_mask[persist_ids]
            depth_image[persist_ids] = torch.where(cached, self.near_clip, depth_image[persist_ids])
            # Only decrement counter for transient envs; persistent envs stay occluded
            transient_persisting = persisting & (~self.edge_occlusion_persistent)
            if torch.any(transient_persisting):
                transient_ids = transient_persisting.nonzero(as_tuple=True)[0]
                self.edge_occlusion_persist_counter[transient_ids] -= 1

        # --- Phase 2: Decrement idle counters for transient envs in IDLE state ---
        # Persistent envs use idle_counter = max_episode_length when not activated,
        # so they never re-transition within the same episode.
        idling = (~persisting) & (self.edge_occlusion_idle_counter > 0)
        if torch.any(idling):
            transient_idling = idling & (~self.edge_occlusion_persistent)
            if torch.any(transient_idling):
                self.edge_occlusion_idle_counter[transient_idling] -= 1

        # --- Phase 3: Envs with both counters at 0 transition to a new state ---
        #   roll prob once → if hit, start an OCCLUDING block; else start an IDLE block.
        needs_transition = (self.edge_occlusion_persist_counter == 0) & (self.edge_occlusion_idle_counter == 0)
        if not torch.any(needs_transition):
            return depth_image

        trans_ids = needs_transition.nonzero(as_tuple=True)[0]
        activate = torch.rand(len(trans_ids), device=device) < self.edge_occlusion_prob[trans_ids]
        is_persistent = self.edge_occlusion_persistent[trans_ids]

        # Envs that fail the roll → IDLE block
        idle_new_ids = trans_ids[~activate]
        if len(idle_new_ids) > 0:
            idle_persistent = is_persistent[~activate]
            # Persistent envs that fail: stay idle for the rest of the episode
            if torch.any(idle_persistent):
                self.edge_occlusion_idle_counter[idle_new_ids[idle_persistent]] = self.max_episode_length
            # Transient envs that fail: normal idle duration
            if torch.any(~idle_persistent):
                transient_idle_ids = idle_new_ids[~idle_persistent]
                self.edge_occlusion_idle_counter[transient_idle_ids] = self._sample_edge_occlusion_persist(transient_idle_ids)

        # Envs that pass the roll → sample a new occlusion mask + OCCLUDING block
        new_ids = trans_ids[activate]
        if len(new_ids) == 0:
            return depth_image

        new_masks = self._generate_edge_occlusion_mask(new_ids, H, W)
        self._edge_occlusion_cached_mask[new_ids] = new_masks
        depth_image[new_ids] = torch.where(new_masks, self.near_clip, depth_image[new_ids])

        new_is_persistent = is_persistent[activate]
        # Persistent envs: set counter to max_episode_length (never expires within episode)
        if torch.any(new_is_persistent):
            self.edge_occlusion_persist_counter[new_ids[new_is_persistent]] = self.max_episode_length
        # Transient envs: normal persist duration
        if torch.any(~new_is_persistent):
            transient_new_ids = new_ids[~new_is_persistent]
            self.edge_occlusion_persist_counter[transient_new_ids] = self._sample_edge_occlusion_persist(transient_new_ids)

        return depth_image

    def apply_distance_dropout(self, depth_image):
        """Drop pixels beyond an effective range with exponential falloff.

        Simulates D435i depth camera degradation under strong ambient light,
        fog, or low-reflectance surfaces where far pixels fail first.
        Pixels within effective range have zero dropout probability.

        Args:
            depth_image: (N, H, W) raw depth tensor in [near_clip, far_clip]
        Returns:
            modified depth_image
        """
        N, H, W = depth_image.shape
        device = depth_image.device

        active = torch.rand(N, device=device) < self.distance_dropout_prob
        if not torch.any(active):
            return depth_image

        active_ids = active.nonzero(as_tuple=True)[0]
        eff_range = self.distance_dropout_range[active_ids]  # (n,) in meters

        sub_image = depth_image[active_ids]  # (n, H, W)

        # Exponential decay: p(drop) = 1 - exp(-sharpness * max(0, depth - eff_range) / far_clip)
        # depth <= eff_range → p(drop) = 0 (within range, camera is reliable)
        # depth > eff_range → p(drop) ramps up exponentially
        excess = (sub_image - eff_range.view(-1, 1, 1)).clamp(min=0)
        drop_prob = 1.0 - torch.exp(-self.distance_dropout_sharpness * excess / self.far_clip)

        drop_mask = torch.rand_like(sub_image) < drop_prob
        sub_image[drop_mask] = self.near_clip
        depth_image[active_ids] = sub_image

        return depth_image

    def update_noise_curriculum(self):
        if not self.use_noise_curriculum:
            return

        self._update_parameter_curriculum(
            self.guass_params,
            self.guass_param_bounds,
            ["per_episode_std", "per_step_std"]
        )

        self._update_parameter_curriculum(
            self.salt_pepper_params,
            self.salt_pepper_param_bounds,
            ["salt_pepper_episode_prob", "salt_pepper_step_prob"]
        )

        self._update_parameter_curriculum(
            self.full_failure_params,
            self.full_failure_param_bounds,
            ["full_failure_time_ratio"]
        )

        self._update_parameter_curriculum(
            self.mask_params,
            self.mask_param_bounds,
            ["mask_episode_prob", "mask_step_prob"]
        )

        self._update_parameter_curriculum(
            self.edge_occlusion_params,
            self.edge_occlusion_param_bounds,
            ["prob", "depth_ratio"]
        )

        self._update_parameter_curriculum(
            self.distance_dropout_params,
            self.distance_dropout_param_bounds,
            ["prob", "range_ratio"],
            decreasing_params={"range_ratio"},
        )

    def _update_parameter_curriculum(self, params_dict, bounds_dict, param_names, decreasing_params=None):
        """Multiplicative curriculum update.

        For params in `decreasing_params`, difficulty increases by shrinking the value
        (cur *= 1 - degree), clamped to bounds[0]. Otherwise the value grows
        (cur *= 1 + degree), clamped to bounds[1].
        """
        if decreasing_params is None:
            decreasing_params = set()
        for noise_type in [self.NoiseType.NOMINAL, self.NoiseType.OFFSET, self.NoiseType.NOISY]:
            if noise_type not in params_dict:
                continue

            curriculum_degree = params_dict[noise_type].get("curriculum_degree", 0)
            if curriculum_degree == 0:
                continue

            for param_name in param_names:
                if param_name not in params_dict[noise_type]:
                    continue

                current_val = params_dict[noise_type][param_name]
                bounds = bounds_dict[noise_type][param_name]

                if param_name in decreasing_params:
                    new_val = current_val * (1 - curriculum_degree)
                else:
                    new_val = current_val * (1 + curriculum_degree)

                if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                    new_val = max(bounds[0], min(bounds[1], new_val))

                params_dict[noise_type][param_name] = new_val
