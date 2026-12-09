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

import isaacgym  # noqa: F401  (must import before torch)
import legged_gym.envs  # noqa: F401  (registers tasks)
from legged_gym.utils import get_args, task_registry

from _play_utils import run_rollout, setup_play


def play(args, x_vel=1.0, y_vel=0.0, yaw_vel=0.0, heading=0.0):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 50)
    env_cfg.terrain.num_rows = 10
    env_cfg.terrain.num_cols = 20
    env_cfg.terrain.curriculum = True
    env_cfg.terrain.max_init_terrain_level = 9
    env_cfg.terrain.max_difficulty = False
    env_cfg.depth.use_depth_noise_generator = True
    env_cfg.depth.noise.use_depth_noise_curriculum = False
    env_cfg.depth.noise.use_adaptive_noise_curriculum = False
    env_cfg.depth.noise.noise_type_probs = [1.0, 0.0, 0.0]
    env_cfg.depth.noise.full_failure_time_ratio_noisy = [1.0, 1.0]
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = True
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.disturbance = False
    env_cfg.domain_rand.randomize_payload_mass = False
    env_cfg.domain_rand.randomize_com_displacement = False
    env_cfg.domain_rand.randomize_body_displacement = False
    env_cfg.domain_rand.randomize_link_mass = False
    env_cfg.domain_rand.randomize_initial_joint_pos = False
    env_cfg.commands.heading_command = True
    env_cfg.commands.resampling_time = 60
    for ranges in (env_cfg.commands.easy_terrain_ranges, env_cfg.commands.hard_terrain_ranges):
        ranges.lin_vel_x = [x_vel, x_vel]
        ranges.lin_vel_y = [y_vel, y_vel]
        ranges.ang_vel_yaw = [yaw_vel, yaw_vel]
        ranges.heading = [heading, heading]

    env, ppo_runner, _, policy = setup_play(
        args, env_cfg, train_cfg, use_moe_parallel=True)
    run_rollout(env, ppo_runner, policy)


if __name__ == '__main__':
    args = get_args()
    play(args, x_vel=0.8, y_vel=0.0, yaw_vel=0.0, heading=0.0)
