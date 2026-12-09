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

import os

import isaacgym  # Import before PyTorch.
import legged_gym.envs  # Register the CAP task.
from legged_gym.utils import get_args, task_registry
import torch.distributed as dist

def train(args, headless=True):
    args.headless = headless

    # Multi-GPU distributed setup
    if args.distributed:
        dist.init_process_group("nccl")
        rank = int(os.environ["LOCAL_RANK"])
        args.rl_device = f"cuda:{rank}"
        args.sim_device = f"cuda:{rank}"
        if not hasattr(args, "wm_device") or args.wm_device in [None, "None"]:
            args.wm_device = f"cuda:{rank}"
        args.headless = True
        # Ensure different seed per rank for diverse rollout data
        if args.seed is not None:
            args.seed += rank
        else:
            # No seed provided: use rank as offset so each GPU gets a different seed
            # Config default seed (e.g. 1) will be offset by rank in set_seed()
            args.seed = rank + 1

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    env, env_cfg = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg, log_root=args.log_root)
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

    if args.distributed:
        dist.destroy_process_group()

if __name__ == '__main__':
    args = get_args()
    train(args, headless=True)
