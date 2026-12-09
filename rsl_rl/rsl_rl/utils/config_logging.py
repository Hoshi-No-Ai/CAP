# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Snapshot the exact on-disk configs used for a training run into log_dir, so
# every checkpoint has a self-contained "how was this trained" record.

import inspect
import json
import os
import shutil


def snapshot_run_configs(env, log_dir, runner_cfg=None, extra_files=None):
    """Save the environment inheritance chain, PPO config and WM config."""
    if log_dir is None:
        return
    try:
        seen_paths = set()
        for klass in type(env.cfg).__mro__:
            if klass is object:
                continue
            try:
                src = inspect.getfile(klass)
            except (TypeError, OSError):
                continue
            if src not in seen_paths and os.path.isfile(src):
                seen_paths.add(src)
                shutil.copy(src, log_dir)
        for path in extra_files or []:
            if path and os.path.isfile(path):
                shutil.copy(path, log_dir)
        with open(os.path.join(log_dir, "runner_config.json"), "w") as stream:
            json.dump(runner_cfg or {}, stream, indent=2, default=str)
    except Exception as error:
        print(f"[WARN] snapshot_run_configs failed: {error}")
