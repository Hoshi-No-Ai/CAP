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

def parkour_gap_terrain(terrain,
                        platform_len=2,
                        platform_height=0.,
                        num_gaps=4,
                        gap_size=0.3,
                        x_range=[1.6, 2.4],
                        y_range=[-0.1, 0.1],
                        half_valid_width=[0.6, 1.2],
                        gap_depth=[0.5, 1],
                        pad_width=0.1,
                        pad_height=0.5,
                        flat=False,
                        use_half_valid_width=False,
                        gap_size_is_opening=False):
    # Generate a sequence of gaps.
    mid_y = terrain.length // 2  # length is actually y width

    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    gap_depth = -round(np.random.uniform(gap_depth[0], gap_depth[1]) / terrain.vertical_scale)

    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    terrain.height_field_raw[0:platform_len, :] = platform_height

    gap_size = round(gap_size / terrain.horizontal_scale)
    if gap_size_is_opening and gap_size < 2:
        raise ValueError("Gap opening must span at least two horizontal grid cells")
    dis_x_min = round(x_range[0] / terrain.horizontal_scale) + gap_size
    dis_x_max = round(x_range[1] / terrain.horizontal_scale) + gap_size

    dis_x = platform_len
    last_dis_x = dis_x
    for i in range(num_gaps):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        dis_x += rand_x
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        if not flat:
            if gap_size_is_opening:
                # Two top vertices separated by N cells enclose N - 1 lowered vertices.
                gap_cells = gap_size - 1
                gap_start = dis_x - gap_cells // 2
                terrain.height_field_raw[gap_start:gap_start + gap_cells, :] = gap_depth
            else:
                terrain.height_field_raw[dis_x-gap_size//2 : dis_x+gap_size//2, :] = gap_depth

        # Set the regions outside the traversable corridor to gap depth.
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = gap_depth
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = gap_depth

        last_dis_x = dis_x
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height

def parkour_hurdle_terrain(terrain,
                           platform_len=2,
                           platform_height=0.,
                           num_stones=8,
                           stone_len_range=[0.2, 0.3],
                           x_range=[1.5, 2.4],
                           y_range=[-0.1, 0.1],
                           half_valid_width=[0.4, 0.8],
                           hurdle_height_range=[0.2, 0.3],
                           pad_width=0.1,
                           pad_height=0.5,
                           flat=False,
                           use_half_valid_width=False):
    # Generate a sequence of raised hurdles.
    mid_y = terrain.length // 2  # length is actually y width

    dis_x_min = round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    # half_valid_width is half the traversable corridor width.
    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)
    hurdle_height_max = round(hurdle_height_range[1] / terrain.vertical_scale)
    hurdle_height_min = round(hurdle_height_range[0] / terrain.vertical_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    stone_len_max = round(stone_len_range[1] / terrain.horizontal_scale)
    stone_len_min = round(stone_len_range[0] / terrain.horizontal_scale)

    dis_x = platform_len
    last_dis_x = dis_x
    for i in range(num_stones):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        stone_len = np.random.randint(stone_len_min, stone_len_max + 1)
        dis_x += rand_x
        if not flat:
            terrain.height_field_raw[dis_x-stone_len//2:dis_x+stone_len//2, :] = np.random.randint(hurdle_height_min, hurdle_height_max)
            if use_half_valid_width:
                terrain.height_field_raw[dis_x-stone_len//2:dis_x+stone_len//2, :mid_y+rand_y-half_valid_width] = 0
                terrain.height_field_raw[dis_x-stone_len//2:dis_x+stone_len//2, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height

def parkour_step_terrain(terrain,
                        platform_len=2,
                        platform_height=0.,
                        num_stones=6,
                        x_range=[0.2, 0.4],
                        y_range=[-0.1, 0.1],
                        half_valid_width=[0.5, 1],
                        step_height = 0.2,
                        pad_width=0.1,
                        pad_height=0.5,
                        use_half_valid_width=False):
    mid_y = terrain.length // 2  # length is actually y width

    dis_x_min = round( (x_range[0] + abs(step_height)) / terrain.horizontal_scale)
    dis_x_max = round( (x_range[1] + abs(step_height)) / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    step_height = round(step_height / terrain.vertical_scale)

    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height


    dis_x = platform_len
    last_dis_x = dis_x
    stair_height = 0
    for i in range(num_stones):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        if i < num_stones // 2:
            stair_height += step_height
        elif i > num_stones // 2:
            stair_height -= step_height
        terrain.height_field_raw[dis_x:dis_x+rand_x, ] = stair_height
        dis_x += rand_x
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0

        last_dis_x = dis_x
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height

def parkour_stair_terrain(terrain,
                        platform_len=2,
                        platform_height=0.,
                        num_stones=6,
                        step_width=0.3,
                        step_height = 0.2,
                        mid_platform_len = [0.9, 1.0],
                        y_range=[-0.1, 0.1],
                        half_valid_width=[0.5, 1],
                        pad_width=0.1,
                        pad_height=0.5,
                        use_half_valid_width=False):
    mid_y = terrain.length // 2  # length is actually y width

    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    step_height = round(step_height / terrain.vertical_scale)

    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    dis_x = platform_len
    last_dis_x = dis_x
    stair_height = 0
    for i in range(num_stones):
        delta_x = round(step_width / terrain.horizontal_scale)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        if i < num_stones // 2:
            stair_height += step_height
        elif i == num_stones // 2:
            delta_x = round(np.random.uniform(mid_platform_len[0], mid_platform_len[1]) / terrain.horizontal_scale)
        elif i > num_stones // 2:
            stair_height -= step_height
        terrain.height_field_raw[dis_x:dis_x+delta_x, :] = stair_height
        dis_x += delta_x
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0

        last_dis_x = dis_x
    final_dis_x = dis_x + delta_x
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


def demo_terrain(terrain,
                platform_len=2,
                platform_height=0.,
                num_stones_up=4,
                num_stones_down=4,
                step_width=0.3,
                step_height = 0.2,
                num_gaps=2,
                gap_size=0.6,
                gap_x_range=[1.6, 2.4],
                num_stones_hurdle=2,
                hurdle_len_range=[0.2, 0.3],
                hurdle_height_range=[0.2, 0.3],
                hurdle_x_range=[1.6, 2.4],
                y_range=[-0.1, 0.1],
                half_valid_width=[0.5, 1],
                pad_width=0.1,
                pad_height=0.5,
                use_half_valid_width=False):
    mid_y = terrain.length // 2  # length is actually y width

    delta_x_stair = round(step_width / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    step_height = round(step_height / terrain.vertical_scale)

    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    gap_size = round(gap_size / terrain.horizontal_scale)
    dis_gap_x_min = round(gap_x_range[0] / terrain.horizontal_scale) + gap_size
    dis_gap_x_max = round(gap_x_range[1] / terrain.horizontal_scale) + gap_size

    hurdle_len_max = round(hurdle_len_range[1] / terrain.horizontal_scale)
    hurdle_len_min = round(hurdle_len_range[0] / terrain.horizontal_scale)
    hurdle_height_max = round(hurdle_height_range[1] / terrain.vertical_scale)
    hurdle_height_min = round(hurdle_height_range[0] / terrain.vertical_scale)
    dis_hurdle_x_min = round(hurdle_x_range[0] / terrain.horizontal_scale)
    dis_hurdle_x_max = round(hurdle_x_range[1] / terrain.horizontal_scale)

    # platform
    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    # parkour stair up
    dis_x = platform_len
    last_dis_x = dis_x
    stair_height = 0
    for i in range(num_stones_up):
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        stair_height += step_height
        terrain.height_field_raw[dis_x:dis_x+delta_x_stair, :] = stair_height
        dis_x += delta_x_stair
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x

    # parkour gap
    for i in range(num_gaps):
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        rand_x = np.random.randint(dis_gap_x_min, dis_gap_x_max)
        if i == 0:
            terrain.height_field_raw[dis_x:dis_x+rand_x-gap_size//2, :] = stair_height
        else:
            terrain.height_field_raw[dis_x+gap_size//2:dis_x+rand_x-gap_size//2, :] = stair_height
        dis_x += rand_x
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x
        if i == num_gaps - 1:
            rand_x = np.random.randint(dis_gap_x_min, dis_gap_x_max)
            terrain.height_field_raw[dis_x+gap_size//2:dis_x+rand_x, :] = stair_height
            dis_x += rand_x
            if use_half_valid_width:
                terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
                terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0
            last_dis_x = dis_x

    # parkour stair down
    for i in range(num_stones_down):
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        stair_height -= step_height
        terrain.height_field_raw[dis_x:dis_x+delta_x_stair, ] = stair_height
        dis_x += delta_x_stair
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x

    # parkour hurdle
    for i in range(num_stones_hurdle):
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        rand_x = np.random.randint(dis_hurdle_x_min, dis_hurdle_x_max)
        hurdle_len = np.random.randint(hurdle_len_min, hurdle_len_max + 1)
        dis_x += rand_x
        terrain.height_field_raw[dis_x-hurdle_len//2:dis_x+hurdle_len//2, :] = np.random.randint(hurdle_height_min, hurdle_height_max)
        if use_half_valid_width:
            terrain.height_field_raw[dis_x-hurdle_len//2:dis_x+hurdle_len//2, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[dis_x-hurdle_len//2:dis_x+hurdle_len//2, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


# ============================================================
# Mixed terrain helper functions
# ============================================================

def _fill_flat_transition(terrain, start_x, length, height, mid_y, half_valid_width, use_half_valid_width):
    """Fill a flat horizontal platform at start_x with given height. Returns end_x."""
    length_px = round(length / terrain.horizontal_scale)
    end_x = start_x + length_px
    terrain.height_field_raw[start_x:end_x, :] = height
    if use_half_valid_width:
        terrain.height_field_raw[start_x:end_x, :mid_y - half_valid_width] = 0
        terrain.height_field_raw[start_x:end_x, mid_y + half_valid_width:] = 0
    return end_x

def _fill_stairs_up(terrain, start_x, num_steps, step_width, step_height,
                    mid_y, half_valid_width, use_half_valid_width,
                    y_range=[-0.1, 0.1]):
    """Fill ascending stairs from start_x. Returns (end_x, current_height).

    step_width and step_height are in PIXELS (already converted from meters).
    y_range is in meters (converted internally).
    """
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    dis_x = start_x
    last_dis_x = dis_x
    current_height = 0
    for i in range(num_steps):
        rand_y = np.random.randint(dis_y_min, dis_y_max) if dis_y_min < dis_y_max else 0
        current_height += step_height
        terrain.height_field_raw[dis_x:dis_x + step_width, :] = current_height
        dis_x += step_width
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width:] = 0
        last_dis_x = dis_x
    return dis_x, current_height

def _fill_stairs_down(terrain, start_x, num_steps, step_width, step_height,
                      current_height, mid_y, half_valid_width, use_half_valid_width,
                      y_range=[-0.1, 0.1]):
    """Fill descending stairs from start_x back to height 0. Returns (end_x, final_height=0).

    step_width and step_height are in PIXELS (already converted from meters).
    y_range is in meters (converted internally).
    num_steps and step_height should match stairs_up to guarantee end height = 0.
    """
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    dis_x = start_x
    last_dis_x = dis_x
    for i in range(num_steps):
        rand_y = np.random.randint(dis_y_min, dis_y_max) if dis_y_min < dis_y_max else 0
        current_height -= step_height
        terrain.height_field_raw[dis_x:dis_x + step_width, :] = current_height
        dis_x += step_width
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width:] = 0
        last_dis_x = dis_x
    return dis_x, current_height


# ============================================================
# Mixed terrain generation functions
# ============================================================

def mixed_precise_terrain(terrain, step_width=0.3, step_height=0.2,
                          num_stones_up=4, num_stones_down=4,
                          gap_size=0.6, gap_x_range=[1.6, 2.4], num_gaps=2,
                          y_range=[-0.1, 0.1],
                          half_valid_width=[0.5, 1],
                          pad_width=0.1, pad_height=0.5,
                          use_half_valid_width=False,
                          platform_len=2.0, transition_len=0.5):
    """Mixed terrain: stairs_up + gaps (with height variation) + stairs_down.
    Category: precise stepping. Randomizes stair counts for diversity."""
    mid_y = terrain.length // 2

    # Randomize stair counts for diversity (±1 from specified)
    actual_up = num_stones_up + np.random.randint(-1, 1)
    actual_up = max(2, actual_up)
    actual_down = actual_up  # match to guarantee end height = 0

    delta_x_stair = round(step_width / terrain.horizontal_scale)
    step_height_px = round(step_height / terrain.vertical_scale)
    half_valid_width_px = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    gap_size_px = round(gap_size / terrain.horizontal_scale)
    dis_gap_x_min = round(gap_x_range[0] / terrain.horizontal_scale) + gap_size_px
    dis_gap_x_max = round(gap_x_range[1] / terrain.horizontal_scale) + gap_size_px

    # Start platform
    dis_x = _fill_flat_transition(terrain, 0, platform_len, 0, mid_y, half_valid_width_px, use_half_valid_width)

    # Stairs up
    dis_x, stair_height = _fill_stairs_up(terrain, dis_x, actual_up, delta_x_stair, step_height_px,
                                           mid_y, half_valid_width_px, use_half_valid_width, y_range)

    # Flat transition at elevated height
    dis_x = _fill_flat_transition(terrain, dis_x, transition_len, stair_height, mid_y, half_valid_width_px, use_half_valid_width)

    # Gaps at elevated height with random platform height offsets for diversity
    last_dis_x = dis_x
    height_offset_max = step_height_px // 3  # small height variation on gap platforms
    for i in range(num_gaps):
        rand_y = np.random.randint(dis_y_min, dis_y_max) if dis_y_min < dis_y_max else 0
        rand_x = np.random.randint(dis_gap_x_min, dis_gap_x_max)
        h_offset = np.random.randint(-height_offset_max, height_offset_max + 1) if height_offset_max > 0 else 0
        platform_h = stair_height + h_offset
        if i == 0:
            terrain.height_field_raw[dis_x:dis_x + rand_x - gap_size_px // 2, :] = platform_h
        else:
            terrain.height_field_raw[dis_x + gap_size_px // 2:dis_x + rand_x - gap_size_px // 2, :] = platform_h
        dis_x += rand_x
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width_px] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width_px:] = 0
        last_dis_x = dis_x
        if i == num_gaps - 1:
            rand_x = np.random.randint(dis_gap_x_min, dis_gap_x_max)
            terrain.height_field_raw[dis_x + gap_size_px // 2:dis_x + rand_x, :] = stair_height
            dis_x += rand_x
            if use_half_valid_width:
                terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width_px] = 0
                terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width_px:] = 0
            last_dis_x = dis_x

    # Flat transition before stairs down
    dis_x = _fill_flat_transition(terrain, dis_x, transition_len, stair_height, mid_y, half_valid_width_px, use_half_valid_width)

    # Stairs down (same num_steps and step_height to guarantee end height = 0)
    dis_x, _ = _fill_stairs_down(terrain, dis_x, actual_down, delta_x_stair, step_height_px,
                                  stair_height, mid_y, half_valid_width_px, use_half_valid_width, y_range)

    # Pad edges
    pad_w = int(pad_width // terrain.horizontal_scale)
    pad_h = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_w] = pad_h
    terrain.height_field_raw[:, -pad_w:] = pad_h
    terrain.height_field_raw[:pad_w, :] = pad_h
    terrain.height_field_raw[-pad_w:, :] = pad_h

def mixed_dynamic_terrain(terrain, step_width=0.3, step_height=0.2,
                          num_stones_up=4, num_stones_down=4,
                          hurdle_len_range=[0.2, 0.3], hurdle_height_range=[0.2, 0.3],
                          hurdle_x_range=[1.6, 2.4], num_hurdles=2,
                          y_range=[-0.1, 0.1],
                          half_valid_width=[0.5, 1],
                          pad_width=0.1, pad_height=0.5,
                          use_half_valid_width=False,
                          platform_len=2.0, transition_len=0.5):
    """Mixed terrain: stairs_up + hurdles on elevated floor + stairs_down.
    Category: dynamic crossing.
    Fills entire hurdle section floor first, then places hurdles on top to avoid overwrite bugs.
    Randomizes stair counts for diversity."""
    mid_y = terrain.length // 2

    # Randomize stair counts for diversity (±1 from specified)
    actual_up = num_stones_up + np.random.randint(-1, 1)
    actual_up = max(2, actual_up)
    actual_down = actual_up  # match to guarantee end height = 0

    delta_x_stair = round(step_width / terrain.horizontal_scale)
    step_height_px = round(step_height / terrain.vertical_scale)
    half_valid_width_px = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    hurdle_len_max = round(hurdle_len_range[1] / terrain.horizontal_scale)
    hurdle_len_min = round(hurdle_len_range[0] / terrain.horizontal_scale)
    hurdle_height_max = round(hurdle_height_range[1] / terrain.vertical_scale)
    hurdle_height_min = round(hurdle_height_range[0] / terrain.vertical_scale)
    dis_hurdle_x_min = round(hurdle_x_range[0] / terrain.horizontal_scale)
    dis_hurdle_x_max = round(hurdle_x_range[1] / terrain.horizontal_scale)

    # Start platform
    dis_x = _fill_flat_transition(terrain, 0, platform_len, 0, mid_y, half_valid_width_px, use_half_valid_width)

    # Stairs up
    dis_x, stair_height = _fill_stairs_up(terrain, dis_x, actual_up, delta_x_stair, step_height_px,
                                           mid_y, half_valid_width_px, use_half_valid_width, y_range)

    # Flat transition at elevated height
    dis_x = _fill_flat_transition(terrain, dis_x, transition_len, stair_height, mid_y, half_valid_width_px, use_half_valid_width)

    # Pre-calculate hurdle layout with independently random segment lengths
    # (front / between / back) to avoid fixed front-length bias.
    hurdle_info = []
    for i in range(num_hurdles):
        hurdle_len = np.random.randint(hurdle_len_min, hurdle_len_max + 1)
        hurdle_h = stair_height + np.random.randint(hurdle_height_min, hurdle_height_max)
        hurdle_info.append((hurdle_len, hurdle_h))

    if num_hurdles > 0:
        # Partition the sampled section length with bounded randomness to
        # distribute spacing across the front, middle and back segments.
        base_total_len = sum(
            np.random.randint(dis_hurdle_x_min, dis_hurdle_x_max)
            for _ in range(num_hurdles)
        )
        trailing = round(0.3 / terrain.horizontal_scale)
        hurdle_section_len = base_total_len + trailing

        num_segments = num_hurdles + 1
        weights = np.random.uniform(0.8, 1.2, size=num_segments)
        section_segments = np.maximum(1, np.round(weights / np.sum(weights) * hurdle_section_len).astype(int))
        diff = int(hurdle_section_len - np.sum(section_segments))
        while diff != 0:
            idx = np.random.randint(0, num_segments)
            if diff > 0:
                section_segments[idx] += 1
                diff -= 1
            elif section_segments[idx] > 1:
                section_segments[idx] -= 1
                diff += 1
        section_segments = section_segments.tolist()
    else:
        section_segments = []
        hurdle_section_len = 0

    # Fill entire hurdle section floor at stair_height
    hurdle_section_start = dis_x
    terrain.height_field_raw[dis_x:dis_x + hurdle_section_len, :] = stair_height

    # Place hurdles on top using independently random front/middle/back distances
    cursor = dis_x
    for k, (hurdle_len, hurdle_h) in enumerate(hurdle_info):
        cursor += section_segments[k]
        terrain.height_field_raw[cursor - hurdle_len // 2:cursor + hurdle_len // 2, :] = hurdle_h

    dis_x += hurdle_section_len

    # Apply half_valid_width to entire hurdle section
    if use_half_valid_width:
        terrain.height_field_raw[hurdle_section_start:dis_x, :mid_y - half_valid_width_px] = 0
        terrain.height_field_raw[hurdle_section_start:dis_x, mid_y + half_valid_width_px:] = 0

    # Flat transition before stairs down
    dis_x = _fill_flat_transition(terrain, dis_x, transition_len, stair_height, mid_y, half_valid_width_px, use_half_valid_width)

    # Stairs down
    dis_x, _ = _fill_stairs_down(terrain, dis_x, actual_down, delta_x_stair, step_height_px,
                                  stair_height, mid_y, half_valid_width_px, use_half_valid_width, y_range)

    # Pad edges
    pad_w = int(pad_width // terrain.horizontal_scale)
    pad_h = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_w] = pad_h
    terrain.height_field_raw[:, -pad_w:] = pad_h
    terrain.height_field_raw[:pad_w, :] = pad_h
    terrain.height_field_raw[-pad_w:, :] = pad_h

def mixed_steady_terrain(terrain, slope_angle=0.4, roughness=0.03,
                         num_discrete_bumps=6,
                         half_valid_width=[0.5, 1],
                         pad_width=0.1, pad_height=0.5,
                         use_half_valid_width=False,
                         platform_len=2.0, top_platform_len_range=[1.2, 1.8],
                         end_flat_len=1.0):
    """Mixed terrain: smooth slope up + rough flat top + smooth slope down.
    Category: steady walking. Uses smooth per-column height (no per-column noise)
    with discrete bumps on the flat top for variety.

    slope_angle is in radians and controls terrain difficulty directly.
    """
    mid_y = terrain.length // 2
    half_valid_width_px = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    # Start platform
    platform_px = round(platform_len / terrain.horizontal_scale)
    terrain.height_field_raw[0:platform_px, :] = 0

    # Layout: platform | slope_up | top_platform(random) | slope_down | end_flat
    top_platform_px = round(np.random.uniform(top_platform_len_range[0], top_platform_len_range[1]) / terrain.horizontal_scale)
    top_platform_px = max(1, top_platform_px)
    end_flat_px = max(0, round(end_flat_len / terrain.horizontal_scale))

    max_top_px = max(1, terrain.width - platform_px - end_flat_px - 2)
    top_platform_px = min(top_platform_px, max_top_px)

    remaining = terrain.width - platform_px - top_platform_px - end_flat_px
    slope_len = max(0, remaining // 2)

    slope_len_m = max(slope_len * terrain.horizontal_scale, terrain.horizontal_scale)
    peak_height_m = np.tan(max(0.0, slope_angle)) * slope_len_m
    peak_height_px = max(0, round(peak_height_m / terrain.vertical_scale))

    # Smooth slope up (linear, no per-column noise)
    dis_x = platform_px
    if slope_len > 0:
        for x in range(slope_len):
            h = round(peak_height_px * (x + 1) / slope_len)
            terrain.height_field_raw[dis_x + x, :] = h
    dis_x += slope_len

    # Flat top platform with discrete bumps for roughness
    terrain.height_field_raw[dis_x:dis_x + top_platform_px, :] = peak_height_px
    roughness_px = round(roughness / terrain.vertical_scale)
    if roughness_px > 0:
        for _ in range(num_discrete_bumps):
            bump_x = np.random.randint(dis_x, max(dis_x + 1, dis_x + top_platform_px))
            bump_len_x = np.random.randint(5, 20)
            bump_y_center = np.random.randint(mid_y - half_valid_width_px // 2, mid_y + half_valid_width_px // 2 + 1)
            bump_half_w = np.random.randint(5, 30)
            h_offset = np.random.randint(-roughness_px, roughness_px + 1)
            y_start = max(0, bump_y_center - bump_half_w)
            y_end = min(terrain.length, bump_y_center + bump_half_w)
            x_end = min(dis_x + top_platform_px, bump_x + bump_len_x)
            terrain.height_field_raw[bump_x:x_end, y_start:y_end] = peak_height_px + h_offset
    dis_x += top_platform_px

    # Smooth slope down (linear, symmetric)
    if slope_len > 0:
        for x in range(slope_len):
            h = round(peak_height_px * (1 - (x + 1) / slope_len))
            terrain.height_field_raw[dis_x + x, :] = h
    dis_x += slope_len

    # Reserved end flat area
    if end_flat_px > 0:
        end_x = min(terrain.width, dis_x + end_flat_px)
        terrain.height_field_raw[dis_x:end_x, :] = 0
        dis_x = end_x

    # Apply half_valid_width masking
    if use_half_valid_width:
        terrain.height_field_raw[:, :mid_y - half_valid_width_px] = 0
        terrain.height_field_raw[:, mid_y + half_valid_width_px:] = 0

    # Pad edges
    pad_w = int(pad_width // terrain.horizontal_scale)
    pad_h = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_w] = pad_h
    terrain.height_field_raw[:, -pad_w:] = pad_h
    terrain.height_field_raw[:pad_w, :] = pad_h
    terrain.height_field_raw[-pad_w:, :] = pad_h

def mixed_cross_terrain(terrain, step_width=0.3, step_height=0.2,
                        num_stones_up=3, num_stones_down=3,
                        gap_size=0.6, gap_x_range=[1.2, 1.6], num_gaps=1,
                        hurdle_len_range=[0.2, 0.3], hurdle_height_range=[0.2, 0.3],
                        hurdle_x_range=[1.2, 1.6], num_hurdles=1,
                        y_range=[-0.1, 0.1],
                        half_valid_width=[0.5, 1],
                        pad_width=0.1, pad_height=0.5,
                        use_half_valid_width=False,
                        platform_len=2.0, transition_len=0.5):
    """Mixed terrain: stairs_up + gaps + hurdles + stairs_down. Category: dynamic crossing.
    Fills hurdle section floor first, then places hurdles on top to avoid overwrite bugs.
    Randomizes stair counts for diversity."""
    mid_y = terrain.length // 2

    # Randomize stair counts for diversity (±1 from specified)
    actual_up = num_stones_up + np.random.randint(-1, 1)
    actual_up = max(2, actual_up)
    actual_down = actual_up  # match to guarantee end height = 0

    delta_x_stair = round(step_width / terrain.horizontal_scale)
    step_height_px = round(step_height / terrain.vertical_scale)
    half_valid_width_px = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    gap_size_px = round(gap_size / terrain.horizontal_scale)
    dis_gap_x_min = round(gap_x_range[0] / terrain.horizontal_scale) + gap_size_px
    dis_gap_x_max = round(gap_x_range[1] / terrain.horizontal_scale) + gap_size_px

    hurdle_len_max = round(hurdle_len_range[1] / terrain.horizontal_scale)
    hurdle_len_min = round(hurdle_len_range[0] / terrain.horizontal_scale)
    hurdle_height_max = round(hurdle_height_range[1] / terrain.vertical_scale)
    hurdle_height_min = round(hurdle_height_range[0] / terrain.vertical_scale)
    dis_hurdle_x_min = round(hurdle_x_range[0] / terrain.horizontal_scale)
    dis_hurdle_x_max = round(hurdle_x_range[1] / terrain.horizontal_scale)

    # Start platform
    dis_x = _fill_flat_transition(terrain, 0, platform_len, 0, mid_y, half_valid_width_px, use_half_valid_width)

    # Stairs up
    dis_x, stair_height = _fill_stairs_up(terrain, dis_x, actual_up, delta_x_stair, step_height_px,
                                           mid_y, half_valid_width_px, use_half_valid_width, y_range)

    # Transition
    dis_x = _fill_flat_transition(terrain, dis_x, transition_len, stair_height, mid_y, half_valid_width_px, use_half_valid_width)

    def _apply_gap_section(section_start_x):
        section_dis_x = section_start_x
        last_dis_x = section_dis_x
        for i in range(num_gaps):
            rand_y = np.random.randint(dis_y_min, dis_y_max) if dis_y_min < dis_y_max else 0
            rand_x = np.random.randint(dis_gap_x_min, dis_gap_x_max)
            if i == 0:
                terrain.height_field_raw[section_dis_x:section_dis_x + rand_x - gap_size_px // 2, :] = stair_height
            else:
                terrain.height_field_raw[section_dis_x + gap_size_px // 2:section_dis_x + rand_x - gap_size_px // 2, :] = stair_height
            section_dis_x += rand_x
            if use_half_valid_width:
                terrain.height_field_raw[last_dis_x:section_dis_x, :mid_y + rand_y - half_valid_width_px] = 0
                terrain.height_field_raw[last_dis_x:section_dis_x, mid_y + rand_y + half_valid_width_px:] = 0
            last_dis_x = section_dis_x
            if i == num_gaps - 1:
                rand_x = np.random.randint(dis_gap_x_min, dis_gap_x_max)
                terrain.height_field_raw[section_dis_x + gap_size_px // 2:section_dis_x + rand_x, :] = stair_height
                section_dis_x += rand_x
                if use_half_valid_width:
                    terrain.height_field_raw[last_dis_x:section_dis_x, :mid_y + rand_y - half_valid_width_px] = 0
                    terrain.height_field_raw[last_dis_x:section_dis_x, mid_y + rand_y + half_valid_width_px:] = 0
                last_dis_x = section_dis_x
        return section_dis_x

    def _apply_hurdle_section(section_start_x):
        # Pre-calculate hurdle layout with independently random segment lengths
        # (front / between / back) to avoid fixed front-length bias.
        hurdle_info = []
        for i in range(num_hurdles):
            hurdle_len = np.random.randint(hurdle_len_min, hurdle_len_max + 1)
            hurdle_h = stair_height + np.random.randint(hurdle_height_min, hurdle_height_max)
            hurdle_info.append((hurdle_len, hurdle_h))

        if num_hurdles > 0:
            # Randomly split the sampled section length into bounded segments.
            base_total_len = sum(
                np.random.randint(dis_hurdle_x_min, dis_hurdle_x_max)
                for _ in range(num_hurdles)
            )
            trailing = round(0.0 / terrain.horizontal_scale)
            hurdle_section_len = base_total_len + trailing

            num_segments = num_hurdles + 1
            weights = np.random.uniform(0.8, 1.2, size=num_segments)
            section_segments = np.maximum(1, np.round(weights / np.sum(weights) * hurdle_section_len).astype(int))
            diff = int(hurdle_section_len - np.sum(section_segments))
            while diff != 0:
                idx = np.random.randint(0, num_segments)
                if diff > 0:
                    section_segments[idx] += 1
                    diff -= 1
                elif section_segments[idx] > 1:
                    section_segments[idx] -= 1
                    diff += 1
            section_segments = section_segments.tolist()
        else:
            section_segments = []
            hurdle_section_len = 0

        # Fill entire hurdle section floor at stair_height
        terrain.height_field_raw[section_start_x:section_start_x + hurdle_section_len, :] = stair_height

        # Place hurdles on top using independently random front/middle/back distances
        cursor = section_start_x
        for k, (hurdle_len, hurdle_h) in enumerate(hurdle_info):
            cursor += section_segments[k]
            terrain.height_field_raw[cursor - hurdle_len // 2:cursor + hurdle_len // 2, :] = hurdle_h

        section_end_x = section_start_x + hurdle_section_len
        if use_half_valid_width:
            terrain.height_field_raw[section_start_x:section_end_x, :mid_y - half_valid_width_px] = 0
            terrain.height_field_raw[section_start_x:section_end_x, mid_y + half_valid_width_px:] = 0
        return section_end_x

    # Randomize order of gap and hurdle sections
    if np.random.rand() < 0.5:
        dis_x = _apply_gap_section(dis_x)
        dis_x = _apply_hurdle_section(dis_x)
    else:
        dis_x = _apply_hurdle_section(dis_x)
        dis_x = _apply_gap_section(dis_x)

    # Transition
    dis_x = _fill_flat_transition(terrain, dis_x, transition_len, stair_height, mid_y, half_valid_width_px, use_half_valid_width)

    # Stairs down
    dis_x, _ = _fill_stairs_down(terrain, dis_x, actual_down, delta_x_stair, step_height_px,
                                  stair_height, mid_y, half_valid_width_px, use_half_valid_width, y_range)

    # Pad edges
    pad_w = int(pad_width // terrain.horizontal_scale)
    pad_h = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_w] = pad_h
    terrain.height_field_raw[:, -pad_w:] = pad_h
    terrain.height_field_raw[:pad_w, :] = pad_h
    terrain.height_field_raw[-pad_w:, :] = pad_h

def stairs_random_platform_terrain(terrain, step_width=0.3, step_height=0.2,
                                   num_stones_up=6, num_stones_down=6,
                                   platform_interval_range=[2, 3], platform_width_range=[0.6, 0.9],
                                   stair_width_group_choices=[0.25, 0.3],
                                   y_range=[-0.1, 0.1],
                                   half_valid_width=[0.5, 1],
                                   pad_width=0.1, pad_height=0.5,
                                   use_half_valid_width=False,
                                   platform_len=2.0):
    """Stairs with random flat platforms inserted every 2-3 steps. Category: precise stepping.

    Goes up for num_stones_up steps, random-width top platform, then down for num_stones_down steps.
    Random flat platforms (width sampled from platform_width_range, in meters)
    are inserted at random intervals for transition.
    Stairs are divided by platforms; each group uses a fixed stair width sampled
    from stair_width_group_choices.
    """
    mid_y = terrain.length // 2

    step_height_px = round(step_height / terrain.vertical_scale)
    half_valid_width_px = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    if stair_width_group_choices is None or len(stair_width_group_choices) == 0:
        stair_width_group_choices = [step_width]

    def _sample_group_delta_x():
        group_step_width = float(np.random.choice(stair_width_group_choices))
        return max(1, round(group_step_width / terrain.horizontal_scale))

    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    # Start platform
    platform_len_px = round(platform_len / terrain.horizontal_scale)
    terrain.height_field_raw[0:platform_len_px, :] = 0

    dis_x = platform_len_px
    last_dis_x = dis_x
    current_height = 0
    next_platform_at = np.random.randint(platform_interval_range[0], platform_interval_range[1] + 1)
    step_count = 0
    delta_x_group = _sample_group_delta_x()

    # Stairs up with random platforms
    for i in range(num_stones_up):
        rand_y = np.random.randint(dis_y_min, dis_y_max) if dis_y_min < dis_y_max else 0
        current_height += step_height_px
        terrain.height_field_raw[dis_x:dis_x + delta_x_group, :] = current_height
        dis_x += delta_x_group
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width_px] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width_px:] = 0
        last_dis_x = dis_x
        step_count += 1

        # Insert flat platform at interval (using platform_width, not step_width)
        if step_count >= next_platform_at and i < num_stones_up - 1:
            platform_width_px = round(np.random.uniform(platform_width_range[0], platform_width_range[1]) / terrain.horizontal_scale)
            terrain.height_field_raw[dis_x:dis_x + platform_width_px, :] = current_height
            dis_x += platform_width_px
            if use_half_valid_width:
                terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width_px] = 0
                terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width_px:] = 0
            last_dis_x = dis_x
            step_count = 0
            next_platform_at = np.random.randint(platform_interval_range[0], platform_interval_range[1] + 1)
            delta_x_group = _sample_group_delta_x()

    # Top platform between up and down stairs (same random width rule as inserted platforms)
    top_platform_px = round(np.random.uniform(platform_width_range[0], platform_width_range[1]) / terrain.horizontal_scale)
    terrain.height_field_raw[dis_x:dis_x + top_platform_px, :] = current_height
    if use_half_valid_width:
        terrain.height_field_raw[dis_x:dis_x + top_platform_px, :mid_y - half_valid_width_px] = 0
        terrain.height_field_raw[dis_x:dis_x + top_platform_px, mid_y + half_valid_width_px:] = 0
    dis_x += top_platform_px
    last_dis_x = dis_x

    # Stairs down with random platforms
    step_count = 0
    next_platform_at = np.random.randint(platform_interval_range[0], platform_interval_range[1] + 1)
    delta_x_group = _sample_group_delta_x()
    for i in range(num_stones_down):
        rand_y = np.random.randint(dis_y_min, dis_y_max) if dis_y_min < dis_y_max else 0
        current_height -= step_height_px
        terrain.height_field_raw[dis_x:dis_x + delta_x_group, :] = current_height
        dis_x += delta_x_group
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width_px] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width_px:] = 0
        last_dis_x = dis_x
        step_count += 1

        if step_count >= next_platform_at and i < num_stones_down - 1:
            platform_width_px = round(np.random.uniform(platform_width_range[0], platform_width_range[1]) / terrain.horizontal_scale)
            terrain.height_field_raw[dis_x:dis_x + platform_width_px, :] = current_height
            dis_x += platform_width_px
            if use_half_valid_width:
                terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width_px] = 0
                terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width_px:] = 0
            last_dis_x = dis_x
            step_count = 0
            next_platform_at = np.random.randint(platform_interval_range[0], platform_interval_range[1] + 1)
            delta_x_group = _sample_group_delta_x()

    # Pad edges
    pad_w = int(pad_width // terrain.horizontal_scale)
    pad_h = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_w] = pad_h
    terrain.height_field_raw[:, -pad_w:] = pad_h
    terrain.height_field_raw[:pad_w, :] = pad_h
    terrain.height_field_raw[-pad_w:, :] = pad_h

def experimental_terrain(terrain,
                platform_len=2,
                platform_height=0.,
                num_stones_up=4,
                num_stones_down=4,
                step_width=0.3,
                step_height = 0.2,
                step_height_up=None,
                step_height_down=None,
                num_gaps=2,
                gap_size=0.6,
                gap_x_range=[1.6, 2.4],
                num_stones_hurdle=2,
                hurdle_len_range=[0.2, 0.3],
                hurdle_height_range=[0.2, 0.3],
                hurdle_x_range=[1.6, 2.4],
                y_range=[-0.1, 0.1],
                half_valid_width=[0.5, 1],
                pad_width=0.1,
                pad_height=0.5,
                use_half_valid_width=False):
    mid_y = terrain.length // 2  # length is actually y width

    delta_x_stair = round(step_width / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    # Use step_height when a separate ascent or descent height is not provided.
    if step_height_up is None:
        step_height_up = step_height
    if step_height_down is None:
        step_height_down = step_height

    step_height_up = round(step_height_up / terrain.vertical_scale)
    step_height_down = round(step_height_down / terrain.vertical_scale)

    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    gap_size = round(gap_size / terrain.horizontal_scale)
    dis_gap_x_min = round(gap_x_range[0] / terrain.horizontal_scale) + gap_size
    dis_gap_x_max = round(gap_x_range[1] / terrain.horizontal_scale) + gap_size

    hurdle_len_max = round(hurdle_len_range[1] / terrain.horizontal_scale)
    hurdle_len_min = round(hurdle_len_range[0] / terrain.horizontal_scale)
    hurdle_height_max = round(hurdle_height_range[1] / terrain.vertical_scale)
    hurdle_height_min = round(hurdle_height_range[0] / terrain.vertical_scale)
    dis_hurdle_x_min = round(hurdle_x_range[0] / terrain.horizontal_scale)
    dis_hurdle_x_max = round(hurdle_x_range[1] / terrain.horizontal_scale)

    # platform
    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    # parkour stair up
    dis_x = platform_len
    last_dis_x = dis_x
    stair_height = 0
    for i in range(num_stones_up):
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        stair_height += step_height_up
        terrain.height_field_raw[dis_x:dis_x+delta_x_stair, :] = stair_height
        dis_x += delta_x_stair
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x

    # parkour gap
    for i in range(num_gaps):
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        rand_x = np.random.randint(dis_gap_x_min, dis_gap_x_max)
        if i == 0:
            terrain.height_field_raw[dis_x:dis_x+rand_x-gap_size//2, :] = stair_height
        else:
            terrain.height_field_raw[dis_x+gap_size//2:dis_x+rand_x-gap_size//2, :] = stair_height
        dis_x += rand_x
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x
        if i == num_gaps - 1:
            rand_x = np.random.randint(dis_gap_x_min, dis_gap_x_max)
            terrain.height_field_raw[dis_x+gap_size//2:dis_x+rand_x, :] = stair_height
            dis_x += rand_x
            if use_half_valid_width:
                terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
                terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0
            last_dis_x = dis_x

    # parkour stair down
    for i in range(num_stones_down):
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        stair_height -= step_height_down
        terrain.height_field_raw[dis_x:dis_x+delta_x_stair, ] = stair_height
        dis_x += delta_x_stair
        if use_half_valid_width:
            terrain.height_field_raw[last_dis_x:dis_x, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[last_dis_x:dis_x, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x

    # parkour hurdle
    for i in range(num_stones_hurdle):
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        rand_x = np.random.randint(dis_hurdle_x_min, dis_hurdle_x_max)
        hurdle_len = np.random.randint(hurdle_len_min, hurdle_len_max + 1)
        dis_x += rand_x
        terrain.height_field_raw[dis_x-hurdle_len//2:dis_x+hurdle_len//2, :] = np.random.randint(hurdle_height_min, hurdle_height_max)
        if use_half_valid_width:
            terrain.height_field_raw[dis_x-hurdle_len//2:dis_x+hurdle_len//2, :mid_y+rand_y-half_valid_width] = 0
            terrain.height_field_raw[dis_x-hurdle_len//2:dis_x+hurdle_len//2, mid_y+rand_y+half_valid_width:] = 0
        last_dis_x = dis_x

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height
