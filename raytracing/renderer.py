"""Camera rays for simulated CAP depth.

Derived from ashawkey/raytracing. See LICENSE for the upstream MIT notice.
"""

from collections import OrderedDict

import torch


class CameraProjectionCache:
    """Reuse camera-space geometry for the input and target cameras."""

    def __init__(self):
        self._entries = OrderedDict()

    def get(self, key, intrinsics, compute):
        if torch.is_grad_enabled() or any(not torch.is_tensor(value) or value.is_inference()
                                         for value in intrinsics):
            return compute()
        key = (key, tuple((id(value), value._version) for value in intrinsics))
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key][1]
        if len(self._entries) == 4:
            self._entries.popitem(last=False)
        value = compute()
        # Keep the intrinsics alive while their identities are in the cache key.
        self._entries[key] = (intrinsics, value)
        return value


@torch.cuda.amp.autocast(enabled=False)
def get_rays(poses, intrinsics, H, W, *, use_parallel_intrinsics=False,
             pixel_window=None, projection_cache=None):
    """Generate world-space rays for an image or an in-bounds crop.

    Pixel windows are (top, bottom, left, right) in the original image.
    """
    if projection_cache is not None:
        window = None if pixel_window is None else tuple(pixel_window)
        key = ("directions", poses.shape[0], poses.device, H, W, window,
               use_parallel_intrinsics, torch.get_default_dtype())
        directions = projection_cache.get(
            key, intrinsics,
            lambda: _camera_directions(poses, intrinsics, H, W,
                                       use_parallel_intrinsics, pixel_window),
        )
    else:
        directions = _camera_directions(poses, intrinsics, H, W,
                                        use_parallel_intrinsics, pixel_window)
    rays_d = directions @ poses[:, :3, :3].transpose(-1, -2)
    rays_o = poses[..., :3, 3][..., None, :].expand_as(rays_d)
    return {"rays_o": rays_o, "rays_d": rays_d}


def _camera_directions(poses, intrinsics, H, W, use_parallel_intrinsics, pixel_window):
    device = poses.device
    B = poses.shape[0]
    fx, fy, cx, cy = intrinsics
    if use_parallel_intrinsics:
        fx, fy, cx, cy = fx[:, None], fy[:, None], cx[:, None], cy[:, None]

    columns = torch.linspace(0, W - 1, W, device=device)
    rows = torch.linspace(0, H - 1, H, device=device)
    if pixel_window is not None:
        top, bottom, left, right = pixel_window
        if not (0 <= top < bottom <= H and 0 <= left < right <= W):
            raise ValueError("Pixel window must be inside the image")
        columns = columns[left:right]
        rows = rows[top:bottom]
        H, W = bottom - top, right - left
    i, j = torch.meshgrid(columns, rows, indexing="ij")
    i = i.t().reshape([1, H*W]).expand([B, H*W]) + 0.5
    j = j.t().reshape([1, H*W]).expand([B, H*W]) + 0.5

    zs = torch.ones_like(i)
    xs = (i - cx) / fx * zs
    ys = (j - cy) / fy * zs
    directions = torch.stack((xs, ys, zs), dim=-1)
    directions = directions / torch.norm(directions, dim=-1, keepdim=True)
    return directions

