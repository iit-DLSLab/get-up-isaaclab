"""Small helpers shared by the MDP terms of the manager-based get up env."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Names of the legs, in the order used by every per-foot term (and by the deploy)
FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
HIPS = ["FL_hip", "FR_hip", "RL_hip", "RR_hip"]
THIGHS = ["FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh"]
CALVES = ["FL_calf", "FR_calf", "RL_calf", "RR_calf"]


def t(x):
    """Isaac Lab 3 data buffers are warp-backed proxies: return the torch view (tensors are returned unchanged)."""
    return x.torch if hasattr(x, "torch") else x


def resolve_env_ids(env: ManagerBasedRLEnv, env_ids) -> torch.Tensor:
    """Environment ids as a long tensor on the env device (None or a slice means all the envs)."""
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids if env_ids is not None else slice(None)]
    if not torch.is_tensor(env_ids):
        try:
            import warp as wp

            env_ids = wp.to_torch(env_ids)
        except Exception:
            env_ids = torch.as_tensor(env_ids, device=env.device)
    return env_ids.to(device=env.device, dtype=torch.long)


def feet_contacts(contact_sensor, body_ids, threshold: float = 1.0) -> torch.Tensor:
    """Contact of each foot over the sensor history (max of the force norms above the threshold)."""
    forces = t(contact_sensor.data.net_forces_w_history)[:, :, body_ids, :]
    return forces.norm(dim=-1).max(dim=1)[0] > threshold


# Terrain under the base, from the pose height scanner ----------------------------------------------------------------


def clean_hits_z(scanner) -> torch.Tensor:
    hits = t(scanner.data.ray_hits_w)[..., 2]
    hits = torch.nan_to_num(hits, nan=0.0, posinf=1.0, neginf=-1.0)
    return torch.clip(hits, min=-5, max=5)


def terrain_height_under_base(scanner) -> torch.Tensor:
    """Mean terrain height measured by the pose height scanner."""
    return torch.mean(clean_hits_z(scanner), dim=1)


def terrain_pitch(scanner, device) -> torch.Tensor:
    """Terrain pitch under the base, from the front and back halves of the pose height scanner."""
    heights = clean_hits_z(scanner)
    pattern_cfg = scanner.cfg.pattern_cfg
    resolution = pattern_cfg.resolution
    x_points = int(round(pattern_cfg.size[0] / resolution)) + 1
    distance_between_front_and_back = (x_points / 2) * resolution
    half = int(x_points / 2)
    cols_back = (torch.arange(0, heights.shape[1], x_points).unsqueeze(1) + torch.arange(half)).flatten().to(device)
    cols_front = (torch.arange(half, heights.shape[1], x_points).unsqueeze(1) + torch.arange(half)).flatten().to(device)
    delta_z = torch.mean(heights[:, cols_front], dim=1) - torch.mean(heights[:, cols_back], dim=1)
    return -torch.atan2(delta_z, torch.tensor(distance_between_front_and_back, device=device))
