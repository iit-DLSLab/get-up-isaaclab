"""Event terms of the get up env, besides the Isaac Lab ones.

The robot reset spawns the robot around the origin of its terrain tile with a random orientation (upside down, on a
side, ...) and random joint positions: the policy has to get up from there. The actuator randomizations are the ones
of the actuator models of the repo (Pace delay): the gains, joint friction and armature use the Isaac Lab events.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .utils import resolve_env_ids, t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_root_state_get_up(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    xy_range: tuple[float, float] = (-2.0, 2.0),
    num_upright_envs: int = 500,
):
    """Default root state at the env origin, shifted by a uniform xy offset in xy_range [m], with zero velocity and a
    uniform random orientation. The envs with id <= num_upright_envs keep the default (upright) orientation, when
    the env has more envs than that."""
    asset = env.scene[asset_cfg.name]
    ids = resolve_env_ids(env, env_ids)
    root_pose = t(asset.data.default_root_pose)[ids].clone()
    root_vel = t(asset.data.default_root_vel)[ids].clone()
    root_pose[:, :3] += env.scene.env_origins[ids]
    root_pose[:, 0:2] += torch.empty_like(root_pose[:, 0:2]).uniform_(*xy_range)

    random_quat = math_utils.random_orientation(len(ids), device=env.device)
    if env.num_envs > num_upright_envs:
        upright = ids <= num_upright_envs
        random_quat[upright] = root_pose[upright, 3:7]
    root_pose[:, 3:7] = random_quat

    asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
    asset.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=ids)


def reset_joints_get_up(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    position_range: tuple[float, float] = (-3.14159, 3.14159),
):
    """Default joint positions plus a uniform offset in position_range [rad], clamped to the joint limits (the hard
    ones, not the soft ones), and the default joint velocities."""
    asset = env.scene[asset_cfg.name]
    ids = resolve_env_ids(env, env_ids)
    joint_pos = t(asset.data.default_joint_pos)[ids].clone()
    joint_vel = t(asset.data.default_joint_vel)[ids].clone()
    joint_pos += torch.empty_like(joint_pos).uniform_(*position_range)
    limits = t(asset.data.default_joint_pos_limits)[0]
    joint_pos = torch.clamp(joint_pos, limits[:, 0], limits[:, 1])
    asset.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
    asset.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=ids)


def randomize_pace_actuator_delay(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    min_delay: int = 0,
    max_delay: int | None = None,
):
    """Delay of the Pace actuators (actuators/pace_actuator.py), an integer number of physics steps in
    [min_delay, max_delay] sampled per env. max_delay None: the largest max_delay of the actuator cfgs of the asset.
    The Pace actuators do not resample their delay at reset by themselves."""
    if min_delay < 0:
        raise ValueError(f"min_delay must be >= 0, got {min_delay}.")
    asset = env.scene[asset_cfg.name]
    if max_delay is None:
        max_delay = max(
            [int(getattr(actuator.cfg, "max_delay", 0) or 0) for actuator in asset.actuators.values()], default=0
        )
    if max_delay < min_delay:
        raise ValueError(f"max_delay must be >= min_delay, got [{min_delay}, {max_delay}].")

    env_ids = resolve_env_ids(env, env_ids)
    if len(env_ids) == 0:
        return
    delays = torch.randint(min_delay, max_delay + 1, (len(env_ids),), dtype=torch.int, device=asset.device)
    for actuator in asset.actuators.values():
        if hasattr(actuator, "update_time_lags"):
            actuator.update_time_lags(delays, env_ids)
