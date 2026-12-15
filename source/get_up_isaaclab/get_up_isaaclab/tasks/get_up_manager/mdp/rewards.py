"""Reward terms of the get up env.

Each term returns the unscaled reward: the reward manager multiplies it by the weight of the term and by step_dt.
Terms with weight 0 are not computed.

The robot is "upright" when its pitch is within ``max_orientation_error`` of the terrain pitch and its roll within
``max_orientation_error`` of zero: the height and feet placement terms are active only then.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .utils import t, terrain_height_under_base, terrain_pitch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _orientation_errors(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_name: str):
    """Base pitch error w.r.t. the terrain pitch and base roll error w.r.t. zero (the terrain roll is not measured)."""
    robot = env.scene[asset_cfg.name]
    roll, pitch, _ = math_utils.euler_xyz_from_quat(t(robot.data.root_quat_w))
    roll = torch.atan2(torch.sin(roll), torch.cos(roll))
    pitch = torch.atan2(torch.sin(pitch), torch.cos(pitch))
    return terrain_pitch(env.scene.sensors[sensor_name], env.device) - pitch, -roll


def _is_upright(env, asset_cfg, sensor_name, max_orientation_error) -> torch.Tensor:
    pitch_error, roll_error = _orientation_errors(env, asset_cfg, sensor_name)
    return (torch.abs(pitch_error) < max_orientation_error) & (torch.abs(roll_error) < max_orientation_error)


# Base tracking --------------------------------------------------------------------------------------------------------


def track_height_exp(
    env: ManagerBasedRLEnv,
    desired_base_height: float,
    max_orientation_error: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_name: str = "pose_height_scanner",
) -> torch.Tensor:
    """Base height above the terrain under it, only while upright."""
    robot = env.scene[asset_cfg.name]
    terrain_height = terrain_height_under_base(env.scene.sensors[sensor_name])
    height_error = torch.square(desired_base_height + terrain_height - t(robot.data.root_pos_w)[:, 2])
    upright = _is_upright(env, asset_cfg, sensor_name, max_orientation_error)
    return torch.exp(-height_error / 0.1) * upright


def track_orientation_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_name: str = "pose_height_scanner",
) -> torch.Tensor:
    """Base pitch aligned with the terrain pitch and zero roll."""
    pitch_error, roll_error = _orientation_errors(env, asset_cfg, sensor_name)
    return torch.exp(-(torch.square(pitch_error) + torch.square(roll_error)) / 0.1)


# Actions --------------------------------------------------------------------------------------------------------------


def action_rate_l2(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    action = env.action_manager.get_term(action_name)
    return torch.sum(torch.square(action.raw_actions - action.prev_actions), dim=1)


def action_smoothness_l2(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    action = env.action_manager.get_term(action_name)
    return torch.sum(torch.square(action.raw_actions - 2 * action.prev_actions + action.prev_prev_actions), dim=1)


# Joints ---------------------------------------------------------------------------------------------------------------


def joint_acc_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.sum(torch.square(t(env.scene[asset_cfg.name].data.joint_acc)), dim=1)


def joint_torques_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.sum(torch.square(t(env.scene[asset_cfg.name].data.applied_torque)), dim=1)


def joint_power_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Mechanical power of the joints, sum of |torque * velocity| [W]."""
    robot = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(t(robot.data.applied_torque) * t(robot.data.joint_vel)), dim=1)


# Feet -----------------------------------------------------------------------------------------------------------------


def feet_to_hip_distance_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    hip_cfg: SceneEntityCfg,
    desired_hip_offset_x: float = 0.0,
    desired_hip_offset_y: float = 0.0,
    max_orientation_error: float = 0.5,
    sensor_name: str = "pose_height_scanner",
) -> torch.Tensor:
    """Horizontal distance (heading frame) of each foot from its hip, shifted outward by the desired offsets, mean
    over the feet, only while upright."""
    robot = env.scene[asset_cfg.name]
    offset_y = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=env.device) * desired_hip_offset_y
    offset_x = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=env.device) * desired_hip_offset_x
    rot_w2h = math_utils.matrix_from_quat(math_utils.yaw_quat(t(robot.data.root_quat_w)))
    root_pos = t(robot.data.root_pos_w)[:, :3].unsqueeze(1)
    body_pos = t(robot.data.body_pos_w)
    feet_h = torch.matmul(rot_w2h.transpose(1, 2), (body_pos[:, asset_cfg.body_ids, :3] - root_pos).transpose(1, 2))
    hips_h = torch.matmul(rot_w2h.transpose(1, 2), (body_pos[:, hip_cfg.body_ids, :3] - root_pos).transpose(1, 2))
    distance_x = torch.square(feet_h[:, 0] + offset_x.unsqueeze(0) - hips_h[:, 0])
    distance_y = torch.square(feet_h[:, 1] + offset_y.unsqueeze(0) - hips_h[:, 1])
    distance = torch.mean(torch.sqrt(distance_x + distance_y), dim=1)
    return distance * _is_upright(env, asset_cfg, sensor_name, max_orientation_error)
