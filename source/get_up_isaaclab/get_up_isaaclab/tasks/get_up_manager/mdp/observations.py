"""Observation terms of the get up env, on top of
the Isaac Lab ones (imu_ang_vel, pva_projected_gravity, joint_pos_rel, joint_vel).

- the last action after the noise and the clip, and the height map of a ray caster;
- RMA, a network trained alongside the policy that estimates the actuator gains (optional);
- privileged terms of the critic.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.noise import GaussianNoiseCfg, NoiseModelWithAdditiveBiasCfg

from .utils import feet_contacts, t, terrain_height_under_base, terrain_pitch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# Proprioception -------------------------------------------------------------------------------------------------------


def last_clipped_action(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Last action of the policy after the noise and the clip (what the action rate rewards see)."""
    return env.action_manager.get_term(action_name).raw_actions


def height_map(env: ManagerBasedRLEnv, sensor_name: str, offset: float = 0.5) -> torch.Tensor:
    """Height of the scanner above the hits, minus offset, clipped to [-1, 1]."""
    scanner = env.scene.sensors[sensor_name]
    heights = t(scanner.data.pos_w)[:, 2].unsqueeze(1) - t(scanner.data.ray_hits_w)[..., 2] - offset
    heights = torch.nan_to_num(heights, nan=0.0, posinf=1.0, neginf=-1.0)
    return heights.clip(-1.0, 1.0)


def proprioceptive_estimator_input(
    env: ManagerBasedRLEnv, joint_cfg: SceneEntityCfg, action_name: str = "joint_pos"
) -> torch.Tensor:
    """One step of the input of RMA: IMU angular velocity, projected gravity, joint positions and velocities, last
    action (the terms of the policy)."""
    robot = env.scene[joint_cfg.name]
    return torch.cat(
        (
            t(env.scene.sensors["imu"].data.ang_vel_b),
            t(env.scene.sensors["pva"].data.projected_gravity_b),
            t(robot.data.joint_pos)[:, joint_cfg.joint_ids] - t(robot.data.default_joint_pos)[:, joint_cfg.joint_ids],
            t(robot.data.joint_vel)[:, joint_cfg.joint_ids],
            last_clipped_action(env, action_name),
        ),
        dim=-1,
    )


def _estimator_input_noise(env: ManagerBasedRLEnv, group: str, num_joints: int, history_length: int):
    """(noise std, bias std) of each component of the flattened input history, in the order of
    proprioceptive_estimator_input: the ones of the terms with the same name in the observation group ``group``."""
    group_cfg = getattr(env.cfg.observations, group)
    sizes = [("base_ang_vel", 3), ("projected_gravity", 3), ("joint_pos", num_joints), ("joint_vel", num_joints),
             ("actions", num_joints)]
    std = {}
    for name, _ in sizes:
        term_cfg = getattr(group_cfg, name, None)
        assert term_cfg is not None and term_cfg.noise is not None, f"No noisy term {name} in the group {group}"
        std[name] = (term_cfg.noise.noise_cfg.std, term_cfg.noise.bias_noise_cfg.std)
    terms = sizes * history_length
    noise = [std[name][0] for name, size in terms for _ in range(size)]
    bias = [std[name][1] for name, size in terms for _ in range(size)]
    return noise, bias


def _normalize(value: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
    """value / nominal, 0 where the nominal value is 0."""
    valid = nominal.abs() > torch.finfo(nominal.dtype).eps
    return torch.where(valid, value / torch.where(valid, nominal, torch.ones_like(nominal)), torch.zeros_like(value))


class actuator_gains(ManagerTermBase):
    """P and D gains of the actuators (hip, thigh, calf, each in its joint order), normalized by the nominal ones.

    The nominal gains are read when the observation manager is created, before any reset event randomizes them
    (asset.data.default_joint_stiffness reads 0 for explicit actuators such as the Pace ones)."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        robot = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        names = cfg.params.get("actuator_names", ("hip", "thigh", "calf"))
        self.nominal_stiffness = {name: robot.actuators[name].stiffness.clone() for name in names}
        self.nominal_damping = {name: robot.actuators[name].damping.clone() for name in names}

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        actuator_names: tuple[str, ...] = ("hip", "thigh", "calf"),
    ) -> torch.Tensor:
        actuators = env.scene[asset_cfg.name].actuators
        stiffness = [_normalize(actuators[name].stiffness, self.nominal_stiffness[name]) for name in actuator_names]
        damping = [_normalize(actuators[name].damping, self.nominal_damping[name]) for name in actuator_names]
        return torch.cat(stiffness + damping, dim=-1)


class rma_estimation(ManagerTermBase):
    """Rapid Motor Adaptation: estimate of the normalized actuator gains (:class:`actuator_gains`) from the history of
    :func:`proprioceptive_estimator_input`, noisy with the noise of the terms of the observation group
    ``input_noise_group`` (None for no noise). The target itself before ``ep_saving_start``. The network is trained
    every ``ep_saving_interval`` iterations from ``ep_saving_start`` to ``ep_saving_end`` and saved next to the
    exported policy (``<log_dir>/exported/rma.pth``)."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from get_up_isaaclab.tasks.supervised_learning_networks import SimpleNN

        p = cfg.params
        joint_cfg = p["joint_cfg"]
        self.gains = actuator_gains(cfg, env)
        self.history_length = p.get("history_length", 5)
        single_input = proprioceptive_estimator_input(env, joint_cfg)
        self.history = torch.zeros(env.num_envs, self.history_length, single_input.shape[1], device=env.device)
        output_size = self.gains(env, actuator_names=p.get("actuator_names", ("hip", "thigh", "calf"))).shape[1]
        self.network = SimpleNN(single_input.shape[1] * self.history_length, output_size)
        self.network.to(env.device)

        self.noise_model = None
        if p.get("input_noise_group") is not None:
            noise, bias = _estimator_input_noise(env, p["input_noise_group"], len(joint_cfg.joint_ids), self.history_length)
            noise_cfg = NoiseModelWithAdditiveBiasCfg(
                noise_cfg=GaussianNoiseCfg(mean=0.0, std=torch.tensor(noise, device=env.device), operation="add"),
                bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=torch.tensor(bias, device=env.device), operation="abs"),
            )
            self.noise_model = noise_cfg.class_type(noise_cfg, num_envs=env.num_envs, device=env.device)
            # A first call sizes the bias to the input
            self.noise_model(torch.zeros(env.num_envs, len(noise), device=env.device))

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.history[ids] = 0.0
        if self.noise_model is not None:
            self.noise_model.reset(env_ids)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        joint_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        actuator_names: tuple[str, ...] = ("hip", "thigh", "calf"),
        action_name: str = "joint_pos",
        history_length: int = 5,
        input_noise_group: str | None = None,
        batch_size: int = 512,
        train_epochs: int = 1000,
        lr: float = 1e-3,
        ep_saving_start: int = 6000,
        ep_saving_interval: int = 1000,
        ep_saving_end: int = 8000,
    ) -> torch.Tensor:
        # The newest observation is the last one of the history
        step = proprioceptive_estimator_input(env, joint_cfg, action_name)
        self.history = torch.cat((self.history[:, 1:, :], step.unsqueeze(1)), dim=1)
        obs = torch.flatten(self.history, start_dim=1)
        if self.noise_model is not None:
            obs = self.noise_model(obs.clone())
        target = self.gains(env, asset_cfg, actuator_names)
        self.network.dataset.add_sample(obs, target)

        # Learning iterations (24 env steps each)
        iterations = env.common_step_counter / 24.0
        if iterations > ep_saving_start:
            with torch.no_grad():
                output = self.network(obs)
        else:
            output = target

        if (
            iterations % ep_saving_interval == 0
            and iterations > ep_saving_start - 1
            and iterations < ep_saving_end - 500
        ):
            self.network.train_network(batch_size=batch_size, epochs=train_epochs, learning_rate=lr, device=env.device)
            log_dir = getattr(env.cfg, "log_dir", None)
            path = "rma.pth" if log_dir is None else os.path.join(log_dir, "exported", "rma.pth")
            self.network.save_network(path, env.device)
        return output


# Privileged (critic) --------------------------------------------------------------------------------------------------


def base_height_error(
    env: ManagerBasedRLEnv, desired_base_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_name: str = "pose_height_scanner",
) -> torch.Tensor:
    """|desired_base_height + terrain under the base - base height|."""
    terrain_height = terrain_height_under_base(env.scene.sensors[sensor_name])
    return torch.abs(desired_base_height + terrain_height - t(env.scene[asset_cfg.name].data.root_pos_w)[:, 2]).unsqueeze(1)


def terrain_pitch_obs(env: ManagerBasedRLEnv, sensor_name: str = "pose_height_scanner") -> torch.Tensor:
    return terrain_pitch(env.scene.sensors[sensor_name], env.device).unsqueeze(1)


def feet_contact_state(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    return feet_contacts(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids).float()
