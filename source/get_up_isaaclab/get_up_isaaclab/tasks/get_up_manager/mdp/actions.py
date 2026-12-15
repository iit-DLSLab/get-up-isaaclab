"""Joint position action of the get up policy: noise, clip and filter on the policy output."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseModelCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class GetUpJointPositionAction(JointPositionAction):
    """Joint position targets = default joint positions + scale * filter(clip(noise(action))).

    Processing of the policy output:
    - the action noise model (gaussian + bias sampled at reset) is applied to the policy output first;
    - the noisy action is clipped to +/- ``raw_action_clip``: this clipped action is the "last action" seen by the
      policy and used by the action rate/smoothness rewards (see :attr:`raw_actions`, :attr:`prev_actions`,
      :attr:`prev_prev_actions`);
    - the filter blends it with the clipped action of the previous step,
      ``filter_alpha * action + (1 - filter_alpha) * previous action``. Unlike an exponential moving average it does
      not feed back its own output (as the get up deploy).
    """

    cfg: GetUpJointPositionActionCfg

    def __init__(self, cfg: GetUpJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._prev_actions = torch.zeros_like(self._raw_actions)
        self._prev_prev_actions = torch.zeros_like(self._raw_actions)
        self._noise_model = None
        if cfg.noise_model is not None:
            self._noise_model = cfg.noise_model.class_type(cfg.noise_model, num_envs=self.num_envs, device=self.device)

    @property
    def prev_actions(self) -> torch.Tensor:
        """Clipped action of the previous step."""
        return self._prev_actions

    @property
    def prev_prev_actions(self) -> torch.Tensor:
        """Clipped action of two steps ago."""
        return self._prev_prev_actions

    def process_actions(self, actions: torch.Tensor):
        self._prev_prev_actions[:] = self._prev_actions
        self._prev_actions[:] = self._raw_actions

        if self._noise_model is not None:
            actions = self._noise_model(actions)
        if self.cfg.raw_action_clip is not None:
            actions = torch.clamp(actions, -self.cfg.raw_action_clip, self.cfg.raw_action_clip)
        self._raw_actions[:] = actions

        if self.cfg.filter_alpha is not None:
            alpha = self.cfg.filter_alpha
            actions = alpha * self._raw_actions + (1.0 - alpha) * self._prev_actions
        else:
            actions = self._raw_actions

        self._processed_actions = actions * self._scale + self._offset
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._prev_actions[ids] = 0.0
        self._prev_prev_actions[ids] = 0.0
        if self._noise_model is not None:
            self._noise_model.reset(env_ids)


@configclass
class GetUpJointPositionActionCfg(JointPositionActionCfg):
    """Configuration of :class:`GetUpJointPositionAction`."""

    class_type: type = GetUpJointPositionAction

    raw_action_clip: float | None = None
    """The policy output is clipped to +/- this value (before the filter and the scale). None: no clip."""

    filter_alpha: float | None = None
    """Weight of the new action in the blend with the previous one (lower is smoother). None: no filter."""

    noise_model: NoiseModelCfg | None = None
    """Noise model applied to the policy output (e.g. gaussian noise + bias sampled at reset). None: no noise."""
