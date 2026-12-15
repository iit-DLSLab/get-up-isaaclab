"""Termination terms of the get up env: only the time out, the robot is never terminated for falling (it has to get
up from any pose)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def time_out_before_max_length(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Time out one step before the maximum episode length (episodes of max_episode_length - 1 steps)."""
    return env.episode_length_buf >= env.max_episode_length - 1
