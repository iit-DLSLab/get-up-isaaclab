"""Manager-based get up environments (ManagerBasedRLEnv).

Registered as GetUp-<Robot>-{Flat, Rough-Blind}.
"""

import gymnasium as gym

from . import agents
from .go2_env_cfg import Go2FlatEnvCfg, Go2RoughBlindEnvCfg
from .pegasus_env_cfg import PegasusFlatEnvCfg, PegasusRoughBlindEnvCfg

_ENVS = {
    "Go2": (Go2FlatEnvCfg, Go2RoughBlindEnvCfg),
    "Pegasus": (PegasusFlatEnvCfg, PegasusRoughBlindEnvCfg),
}

for _robot, (_flat, _rough_blind) in _ENVS.items():
    for _variant, _cfg, _runner in (
        ("Flat", _flat, "FlatPPORunnerCfg"),
        ("Rough-Blind", _rough_blind, "RoughPPORunnerCfg"),
    ):
        gym.register(
            id=f"GetUp-{_robot}-{_variant}",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": _cfg,
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_runner}",
            },
        )
