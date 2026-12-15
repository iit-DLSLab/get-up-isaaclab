"""morphosymm-rsl-rl (scripts/morphosymm_rl) configuration of the manager-based get up envs."""

import copy

from isaaclab.utils.configclass import configclass

from .. import mdp


@configclass
class MorphologycalSymmetriesCfg:
    """Configuration for using morphosymm-rsl-rl.

    The observation names, the joints order and the robot are filled automatically from the env cfg by
    build_morphologycal_symmetries_cfg (called in scripts/morphosymm_rl/train_symm.py and play_symm.py)."""

    class_name: str = "MorphologycalSymmetries"

    obs_space_names_actor = None
    obs_space_names_critic = None
    action_space_names = None
    joints_order = None
    robot_name = None

    state_dependent_std = False
    """Whether the actor emits its action covariance directly, instead of learning a fixed one."""

    small_init_output = True
    """Whether to start the actor mean and the critic value with small (near-zero) initial outputs."""

    symmetric_initialization = True
    """Whether to project the actor/critic initial weights onto the symmetry-equivariant subspace."""

    use_data_augmentation = False
    """Whether to augment the rollout storage with every symmetry-group replica of each collected transition
    (selects PPOSymmDataAugmented). If False, uses the plain equivariant PPO with no augmentation."""


morphologycal_symmetries_cfg = MorphologycalSymmetriesCfg()

# Morphosymm names of one step of each observation term (by term name). Names: gravity (3, vector), base_ang_vel (3,
# pseudo-vector), joints_pos, joints_vel (12), clock_data (4, one value per foot), invariant_scalar (1),
# heightmap:<x>x<y>.
TERM_NAMES = {
    "base_ang_vel": ["base_ang_vel"],
    "projected_gravity": ["gravity"],
    "joint_pos": ["joints_pos"],
    "joint_vel": ["joints_vel"],
    "actions": ["joints_pos"],
    # privileged
    "base_height_error": ["invariant_scalar"],
    "terrain_pitch": ["invariant_scalar"],
    "feet_contacts": ["clock_data"],
}

# Settings of an observation group, not terms (skipped as the observation manager does)
GROUP_SETTINGS = ("enable_corruption", "concatenate_terms", "history_length", "flatten_history_dim", "history_order",
                  "concatenate_dim")


def heightmap(scanner_cfg) -> str:
    """Morphosymm name of a height map, 'heightmap:<x points>x<y points>' (same ordering as the Isaac Lab grid)."""
    pattern = scanner_cfg.pattern_cfg
    x_points = int(round(pattern.size[0] / pattern.resolution)) + 1
    y_points = int(round(pattern.size[1] / pattern.resolution)) + 1
    return f"heightmap:{x_points}x{y_points}"


def group_names(env_cfg, group_cfg) -> list[str]:
    """Morphosymm names of an observation group, in the order of the observation manager. The history of a term is
    contiguous (term-major), so each step of it is one more copy of its names."""
    names = []
    for name, term_cfg in group_cfg.__dict__.items():
        if name in GROUP_SETTINGS or term_cfg is None:
            continue
        if term_cfg.func is mdp.height_map:
            step = [heightmap(getattr(env_cfg.scene, term_cfg.params["sensor_name"]))]
        elif name in ("actuator_gains", "rma"):
            # P and D gains of each actuator (hip, thigh, calf), one value per foot
            step = ["clock_data"] * 2 * len(term_cfg.params.get("actuator_names", ("hip", "thigh", "calf")))
        elif name in TERM_NAMES:
            step = TERM_NAMES[name]
        else:
            raise KeyError(f"No morphosymm names for the observation term '{name}': add them to TERM_NAMES")
        names += step * max(term_cfg.history_length, 1)
    return names


def build_morphologycal_symmetries_cfg(env_cfg, base_cfg=None):
    """Fill the morphosymm cfg from the observation groups of the env cfg."""
    cfg = copy.deepcopy(base_cfg) if base_cfg is not None else MorphologycalSymmetriesCfg()
    cfg.obs_space_names_actor = group_names(env_cfg, env_cfg.observations.policy)
    cfg.obs_space_names_critic = group_names(env_cfg, env_cfg.observations.critic)
    cfg.action_space_names = ["joints_pos"]
    cfg.joints_order = list(env_cfg.observations.policy.joint_pos.params["asset_cfg"].joint_names)
    # The hips of Pegasus keep their sign under the reflection (mirrored hip axes, symmetry_joint_signs), the ones of
    # Go2 change it
    cfg.robot_name = "a1-mirrored-hip" if env_cfg.symmetry_joint_signs["hip"] == 1.0 else "a1"
    return cfg
