"""Pegasus, manager-based get up env (ManagerBasedRLEnv). Scene, actions, observations, rewards,
randomizations and terminations, written as manager terms (mdp/).

The robot is spawned with a random orientation and random joint positions, and has to get up and stand at the desired
base height. PegasusFlatEnvCfg: flat ground. PegasusRoughBlindEnvCfg: rough terrains, blind policy.
"""

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg, PvaCfg, RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)

from get_up_isaaclab.assets.pegasus_asset import PEGASUS_CFG

from . import mdp
from .mdp.utils import FEET, HIPS

##
# Robot constants
##

# Order of the joints of the actions and of the joint observations
JOINT_ORDER = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]

ROBOT_JOINTS = SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True)
ROBOT_FEET = SceneEntityCfg("robot", body_names=FEET, preserve_order=True)
CONTACT_FEET = SceneEntityCfg("contact_forces", body_names=FEET, preserve_order=True)

# Position of the IMU in the base frame [m]
IMU_POS = (0.0, 0.0, 0.0)

DESIRED_BASE_HEIGHT = 0.60  # [m] base height above the terrain under it
# The height and feet placement rewards are active only with the base pitch (w.r.t. the terrain) and roll below this
MAX_ORIENTATION_ERROR = 0.5  # [rad]

# History of the proprioceptive observations
HISTORY_LENGTH = 5

##
# Scene
##

@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = terrain_gen.TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        # "max" (not "multiply"): Newton/MJWarp ignores "multiply" and always uses max (IsaacLab PR #8877).
        # With max + low ground mu, effective mu = max(0.2, robot mu) -> spans the full randomized range on all
        # backends.
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="max",
            restitution_combine_mode="multiply",
            static_friction=0.2,
            dynamic_friction=0.2,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    robot = PEGASUS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )
    # IMU on the base (for now we can't use the sites of the xml) and the ideal projected gravity in its frame
    imu = ImuCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=ImuCfg.OffsetCfg(pos=IMU_POS),
        debug_vis=False,
    )
    pva = PvaCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=PvaCfg.OffsetCfg(pos=IMU_POS),
    )
    # base height and terrain pitch (rewards, privileged observations). The rays start at the base (no offset)
    pose_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.2, size=[0.6, 0.6]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


##
# MDP
##


@configclass
class ActionsCfg:
    joint_pos = mdp.GetUpJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_ORDER,
        preserve_order=True,
        scale=0.5,
        use_default_offset=True,
        raw_action_clip=6.0,
        filter_alpha=0.8,
        noise_model=mdp.additive_bias_noise(0.05, 0.015),
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Proprioception with history, from the sensors of the robot: IMU angular velocity and gravity at the IMU."""

        base_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel,
            noise=mdp.additive_bias_noise(0.02, 0.001),
            history_length=HISTORY_LENGTH,
        )
        projected_gravity = ObsTerm(
            func=mdp.pva_projected_gravity,
            noise=mdp.additive_bias_noise(0.02, 0.001),
            history_length=HISTORY_LENGTH,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": ROBOT_JOINTS},
            noise=mdp.additive_bias_noise(0.02, 0.001),
            history_length=HISTORY_LENGTH,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": ROBOT_JOINTS},
            noise=mdp.additive_bias_noise(0.02, 0.001),
            history_length=HISTORY_LENGTH,
        )
        actions = ObsTerm(
            func=mdp.last_clipped_action,
            params={"action_name": "joint_pos"},
            noise=mdp.additive_bias_noise(0.02, 0.001),
            history_length=HISTORY_LENGTH,
        )
        # Rapid Motor Adaptation estimate of the actuator gains from the proprioceptive history: to use it,
        # ObsTerm(func=mdp.rma_estimation, params={"joint_cfg": ROBOT_JOINTS, "input_noise_group": "policy"},
        # noise=mdp.additive_bias_noise(0.02, 0.001))
        rma: ObsTerm | None = None

        enable_corruption = True

    @configclass
    class CriticCfg(PolicyCfg):
        """The observations of the policy, without noise (enable_corruption=False), and the privileged terms."""

        # not a second RMA term, which would train another network: the critic observes the true gains below
        rma: ObsTerm | None = None

        # privileged
        actuator_gains = ObsTerm(
            func=mdp.actuator_gains,
        )
        base_height_error = ObsTerm(
            func=mdp.base_height_error,
            params={"desired_base_height": DESIRED_BASE_HEIGHT},
        )
        terrain_pitch = ObsTerm(
            func=mdp.terrain_pitch_obs,
        )
        feet_contacts = ObsTerm(
            func=mdp.feet_contact_state,
            params={"sensor_cfg": CONTACT_FEET},
        )
        pose_height_map = ObsTerm(
            func=mdp.height_map,
            params={"sensor_name": "pose_height_scanner"},
        )

        enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.2, 1.25),
            "dynamic_friction_range": (0.2, 1.25),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-5.0, 5.0),
            "operation": "add",
        },
    )
    scale_all_link_masses = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (-5.0, 5.0),
            "torque_range": (-5.0, 5.0),
        },
    )
    randomize_joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "friction_distribution_params": (0.8, 1.2),
            "armature_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    # Delay of the Pace actuators: EventTerm(func=mdp.randomize_pace_actuator_delay, mode="reset",
    # params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]), "min_delay": 0}) to use it
    randomize_pace_actuator_delay: EventTerm | None = None
    # random orientation (the first 500 envs upright), xy offset of +/- 2 m around the env origin
    reset_base = EventTerm(
        func=mdp.reset_root_state_get_up,
        mode="reset",
        params={"xy_range": (-2.0, 2.0), "num_upright_envs": 500},
    )
    # default joint positions + uniform offset of +/- pi, clamped to the joint limits
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_get_up,
        mode="reset",
        params={"position_range": (-3.14159, 3.14159)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        # the timer keeps running across the resets
        resample_interval_on_reset=False,
        params={
            "velocity_range": {
                "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5),
            }
        },
    )


@configclass
class RewardsCfg:
    # Tracking
    track_height_exp = RewTerm(
        func=mdp.track_height_exp,
        weight=1.0,
        params={"desired_base_height": DESIRED_BASE_HEIGHT, "max_orientation_error": MAX_ORIENTATION_ERROR},
    )
    track_orientation_exp = RewTerm(
        func=mdp.track_orientation_exp,
        weight=1.0,
    )

    # Actions
    action_rate_l2 = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.001,
    )
    action_smoothness_l2 = RewTerm(
        func=mdp.action_smoothness_l2,
        weight=-0.001,
    )

    # Joints
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
    )
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.5e-8,
    )
    joint_power_l1 = RewTerm(
        func=mdp.joint_power_l1,
        weight=-1e-5,
    )

    # Feet
    feet_to_hip_distance_l2 = RewTerm(
        func=mdp.feet_to_hip_distance_l2,
        weight=-1.5,
        params={
            "asset_cfg": ROBOT_FEET,
            "hip_cfg": SceneEntityCfg("robot", body_names=HIPS, preserve_order=True),
            "desired_hip_offset_x": 0.0,
            "desired_hip_offset_y": 0.095,
            "max_orientation_error": MAX_ORIENTATION_ERROR,
        },
    )


@configclass
class TerminationsCfg:
    # no termination for falling: the robot has to get up from any pose
    time_out = DoneTerm(
        func=mdp.time_out_before_max_length,
        time_out=True,
    )


##
# Environments
##


@configclass
class PegasusFlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    # Sign of each joint type after the left-right reflection (agents/morphosymm_cfg.py), from the MJCF kinematics:
    # the hip axes of the right legs are mirrored, so no joint changes sign
    symmetry_joint_signs: dict = {"hip": 1.0, "thigh": 1.0, "calf": 1.0}

    def __post_init__(self):
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 1 / 200
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=1000,
                nconmax=300,
                cone="pyramidal",
                impratio=1.0,
                integrator="implicitfast",
                use_mujoco_contacts=False,
            ),
            num_substeps=2,
            debug_mode=False,
            default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0),
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        )
        self.sim.use_newton_actuators = False
        # the contact sensor updates at the physics rate
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class PegasusRoughBlindEnvCfg(PegasusFlatEnvCfg):
    def __post_init__(self):
        # the rough terrains instead of the flat ground
        self.scene.terrain = terrain_gen.TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=terrain_gen.TerrainGeneratorCfg(
                # no terrain curriculum: the tiles are laid out randomly
                curriculum=False,
                size=(8.0, 8.0),
                border_width=20.0,
                num_rows=10,
                num_cols=20,
                horizontal_scale=0.1,
                vertical_scale=0.005,
                slope_threshold=0.75,
                use_cache=False,
                sub_terrains={
                    "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
                    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                        proportion=0.2,
                        grid_width=0.45,
                        grid_height_range=(0.02, 0.10),
                        platform_width=2.0,
                    ),
                    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                        proportion=0.1,
                        noise_range=(0.02, 0.06),
                        noise_step=0.02,
                        border_width=0.25,
                    ),
                    "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                        proportion=0.3,
                        slope_range=(0.2, 0.4),
                        platform_width=2.0,
                        border_width=0.25,
                    ),
                    "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                        proportion=0.3,
                        step_height_range=(0.05, 0.10),
                        step_width=0.3,
                        platform_width=3.0,
                        border_width=1.0,
                        holes=False,
                    ),
                },
            ),
            max_init_terrain_level=10,
            collision_group=-1,
            physics_material=self.scene.terrain.physics_material,
            visual_material=sim_utils.MdlFileCfg(
                mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
                project_uvw=True,
            ),
            debug_vis=False,
        )
        super().__post_init__()
