# Description: Wrapper of the getup policy
#
# The policy is trained with the manager-based env (tasks/get_up_manager): the settings are read from the
# env.yaml of the training run (config.training_env).

# Authors:
# Giulio Turrisi

import time
import copy
import numpy as np
np.set_printoptions(precision=3, suppress=True)

from tqdm import tqdm
import mujoco
import onnxruntime as ort

import config


import sys
import os 
dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(dir_path+"/../")
sys.path.append(dir_path+"/../source/get_up_isaaclab/get_up_isaaclab/tasks/")


def load_supervised_network(checkpoint_path):
    """Load a supervised network (concurrent state estimator, RMA) as a function obs -> prediction.

    Uses the ONNX export saved next to the checkpoint (same name, .onnx) with onnxruntime.
    """
    onnx_path = os.path.splitext(checkpoint_path)[0] + ".onnx"
    options = ort.SessionOptions()
    # Small network called once per step: one thread, no worker threads spinning between the calls
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(onnx_path, sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"Network loaded from {onnx_path}")
    return lambda obs: session.run(None, {input_name: np.asarray(obs, dtype=np.float32).reshape(1, -1)})[0].squeeze()


class GetUpPolicyWrapper:
    def __init__(self, mjModel):

        self.policy = ort.InferenceSession(config.policy_folder_path + "/exported/policy.onnx")
        self.Kp_walking = config.Kp_walking
        self.Kd_walking = config.Kd_walking
        self.Kp_stand_up_and_down = config.Kp_stand_up_and_down
        self.Kd_stand_up_and_down = config.Kd_stand_up_and_down

        self.RL_FREQ = 1./(config.training_env["sim"]["dt"]*config.training_env["decimation"])  # Hz, frequency of the RL controller

        # Observation terms of the policy (observations.policy of the env cfg)
        policy_obs_cfg = config.training_env["observations"]["policy"]


        # RL controller initialization -------------------------------------------------------------
        actions_cfg = config.training_env["actions"]["joint_pos"]
        self.action_scale = actions_cfg["scale"]
        self.past_rl_actions = np.zeros(12)
        # The policy joint order is hips, thighs, calves (each FL, FR, RL, RR): see the reordering at the end of
        # compute_control
        policy_joint_names = [f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
        assert list(actions_cfg["joint_names"]) == policy_joint_names, "Unexpected joint order of the policy"

        keyframe_id = mujoco.mj_name2id(mjModel, mujoco.mjtObj.mjOBJ_KEY, "home")
        standUp_qpos = mjModel.key_qpos[keyframe_id]
        self.default_joint_pos_leg = standUp_qpos[7:19]

        # Observation space initialization -------------------------------------------------------
        self.desired_clip_actions = actions_cfg["raw_action_clip"]

        # The filter blends the new action with the previous one (not with its own output), see the action term
        self.use_filter_actions = actions_cfg["filter_alpha"] is not None
        self.action_filter_alpha = actions_cfg["filter_alpha"]

        # Single observation (one step), in the order of the terms of the policy: name and size of each term
        self.observation_terms = [
            ("base_ang_vel", 3),
            ("projected_gravity", 3),
            ("joint_pos", 12),
            ("joint_vel", 12),
            ("actions", 12),
        ]
        # Check that the policy has these terms, in this order, then optionally rma
        policy_terms = [name for name, term in policy_obs_cfg.items() if isinstance(term, dict) and "func" in term]
        supported_terms = [name for name, _ in self.observation_terms] + ["rma"]
        assert policy_terms == [name for name in supported_terms if name in policy_terms] and all(
            name in policy_terms for name, _ in self.observation_terms
        ), f"Policy terms {policy_terms} not supported by the deploy"

        # Each term has its own history (same length for all the terms)
        self.history_length = int(policy_obs_cfg["joint_pos"].get("history_length", 0))
        self.use_observation_history = self.history_length > 0
        assert all(int(policy_obs_cfg[name].get("history_length", 0)) == self.history_length for name, _ in self.observation_terms)
        self._observation_history = None  # filled with the first observation, as in training

        # RMA (estimate of the actuator gains)
        self.use_rma = policy_obs_cfg.get("rma") is not None
        if(self.use_rma):
            self._rma_network = load_supervised_network(config.rma_network)
            self.rma_history_length = int(policy_obs_cfg["rma"]["params"].get("history_length", 5))
            self._observation_history_rma = None


        # Desired joint vector
        self.desired_joint_pos = np.zeros(12)


    def _get_projected_gravity(self, quat_wxyz):        
        # Get the projected gravity in the base frame: the unit gravity vector rotated by the inverse of quat_wxyz
        # (same formula as quat_rotate_inverse of Isaac Lab)
        v = np.array([0.0, 0.0, -1.0])
        q_w = float(quat_wxyz[0])
        q_vec = np.asarray(quat_wxyz[1:], dtype=np.float64)
        a = v * (2.0 * q_w**2 - 1.0)
        b = np.cross(q_vec, v) * q_w * 2.0
        c = q_vec * np.dot(q_vec, v) * 2.0
        return a - b + c


    def compute_control(self,
            joints_pos_leg,
            joints_vel_leg,
            imu_linear_acceleration=None,
            imu_angular_velocity=None,
            imu_orientation=None):

        # Update Observation ----------------------
        base_projected_gravity = self._get_projected_gravity(imu_orientation)


        # Fill the observation vector
        joints_pos_delta = joints_pos_leg - self.default_joint_pos_leg
        joints_pos_delta_FL = joints_pos_delta[0:3]
        joints_pos_delta_FR = joints_pos_delta[3:6]
        joints_pos_delta_RL = joints_pos_delta[6:9]
        joints_pos_delta_RR = joints_pos_delta[9:12]

        joints_vel_FL = joints_vel_leg[0:3]
        joints_vel_FR = joints_vel_leg[3:6]
        joints_vel_RL = joints_vel_leg[6:9]
        joints_vel_RR = joints_vel_leg[9:12]
        obs = np.concatenate([
            imu_angular_velocity,
            base_projected_gravity,
            [joints_pos_delta_FL[0]], [joints_pos_delta_FR[0]], [joints_pos_delta_RL[0]], [joints_pos_delta_RR[0]],
            [joints_pos_delta_FL[1]], [joints_pos_delta_FR[1]], [joints_pos_delta_RL[1]], [joints_pos_delta_RR[1]],
            [joints_pos_delta_FL[2]], [joints_pos_delta_FR[2]], [joints_pos_delta_RL[2]], [joints_pos_delta_RR[2]],

            [joints_vel_FL[0]],
            [joints_vel_FR[0]],
            [joints_vel_RL[0]],
            [joints_vel_RR[0]],

            [joints_vel_FL[1]],
            [joints_vel_FR[1]],
            [joints_vel_RL[1]],
            [joints_vel_RR[1]],

            [joints_vel_FL[2]],
            [joints_vel_FR[2]],
            [joints_vel_RL[2]],
            [joints_vel_RR[2]],

            self.past_rl_actions.copy(),
        ])



        if(self.use_rma):
            # history zero at the start, as in training; the bottom element is the newest observation!!
            if(self._observation_history_rma is None):
                self._observation_history_rma = np.zeros((self.rma_history_length, obs.shape[0]), dtype=np.float32)
            past_rma = self._observation_history_rma[1:,:]
            self._observation_history_rma = np.vstack((past_rma, copy.deepcopy(obs)))
            obs_rma = self._rma_network(self._observation_history_rma.flatten())


        if(self.use_observation_history):
            # filled with the first observation at the start, as in training; the bottom element is the newest observation!!
            if(self._observation_history is None):
                self._observation_history = np.tile(obs, (self.history_length, 1)).astype(np.float32)
            past = self._observation_history[1:,:]
            self._observation_history = np.vstack((past, copy.deepcopy(obs)))
            # Each term with its own history (oldest first), one term after the other, as the observation manager
            obs_terms = []
            start = 0
            for _, size in self.observation_terms:
                obs_terms.append(self._observation_history[:, start:start+size].flatten())
                start += size
            obs = np.concatenate(obs_terms, axis=0)

        if(self.use_rma):
            obs = np.concatenate((obs, obs_rma), axis=0)


        # RL Prediction
        obs = obs.reshape(1, -1)
        obs = obs.astype(np.float32)
        rl_action_temp = self.policy.run(None, {'obs': obs})[0][0]
        rl_action_temp = np.clip(rl_action_temp, -self.desired_clip_actions, self.desired_clip_actions)
        

        # Action Filtering
        if(self.use_filter_actions):
            alpha = self.action_filter_alpha
            past_rl_actions_temp = self.past_rl_actions.copy()
            self.past_rl_actions = rl_action_temp.copy()
            rl_action_temp = alpha * rl_action_temp + (1-alpha) * past_rl_actions_temp
        else:
            self.past_rl_actions = rl_action_temp.copy()


        rl_actions = np.array([
            rl_action_temp[0], rl_action_temp[4], rl_action_temp[8],
            rl_action_temp[1], rl_action_temp[5], rl_action_temp[9],
            rl_action_temp[2], rl_action_temp[6], rl_action_temp[10],
            rl_action_temp[3], rl_action_temp[7], rl_action_temp[11],
        ])


        # Impedence Loop
        self.desired_joint_pos = self.default_joint_pos_leg + rl_actions*self.action_scale


        return self.desired_joint_pos

