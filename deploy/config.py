import sys
import os 
dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(dir_path+"/../")
sys.path.append(dir_path+"/../scripts/rsl_rl")

robot = 'go2'  # 'go2' 
scene = 'scene_random_boxes'  # scene_flat, scene_random_boxes

# ----------------------------------------------------------------------------------------------------------------
if(robot == "go2"):
    Kp_walking = 20.0
    Kd_walking = 2.0 #1.5

    Kp_stand_up_and_down = 25.
    Kd_stand_up_and_down = 2.

    policy_folder_path = dir_path + "/../logs/rsl_rl/<experiment_name>/<run>"  # TODO: a manager-based training run

elif(robot == "pegasus"):
    Kp_walking = 120.
    Kd_walking = 6.

    Kp_stand_up_and_down = 200.
    Kd_stand_up_and_down = 10.

    policy_folder_path = dir_path + "/../logs/rsl_rl/<experiment_name>/<run>"  # TODO: a manager-based training run

else:
    raise ValueError(f"Robot {robot} not supported")

# ----------------------------------------------------------------------------------------------------------------

concurrent_state_est_network = policy_folder_path + "/exported/concurrent_state_estimator.pth"
rma_network = policy_folder_path + "/exported/rma.pth"

# Load specific training parameters (env.yaml of a manager-based training run, tasks/get_up_manager)
import yaml
with open(policy_folder_path + "/params/env.yaml", "r") as file:
    training_env = yaml.unsafe_load(file)
