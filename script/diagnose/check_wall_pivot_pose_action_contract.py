import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml

from envs.tasks.wall_pivot import PandaWallPivotRLEnv


def load_yaml(path: Path) -> dict:
    with path.open("r",encoding="utf-8") as file:
        return yaml.safe_load(file)


def wall_pivot_environment_config(config: dict) -> dict:
    environment = config.get("environment")
    if isinstance(environment, dict):
        wall_pivot = environment.get("wall_pivot")
        if isinstance(wall_pivot, dict):
            return dict(wall_pivot)
    return dict(config)


def angle_deg(a: np.ndarray,b: np.ndarray) -> float:
    return float(np.rad2deg(np.arccos(np.clip(np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b)),-1.0,1.0))))


def settle(env: PandaWallPivotRLEnv,steps: int) -> None:
    for _ in range(steps):
        env.data.mocap_pos[env._mocap_id] = env._target_pos
        env.data.mocap_quat[env._mocap_id] = env._target_quat
        env.data.ctrl[env._panda_ctrl_ids] = env._compute_arm_torque()
        mujoco.mj_step(env.model,env.data)
        env._enforce_gripper_lock()


def action_for(env: PandaWallPivotRLEnv,values: tuple[float,float,float]) -> np.ndarray:
    if env.action_space.shape == (2,):
        return np.array([values[0],values[2]],dtype=np.float32)
    action = np.zeros(env.action_space.shape,dtype=np.float32)
    action[:3] = values
    return action


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-config",type=Path,required=True)
    parser.add_argument("--settle-steps",type=int,default=1500)
    args = parser.parse_args()
    config = wall_pivot_environment_config(load_yaml(args.environment_config))
    env = PandaWallPivotRLEnv(render_mode="rgb_array",**config)
    try:
        env.reset(seed=int(config.get("seed",0)))
        settle(env,args.settle_steps)
        site_rot = env.data.site_xmat[env._site_id].reshape(3,3)
        site_z_y = float(site_rot[1,2])
        site_y_z = float(site_rot[2,1])
        z_front_angle = angle_deg(site_rot[:,2],np.array([1.0,0.0,0.0],dtype=np.float64))
        box_y = float(env.data.xpos[env.model.body("pivot_box").id,1])
        finger_y = float(env.data.xpos[env.model.body("left_finger").id,1] - box_y)
        target_before = env._target_pos.copy()
        env.step(action_for(env,(1.0,0.0,1.0)))
        forward_delta = env._target_pos - target_before
        target_before = env._target_pos.copy()
        env.step(action_for(env,(-1.0,0.0,-1.0)))
        backward_delta = env._target_pos - target_before
        y_positive_delta = np.zeros(3,dtype=np.float64)
        y_negative_delta = np.zeros(3,dtype=np.float64)
        if env.action_space.shape != (2,):
            target_before = env._target_pos.copy()
            env.step(action_for(env,(0.0,1.0,0.0)))
            y_positive_delta = env._target_pos - target_before
            target_before = env._target_pos.copy()
            env.step(action_for(env,(0.0,-1.0,0.0)))
            y_negative_delta = env._target_pos - target_before
        print(f"pose_action_contract site_z_y={site_z_y:.4f} site_y_z={site_y_z:.4f} z_front_angle_deg={z_front_angle:.3f} finger_box_centerline_y_mm={1000.0 * finger_y:.3f}")
        print(f"pose_action_contract forward_delta={forward_delta.round(6).tolist()} backward_delta={backward_delta.round(6).tolist()}")
        if env.action_space.shape != (2,):
            print(f"pose_action_contract y_positive_delta={y_positive_delta.round(6).tolist()} y_negative_delta={y_negative_delta.round(6).tolist()}")
        if abs(site_z_y) > 0.08:
            raise AssertionError(f"tool forward axis has excessive lateral component: {site_z_y}")
        if abs(site_y_z) > 0.08:
            raise AssertionError(f"rail axis is not sufficiently horizontal: {site_y_z}")
        if abs(finger_y) > 0.01:
            raise AssertionError(f"finger is not near box centerline: {finger_y}")
        if not (forward_delta[0] > 0.0 and forward_delta[2] > 0.0):
            raise AssertionError(f"positive planar action does not move target forward/up: {forward_delta}")
        if not (backward_delta[0] < 0.0 and backward_delta[2] < 0.0):
            raise AssertionError(f"negative planar action does not move target backward/down: {backward_delta}")
        if env.action_space.shape != (2,) and not (y_positive_delta[1] > 0.0 and y_negative_delta[1] < 0.0):
            raise AssertionError(f"y action does not move target laterally in both directions: positive={y_positive_delta}, negative={y_negative_delta}")
        print("pose_action_contract_ok")
    finally:
        env.close()


if __name__ == "__main__":
    main()
