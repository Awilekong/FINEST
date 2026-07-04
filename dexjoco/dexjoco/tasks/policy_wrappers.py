import gymnasium as gym
import numpy as np


class SingleArmPolicyWrapper(gym.ActionWrapper):
    """Adapt single-arm policy actions to the raw Panda gripper task format.

    Policy/raw layout:
      [target_position_3, target_quaternion_wxyz_4, gripper_width_1]
    """

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(
            low=np.asarray([-np.inf] * 7 + [0.0], dtype=np.float32),
            high=np.asarray([np.inf] * 7 + [0.08], dtype=np.float32),
            dtype=np.float32,
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (8,):
            raise ValueError(f"Expected single-arm policy action shape (8,), got {action.shape}.")
        return action


class DualArmPolicyWrapper(gym.ActionWrapper):
    """Adapt bimanual policy actions to the raw bimanual dict format.

    Policy layout:
      [right_pose_7, left_pose_7, right_gripper_width_1, left_gripper_width_1]

    Raw env layout:
      {"right": [right_pose_7, right_gripper_width_1],
       "left": [left_pose_7, left_gripper_width_1]}
    """

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(
            low=np.asarray([-np.inf] * 14 + [0.0, 0.0], dtype=np.float32),
            high=np.asarray([np.inf] * 14 + [0.08, 0.08], dtype=np.float32),
            dtype=np.float32,
        )

    def action(self, action: np.ndarray) -> dict[str, np.ndarray]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (16,):
            raise ValueError(f"Expected bimanual policy action shape (16,), got {action.shape}.")

        right_pose = action[0:7]
        left_pose = action[7:14]
        right_gripper = action[14:15]
        left_gripper = action[15:16]
        return {
            "right": np.concatenate([right_pose, right_gripper], axis=0),
            "left": np.concatenate([left_pose, left_gripper], axis=0),
        }
