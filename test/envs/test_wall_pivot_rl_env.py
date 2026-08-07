import numpy as np

from envs.tasks.wall_pivot import PandaWallPivotRLEnv


env = PandaWallPivotRLEnv(
    render_mode="rgb_array"
)

obs, info = env.reset()

print("reset obs:", obs.shape)

for i in range(100):
    action = np.random.uniform(-1,1,6)

    obs, reward, terminated, truncated, info = env.step(action)

    if i % 10 == 0:
        print(
            "step:",
            i,
            "reward:",
            reward,
            "theta:",
            info.get("theta"),
            "force:",
            info.get("force_norm"),
            "success:",
            info.get("success"),
            "failure:",
            info.get("failure"),
        )

    if terminated or truncated:
        print("episode end:", info)
        break

env.close()