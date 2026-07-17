import argparse
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the single-arm InsertJoco gear assembly environment."
    )
    parser.add_argument("--steps", type=int, default=1, help="Number of zero-action steps to run.")
    parser.add_argument("--seed", type=int, default=0, help="Environment reset seed.")
    parser.add_argument("--camera", default="front", help="Camera key to request from the environment.")
    parser.add_argument("--human", action="store_true", help="Open an interactive MuJoCo viewer window.")
    parser.add_argument(
        "--render",
        action="store_true",
        help="Use offscreen rgb_array rendering instead of disabling rendering.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.02,
        help="Seconds to sleep between steps when --human is set.",
    )
    return parser.parse_args(argv)


def configure_rendering(args):
    if args.human:
        os.environ.pop("MUJOCO_GL", None)
        return "human"
    os.environ.setdefault("MUJOCO_GL", "egl")
    return "rgb_array" if args.render else None


def main(argv=None):
    import numpy as np

    args = parse_args(argv)
    render_mode = configure_rendering(args)

    from dexjoco.tasks.mappings import CONFIG_MAPPING

    env = CONFIG_MAPPING["gear_assembly_single"]().get_environment(
        policy_mode=True,
        render_mode=render_mode,
        camera_keys=(args.camera,),
        seed=args.seed,
    )

    try:
        obs, info = env.reset(seed=args.seed)
        action = np.zeros(env.action_space.shape, dtype=np.float64)
        reward = 0.0
        terminated = False
        truncated = False

        for step_id in range(args.steps):
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                f"step={step_id + 1} reward={reward:.6f} "
                f"terminated={terminated} truncated={truncated}"
            )
            if args.human:
                time.sleep(args.sleep)
            if terminated or truncated:
                break

        print("gear_assembly_single run finished")
        print(f"observation_shape={getattr(obs, 'shape', None)}")
        print(f"final_reward={reward:.6f}")
        print(f"terminated={terminated} truncated={truncated}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
