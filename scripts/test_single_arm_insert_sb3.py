import os
import csv
import contextlib
import io
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import numpy as np
import yaml

from dexjoco.tasks.mappings import CONFIG_MAPPING

import train_single_arm_insert_sb3 as train_script
from train_single_arm_insert_sb3 import build_model, make_vec_env, train_from_args
from eval_single_arm_insert_sb3 import evaluate_checkpoint


def _raw_env_from_dummy_vec(vec_env):
    env = vec_env.envs[0]
    while hasattr(env, "env"):
        env = env.env
    return env


def test_success_does_not_terminate_episode():
    env = CONFIG_MAPPING["bimanual_assembly_single"]().get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        seed=23,
    )
    try:
        env.reset(seed=23)
        env._set_peg_to_success_pose()
        _, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert reward > 1.0
        assert info["succeed"] is True
        assert info["is_success"] is True
        assert terminated is False
        assert truncated is False
    finally:
        env.close()


def test_sb3_tiny_learn_saves_model_and_vecnormalize():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        train_from_args(
            [
                "--total-timesteps",
                "32",
                "--num-envs",
                "1",
                "--n-steps",
                "8",
                "--batch-size",
                "8",
                "--n-epochs",
                "1",
                "--device",
                "cpu",
                "--vec-env",
                "dummy",
                "--run-dir",
                str(run_dir),
                "--controller-mode",
                "isaaclab_jt",
                "--controller-preset",
                "isaaclab_default",
                "--gripper-hold-width",
                "0.0",
                "--safety-profile",
                "tail_safe",
                "--held-peg-mass",
                "0.064125",
            ]
        )
        assert (run_dir / "model.zip").is_file()
        assert (run_dir / "vecnormalize.pkl").is_file()
        assert (run_dir / "params.yaml").is_file()
        with (run_dir / "params.yaml").open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        assert params["controller_mode"] == "isaaclab_jt"
        assert params["controller_preset"] == "isaaclab_default"
        assert params["gripper_hold_width"] == 0.0
        assert params["safety_profile"] == "tail_safe"
        assert params["held_peg_mass"] == 0.064125


def test_train_defaults_to_cpu_device():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        train_from_args(
            [
                "--total-timesteps",
                "8",
                "--num-envs",
                "1",
                "--n-steps",
                "8",
                "--batch-size",
                "8",
                "--n-epochs",
                "1",
                "--vec-env",
                "dummy",
                "--run-dir",
                str(run_dir),
            ]
        )
        with (run_dir / "params.yaml").open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        assert params["device"] == "cpu"


def test_training_vec_env_disables_rendering_by_default():
    env = make_vec_env(num_envs=1, seed=31, vec_env="dummy")
    try:
        raw_env = _raw_env_from_dummy_vec(env)
        assert raw_env.render_mode is None
        assert raw_env.image_obs is False
        assert raw_env._viewer is None
        env.reset()
        assert raw_env._viewer is None
    finally:
        env.close()


def test_resume_from_run_dir_loads_model_and_vecnormalize():
    with tempfile.TemporaryDirectory() as tmpdir:
        source_dir = Path(tmpdir) / "source"
        resumed_dir = Path(tmpdir) / "resumed"
        common_args = [
            "--total-timesteps",
            "8",
            "--num-envs",
            "1",
            "--n-steps",
            "8",
            "--batch-size",
            "8",
            "--n-epochs",
            "1",
            "--device",
            "cpu",
            "--vec-env",
            "dummy",
        ]
        train_from_args([*common_args, "--run-dir", str(source_dir)])

        model_path, vec_path = train_script._resolve_resume_paths(source_dir)
        assert model_path == source_dir / "model.zip"
        assert vec_path == source_dir / "vecnormalize.pkl"

        train_from_args(
            [
                *common_args,
                "--run-dir",
                str(resumed_dir),
                "--resume-from",
                str(source_dir),
            ]
        )
        assert (resumed_dir / "model.zip").is_file()
        assert (resumed_dir / "vecnormalize.pkl").is_file()
        with (resumed_dir / "params.yaml").open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        assert params["resume_from"] == str(source_dir)


def test_eval_checkpoint_writes_metrics_curve_and_videos():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        train_from_args(
            [
                "--total-timesteps",
                "32",
                "--num-envs",
                "1",
                "--n-steps",
                "8",
                "--batch-size",
                "8",
                "--n-epochs",
                "1",
                "--device",
                "cpu",
                "--vec-env",
                "dummy",
                "--run-dir",
                str(run_dir),
            ]
        )

        eval_dir = run_dir / "eval"
        evaluate_checkpoint(
            run_dir=run_dir,
            output_dir=eval_dir,
            episodes=1,
            max_steps=5,
            compare_random=True,
            cameras=("front", "wrist"),
            seed=41,
        )
        assert (eval_dir / "eval_metrics.csv").is_file()
        assert (eval_dir / "reward_curve.png").is_file()
        assert (eval_dir / "trained_front.mp4").is_file()
        assert (eval_dir / "trained_wrist.mp4").is_file()
        assert (eval_dir / "random_front.mp4").is_file()
        assert (eval_dir / "random_wrist.mp4").is_file()
        with (eval_dir / "eval_metrics.csv").open("r", encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
        assert "root_to_socket_xy" in header
        assert "root_to_socket_z" in header
        assert "peg_tilt_deg" in header
        assert "finger_peg_max_penetration" in header
        assert "peg_socket_max_penetration" in header
        assert "arm_tau_max_abs" in header
        assert "invalid_physics" in header
        assert "invalid_physics_reason" in header
        assert "safety_profile" in header
        assert "held_peg_mass" in header
        assert "held_peg_mass_scale" in header


def test_train_eval_video_callback_writes_fractional_videos():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            train_from_args(
                [
                    "--total-timesteps",
                    "16",
                    "--num-envs",
                    "1",
                    "--n-steps",
                    "8",
                    "--batch-size",
                    "8",
                    "--n-epochs",
                    "1",
                    "--device",
                    "cpu",
                    "--vec-env",
                    "dummy",
                    "--run-dir",
                    str(run_dir),
                    "--eval-video",
                    "--eval-video-intervals",
                    "2",
                    "--eval-video-episodes",
                    "1",
                    "--eval-video-max-steps",
                    "2",
                    "--eval-video-cameras",
                    "front",
                    "--eval-video-device",
                    "cpu",
                ]
            )

        eval_dirs = sorted((run_dir / "eval_videos").glob("step_*"))
        assert eval_dirs
        assert any((path / "trained_front.mp4").is_file() for path in eval_dirs)
        assert any((path / "eval_metrics.csv").is_file() for path in eval_dirs)
        eval_log = stdout.getvalue()
        assert "[eval-video] start" in eval_log
        assert "[eval-video] done" in eval_log
        with (run_dir / "params.yaml").open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        assert params["eval_video"] is True
        assert params["eval_video_intervals"] == 2


def test_recurrent_ppo_model_can_be_constructed():
    env = make_vec_env(num_envs=1, seed=5, vec_env="dummy")
    try:
        model = build_model(
            env=env,
            algo="recurrent_ppo",
            device="cpu",
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            tensorboard_log=None,
        )
        assert model.__class__.__name__ == "RecurrentPPO"
    finally:
        env.close()


def main():
    test_success_does_not_terminate_episode()
    test_sb3_tiny_learn_saves_model_and_vecnormalize()
    test_train_defaults_to_cpu_device()
    test_training_vec_env_disables_rendering_by_default()
    test_resume_from_run_dir_loads_model_and_vecnormalize()
    test_eval_checkpoint_writes_metrics_curve_and_videos()
    test_train_eval_video_callback_writes_fractional_videos()
    test_recurrent_ppo_model_can_be_constructed()


if __name__ == "__main__":
    main()
