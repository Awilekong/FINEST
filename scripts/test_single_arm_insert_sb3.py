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
import pytest
import torch.nn as nn
import yaml
from omegaconf import OmegaConf

from dexjoco.tasks.mappings import CONFIG_MAPPING
from dexjoco.training.single_arm_insert_config import compose_single_arm_config
from dexjoco.training.single_arm_insert_policies import (
    AsymmetricActorCriticPolicy,
    TacInsertRecurrentPolicy,
)

import train_single_arm_insert_sb3 as train_script
from train_single_arm_insert_sb3 import build_model, make_vec_env, train
from eval_single_arm_insert_sb3 import _load_params, evaluate_checkpoint


def _raw_env_from_dummy_vec(vec_env):
    env = vec_env.envs[0]
    while hasattr(env, "env"):
        env = env.env
    return env


def _tiny_config(run_dir: Path, total_timesteps: int = 32):
    cfg = compose_single_arm_config("train")
    OmegaConf.set_readonly(cfg, False)
    cfg.run.dir = str(run_dir)
    cfg.training.total_timesteps = total_timesteps
    cfg.training.max_total_timesteps = total_timesteps
    cfg.training.num_envs = 1
    cfg.training.vec_env = "dummy"
    cfg.training.device = "cpu"
    cfg.algorithm.n_steps = 8
    cfg.algorithm.batch_size = 8
    cfg.algorithm.n_epochs = 1
    cfg.policy.actor_layers = [32, 16]
    cfg.policy.critic_layers = [32, 16]
    cfg.policy.recurrent.hidden_size = 32
    cfg.policy.recurrent.num_layers = 1
    cfg.checkpoint.every_timesteps = 8
    cfg.eval_video.enabled = False
    cfg.wandb.mode = "disabled"
    return cfg


def test_eval_params_require_current_hydra_checkpoint_format(tmp_path):
    with pytest.raises(FileNotFoundError, match="params.yaml"):
        _load_params(tmp_path)

    params_path = tmp_path / "params.yaml"
    params_path.write_text("controller_mode: mujoco_opspace\n", encoding="utf-8")
    with pytest.raises(ValueError, match="current Hydra format"):
        _load_params(tmp_path)

    params_path.write_text(
        "environment: {}\ntraining: {}\nalgorithm: {}\npolicy: {}\n",
        encoding="utf-8",
    )
    params = _load_params(tmp_path)
    assert params["policy"]["recurrent"]["enabled"] is True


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
        cfg = _tiny_config(run_dir)
        cfg.environment.controller_mode = "isaaclab_jt"
        cfg.environment.controller_preset = "isaaclab_default"
        train(cfg)
        assert (run_dir / "model.zip").is_file()
        assert (run_dir / "vecnormalize.pkl").is_file()
        assert (run_dir / "params.yaml").is_file()
        with (run_dir / "params.yaml").open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        assert params["environment"]["controller_mode"] == "isaaclab_jt"
        assert params["environment"]["controller_preset"] == "isaaclab_default"
        assert params["environment"]["gripper_hold_width"] == 0.0
        assert params["environment"]["safety_profile"] == "tail_safe"
        assert params["environment"]["held_peg_mass"] == 0.064125


def test_train_defaults_to_cpu_device():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        train(_tiny_config(run_dir, total_timesteps=8))
        with (run_dir / "params.yaml").open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        assert params["training"]["device"] == "cpu"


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
        cfg = _tiny_config(source_dir, total_timesteps=8)
        train(cfg)

        model_path, vec_path = train_script._resolve_resume_paths(source_dir)
        assert model_path == source_dir / "model.zip"
        assert vec_path == source_dir / "vecnormalize.pkl"

        (source_dir / "wandb_run_id.txt").write_text("test-run-id\n", encoding="utf-8")
        cfg.run.resume = True
        train(cfg)
        assert (source_dir / "model.zip").is_file()
        assert (source_dir / "vecnormalize.pkl").is_file()
        with (source_dir / "params.yaml").open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        assert params["run"]["resume"] is True


def test_eval_checkpoint_writes_metrics_curve_and_videos():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        train(_tiny_config(run_dir))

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
        assert "wrist_force_norm" in header
        assert "wrist_torque_norm" in header
        assert "reward_xy" in header
        assert "reward_z" in header
        assert "reward_action" in header
        assert "reward_action_gradient" in header
        assert "reward_engage_half" in header
        assert "reward_engage" in header
        assert "reward_success" in header
        assert "reward_force_limit" in header


def test_train_eval_video_callback_writes_fractional_videos():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            cfg = _tiny_config(run_dir, total_timesteps=16)
            cfg.eval_video.enabled = True
            cfg.eval_video.every_timesteps = 8
            cfg.eval_video.max_evaluations = 2
            cfg.eval_video.episodes = 1
            cfg.eval_video.max_steps = 2
            cfg.eval_video.cameras = ["front"]
            cfg.eval_video.device = "cpu"
            train(cfg)

        eval_dirs = sorted((run_dir / "eval_videos").glob("step_*"))
        assert eval_dirs
        assert any((path / "trained_front.mp4").is_file() for path in eval_dirs)
        assert any((path / "eval_metrics.csv").is_file() for path in eval_dirs)
        eval_log = stdout.getvalue()
        assert "[eval-video] start" in eval_log
        assert "[eval-video] done" in eval_log
        with (run_dir / "params.yaml").open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        assert params["eval_video"]["enabled"] is True
        assert params["eval_video"]["max_evaluations"] == 2


def test_recurrent_ppo_model_can_be_constructed():
    env = make_vec_env(num_envs=1, seed=5, vec_env="dummy")
    try:
        model = build_model(
            env=env,
            device="cpu",
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            policy_config={
                "activation": "elu",
                "actor_layers": [32, 16],
                "critic_layers": [32, 16],
                "log_std_init": 0.0,
                "use_sde": False,
                "recurrent": {
                    "enabled": True,
                    "hidden_size": 32,
                    "num_layers": 2,
                    "layer_norm": True,
                },
                "asymmetric": {"enabled": False},
            },
        )
        assert model.__class__.__name__ == "RecurrentPPO"
        assert isinstance(model.policy, TacInsertRecurrentPolicy)
        assert model.policy.lstm_actor.hidden_size == 32
        assert model.policy.lstm_actor.num_layers == 2
        assert isinstance(model.policy.actor_layer_norm, nn.LayerNorm)
    finally:
        env.close()


def test_policy_network_architecture_comes_from_yaml_config():
    env = make_vec_env(num_envs=1, seed=6, vec_env="dummy")
    try:
        model = build_model(
            env=env,
            device="cpu",
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            policy_config={
                "activation": "relu",
                "actor_layers": [32, 16],
                "critic_layers": [24, 12],
                "log_std_init": 0.0,
                "use_sde": False,
                "recurrent": {"enabled": False},
                "asymmetric": {"enabled": False},
            },
        )
        assert model.policy_kwargs["activation_fn"] is nn.ReLU
        assert model.policy_kwargs["net_arch"] == {"pi": [32, 16], "vf": [24, 12]}
    finally:
        env.close()


@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_policy_feature_switch_matrix_constructs_and_predicts(recurrent, asymmetric):
    cfg = compose_single_arm_config("train")
    OmegaConf.set_readonly(cfg, False)
    cfg.policy.recurrent.enabled = recurrent
    cfg.policy.recurrent.hidden_size = 16
    cfg.policy.recurrent.num_layers = 1
    cfg.policy.asymmetric.enabled = asymmetric
    cfg.policy.actor_layers = [16]
    cfg.policy.critic_layers = [16]
    environment_config = OmegaConf.to_container(cfg.environment, resolve=True)
    policy_config = OmegaConf.to_container(cfg.policy, resolve=True)
    env = make_vec_env(
        num_envs=1,
        seed=101,
        vec_env="dummy",
        environment_config=environment_config,
        policy_config=policy_config,
    )
    try:
        model = build_model(
            env=env,
            device="cpu",
            n_steps=4,
            batch_size=4,
            n_epochs=1,
            policy_config=policy_config,
        )
        obs = env.reset()
        action, state = model.predict(
            obs,
            state=None,
            episode_start=np.ones((1,), dtype=bool),
            deterministic=True,
        )
        assert action.shape == (1, 6)
        assert (state is not None) is recurrent
        if asymmetric and recurrent:
            assert isinstance(model.policy, TacInsertRecurrentPolicy)
        elif asymmetric:
            assert isinstance(model.policy, AsymmetricActorCriticPolicy)
        elif recurrent:
            assert isinstance(model.policy, TacInsertRecurrentPolicy)
        else:
            assert model.policy.__class__.__name__ == "ActorCriticPolicy"
        model.learn(total_timesteps=4)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model"
            model.save(path)
            loaded = model.__class__.load(path, env=env, device="cpu")
            loaded_action, _ = loaded.predict(
                env.reset(),
                episode_start=np.ones((1,), dtype=bool),
                deterministic=True,
            )
            assert loaded_action.shape == (1, 6)
    finally:
        env.close()


@pytest.mark.parametrize("recurrent", [False, True])
def test_asymmetric_actor_is_invariant_to_critic_only_observation_changes(recurrent):
    cfg = compose_single_arm_config("train")
    OmegaConf.set_readonly(cfg, False)
    cfg.policy.recurrent.enabled = recurrent
    cfg.policy.recurrent.hidden_size = 16
    cfg.policy.recurrent.num_layers = 1
    cfg.policy.asymmetric.enabled = True
    cfg.policy.actor_layers = [16]
    cfg.policy.critic_layers = [16]
    environment_config = OmegaConf.to_container(cfg.environment, resolve=True)
    policy_config = OmegaConf.to_container(cfg.policy, resolve=True)
    env = make_vec_env(
        num_envs=1,
        seed=103,
        vec_env="dummy",
        environment_config=environment_config,
        policy_config=policy_config,
    )
    try:
        model = build_model(
            env=env,
            device="cpu",
            n_steps=4,
            batch_size=4,
            n_epochs=1,
            policy_config=policy_config,
        )
        obs = env.reset()
        changed = {name: value.copy() for name, value in obs.items()}
        changed["critic"] += 1000.0
        episode_start = np.ones((1,), dtype=bool)
        action_a, _ = model.predict(obs, episode_start=episode_start, deterministic=True)
        action_b, _ = model.predict(changed, episode_start=episode_start, deterministic=True)
        assert np.array_equal(action_a, action_b)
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
    test_policy_network_architecture_comes_from_yaml_config()


if __name__ == "__main__":
    main()
