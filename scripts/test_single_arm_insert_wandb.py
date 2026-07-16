# ruff: noqa: E402

import sys
import tempfile
from pathlib import Path

import pytest
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))
sys.path.insert(0, str(ROOT / "scripts"))

from dexjoco.training.single_arm_insert_config import compose_single_arm_config
from dexjoco.training.wandb_logging import WandbKVWriter
import eval_single_arm_insert_sb3 as eval_module
from eval_single_arm_insert_sb3 import _environment_config
from train_single_arm_insert_sb3 import train


class _FakeRun:
    def __init__(self):
        self.logged = []

    def log(self, values, step=None):
        self.logged.append((values, step))


def _tiny_train_config(run_dir: Path):
    cfg = compose_single_arm_config("train")
    OmegaConf.set_readonly(cfg, False)
    cfg.run.dir = str(run_dir)
    cfg.training.total_timesteps = 8
    cfg.training.max_total_timesteps = 8
    cfg.training.num_envs = 1
    cfg.training.vec_env = "dummy"
    cfg.training.device = "cpu"
    cfg.algorithm.n_steps = 8
    cfg.algorithm.batch_size = 8
    cfg.algorithm.n_epochs = 1
    cfg.checkpoint.every_timesteps = 8
    cfg.eval_video.enabled = False
    cfg.wandb.mode = "disabled"
    return cfg


def test_wandb_kv_writer_logs_numeric_sb3_metrics_at_global_step():
    run = _FakeRun()
    writer = WandbKVWriter(run)

    writer.write(
        {"rollout/ep_rew_mean": 1.25, "time/total_timesteps": 128, "ignored": "text"},
        {"rollout/ep_rew_mean": (), "time/total_timesteps": (), "ignored": ()},
        step=128,
    )

    assert run.logged == [
        ({"rollout/ep_rew_mean": 1.25, "time/total_timesteps": 128}, 128)
    ]


def test_evaluation_extracts_complete_nested_training_environment():
    cfg = compose_single_arm_config("train")
    params = OmegaConf.to_container(cfg, resolve=True)

    environment = _environment_config(params)

    assert environment["randomization"]["visual"]["enabled"] is False
    assert environment["randomization"]["dynamics"]["mass_scale_range"] == [0.75, 1.25]
    socket_noise = environment["observation_noise"]["socket_position"]
    assert socket_noise["episode_bias_std"] == [0.0, 0.0, 0.0]
    assert socket_noise["step_noise_std"] == [0.004, 0.004, 0.004]


def test_eval_hydra_config_forwards_yaml_options(monkeypatch, tmp_path):
    cfg = compose_single_arm_config("eval")
    OmegaConf.set_readonly(cfg, False)
    cfg.eval.run_dir = str(tmp_path / "run")
    cfg.eval.output_dir = str(tmp_path / "out")
    cfg.eval.episodes = 7
    cfg.eval.seed = 123
    captured = {}

    def fake_evaluate_checkpoint(**kwargs):
        captured.update(kwargs)
        return Path(kwargs["output_dir"])

    monkeypatch.setattr(eval_module, "evaluate_checkpoint", fake_evaluate_checkpoint)
    eval_module.evaluate_from_config(cfg)

    assert captured["episodes"] == 7
    assert captured["seed"] == 123
    assert captured["cameras"] == ("front", "wrist")


def test_tiny_hydra_training_saves_resolved_config_without_legacy_event_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        cfg = _tiny_train_config(run_dir)

        result = train(cfg)

        assert result == run_dir
        assert (run_dir / "model.zip").is_file()
        assert (run_dir / "vecnormalize.pkl").is_file()
        params = OmegaConf.load(run_dir / "params.yaml")
        socket_noise = params.environment.observation_noise.socket_position
        assert socket_noise.episode_bias_std == [0.0, 0.0, 0.0]
        assert socket_noise.step_noise_std == [0.004, 0.004, 0.004]
        assert params.wandb.mode == "disabled"
        assert not (run_dir / "tb").exists()
        assert not list(run_dir.rglob("events.out.tfevents.*"))


def test_yaml_periodic_eval_writes_local_video_and_metrics():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        cfg = _tiny_train_config(run_dir)
        cfg.eval_video.enabled = True
        cfg.eval_video.every_timesteps = 8
        cfg.eval_video.max_evaluations = 1
        cfg.eval_video.episodes = 1
        cfg.eval_video.max_steps = 2
        cfg.eval_video.cameras = ["front"]
        cfg.eval_video.compare_random = True

        train(cfg)

        eval_dirs = list((run_dir / "eval_videos").glob("step_*"))
        assert len(eval_dirs) == 1
        assert (eval_dirs[0] / "trained_front.mp4").is_file()
        assert (eval_dirs[0] / "random_front.mp4").is_file()
        assert (eval_dirs[0] / "eval_metrics.csv").is_file()


def test_resume_rejects_core_config_changes_before_overwriting_params():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        cfg = _tiny_train_config(run_dir)
        train(cfg)
        original_params = (run_dir / "params.yaml").read_text(encoding="utf-8")
        (run_dir / "wandb_run_id.txt").write_text("test-run-id\n", encoding="utf-8")

        cfg.run.resume = True
        cfg.algorithm.learning_rate = 0.0002
        with pytest.raises(ValueError, match="core training configuration"):
            train(cfg)

        assert (run_dir / "params.yaml").read_text(encoding="utf-8") == original_params


def test_resume_loads_model_and_keeps_global_timestep_continuity():
    from stable_baselines3 import PPO

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        cfg = _tiny_train_config(run_dir)
        train(cfg)
        (run_dir / "wandb_run_id.txt").write_text("test-run-id\n", encoding="utf-8")

        cfg.run.resume = True
        train(cfg)

        model = PPO.load(run_dir / "model.zip", device="cpu")
        assert model.num_timesteps == 16
        assert list((run_dir / "config_history").glob("resume_*.yaml"))


def test_resume_checkpoint_must_be_inside_the_original_run_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run"
        other_run = Path(tmpdir) / "other"
        cfg = _tiny_train_config(run_dir)
        train(cfg)
        other_run.mkdir()
        external_model = other_run / "model.zip"
        external_model.write_bytes((run_dir / "model.zip").read_bytes())
        (run_dir / "wandb_run_id.txt").write_text("test-run-id\n", encoding="utf-8")

        cfg.run.resume = True
        cfg.run.resume_checkpoint = str(external_model)
        with pytest.raises(ValueError, match="inside run.dir"):
            train(cfg)
