from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RDP_POLICY_ROOT = REPO_ROOT / "policy" / "RDP"
TRAINING_ROOT = RDP_POLICY_ROOT / "rdp_training"
CONFIG_ROOT = (
    TRAINING_ROOT / "reactive_diffusion_policy" / "config"
)


def test_training_bundle_has_no_real_robot_dependencies() -> None:
    forbidden = (
        "geometry_msgs",
        "pyrealsense",
        "reactive_diffusion_policy.env_runner",
        "reactive_diffusion_policy.real_world",
        "transforms3d",
    )
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in TRAINING_ROOT.rglob("*.py")
    )
    for dependency in forbidden:
        assert dependency not in source


def test_insertjoco_training_config_contract() -> None:
    at_task = yaml.safe_load(
        (CONFIG_ROOT / "task" / "insertjoco_image_wrench_at_50fps.yaml")
        .read_text(encoding="utf-8")
    )
    ldp_task = yaml.safe_load(
        (CONFIG_ROOT / "task" / "insertjoco_image_wrench_ldp_50fps.yaml")
        .read_text(encoding="utf-8")
    )
    at_config = yaml.safe_load(
        (CONFIG_ROOT / "at" / "at_insertjoco_50fps.yaml")
        .read_text(encoding="utf-8")
    )
    ldp_train = yaml.safe_load(
        (
            CONFIG_ROOT
            / "train_latent_diffusion_unet_real_image_workspace.yaml"
        ).read_text(encoding="utf-8")
    )
    ldp_overrides = yaml.safe_load(
        (CONFIG_ROOT / "train_ldp.yaml").read_text(encoding="utf-8")
    )

    assert at_task["control_fps"] == 50
    assert at_task["dataset"]["relative_action"] is True
    assert at_task["dataset"]["delta_action"] is False
    assert at_task["dataset"]["val_ratio"] == 0.1
    assert ldp_task["image_shape"] == [3, 320, 320]
    assert set(ldp_task["shape_meta"]["obs"]) == {
        "external_img",
        "left_wrist_img",
        "left_robot_tcp_pose",
        "left_robot_gripper_width",
        "left_robot_tcp_wrench",
    }
    assert at_config["horizon"] == 64
    assert at_config["dataset_obs_temporal_downsample_ratio"] == 4
    assert "latent" in ldp_train["name"]
    assert ldp_train["policy"]["obs_encoder"]["resize_shape"] == [320, 320]
    assert ldp_train["policy"]["obs_encoder"]["random_transforms"] == [
        {"_target_": "torch.nn.Identity"}
    ]
    assert ldp_overrides["defaults"] == [
        "train_latent_diffusion_unet_real_image_workspace",
        "_self_",
    ]
    assert ldp_overrides["dataloader"] == {
        "batch_size": 64,
        "num_workers": 4,
    }
    assert ldp_overrides["optimizer"] == {
        "lr": 5.0e-5,
        "weight_decay": 1.0e-5,
    }
    assert ldp_overrides["training"] == {
        "num_epochs": 121,
        "checkpoint_every": 5,
    }
    assert ldp_overrides["checkpoint"] == {"topk": {"k": 5}}


def test_vendored_relative_action_round_trip(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    action_utils = importlib.import_module(
        "reactive_diffusion_policy.common.action_utils"
    )
    base = np.asarray(
        [0.1, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.04]
    )
    actions = np.stack((base, base.copy()))
    actions[1, :3] += np.asarray([0.01, 0.02, -0.03])

    relative = action_utils.absolute_actions_to_relative_actions(actions, base)
    reconstructed = action_utils.relative_actions_to_absolute_actions(
        relative, base
    )

    np.testing.assert_allclose(reconstructed, actions, rtol=0.0, atol=1.0e-12)


def test_diffusers_scheduler_uses_stdlib_typing_symbols() -> None:
    source = (
        TRAINING_ROOT
        / "reactive_diffusion_policy"
        / "model"
        / "common"
        / "lr_scheduler.py"
    ).read_text(encoding="utf-8")
    assert "from typing import Optional, Union" in source
    assert "from torch.optim import Optimizer" in source
    assert "Union, SchedulerType, Optional" not in source


def test_vendored_vae_uses_python_int_for_gru_input(monkeypatch) -> None:
    pytest.importorskip("dill")
    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    model_module = importlib.import_module(
        "reactive_diffusion_policy.model.vae.model"
    )
    model = model_module.VAE(
        horizon=8,
        shape_meta={
            "action": {"shape": [10]},
            "extended_obs": {
                "left_robot_tcp_wrench": {"shape": [6]},
            },
        },
        n_latent_dims=2,
        use_conv_encoder=True,
        conv_latent_dims=4,
        conv_layer_num=1,
        use_rnn_decoder=True,
        rnn_latent_dims=4,
        rnn_layer_num=1,
        use_vq=False,
        n_embed=2,
        device="cpu",
    )
    assert isinstance(model.decoder.rnn.input_size, int)


def test_checkpoint_loads_preserve_original_dill_payload_semantics() -> None:
    vae_source = (
        TRAINING_ROOT
        / "reactive_diffusion_policy"
        / "model"
        / "vae"
        / "model.py"
    ).read_text(encoding="utf-8")
    workspace_source = (
        TRAINING_ROOT
        / "reactive_diffusion_policy"
        / "workspace"
        / "base_workspace.py"
    ).read_text(encoding="utf-8")

    assert "pickle_module=dill" in vae_source
    assert "weights_only=False" in vae_source
    assert "weights_only=False" in workspace_source


def test_training_script_requires_explicit_shared_eval_gpu_opt_in() -> None:
    source = (RDP_POLICY_ROOT / "train_rdp.sh").read_text(encoding="utf-8")
    assert "--allow-shared-eval-gpu" in source
    assert "--eval-use-dataset-environment" in source
    assert "--eval-backend" in source
    assert "--eval-max-steps" in source
    assert '--benchmark-backend "${EVAL_BACKEND}"' in source
    assert 'ALLOW_SHARED_EVAL_GPU="false"' in source
    assert "((BATCH_SIZE > 512))" in source
    assert "--config-name=train_ldp" in source
    assert 'PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"' in source
    assert 'PYTHONPATH="${PROJECT_ROOT}:${TRAINING_ROOT}' in source
    assert '"${PYTHON_BIN}" -m policy.RDP.check_training' in source


def test_checkpoint_watcher_can_use_embedded_dataset_environment() -> None:
    from policy.RDP.watch_eval_checkpoints import _parser

    source = (RDP_POLICY_ROOT / "watch_eval_checkpoints.py").read_text(
        encoding="utf-8"
    )

    assert "if args.environment_config_path is not None:" in source
    assert 'parser.add_argument("--environment-config-path", type=Path)' in source
    args = _parser().parse_args(
        [
            "--checkpoint-dir",
            "checkpoints",
            "--dataset-dir",
            "dataset",
            "--eval-root",
            "eval",
            "--stop-file",
            "stop",
            "--gpu-id",
            "0",
        ]
    )
    assert args.environment_config_path is None


def test_training_resume_targets_total_epochs_and_preserves_console_log() -> None:
    at_source = (
        TRAINING_ROOT
        / "reactive_diffusion_policy"
        / "workspace"
        / "train_at_workspace.py"
    ).read_text(encoding="utf-8")
    ldp_source = (
        TRAINING_ROOT
        / "reactive_diffusion_policy"
        / "workspace"
        / "train_diffusion_unet_image_workspace.py"
    ).read_text(encoding="utf-8")
    for source in (at_source, ldp_source):
        assert "self.epoch += 1" in source
        assert "self.global_step += 1" in source
        assert "while self.epoch < cfg.training.num_epochs:" in source
        assert "range(cfg.training.num_epochs)" not in source

    train_source = (RDP_POLICY_ROOT / "train_rdp.sh").read_text(
        encoding="utf-8"
    )
    assert '>>"${console_log}"' in train_source


def test_vendored_vae_loads_workspace_checkpoint(
    monkeypatch,
    tmp_path: Path,
) -> None:
    dill = pytest.importorskip("dill")
    import torch

    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    model_module = importlib.import_module(
        "reactive_diffusion_policy.model.vae.model"
    )
    kwargs = {
        "horizon": 8,
        "shape_meta": {
            "action": {"shape": [10]},
            "extended_obs": {
                "left_robot_tcp_wrench": {"shape": [6]},
            },
        },
        "n_latent_dims": 2,
        "use_conv_encoder": True,
        "conv_latent_dims": 4,
        "conv_layer_num": 1,
        "use_rnn_decoder": True,
        "rnn_latent_dims": 4,
        "rnn_layer_num": 1,
        "use_vq": False,
        "n_embed": 2,
        "device": "cpu",
    }
    source = model_module.VAE(**kwargs)
    checkpoint = tmp_path / "at.ckpt"
    torch.save(
        {"state_dicts": {"model": source.state_dict()}},
        checkpoint,
        pickle_module=dill,
    )

    loaded = model_module.VAE(**kwargs, load_dir=checkpoint)

    for key, tensor in source.encoder.state_dict().items():
        torch.testing.assert_close(loaded.encoder.state_dict()[key], tensor)
