from pathlib import Path

import argparse
import json
from pydantic import ValidationError
import pytest

from policy.FTP.config import Ftp1TrainConfig
from policy.FTP.config import load_convert_config
from policy.FTP.config import load_train_config
from policy.FTP.contract import FTP1_ACTION_UAS_INDICES
from policy.FTP.contract import FTP1_NORM_REPO_ID
from policy.FTP.contract import FTP1_NORM_REPO_ID_1000EP
from policy.FTP.contract import FTP1_STATE_UAS_INDICES
from policy.FTP.train import _apply_overrides
from policy.FTP.train import _latest_checkpoint_step
from policy.FTP.train import _worker_command


CONFIG_PATH = Path("policy/FTP/configs/train_circle_2mm.yaml")
CONFIG_1000EP_PATH = Path("policy/FTP/configs/train_circle_2mm_1000ep.yaml")
PROCESS_CONFIG_PATH = Path("policy/FTP/configs/process_circle_2mm.yaml")
PROCESS_1000EP_CONFIG_PATH = Path(
    "policy/FTP/configs/process_circle_2mm_1000ep.yaml"
)


def test_circle_2mm_training_config_is_frozen() -> None:
    config = load_train_config(CONFIG_PATH)

    assert config.experiment.name == "insertjoco_circle_2mm_100ep_expert_gsmall_ftp1"
    assert config.dataset.repo_id == FTP1_NORM_REPO_ID
    assert config.model.action_dim == 120
    assert config.model.action_horizon == 32
    assert config.representation.action_joint_rep == "mix"
    assert config.representation.state_uas_indices == FTP1_STATE_UAS_INDICES
    assert config.representation.action_uas_indices == FTP1_ACTION_UAS_INDICES
    assert config.normalization.norm_type == "zscore"
    assert config.normalization.sample_ratio == 1.0
    assert config.normalization.batch_size == 64
    assert config.normalization.num_workers == 0
    assert config.runtime.cuda_visible_devices == (0, 1, 2, 3)
    assert config.runtime.local_batch_size == 16
    assert config.runtime.use_torch_compile is True
    assert config.optimization.ema_decay == 0.99
    assert config.optimization.ema_rank == 1
    assert config.training.num_train_steps == 20_000
    assert config.training.log_interval == 100
    assert config.training.save_interval == 1_000
    assert config.training.keep_period == 5_000
    assert config.training.keep_recent == 3
    assert config.training.checkpoint_base_dir == "checkpoints"
    assert config.training.wandb_enabled is True


def test_circle_2mm_100ep_data_configs_are_isolated_and_aligned() -> None:
    process = load_convert_config(PROCESS_CONFIG_PATH)
    train = load_train_config(CONFIG_PATH)
    dataset = json.loads(Path(train.dataset.config_path).read_text(encoding="utf-8"))

    assert process.source.dataset_dir.endswith(
        "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2"
    )
    assert process.source.max_episodes == 100
    assert process.output.dataset_dir.endswith(
        "data/FTP/processed/ftp1_regular_insert_circle_2mm_v1"
    )
    assert dataset["datasets"] == [
        {
            "name": "InsertJocoCircle2mm",
            "path": process.output.dataset_dir,
            "use_trajectory_ratio": 1.0,
            "enabled": True,
        }
    ]
    assert train.dataset.zarr_path == (
        f"{process.output.dataset_dir}/circle_2mm.zarr"
    )

    process_1000ep = load_convert_config(PROCESS_1000EP_CONFIG_PATH)
    assert process_1000ep.source.dataset_dir.endswith(
        "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v3"
    )
    assert process_1000ep.source.max_episodes == 1000
    assert process_1000ep.output.dataset_dir.endswith(
        "data/FTP/processed/ftp1_regular_insert_circle_2mm_v2"
    )


def test_circle_2mm_1000ep_training_config_is_isolated_and_aligned() -> None:
    process = load_convert_config(PROCESS_1000EP_CONFIG_PATH)
    train = load_train_config(CONFIG_1000EP_PATH)
    train_100ep = load_train_config(CONFIG_PATH)
    dataset = json.loads(Path(train.dataset.config_path).read_text(encoding="utf-8"))

    assert train.experiment.name == (
        "insertjoco_circle_2mm_1000ep_expert_gsmall_ftp1"
    )
    assert train.dataset.repo_id == FTP1_NORM_REPO_ID_1000EP
    assert dataset["datasets"] == [
        {
            "name": "InsertJocoCircle2mm",
            "path": process.output.dataset_dir,
            "use_trajectory_ratio": 1.0,
            "enabled": True,
        }
    ]
    assert train.dataset.zarr_path == (
        f"{process.output.dataset_dir}/circle_2mm.zarr"
    )
    assert train.experiment.name != train_100ep.experiment.name
    assert train.dataset.repo_id != train_100ep.dataset.repo_id
    assert train.dataset.config_path != train_100ep.dataset.config_path
    assert train.dataset.zarr_path != train_100ep.dataset.zarr_path
    for section in (
        "model",
        "representation",
        "normalization",
        "optimization",
        "runtime",
        "training",
    ):
        assert getattr(train, section) == getattr(train_100ep, section)
    assert train.runtime.cuda_visible_devices == (0, 1, 2, 3)
    assert train.runtime.local_batch_size == 16
    assert train.training.num_train_steps == 20_000
    assert train.training.resume is False


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("runtime", "cuda_visible_devices", [0, 0]),
        ("optimization", "ema_rank", 4),
        ("optimization", "warmup_steps", 20_000),
        ("model", "action_dim", 119),
        ("representation", "state_uas_indices", list(range(8))),
        ("representation", "action_uas_indices", list(range(8))),
    ],
)
def test_circle_2mm_training_config_rejects_contract_drift(
    section: str,
    key: str,
    value: object,
) -> None:
    payload = load_train_config(CONFIG_PATH).model_dump()
    payload[section][key] = value

    with pytest.raises(ValidationError):
        Ftp1TrainConfig.model_validate(payload)


def _train_args(**overrides: object) -> argparse.Namespace:
    values = {
        "smoke": False,
        "experiment_name": None,
        "checkpoint_base_dir": None,
        "num_train_steps": None,
        "resume_from": None,
        "resume": False,
        "cuda_visible_devices": None,
        "local_batch_size": None,
        "num_workers": None,
        "val_num_workers": None,
        "use_torch_compile": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_train_cli_overrides_experiment_name_and_num_train_steps() -> None:
    config = _apply_overrides(
        load_train_config(CONFIG_PATH),
        _train_args(
            experiment_name="insertjoco_circle_2mm_100ep_expert_gsmall_ftp1_30k",
            num_train_steps=30_000,
        ),
    )

    assert config.experiment.name.endswith("_30k")
    assert config.training.num_train_steps == 30_000
    assert load_train_config(CONFIG_PATH).training.num_train_steps == 20_000


def test_num_train_steps_override_is_forwarded_to_worker() -> None:
    config = _apply_overrides(
        load_train_config(CONFIG_1000EP_PATH),
        _train_args(num_train_steps=30_000),
    )
    command = _worker_command(
        _train_args(config=CONFIG_1000EP_PATH),
        config,
    )

    option_index = command.index("--num-train-steps")
    assert command[option_index + 1] == "30000"


def _write_checkpoint_marker(experiment_dir: Path, step: int) -> None:
    checkpoint = experiment_dir / str(step)
    checkpoint.mkdir(parents=True)
    for name in ("metadata.pt", "optimizer.pt", "model.safetensors"):
        (checkpoint / name).touch()


def test_resume_from_uses_latest_complete_experiment_checkpoint(
    tmp_path: Path,
) -> None:
    experiment_dir = tmp_path / "checkpoints/ftp1/resume_experiment"
    _write_checkpoint_marker(experiment_dir, 10_000)
    _write_checkpoint_marker(experiment_dir, 11_000)
    (experiment_dir / "12000").mkdir()

    config = _apply_overrides(
        load_train_config(CONFIG_PATH),
        _train_args(resume_from=experiment_dir),
    )

    assert _latest_checkpoint_step(experiment_dir) == 11_000
    assert config.experiment.name == "resume_experiment"
    assert config.training.checkpoint_base_dir == str(tmp_path / "checkpoints")
    assert config.training.resume is True
    assert config.training.overwrite is False


def test_resume_from_rejects_step_directory(tmp_path: Path) -> None:
    step_dir = tmp_path / "checkpoints/ftp1/resume_experiment/11000"
    _write_checkpoint_marker(step_dir, 12_000)

    with pytest.raises(ValueError, match="experiment directory"):
        _apply_overrides(
            load_train_config(CONFIG_PATH),
            _train_args(resume_from=step_dir),
        )
