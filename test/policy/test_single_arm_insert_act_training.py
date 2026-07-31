from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
h5py = pytest.importorskip("h5py")
pytest.importorskip("torchvision")

from policy.ACT.checkpoint import load_payload  # noqa: E402
from benchmark.common import canonical_hash  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V3  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V4  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V5  # noqa: E402
from policy.ACT.inference import load_inference_engine  # noqa: E402
from policy.ACT.training import train_act  # noqa: E402


def _dataset(root: Path, schema_version: int) -> None:
    contract = {
        3: ACT_CONTRACT_V3,
        4: ACT_CONTRACT_V4,
        5: ACT_CONTRACT_V5,
    }[schema_version]
    episode_dir = root / "episodes"
    episode_dir.mkdir(parents=True)
    with h5py.File(episode_dir / "episode_000000.hdf5", "w") as episode:
        observations = episode.create_group("observations")
        observations.create_dataset(
            "state", data=np.zeros((1, contract.state_dim), dtype=np.float32)
        )
        images = observations.create_group("images")
        image = np.zeros((1, 640, 640, 3), dtype=np.uint8)
        images.create_dataset("front", data=image)
        images.create_dataset("wrist", data=image)
        episode.create_dataset(
            "action", data=np.zeros((1, contract.policy_action_dim), dtype=np.float32)
        )
    split = {
        "schema_version": schema_version,
        "seed": 0,
        "train_ratio": 1.0,
        "by_episode": True,
        "episodes": [{"episode_id": 0, "split": "train"}],
    }
    split["split_sha256"] = canonical_hash(split)
    (root / "split.json").write_text(json.dumps(split), encoding="utf-8")
    environment = {"task_id": "regular_insert", "asset_id": None}
    metadata = {
        "schema_version": schema_version,
        "act_contract": contract.to_metadata(),
        "environment_config": environment,
        "environment_identity": {
            "task_id": "regular_insert",
            "task_variant": "generic_insert",
            "asset_id": None,
            "environment_sha256": canonical_hash(environment),
        },
        "rollout_contract": {
            "control_dt": 0.05,
            "render_fps": 20,
            "policy_observation_slices": {"previous_action": [19, 25]},
            "actor_observation_dim": 25,
            "action_ema_factor": 0.2,
            "action_ema_enabled": True,
            "camera_fovy_degrees": {"front": 45.0, "wrist": 60.0},
        },
    }
    if schema_version == 4:
        metadata["demonstration_mode"] = "grasp_then_insert"
        metadata["grasp_planning"] = {"max_planning_steps": 800}
    elif schema_version == 5:
        metadata["demonstration_mode"] = "insert_only"
    (root / "dataset_meta.json").write_text(json.dumps(metadata), encoding="utf-8")


@pytest.mark.parametrize("schema_version", [3, 4, 5])
def test_one_step_training_writes_a_strict_resumable_checkpoint(
    tmp_path: Path, schema_version: int
) -> None:
    contract = {
        3: ACT_CONTRACT_V3,
        4: ACT_CONTRACT_V4,
        5: ACT_CONTRACT_V5,
    }[schema_version]
    dataset = tmp_path / "dataset"
    _dataset(dataset, schema_version)
    output = tmp_path / "run"
    config = {
        "experiment": {
            "name": "act-smoke",
            "seed": 0,
            "device": "cpu",
            "output_dir": str(output),
        },
        "dataset": {"directory": str(dataset)},
        "model": {
            "chunk_size": 2,
            "hidden_dim": 32,
            "feedforward_dim": 64,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "heads": 4,
            "dropout": 0.0,
            "latent_dim": 32,
            "kl_weight": 1.0,
            "pretrained_backbone": False,
        },
        "optimization": {
            "learning_rate": 1.0e-4,
            "backbone_learning_rate": 1.0e-4,
            "weight_decay": 1.0e-4,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
        },
        "training": {
            "precision": "fp32",
            "num_workers": 0,
            "max_optimizer_steps": 1,
            "checkpoint_every_steps": 1,
            "validation_every_steps": 1,
            "log_every_steps": 1,
        },
        "wandb": {
            "enabled": False,
            "project": "act-smoke",
            "mode": "disabled",
            "entity": None,
        },
    }
    assert train_act(config) == output
    checkpoint = output / "checkpoints" / "last.ckpt"
    payload = load_payload(checkpoint)
    assert payload["global_step"] == 1
    assert payload["absolute_batch"] == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "complete"

    engine, metadata = load_inference_engine(checkpoint, device="cpu")
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    chunk = engine.predict_chunk(
        np.zeros(contract.state_dim, dtype=np.float32), frame, frame
    )
    assert chunk.shape == (2, contract.policy_action_dim)
    assert np.isfinite(chunk).all()
    assert metadata["checkpoint_step"] == 1
    assert metadata["schema_version"] == schema_version
    if schema_version == 4:
        assert metadata["grasp_planning"]["max_planning_steps"] == 800
