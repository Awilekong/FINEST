from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D
from policy.FTP.contract import FTP1_ACTION_UAS_INDICES
from policy.FTP.contract import FTP1_NORM_REPO_ID_1000EP
from policy.FTP.contract import FTP1_NORM_REPO_ID_100EP
from policy.FTP.contract import FTP1_STATE_UAS_INDICES
from policy.FTP.contract import FTP1_ZARR_CONTRACT_V2
from policy.FTP.provenance import resolve_checkpoint_provenance


_DOMAIN_NAME = "InsertJocoCircle2mm"


def _write_json(path: Path, value: dict[str, Any]) -> bytes:
    payload = json.dumps(value, indent=2).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def _ftp1_checkpoint(
    tmp_path: Path,
    *,
    repo_id: str,
    episode_count: int,
    experiment_name: str,
    dataset_config_path: Path,
    processed_dataset_dir: Path,
    raw_dataset_dir: Path,
) -> tuple[Path, Path]:
    project_root = tmp_path / "InsertJoco"
    checkpoint = project_root / "checkpoints" / experiment_name / "1000"
    assets_base_dir = project_root / "assets"
    canonical_assets = assets_base_dir / "ftp1" / repo_id

    dataset_config = {
        "datasets": [
            {
                "name": _DOMAIN_NAME,
                "path": str(processed_dataset_dir),
                "use_trajectory_ratio": 1.0,
                "enabled": True,
            }
        ]
    }
    dataset_config_bytes = _write_json(
        project_root / dataset_config_path,
        dataset_config,
    )
    environment = {
        "task_id": FTP1_ZARR_CONTRACT_V2.task_id,
        "asset_id": FTP1_ZARR_CONTRACT_V2.asset_id,
    }
    environment_sha256 = hashlib.sha256(
        json.dumps(environment, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    dataset_metadata_bytes = _write_json(
        project_root / raw_dataset_dir / "dataset_meta.json",
        {
            "dataset_name": raw_dataset_dir.name,
            "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
            "environment_config": environment,
            "environment_identity": {
                "task_id": FTP1_ZARR_CONTRACT_V2.task_id,
                "task_variant": FTP1_ZARR_CONTRACT_V2.task_variant,
                "asset_id": FTP1_ZARR_CONTRACT_V2.asset_id,
                "environment_sha256": environment_sha256,
            },
        },
    )
    environment_path = project_root / raw_dataset_dir / "source_params.yaml"
    environment_path.write_text(
        json.dumps({"environment": environment}),
        encoding="utf-8",
    )
    _write_json(
        project_root / processed_dataset_dir / "conversion_summary.json",
        {
            "episode_count": episode_count,
            "contract": FTP1_ZARR_CONTRACT_V2.to_metadata(),
            "source_dataset_dir": str(project_root / raw_dataset_dir),
            "source_dataset_meta_sha256": hashlib.sha256(
                dataset_metadata_bytes
            ).hexdigest(),
        },
    )

    train_config = {
        "exp_name": experiment_name,
        "assets_base_dir": str(assets_base_dir),
        "repo_id": repo_id,
        "dataset_config_path": str(dataset_config_path),
        "norm_type": "zscore",
        "independent_norm_mode": "all",
        "norm_time_dim": False,
        "state_uas_indices": list(FTP1_STATE_UAS_INDICES),
        "action_uas_indices": list(FTP1_ACTION_UAS_INDICES),
    }
    _write_json(checkpoint / "train_config.json", train_config)
    norm_snapshot = {
        key: train_config[key]
        for key in (
            "repo_id",
            "dataset_config_path",
            "state_uas_indices",
            "action_uas_indices",
            "norm_type",
            "independent_norm_mode",
            "norm_time_dim",
        )
    }
    dataset_stats = {
        "repo_id": repo_id,
        "normalization_config": {
            "norm_type": "zscore",
            "independent_norm_mode": "all",
            "norm_time_dim": False,
        },
        "train_split": {
            "domains": [
                {
                    "domain_name": _DOMAIN_NAME,
                    "trajectories": episode_count,
                }
            ],
            "total": {"trajectories": episode_count},
        },
        "action_group_frequency_stats": {
            "repo_id": repo_id,
            "dataset_config_path": str(dataset_config_path),
            "dataset_config_sha1": hashlib.sha1(dataset_config_bytes).hexdigest(),
        },
        "normalization_validation": {"shared_stats_empty": True},
    }
    independent_stats = {
        "norm_time_dim": False,
        "norm_type": "zscore",
        "params": {"state": {"mean": [0.0], "std": [1.0]}},
        "norm_dim": {
            "state": list(FTP1_STATE_UAS_INDICES),
            "actions": list(FTP1_ACTION_UAS_INDICES),
        },
        "data_dim": {"state": 120, "actions": 120},
    }
    shared_stats = {
        "norm_time_dim": False,
        "norm_type": "zscore",
        "params": {},
        "norm_dim": {},
        "data_dim": {},
    }
    assets = {
        Path("dataset_stats.json"): dataset_stats,
        Path("norm_params_snapshot.json"): norm_snapshot,
        Path(_DOMAIN_NAME) / "independent_norm_stats_all_t0_zscore.json": (
            independent_stats
        ),
        Path("share_norm_stats_all_t0_zscore.json"): shared_stats,
    }
    for relative_path, value in assets.items():
        payload = _write_json(canonical_assets / relative_path, value)
        checkpoint_path = checkpoint / "normalization" / relative_path
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_bytes(payload)
    return project_root, checkpoint


@pytest.mark.parametrize(
    (
        "repo_id",
        "episode_count",
        "experiment_name",
        "dataset_config_path",
        "processed_dataset_dir",
        "raw_dataset_dir",
    ),
    [
        (
            FTP1_NORM_REPO_ID_100EP,
            100,
            "insertjoco_circle_2mm_100ep_expert_gsmall_ftp1_30k",
            Path("policy/FTP/configs/dataset_circle_2mm.json"),
            Path("data/FTP/processed/ftp1_regular_insert_circle_2mm_v1"),
            Path("data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2"),
        ),
        (
            FTP1_NORM_REPO_ID_1000EP,
            1000,
            "insertjoco_circle_2mm_1000ep_expert_gsmall_ftp1",
            Path("policy/FTP/configs/dataset_circle_2mm_1000ep.json"),
            Path("data/FTP/processed/ftp1_regular_insert_circle_2mm_v2"),
            Path("data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v3"),
        ),
    ],
)
def test_checkpoint_provenance_binds_dataset_and_normalization(
    tmp_path: Path,
    repo_id: str,
    episode_count: int,
    experiment_name: str,
    dataset_config_path: Path,
    processed_dataset_dir: Path,
    raw_dataset_dir: Path,
) -> None:
    project_root, checkpoint = _ftp1_checkpoint(
        tmp_path,
        repo_id=repo_id,
        episode_count=episode_count,
        experiment_name=experiment_name,
        dataset_config_path=dataset_config_path,
        processed_dataset_dir=processed_dataset_dir,
        raw_dataset_dir=raw_dataset_dir,
    )

    provenance = resolve_checkpoint_provenance(
        checkpoint,
        project_root=project_root,
        canonical_assets_base_dir=project_root / "assets",
    )

    assert provenance.repo_id == repo_id
    assert provenance.episode_count == episode_count
    assert provenance.dataset_metadata_path == raw_dataset_dir / "dataset_meta.json"
    assert provenance.environment_config_path == raw_dataset_dir / "source_params.yaml"
    assert provenance.independent_norm_path.name.startswith("independent_norm_stats_")
    assert provenance.shared_norm_path.name.startswith("share_norm_stats_")
    assert len(provenance.independent_norm_sha256) == 64
    assert len(provenance.shared_norm_sha256) == 64


def test_checkpoint_provenance_rejects_dataset_episode_mismatch(
    tmp_path: Path,
) -> None:
    project_root, checkpoint = _ftp1_checkpoint(
        tmp_path,
        repo_id=FTP1_NORM_REPO_ID_100EP,
        episode_count=100,
        experiment_name="insertjoco_circle_2mm_100ep_expert_gsmall_ftp1",
        dataset_config_path=Path("policy/FTP/configs/dataset_circle_2mm.json"),
        processed_dataset_dir=Path(
            "data/FTP/processed/ftp1_regular_insert_circle_2mm_v1"
        ),
        raw_dataset_dir=Path(
            "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2"
        ),
    )
    stats_path = checkpoint / "normalization/dataset_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["train_split"]["total"]["trajectories"] = 1000
    _write_json(stats_path, stats)

    with pytest.raises(ValueError, match="differs from its training dataset asset"):
        resolve_checkpoint_provenance(
            checkpoint,
            project_root=project_root,
            canonical_assets_base_dir=project_root / "assets",
        )


def test_checkpoint_provenance_rejects_modified_runtime_norm_stats(
    tmp_path: Path,
) -> None:
    project_root, checkpoint = _ftp1_checkpoint(
        tmp_path,
        repo_id=FTP1_NORM_REPO_ID_1000EP,
        episode_count=1000,
        experiment_name="insertjoco_circle_2mm_1000ep_expert_gsmall_ftp1",
        dataset_config_path=Path(
            "policy/FTP/configs/dataset_circle_2mm_1000ep.json"
        ),
        processed_dataset_dir=Path(
            "data/FTP/processed/ftp1_regular_insert_circle_2mm_v2"
        ),
        raw_dataset_dir=Path(
            "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v3"
        ),
    )
    independent_path = (
        checkpoint
        / "normalization/InsertJocoCircle2mm/independent_norm_stats_all_t0_zscore.json"
    )
    independent_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="differs from its training dataset asset"):
        resolve_checkpoint_provenance(
            checkpoint,
            project_root=project_root,
            canonical_assets_base_dir=project_root / "assets",
        )


def test_checkpoint_provenance_requires_empty_shared_stats_for_all_mode(
    tmp_path: Path,
) -> None:
    project_root, checkpoint = _ftp1_checkpoint(
        tmp_path,
        repo_id=FTP1_NORM_REPO_ID_100EP,
        episode_count=100,
        experiment_name="insertjoco_circle_2mm_100ep_expert_gsmall_ftp1",
        dataset_config_path=Path("policy/FTP/configs/dataset_circle_2mm.json"),
        processed_dataset_dir=Path(
            "data/FTP/processed/ftp1_regular_insert_circle_2mm_v1"
        ),
        raw_dataset_dir=Path(
            "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2"
        ),
    )
    train_config = json.loads(
        (checkpoint / "train_config.json").read_text(encoding="utf-8")
    )
    canonical_shared = (
        Path(train_config["assets_base_dir"])
        / "ftp1"
        / FTP1_NORM_REPO_ID_100EP
        / "share_norm_stats_all_t0_zscore.json"
    )
    shared = json.loads(canonical_shared.read_text(encoding="utf-8"))
    shared["params"] = {"state": {"mean": [0.0], "std": [1.0]}}
    payload = _write_json(canonical_shared, shared)
    (checkpoint / "normalization/share_norm_stats_all_t0_zscore.json").write_bytes(
        payload
    )

    with pytest.raises(ValueError, match="shared stats params"):
        resolve_checkpoint_provenance(
            checkpoint,
            project_root=project_root,
            canonical_assets_base_dir=project_root / "assets",
        )


def test_checkpoint_provenance_uses_evaluation_owned_canonical_assets(
    tmp_path: Path,
) -> None:
    project_root, checkpoint = _ftp1_checkpoint(
        tmp_path,
        repo_id=FTP1_NORM_REPO_ID_100EP,
        episode_count=100,
        experiment_name="arbitrary_ftp1_run_name",
        dataset_config_path=Path("policy/FTP/configs/dataset_circle_2mm.json"),
        processed_dataset_dir=Path(
            "data/FTP/processed/ftp1_regular_insert_circle_2mm_v1"
        ),
        raw_dataset_dir=Path(
            "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2"
        ),
    )
    train_config_path = checkpoint / "train_config.json"
    train_config = json.loads(train_config_path.read_text(encoding="utf-8"))
    train_config["assets_base_dir"] = str(project_root / "untrusted-assets")
    _write_json(train_config_path, train_config)

    provenance = resolve_checkpoint_provenance(
        checkpoint,
        project_root=project_root,
        canonical_assets_base_dir=project_root / "assets",
    )

    assert provenance.repo_id == FTP1_NORM_REPO_ID_100EP


def test_checkpoint_provenance_rejects_environment_contract_mismatch(
    tmp_path: Path,
) -> None:
    project_root, checkpoint = _ftp1_checkpoint(
        tmp_path,
        repo_id=FTP1_NORM_REPO_ID_100EP,
        episode_count=100,
        experiment_name="arbitrary_ftp1_run_name",
        dataset_config_path=Path("policy/FTP/configs/dataset_circle_2mm.json"),
        processed_dataset_dir=Path(
            "data/FTP/processed/ftp1_regular_insert_circle_2mm_v1"
        ),
        raw_dataset_dir=Path(
            "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2"
        ),
    )
    metadata_path = (
        project_root
        / "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2/dataset_meta.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["environment_identity"]["asset_id"] = "wrong_asset"
    _write_json(metadata_path, metadata)

    with pytest.raises(ValueError, match="source environment asset_id"):
        resolve_checkpoint_provenance(
            checkpoint,
            project_root=project_root,
            canonical_assets_base_dir=project_root / "assets",
        )
