"""Validate FTP-1 evaluation provenance from checkpoint-local metadata."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D

from .contract import FTP1_ACTION_UAS_INDICES
from .contract import FTP1_NORM_REPO_ID_1000EP
from .contract import FTP1_NORM_REPO_ID_100EP
from .contract import FTP1_STATE_UAS_INDICES
from .contract import FTP1_ZARR_CONTRACT_V2


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DOMAIN_NAME = "InsertJocoCircle2mm"
_CANONICAL_ASSETS_BASE_DIR = Path("/home/YongweiZhang/.cache/ftp1/assets")


@dataclass(frozen=True)
class _DatasetProvenanceContract:
    episode_count: int
    raw_dataset_dir: Path


_CONTRACT_BY_REPO_ID = {
    FTP1_NORM_REPO_ID_100EP: _DatasetProvenanceContract(
        episode_count=100,
        raw_dataset_dir=Path(
            "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2"
        ),
    ),
    FTP1_NORM_REPO_ID_1000EP: _DatasetProvenanceContract(
        episode_count=1000,
        raw_dataset_dir=Path(
            "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v3"
        ),
    ),
}


@dataclass(frozen=True)
class Ftp1EvaluationProvenance:
    repo_id: str
    episode_count: int
    dataset_metadata_path: Path
    environment_config_path: Path
    independent_norm_path: Path
    independent_norm_sha256: str
    shared_norm_path: Path
    shared_norm_sha256: str


def _load_json_mapping(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"FTP-1 {label} is missing: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"FTP-1 {label} must be a JSON mapping: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(
            f"FTP-1 provenance mismatch for {label}: "
            f"checkpoint={actual!r}, expected={expected!r}"
        )


def _validate_evaluation_environment(
    *,
    project_root: Path,
    contract: _DatasetProvenanceContract,
) -> tuple[Path, Path]:
    dataset_metadata_path = contract.raw_dataset_dir / "dataset_meta.json"
    environment_config_path = contract.raw_dataset_dir / "source_params.yaml"
    absolute_dataset_metadata = project_root / dataset_metadata_path
    absolute_environment_config = project_root / environment_config_path
    for path in (absolute_dataset_metadata, absolute_environment_config):
        if not path.is_file():
            raise FileNotFoundError(f"FTP-1 evaluation provenance file is missing: {path}")
    dataset_metadata = _load_json_mapping(
        absolute_dataset_metadata,
        "source dataset metadata",
    )
    environment = dataset_metadata.get("environment_config")
    identity = dataset_metadata.get("environment_identity")
    if not isinstance(environment, dict) or not isinstance(identity, dict):
        raise ValueError(
            "FTP-1 source dataset metadata must contain environment config and identity"
        )
    _require_equal(
        _canonical_hash(environment),
        identity.get("environment_sha256"),
        "source environment SHA-256",
    )
    _require_equal(
        dataset_metadata.get("action_spec"),
        SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
        "source action specification",
    )
    for key in ("task_id", "task_variant", "asset_id"):
        _require_equal(
            identity.get(key),
            getattr(FTP1_ZARR_CONTRACT_V2, key),
            f"source environment {key}",
        )
    source_params = yaml.safe_load(
        absolute_environment_config.read_text(encoding="utf-8")
    )
    if not isinstance(source_params, dict):
        raise ValueError(
            f"FTP-1 source environment config must be a YAML mapping: "
            f"{absolute_environment_config}"
        )
    _require_equal(
        source_params.get("environment"),
        environment,
        "source_params environment",
    )
    return dataset_metadata_path, environment_config_path


def _validate_normalization_metadata(
    *,
    repo_id: str,
    train_config: dict[str, Any],
    dataset_stats: dict[str, Any],
    norm_snapshot: dict[str, Any],
) -> None:
    for key, expected in (
        ("repo_id", repo_id),
        ("norm_type", "zscore"),
        ("independent_norm_mode", "all"),
        ("norm_time_dim", False),
    ):
        _require_equal(train_config.get(key), expected, f"training {key}")

    for key, snapshot_value in norm_snapshot.items():
        if key not in train_config:
            raise ValueError(f"FTP-1 normalization snapshot contains unknown key: {key}")
        _require_equal(train_config[key], snapshot_value, f"normalization snapshot {key}")

    normalization_config = dataset_stats.get("normalization_config")
    if not isinstance(normalization_config, dict):
        raise ValueError("FTP-1 dataset stats are missing normalization_config")
    for key in ("norm_type", "independent_norm_mode", "norm_time_dim"):
        _require_equal(
            normalization_config.get(key),
            train_config[key],
            f"dataset stats {key}",
        )
    validation = dataset_stats.get("normalization_validation")
    if not isinstance(validation, dict):
        raise ValueError("FTP-1 dataset stats are missing normalization_validation")
    _require_equal(validation.get("shared_stats_empty"), True, "shared stats invariant")


def _validate_runtime_norm_stats(
    *,
    checkpoint: Path,
    canonical_assets_dir: Path,
    train_config: dict[str, Any],
) -> tuple[Path, str, Path, str]:
    suffix = (
        f"{train_config['independent_norm_mode']}_"
        f"t{int(bool(train_config['norm_time_dim']))}_{train_config['norm_type']}.json"
    )
    independent_relative = Path(
        "normalization"
    ) / _DOMAIN_NAME / f"independent_norm_stats_{suffix}"
    shared_relative = Path("normalization") / f"share_norm_stats_{suffix}"

    digests: dict[Path, str] = {}
    for relative_path in (
        Path("normalization/dataset_stats.json"),
        Path("normalization/norm_params_snapshot.json"),
        independent_relative,
        shared_relative,
    ):
        checkpoint_path = checkpoint / relative_path
        canonical_path = canonical_assets_dir / relative_path.relative_to("normalization")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"FTP-1 checkpoint normalization asset is missing: {checkpoint_path}"
            )
        if not canonical_path.is_file():
            raise FileNotFoundError(
                f"FTP-1 canonical normalization asset is missing: {canonical_path}"
            )
        checkpoint_digest = _sha256(checkpoint_path)
        canonical_digest = _sha256(canonical_path)
        if checkpoint_digest != canonical_digest:
            raise ValueError(
                "FTP-1 checkpoint normalization asset differs from its training "
                f"dataset asset: {checkpoint_path}"
            )
        digests[relative_path] = checkpoint_digest

    independent = _load_json_mapping(checkpoint / independent_relative, "independent stats")
    shared = _load_json_mapping(checkpoint / shared_relative, "shared stats")
    for label, stats in (("independent", independent), ("shared", shared)):
        _require_equal(stats.get("norm_type"), "zscore", f"{label} stats norm_type")
        _require_equal(
            stats.get("norm_time_dim"), False, f"{label} stats norm_time_dim"
        )
    independent_norm_dim = independent.get("norm_dim")
    if not isinstance(independent_norm_dim, dict):
        raise ValueError("FTP-1 independent stats are missing norm_dim")
    _require_equal(
        independent_norm_dim.get("state"),
        list(FTP1_STATE_UAS_INDICES),
        "independent state dimensions",
    )
    _require_equal(
        independent_norm_dim.get("actions"),
        list(FTP1_ACTION_UAS_INDICES),
        "independent action dimensions",
    )
    if not independent.get("params"):
        raise ValueError("FTP-1 independent stats must contain normalization parameters")
    for key in ("params", "norm_dim", "data_dim"):
        _require_equal(shared.get(key), {}, f"shared stats {key}")

    return (
        independent_relative,
        digests[independent_relative],
        shared_relative,
        digests[shared_relative],
    )


def resolve_checkpoint_provenance(
    checkpoint: Path,
    *,
    project_root: Path = _PROJECT_ROOT,
    canonical_assets_base_dir: Path = _CANONICAL_ASSETS_BASE_DIR,
) -> Ftp1EvaluationProvenance:
    checkpoint = checkpoint if checkpoint.is_absolute() else project_root / checkpoint
    train_config = _load_json_mapping(checkpoint / "train_config.json", "train config")
    repo_id = train_config.get("repo_id")
    if not isinstance(repo_id, str):
        raise ValueError("FTP-1 checkpoint train config is missing repo_id")
    try:
        contract = _CONTRACT_BY_REPO_ID[repo_id]
    except KeyError as error:
        raise ValueError(
            f"No evaluation provenance mapping for FTP-1 repo_id={repo_id!r}"
        ) from error

    normalization_dir = checkpoint / "normalization"
    dataset_stats = _load_json_mapping(
        normalization_dir / "dataset_stats.json", "dataset stats"
    )
    norm_snapshot = _load_json_mapping(
        normalization_dir / "norm_params_snapshot.json",
        "normalization snapshot",
    )
    _validate_normalization_metadata(
        repo_id=repo_id,
        train_config=train_config,
        dataset_stats=dataset_stats,
        norm_snapshot=norm_snapshot,
    )
    dataset_metadata_path, environment_config_path = _validate_evaluation_environment(
        project_root=project_root,
        contract=contract,
    )

    canonical_assets_dir = canonical_assets_base_dir / "ftp1" / repo_id
    (
        independent_norm_path,
        independent_norm_sha256,
        shared_norm_path,
        shared_norm_sha256,
    ) = _validate_runtime_norm_stats(
        checkpoint=checkpoint,
        canonical_assets_dir=canonical_assets_dir,
        train_config=train_config,
    )
    return Ftp1EvaluationProvenance(
        repo_id=repo_id,
        episode_count=contract.episode_count,
        dataset_metadata_path=dataset_metadata_path,
        environment_config_path=environment_config_path,
        independent_norm_path=independent_norm_path,
        independent_norm_sha256=independent_norm_sha256,
        shared_norm_path=shared_norm_path,
        shared_norm_sha256=shared_norm_sha256,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    provenance = resolve_checkpoint_provenance(args.checkpoint)
    print(
        f"{provenance.repo_id}\t"
        f"{provenance.episode_count}\t"
        f"{provenance.dataset_metadata_path}\t"
        f"{provenance.environment_config_path}\t"
        f"{provenance.independent_norm_path}\t"
        f"{provenance.independent_norm_sha256}\t"
        f"{provenance.shared_norm_path}\t"
        f"{provenance.shared_norm_sha256}"
    )


if __name__ == "__main__":
    main()
