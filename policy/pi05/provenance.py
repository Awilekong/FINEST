"""Resolve evaluation provenance from checkpoint-local normalization assets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from .contract import PI05_LEROBOT_CONTRACT_V1
from .contract import PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_RAW_DATASET_DIR_BY_REPO_ID = {
    PI05_LEROBOT_CONTRACT_V1.repo_id: Path(
        "data/pi05/raw/pi05_regular_insert_circle_2mm_socket_reset"
    ),
    PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID: Path(
        "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2"
    ),
}


@dataclass(frozen=True)
class Pi05EvaluationProvenance:
    repo_id: str
    dataset_metadata_path: Path
    environment_config_path: Path


def _load_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("files"), dict):
        raise ValueError(f"Invalid π0.5 checkpoint manifest: {path}")
    return value


def resolve_checkpoint_provenance(
    checkpoint: Path,
    *,
    project_root: Path = _PROJECT_ROOT,
) -> Pi05EvaluationProvenance:
    checkpoint = checkpoint if checkpoint.is_absolute() else project_root / checkpoint
    manifest = _load_manifest(checkpoint / "checkpoint_manifest.json")
    files = manifest["files"]
    norm_paths = sorted(
        relative_path
        for relative_path in files
        if relative_path.startswith("assets/")
        and relative_path.endswith("/norm_stats.json")
    )
    if len(norm_paths) != 1:
        raise ValueError(
            "π0.5 checkpoint must contain exactly one manifested normalization asset"
        )

    relative_norm_path = norm_paths[0]
    repo_id = relative_norm_path.removeprefix("assets/").removesuffix(
        "/norm_stats.json"
    )
    try:
        raw_dataset_dir = _RAW_DATASET_DIR_BY_REPO_ID[repo_id]
    except KeyError as error:
        raise ValueError(
            f"No evaluation provenance mapping for π0.5 repo_id={repo_id!r}"
        ) from error

    norm_path = checkpoint / relative_norm_path
    manifest_entry = files[relative_norm_path]
    if not isinstance(manifest_entry, dict):
        raise ValueError(f"Invalid normalization manifest entry: {relative_norm_path}")
    expected_size = manifest_entry.get("size")
    expected_sha256 = manifest_entry.get("sha256")
    if (
        not norm_path.is_file()
        or norm_path.stat().st_size != expected_size
        or hashlib.sha256(norm_path.read_bytes()).hexdigest() != expected_sha256
    ):
        raise ValueError(
            f"π0.5 checkpoint normalization asset failed manifest validation: {norm_path}"
        )

    dataset_metadata_path = raw_dataset_dir / "dataset_meta.json"
    environment_config_path = raw_dataset_dir / "source_params.yaml"
    for path in (dataset_metadata_path, environment_config_path):
        if not (project_root / path).is_file():
            raise FileNotFoundError(f"π0.5 evaluation provenance file is missing: {path}")
    return Pi05EvaluationProvenance(
        repo_id=repo_id,
        dataset_metadata_path=dataset_metadata_path,
        environment_config_path=environment_config_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    provenance = resolve_checkpoint_provenance(args.checkpoint)
    print(
        f"{provenance.repo_id}\t"
        f"{provenance.dataset_metadata_path}\t"
        f"{provenance.environment_config_path}"
    )


if __name__ == "__main__":
    main()
