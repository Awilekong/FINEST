from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from policy.pi05.contract import PI05_LEROBOT_CONTRACT_V1
from policy.pi05.contract import (
    PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID,
)
from policy.pi05.provenance import resolve_checkpoint_provenance


ROOT = Path(__file__).resolve().parents[2]


def _checkpoint(tmp_path: Path, repo_id: str) -> Path:
    checkpoint = tmp_path / "8000"
    relative_norm_path = f"assets/{repo_id}/norm_stats.json"
    norm_path = checkpoint / relative_norm_path
    norm_path.parent.mkdir(parents=True)
    payload = b'{"norm_stats": {}}\n'
    norm_path.write_bytes(payload)
    manifest = {
        "schema_version": 1,
        "global_step": 8000,
        "files": {
            relative_norm_path: {
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        },
    }
    (checkpoint / "checkpoint_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return checkpoint


@pytest.mark.parametrize(
    ("repo_id", "raw_dataset_name"),
    [
        (
            PI05_LEROBOT_CONTRACT_V1.repo_id,
            "pi05_regular_insert_circle_2mm_socket_reset",
        ),
        (
            PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID,
            "pi05_regular_insert_circle_2mm_raw_v2",
        ),
    ],
)
def test_checkpoint_provenance_matches_training_dataset(
    tmp_path: Path,
    repo_id: str,
    raw_dataset_name: str,
) -> None:
    raw_dataset_dir = tmp_path / "data/pi05/raw" / raw_dataset_name
    raw_dataset_dir.mkdir(parents=True)
    for name in ("dataset_meta.json", "source_params.yaml"):
        (raw_dataset_dir / name).write_text("{}\n", encoding="utf-8")

    provenance = resolve_checkpoint_provenance(
        _checkpoint(tmp_path, repo_id),
        project_root=tmp_path,
    )

    assert provenance.repo_id == repo_id
    assert provenance.dataset_metadata_path == (
        Path("data/pi05/raw") / raw_dataset_name / "dataset_meta.json"
    )
    assert provenance.environment_config_path == (
        Path("data/pi05/raw") / raw_dataset_name / "source_params.yaml"
    )


def test_checkpoint_provenance_rejects_unknown_dataset(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path, "insertjoco/unknown")

    with pytest.raises(ValueError, match="No evaluation provenance mapping"):
        resolve_checkpoint_provenance(checkpoint, project_root=ROOT)


def test_checkpoint_provenance_rejects_modified_norm_stats(tmp_path: Path) -> None:
    checkpoint = _checkpoint(
        tmp_path,
        PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID,
    )
    norm_path = next((checkpoint / "assets").glob("**/norm_stats.json"))
    norm_path.write_text("modified", encoding="utf-8")

    with pytest.raises(ValueError, match="failed manifest validation"):
        resolve_checkpoint_provenance(checkpoint, project_root=ROOT)
