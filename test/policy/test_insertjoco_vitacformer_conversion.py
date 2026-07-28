from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
av = pytest.importorskip("av")
h5py = pytest.importorskip("h5py")
zarr = pytest.importorskip("zarr")

from benchmark.common import canonical_hash  # noqa: E402
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V1  # noqa: E402
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D  # noqa: E402
from policy.ViTacFormer.contract import VITACFORMER_CONTRACT_V1  # noqa: E402
from policy.ViTacFormer.conversion import convert_dataset  # noqa: E402
from policy.ViTacFormer.data import ViTacFormerEpisodeDataset  # noqa: E402


def _write_video(path: Path, values: list[int]) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=50)
        stream.width = 640
        stream.height = 640
        stream.pix_fmt = "yuv420p"
        for value in values:
            image = np.full((640, 640, 3), value, dtype=np.uint8)
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(image, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _write_source(root: Path, *, asset_id: str, offset: float) -> dict[str, np.ndarray]:
    episode = root / "success" / "episode_000000"
    videos = episode / "videos"
    videos.mkdir(parents=True)
    length = 4
    values = {
        "joint_pos": (
            np.arange(length * 7, dtype=np.float32).reshape(length, 7) + offset
        ),
        "wrist_wrench_raw": (
            np.arange(length * 6, dtype=np.float32).reshape(length, 6) + offset
        ),
        "wrist_wrench_processed": (
            np.arange(length * 6, dtype=np.float32).reshape(length, 6) / 10.0
            + offset
        ),
        "applied_action": (
            np.arange(length * 6, dtype=np.float32).reshape(length, 6) / 100.0
            + offset
        ),
    }
    replay = zarr.open_group(str(episode / "replay.zarr"), mode="w")
    data = replay.create_group("data")
    for name, value in values.items():
        data.create_dataset(name, data=value)
    data.create_dataset(
        "timestamp",
        data=np.arange(length, dtype=np.float64)[:, None] * 0.02,
    )
    data.create_dataset("frame_index", data=np.arange(length)[:, None])
    data.create_dataset(
        "success",
        data=np.asarray([[False], [True], [True], [True]], dtype=bool),
    )
    _write_video(videos / "front.mp4", [10, 20, 30, 40])
    _write_video(videos / "wrist.mp4", [50, 60, 70, 80])

    environment = {"task_id": "regular_insert", "asset_id": asset_id}
    identity = {
        "task_id": "regular_insert",
        "task_variant": "regular_insert_v1",
        "asset_id": asset_id,
        "environment_sha256": canonical_hash(environment),
    }
    (episode / "meta.json").write_text(
        json.dumps(
            {
                "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
                "attempt_index": 7,
                "seed": 101,
                "stable_success": True,
                "stable_success_step": 2,
                "stable_success_steps": 2,
                "capture_phase": BENCHMARK_DATASET_CONTRACT_V1.capture_phase,
                "task_id": identity["task_id"],
                "task_variant": identity["task_variant"],
                "asset_id": identity["asset_id"],
                "control_dt": 0.02,
                "render_fps": 50,
                "camera_names": ["front", "wrist"],
                "action_ema_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    (root / "manifest.jsonl").write_text(
        json.dumps(
            {
                "status": "success",
                "path": "success/episode_000000",
                "attempt_index": 7,
                "seed": 101,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "dataset_meta.json").write_text(
        json.dumps(
            {
                "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
                "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
                "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V1.to_metadata(),
                "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
                "stable_success_steps": 2,
                "environment_identity": identity,
                "environment_config": environment,
                "expert_checkpoint_sha256": "1" * 64,
            }
        ),
        encoding="utf-8",
    )
    return values


def test_conversion_merges_sources_and_keeps_pre_action_alignment(
    tmp_path: Path,
) -> None:
    source_a = tmp_path / "circle"
    source_b = tmp_path / "square"
    values_a = _write_source(source_a, asset_id="circle_2mm", offset=0.0)
    values_b = _write_source(source_b, asset_id="square_2mm", offset=10.0)

    output = tmp_path / "processed"
    summary = convert_dataset(
        [source_a, source_b],
        output,
        train_ratio=0.5,
        split_seed=42,
        compression_level=1,
    )

    assert summary["episode_count"] == 2
    assert summary["total_steps"] == 6
    assert len(summary["sources"]) == 2
    with h5py.File(output / "episodes" / "episode_000000.hdf5", "r") as root:
        np.testing.assert_array_equal(
            root["observations/joint_pos"][:], values_a["joint_pos"][:3]
        )
        np.testing.assert_array_equal(
            root["observations/wrist_wrench_processed"][:],
            values_a["wrist_wrench_processed"][:3],
        )
        np.testing.assert_array_equal(root["action"][:], values_a["applied_action"][:3])
        assert root["observations/images/front"].shape == (3,)
        assert root["observations/images/front"].attrs["encoding"] == "jpeg"
        assert tuple(
            root["observations/images/front"].attrs["decoded_shape_hwc"]
        ) == (640, 640, 3)
        assert root.attrs["asset_id"] == "circle_2mm"
        assert root.attrs["capture_phase"] == "pre_action"
        assert root.attrs["action_target"] == "applied_action"
    with h5py.File(output / "episodes" / "episode_000001.hdf5", "r") as root:
        np.testing.assert_array_equal(
            root["observations/joint_pos"][:], values_b["joint_pos"][:3]
        )
        assert root.attrs["asset_id"] == "square_2mm"

    split = json.loads((output / "split.json").read_text(encoding="utf-8"))
    assert {episode["split"] for episode in split["episodes"]} == {
        "train",
        "validation",
    }
    normalization = json.loads(
        (output / "normalization.json").read_text(encoding="utf-8")
    )
    assert normalization["joint_pos"]["count"] == 3
    metadata = json.loads((output / "dataset_meta.json").read_text(encoding="utf-8"))
    assert metadata["vitacformer_contract"] == VITACFORMER_CONTRACT_V1.to_metadata()
    assert metadata["sources"][0]["environment_config"] == {
        "task_id": "regular_insert",
        "asset_id": "circle_2mm",
    }

    train = ViTacFormerEpisodeDataset(output, "train")
    sample = train[len(train) - 1]
    assert sample["images"].shape == (2, 3, 224, 320)
    assert sample["proprio"].shape == (6, 7)
    assert sample["tactile"].shape == (18, 12)
    assert sample["tactile_next"].shape == (18, 12)
    assert sample["tactile_next_is_pad"].shape == (18,)
    assert sample["action"].shape == (100, 6)
    assert sample["action_is_pad"].shape == (100,)
    assert isinstance(sample["asset_id"], str)
    assert sample["tactile_next_is_pad"][1:].all()
    assert sample["action_is_pad"][1:].all()
