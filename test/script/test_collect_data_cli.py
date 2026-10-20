from __future__ import annotations

# ruff: noqa: E402

import argparse
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.config import load_config
from benchmark.config import validate_collect
from script.collect_data import _apply_collection_overrides
from script.collect_data import _parse_egl_device_ids

def test_collection_overrides_preserve_profile_defaults_when_omitted() -> None:
    config = load_config(ROOT / "config/benchmark/collect.yaml")

    _apply_collection_overrides(
        config,
        task_id="snap_fit_insert",
        backend_name="mjlab",
        profile_name="default",
        dataset_name=None,
        output_dir=None,
        target_success_episodes=None,
        max_attempts=None,
        num_workers=None,
        egl_device_ids=None,
    )

    collection = config["collection"]
    assert collection["dataset_name"] == "default"
    assert collection["grasp_dataset_name"] == "default"
    assert collection["output_dir"] == "data/snap_fit_insert/mjlab"
    assert collection["target_success_episodes"] == 300
    assert collection["num_workers"] == 4
    assert collection["egl_device_ids"] == [0, 1]
    validate_collect(config)


def test_collection_overrides_isolate_and_bound_a_smoke_run(tmp_path: Path) -> None:
    config = load_config(ROOT / "config/benchmark/collect.yaml")
    output = tmp_path / "raw"

    _apply_collection_overrides(
        config,
        task_id="snap_fit_insert",
        backend_name="mjlab",
        profile_name="default",
        dataset_name="qualified-smoke-deadbeef",
        output_dir=output,
        target_success_episodes=2,
        max_attempts=20,
        num_workers=1,
        egl_device_ids=[3],
    )

    collection = config["collection"]
    assert collection["dataset_name"] == "qualified-smoke-deadbeef"
    assert collection["grasp_dataset_name"] == "qualified-smoke-deadbeef"
    assert collection["output_dir"] == str(output)
    assert collection["target_success_episodes"] == 2
    assert collection["max_attempts"] == 20
    assert collection["num_workers"] == 1
    assert collection["egl_device_ids"] == [3]
    validate_collect(config)


@pytest.mark.parametrize("value", ["", "0,broken", "-1", "0,-1"])
def test_egl_device_override_rejects_invalid_values(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_egl_device_ids(value)


def test_collect_cli_prints_isolated_output_without_loading_checkpoint(
    tmp_path: Path,
) -> None:
    output = tmp_path / "raw"
    command = [
        sys.executable,
        "-m",
        "script.collect_data",
        "--task",
        "snap_fit_insert",
        "--profile",
        "mjlab/default",
        "--checkpoint",
        str(tmp_path / "not-loaded.pt"),
        "--dataset-name",
        "qualified-smoke-deadbeef",
        "--output-dir",
        str(output),
        "--target-success-episodes",
        "2",
        "--max-attempts",
        "20",
        "--num-workers",
        "1",
        "--egl-device-ids",
        "3",
        "--print-output-dir",
    ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(output / "qualified-smoke-deadbeef")
