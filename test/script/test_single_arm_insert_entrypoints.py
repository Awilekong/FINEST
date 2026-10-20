from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
ACT_POLICY = ROOT / "policy" / "ACT"
LAUNCHERS = {
    "sb3": ROOT / "envs" / "rl" / "sb3" / "train.sh",
    "mjlab": ROOT / "envs" / "rl" / "mjlab" / "train.sh",
}


PROFILES = [
    ("sb3", "config/regular_insert/sb3/default/train.yaml"),
    ("sb3", "config/charger_insert/sb3/default/train.yaml"),
    ("sb3", "config/gear_insert/sb3/default/train.yaml"),
    ("sb3", "config/gear_assembly/sb3/default/train.yaml"),
    ("sb3", "config/snap_fit_insert/sb3/default/train.yaml"),
    (
        "sb3",
        "config/regular_insert/sb3/"
        "circle_clearance_0p5mm_step_noise_4mm_20m/train.yaml",
    ),
    (
        "sb3",
        "config/connector_insert/sb3/"
        "usb_a_phase_episode_noise_5deg_5m/train.yaml",
    ),
    (
        "sb3",
        "config/connector_insert/sb3/"
        "type_c_phase_episode_noise_5deg_5m/train.yaml",
    ),
    ("mjlab", "config/regular_insert/mjlab/default/train.yaml"),
    ("mjlab", "config/gear_assembly/mjlab/default/train.yaml"),
    ("mjlab", "config/snap_fit_insert/mjlab/default/train.yaml"),
    (
        "mjlab",
        "config/connector_insert/mjlab/"
        "usb_a_phase_episode_noise_5deg_5m/train.yaml",
    ),
    (
        "mjlab",
        "config/connector_insert/mjlab/"
        "type_c_phase_episode_noise_5deg_5m/train.yaml",
    ),
]


def _run(backend: str, *args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.pop("RESUME_FROM", None)
    environment.pop("RUN_DIR", None)
    return subprocess.run(
        ["bash", str(LAUNCHERS[backend]), *args],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(("backend", "config"), PROFILES)
def test_backend_launchers_accept_every_task_profile(
    backend: str,
    config: str,
) -> None:
    result = _run(backend, config, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert str((ROOT / config).resolve()) in result.stdout
    assert "python -m script.rl.train" in result.stdout
    assert "--config" in result.stdout
    assert "conda run --no-capture-output" in result.stdout


def test_backend_launcher_rejects_a_profile_for_the_other_backend() -> None:
    config = (
        "config/connector_insert/mjlab/"
        "type_c_phase_episode_noise_5deg_5m/train.yaml"
    )
    result = _run("sb3", config, "--dry-run")
    assert result.returncode == 2
    assert "config/<task>/sb3/<profile>/train.yaml" in result.stderr


def test_benchmark_owns_collection_and_evaluation_entrypoints() -> None:
    assert (ROOT / "collect_data.sh").is_file()
    assert (ROOT / "eval_policy.sh").is_file()
    assert not (ROOT / "eval_policy_gpu.sh").exists()
    assert (ROOT / "script/collect_data.py").is_file()
    assert (ROOT / "script/eval_policy.py").is_file()


def test_act_is_a_self_contained_policy_strategy() -> None:
    for name in (
        "conversion.py",
        "process_data.py",
        "process_data.sh",
        "training.py",
        "train.py",
        "train.sh",
        "inference.py",
        "deploy_policy.py",
        "deploy_policy.sh",
        "deploy_policy.yaml",
        "eval.sh",
        "run_pipeline.sh",
        "robotwin_adapter.py",
        "third_party/robotwin/ACT/act_policy.py",
    ):
        assert (ACT_POLICY / name).is_file()
    for name in ("process_data.yaml", "train.yaml"):
        assert (ACT_POLICY / "configs" / name).is_file()
