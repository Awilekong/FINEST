import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.gpu_release import (  # noqa: E402
    ReleaseManifest,
    hierarchical_paired_bootstrap,
    quality_gate,
    quick_gate,
    speed_gate,
)
from dexjoco.training.single_arm_insert_config import compose_single_arm_config  # noqa: E402
from run_single_arm_insert_gpu_release_gate import GpuReleaseRunner  # noqa: E402


def _records(gpu_success_offset=0):
    records = []
    for seed in range(3):
        for episode in range(20):
            cpu_success = episode < 15
            gpu_success = episode < 15 + gpu_success_offset
            records.extend(
                [
                    {
                        "backend": "cpu",
                        "training_seed": seed,
                        "episode_seed": 1000 + episode,
                        "success": cpu_success,
                        "invalid_physics": False,
                    },
                    {
                        "backend": "gpu",
                        "training_seed": seed,
                        "episode_seed": 1000 + episode,
                        "success": gpu_success,
                        "invalid_physics": False,
                    },
                ]
            )
    return records


def test_release_yaml_fixes_three_seed_staged_and_benchmark_contract():
    cfg = compose_single_arm_config("eval")

    assert list(cfg.gpu_release.seeds) == [0, 1, 2]
    assert cfg.gpu_release.quick_timesteps == 3_000_000
    assert cfg.gpu_release.full_timesteps == 30_000_000
    assert cfg.gpu_release.evaluation_episodes == 256
    assert cfg.gpu_release.quality_gpu_num_envs_per_device == 1024
    assert list(cfg.gpu_release.benchmark.gpu_device_counts) == [1, 4]
    assert cfg.gpu_release.benchmark.measured_seconds == 300
    assert cfg.gpu_release.benchmark.repeats == 3

    train_cfg = compose_single_arm_config("train")
    assert train_cfg.eval_video.asynchronous is True
    assert train_cfg.eval_video.worker_count == 1
    assert train_cfg.eval_video.drain_on_exit is True


def test_hierarchical_bootstrap_uses_paired_seed_episode_differences():
    result = hierarchical_paired_bootstrap(
        _records(gpu_success_offset=2),
        metric="success",
        resamples=500,
        confidence=0.95,
        seed=7,
    )

    assert np.isclose(result["estimate"], 0.10)
    assert result["lower"] > 0.0


def test_quick_quality_and_speed_gate_decisions():
    assert quick_gate(
        cpu_success=0.70,
        gpu_success=0.54,
        cpu_return=10.0,
        gpu_return=7.0,
        max_success_gap=0.15,
        min_return_fraction=0.80,
    )["passed"] is False
    quality = quality_gate(
        success_interval={"lower": -0.04, "upper": 0.01},
        invalid_interval={"lower": -0.01, "upper": 0.005},
        success_margin=-0.05,
        invalid_margin=0.01,
    )
    assert quality["passed"] is True
    assert speed_gate(cpu=100.0, gpu_one=350.0, gpu_four=600.0, minimum=5.0)[
        "passed"
    ] is True


def test_manifest_updates_atomically_and_report_inputs_are_resumable(tmp_path):
    manifest = ReleaseManifest(tmp_path / "manifest.json")
    manifest.record("contract", status="passed", artifacts=["contract.json"])
    restored = ReleaseManifest(tmp_path / "manifest.json")

    assert restored.data["stages"]["contract"]["status"] == "passed"
    assert json.loads((tmp_path / "manifest.json").read_text())["version"] == 1
    assert not (tmp_path / ".manifest.json.tmp").exists()


def test_release_runner_dry_run_records_all_commands_without_launching(tmp_path):
    cfg = compose_single_arm_config(
        "eval",
        overrides=[
            f"gpu_release.output_dir={tmp_path}",
            "gpu_release.dry_run=true",
        ],
    )
    runner = GpuReleaseRunner(cfg)

    runner.run("contract")

    assert runner.manifest.data["stages"]["contract"]["status"] == "planned"
    assert runner.manifest.data["commands"]
