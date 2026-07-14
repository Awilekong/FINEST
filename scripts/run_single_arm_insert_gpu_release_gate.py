from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.gpu_release import (  # noqa: E402
    ReleaseManifest,
    hierarchical_paired_bootstrap,
    quality_gate,
    quick_gate,
    render_release_report,
    speed_gate,
)
from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
)


class GpuReleaseRunner:
    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.options = cfg.gpu_release
        self.output_dir = (ROOT / str(self.options.output_dir)).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = ReleaseManifest(self.output_dir / "manifest.json")
        self.manifest.data["git_revision"] = self._capture(["git", "rev-parse", "HEAD"])
        self.manifest.data["hardware"] = {
            "platform": platform.platform(),
            "gpus": self._capture(
                ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]
            ).splitlines(),
        }
        self.manifest.data["resolved_gpu_release"] = resolved_config(cfg)["gpu_release"]
        self.manifest.save()

    def _capture(self, command: list[str]) -> str:
        try:
            return subprocess.check_output(command, cwd=ROOT, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"

    def _run(self, stage: str, command: list[str]) -> float:
        entry = {"stage": stage, "command": command, "started_at": time.time()}
        self.manifest.data["commands"].append(entry)
        self.manifest.save()
        if bool(self.options.dry_run):
            entry.update(status="dry-run", duration_seconds=0.0)
            self.manifest.save()
            return 0.0
        started = time.monotonic()
        completed = subprocess.run(command, cwd=ROOT, env=os.environ.copy(), check=False)
        duration = time.monotonic() - started
        entry.update(
            status="passed" if completed.returncode == 0 else "failed",
            returncode=completed.returncode,
            duration_seconds=duration,
        )
        self.manifest.save()
        if completed.returncode:
            raise RuntimeError(f"Release command failed: {' '.join(command)}")
        return duration

    def contract(self) -> None:
        if self.manifest.data["stages"].get("contract", {}).get("status") == "passed":
            return
        commands = [
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "scripts/test_single_arm_insert_backend_contract.py",
                "scripts/test_single_arm_insert_gpu_config.py",
                "scripts/test_single_arm_insert_mjx.py",
            ],
            [sys.executable, "scripts/test_insertjoco_contract.py"],
        ]
        for command in commands:
            self._run("contract", command)
        self.manifest.record(
            "contract",
            status="planned" if self.options.dry_run else "passed",
            commands=len(commands),
        )

    def _train_command(
        self,
        *,
        backend: str,
        seed: int,
        timesteps: int,
        run_dir: Path,
        resume: bool,
        devices: int = 4,
        services: bool = True,
        gpu_envs_per_device: int | None = None,
    ) -> list[str]:
        common = [
            f"training.seed={seed}",
            f"training.total_timesteps={timesteps}",
            f"training.max_total_timesteps={timesteps}",
            f"run.dir={run_dir}",
            f"run.resume={'true' if resume else 'false'}",
            f"eval_video.enabled={'true' if services else 'false'}",
            f"wandb.mode={'offline' if services else 'disabled'}",
        ]
        if backend == "cpu":
            return [sys.executable, "scripts/train_single_arm_insert_sb3.py", *common]
        launcher = (
            [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={devices}"]
            if devices > 1
            else [sys.executable]
        )
        return [
            *launcher,
            "scripts/train_single_arm_insert_rsl_rl.py",
            "simulation.backend=mjx_warp",
            f"simulation.gpu.num_devices={devices}",
            "simulation.gpu.num_envs_per_device="
            f"{gpu_envs_per_device or self.options.quality_gpu_num_envs_per_device}",
            *common,
        ]

    def _evaluate_commands(self, stage: str, backend: str, seed: int, run_dir: Path) -> list[list[str]]:
        output = self.output_dir / "evaluation" / stage / backend / f"seed_{seed}"
        if backend == "cpu":
            return [[
                sys.executable,
                "scripts/eval_single_arm_insert_sb3.py",
                f"eval.run_dir={run_dir}",
                f"eval.output_dir={output}",
                f"eval.episodes={self.options.evaluation_episodes}",
                "eval.max_steps=500",
                f"eval.seed={self.options.evaluation_seed}",
                "eval.compare_random=false",
            ]]
        return [[
            sys.executable,
            "scripts/eval_single_arm_insert_rsl_rl.py",
            "simulation.backend=mjx_warp",
            f"gpu_eval.run_dir={run_dir}",
            f"gpu_eval.output_dir={output}",
            f"gpu_eval.episodes={self.options.evaluation_episodes}",
            f"gpu_eval.cpu_verification.episodes={self.options.evaluation_episodes}",
            f"gpu_eval.seed={self.options.evaluation_seed}",
            "gpu_eval.render_episodes=1",
        ]]

    def _cpu_records(self, path: Path, training_seed: int) -> list[dict[str, Any]]:
        grouped: dict[int, dict[str, Any]] = {}
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["policy"] != "trained":
                    continue
                episode = int(row["episode"])
                record = grouped.setdefault(
                    episode,
                    {"success": False, "invalid_physics": False, "return": 0.0},
                )
                record["success"] |= row["succeed"].lower() == "true"
                record["invalid_physics"] |= row["invalid_physics"].lower() == "true"
                record["return"] += float(row["reward"])
        return [
            {
                "backend": "cpu",
                "training_seed": training_seed,
                "episode_seed": int(self.options.evaluation_seed) + episode,
                **record,
            }
            for episode, record in sorted(grouped.items())
        ]

    def _gpu_records(self, path: Path, training_seed: int) -> list[dict[str, Any]]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [
            {
                "backend": "gpu",
                "training_seed": training_seed,
                "episode_seed": int(record["seed"]),
                "success": bool(record["success"]),
                "invalid_physics": bool(record["invalid_physics"]),
                "return": float(record["return"]),
            }
            for record in payload["cpu_release_records"]
        ]

    def _collect_records(self, stage: str) -> list[dict[str, Any]]:
        records = []
        for seed in self.options.seeds:
            root = self.output_dir / "evaluation" / stage
            records.extend(self._cpu_records(root / "cpu" / f"seed_{seed}" / "eval_metrics.csv", seed))
            records.extend(self._gpu_records(root / "gpu" / f"seed_{seed}" / "metrics.json", seed))
        path = self.output_dir / "evaluation" / stage / "paired_episode_records.json"
        path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return records

    def _inventory_artifacts(self) -> None:
        runs = []
        for backend in ("cpu", "gpu"):
            for seed in self.options.seeds:
                run_dir = self.output_dir / "runs" / backend / f"seed_{seed}"
                runs.append(
                    {
                        "backend": backend,
                        "training_seed": int(seed),
                        "run_dir": str(run_dir),
                        "wandb_run_id": (
                            (run_dir / "wandb_run_id.txt").read_text(encoding="utf-8").strip()
                            if (run_dir / "wandb_run_id.txt").is_file()
                            else None
                        ),
                        "checkpoints": [str(path) for path in sorted(run_dir.glob("model*"))],
                        "videos": [str(path) for path in sorted(run_dir.rglob("*.mp4"))],
                    }
                )
        self.manifest.data["artifacts"]["runs"] = runs
        self.manifest.save()

    def training_stage(self, stage: str, timesteps: int, *, resume: bool) -> None:
        if self.manifest.data["stages"].get(stage, {}).get("status") == "passed":
            return
        gpu_rollout = (
            int(self.options.quality_gpu_num_envs_per_device)
            * 4
            * 128
        )
        effective_timesteps = math.ceil(timesteps / gpu_rollout) * gpu_rollout
        durations: dict[str, list[float]] = {"cpu": [], "gpu": []}
        for backend in ("cpu", "gpu"):
            for seed in self.options.seeds:
                run_dir = self.output_dir / "runs" / backend / f"seed_{seed}"
                durations[backend].append(
                    self._run(
                        stage,
                        self._train_command(
                            backend=backend,
                            seed=seed,
                            timesteps=effective_timesteps,
                            run_dir=run_dir,
                            resume=resume,
                        ),
                    )
                )
                for command in self._evaluate_commands(stage, backend, seed, run_dir):
                    self._run(stage, command)
        if self.options.dry_run:
            self.manifest.record(
                stage,
                status="planned",
                requested_timesteps=timesteps,
                effective_timesteps=effective_timesteps,
                durations=durations,
            )
            return
        records = self._collect_records(stage)
        self._inventory_artifacts()
        if stage == "quick":
            by_backend = {
                backend: [row for row in records if row["backend"] == backend]
                for backend in ("cpu", "gpu")
            }
            decision = quick_gate(
                cpu_success=statistics.mean(row["success"] for row in by_backend["cpu"]),
                gpu_success=statistics.mean(row["success"] for row in by_backend["gpu"]),
                cpu_return=statistics.mean(row["return"] for row in by_backend["cpu"]),
                gpu_return=statistics.mean(row["return"] for row in by_backend["gpu"]),
                max_success_gap=float(self.options.quality.quick_success_gap_percentage_points) / 100.0,
                min_return_fraction=float(self.options.quality.quick_return_fraction),
            )
        else:
            success = hierarchical_paired_bootstrap(
                records,
                metric="success",
                resamples=int(self.options.quality.bootstrap_resamples),
                confidence=float(self.options.quality.confidence),
                seed=0,
            )
            invalid = hierarchical_paired_bootstrap(
                records,
                metric="invalid_physics",
                resamples=int(self.options.quality.bootstrap_resamples),
                confidence=float(self.options.quality.confidence),
                seed=1,
            )
            decision = quality_gate(
                success_interval=success,
                invalid_interval=invalid,
                success_margin=-float(self.options.quality.success_noninferiority_percentage_points) / 100.0,
                invalid_margin=float(self.options.quality.invalid_physics_increase_percentage_points) / 100.0,
            )
        self.manifest.record(
            stage,
            status="passed" if decision["passed"] else "failed",
            requested_timesteps=timesteps,
            effective_timesteps=effective_timesteps,
            decision=decision,
            durations=durations,
        )
        if not decision["passed"]:
            raise RuntimeError(f"{stage} quality gate failed")

    def benchmark(self) -> None:
        full = self.manifest.data["stages"].get("full", {})
        allowed_full_status = {"passed", "planned"} if self.options.dry_run else {"passed"}
        if full.get("status") not in allowed_full_status:
            raise RuntimeError("Benchmark requires a completed full stage")
        cpu_durations = full["durations"]["cpu"]
        gpu_four_durations = full["durations"]["gpu"]
        gpu_one_durations = []
        for repeat, seed in enumerate(self.options.seeds):
            run_dir = self.output_dir / "benchmark" / "gpu_one" / f"repeat_{repeat}"
            gpu_one_durations.append(
                self._run(
                    "benchmark",
                    self._train_command(
                        backend="gpu",
                        seed=seed,
                        timesteps=int(self.options.full_timesteps),
                        run_dir=run_dir,
                        resume=False,
                        devices=1,
                        services=False,
                        gpu_envs_per_device=int(
                            self.options.benchmark.gpu_num_envs_per_device
                        ),
                    ),
                )
            )
        if self.options.dry_run:
            self.manifest.record("benchmark", status="planned")
            return
        if min(cpu_durations + gpu_four_durations + gpu_one_durations) < int(
            self.options.benchmark.measured_seconds
        ):
            raise RuntimeError("A benchmark repeat was shorter than measured_seconds")
        steps = float(self.options.full_timesteps)
        decision = speed_gate(
            cpu=steps / statistics.median(cpu_durations),
            gpu_one=steps / statistics.median(gpu_one_durations),
            gpu_four=steps / statistics.median(gpu_four_durations),
            minimum=float(self.options.benchmark.four_gpu_full_service_min_speedup),
        )
        self.manifest.record(
            "benchmark",
            status="passed" if decision["passed"] else "failed",
            decision=decision,
            durations={"cpu": cpu_durations, "gpu_one": gpu_one_durations, "gpu_four": gpu_four_durations},
        )

    def report(self) -> None:
        report = render_release_report(self.manifest.data)
        (self.output_dir / "report.md").write_text(report, encoding="utf-8")
        (self.output_dir / "report.json").write_text(
            json.dumps(self.manifest.data, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def run(self, stage: str) -> None:
        if stage in {"contract", "all"}:
            self.contract()
        if stage in {"quick", "all"}:
            self.training_stage("quick", int(self.options.quick_timesteps), resume=False)
        if stage in {"full", "all"}:
            self.training_stage("full", int(self.options.full_timesteps), resume=True)
        if stage in {"benchmark", "all"}:
            self.benchmark()
        if stage in {"report", "all"}:
            self.report()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("contract", "quick", "full", "benchmark", "report", "all"))
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = compose_single_arm_config("eval", overrides=args.overrides)
    GpuReleaseRunner(cfg).run(args.stage)


if __name__ == "__main__":
    main()
