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
        for previous in reversed(self.manifest.data["commands"]):
            if previous.get("command") == command and previous.get("status") == "passed":
                return float(previous["duration_seconds"])
        entry = {"stage": stage, "command": command, "started_at": time.time()}
        self.manifest.data["commands"].append(entry)
        self.manifest.save()
        if bool(self.options.dry_run):
            entry.update(status="dry-run", duration_seconds=0.0)
            self.manifest.save()
            return 0.0
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command, cwd=ROOT, env=os.environ.copy(), check=False
            )
        except KeyboardInterrupt:
            entry.update(
                status="interrupted",
                duration_seconds=time.monotonic() - started,
            )
            self.manifest.save()
            raise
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
            [
                sys.executable,
                "scripts/validate_single_arm_insert_backend_contract.py",
                "--output",
                str(self.output_dir / "contract" / "cpu_gpu_differential.json"),
            ],
        ]
        for command in commands:
            self._run("contract", command)
        self.manifest.record(
            "contract",
            status="planned" if self.options.dry_run else "passed",
            commands=len(commands),
            differential_evidence=str(
                self.output_dir / "contract" / "cpu_gpu_differential.json"
            ),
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
            if not services:
                common.append(
                    f"training.num_envs={int(self.options.benchmark.cpu_num_envs)}"
                )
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

    @staticmethod
    def _benchmark_metrics(path: Path, warmup_iterations: int) -> dict[str, float | int]:
        if not path.is_file():
            return {"iterations": 0, "measured_seconds": 0.0, "steps": 0, "steps_per_second": 0.0}
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows = rows[int(warmup_iterations) :]
        measured_seconds = 0.0
        measured_steps = 0.0
        for row in rows:
            duration = float(
                row.get(
                    "performance/iteration_seconds",
                    float(row.get("performance/collection_seconds", 0.0))
                    + float(row.get("performance/learning_seconds", 0.0)),
                )
            )
            throughput = float(row["performance/throughput_steps_per_second"])
            measured_seconds += duration
            measured_steps += throughput * duration
        return {
            "iterations": len(rows),
            "measured_seconds": measured_seconds,
            "steps": int(round(measured_steps)),
            "steps_per_second": (
                measured_steps / measured_seconds if measured_seconds > 0.0 else 0.0
            ),
        }

    def _benchmark_repeat(
        self,
        *,
        label: str,
        backend: str,
        devices: int,
        seed: int,
        repeat: int,
    ) -> dict[str, float | int]:
        run_dir = self.output_dir / "benchmark" / label / f"repeat_{repeat}"
        metrics_path = run_dir / "training_metrics.jsonl"
        warmup = int(self.options.benchmark.warmup_iterations)
        required_seconds = float(self.options.benchmark.measured_seconds)
        num_envs = (
            int(self.options.benchmark.cpu_num_envs)
            if backend == "cpu"
            else int(self.options.benchmark.gpu_num_envs_per_device) * devices
        )
        rollout_size = num_envs * int(self.cfg.algorithm.n_steps)
        target_iterations = warmup + 4
        measurements = self._benchmark_metrics(metrics_path, warmup)
        for _ in range(6):
            if float(measurements["measured_seconds"]) >= required_seconds:
                return measurements
            observed_iterations = int(measurements["iterations"])
            observed_seconds = float(measurements["measured_seconds"])
            if observed_iterations > 0 and observed_seconds > 0.0:
                seconds_per_iteration = observed_seconds / observed_iterations
                missing = required_seconds - observed_seconds
                target_iterations = max(
                    target_iterations + 1,
                    warmup
                    + observed_iterations
                    + math.ceil(missing / seconds_per_iteration)
                    + 1,
                )
            timesteps = target_iterations * rollout_size
            has_checkpoint = (
                (run_dir / "model.zip").is_file()
                if backend == "cpu"
                else any(run_dir.glob("model_*.pt"))
            )
            self._run(
                "benchmark",
                self._train_command(
                    backend=backend,
                    seed=seed,
                    timesteps=timesteps,
                    run_dir=run_dir,
                    resume=has_checkpoint,
                    devices=devices,
                    services=False,
                    gpu_envs_per_device=(
                        int(self.options.benchmark.gpu_num_envs_per_device)
                        if backend == "gpu"
                        else None
                    ),
                ),
            )
            if self.options.dry_run:
                return measurements
            measurements = self._benchmark_metrics(metrics_path, warmup)
        raise RuntimeError(
            f"{label} repeat {repeat} did not accumulate {required_seconds:g}s "
            "of post-warmup core timing"
        )

    def benchmark(self) -> None:
        if self.manifest.data["stages"].get("benchmark", {}).get("status") == "passed":
            return
        full = self.manifest.data["stages"].get("full", {})
        allowed_full_status = {"passed", "planned"} if self.options.dry_run else {"passed"}
        if full.get("status") not in allowed_full_status:
            raise RuntimeError("Benchmark requires a completed full stage")
        quick = self.manifest.data["stages"].get("quick", {})
        if quick.get("status") not in allowed_full_status:
            raise RuntimeError("Benchmark requires a completed quick stage")
        repeat_count = int(self.options.benchmark.repeats)
        seeds = list(self.options.seeds)
        core: dict[str, list[dict[str, float | int]]] = {
            "cpu": [],
            "gpu_one": [],
            "gpu_four": [],
        }
        variants = (
            ("cpu", "cpu", 1),
            ("gpu_one", "gpu", 1),
            ("gpu_four", "gpu", 4),
        )
        for repeat in range(repeat_count):
            for label, backend, devices in variants:
                core[label].append(
                    self._benchmark_repeat(
                        label=label,
                        backend=backend,
                        devices=devices,
                        seed=int(seeds[repeat % len(seeds)]),
                        repeat=repeat,
                    )
                )
        if self.options.dry_run:
            self.manifest.record("benchmark", status="planned", core=core)
            return
        required_seconds = float(self.options.benchmark.measured_seconds)
        core_complete = all(
            float(result["measured_seconds"]) >= required_seconds
            for results in core.values()
            for result in results
        )
        core_throughput = {
            label: statistics.median(
                float(result["steps_per_second"]) for result in results
            )
            for label, results in core.items()
        }
        steps = float(full["effective_timesteps"])
        full_service_durations = {
            backend: [
                float(quick["durations"][backend][index])
                + float(full["durations"][backend][index])
                for index in range(len(full["durations"][backend]))
            ]
            for backend in ("cpu", "gpu")
        }
        full_service = speed_gate(
            cpu=steps / statistics.median(full_service_durations["cpu"]),
            gpu_one=core_throughput["gpu_one"],
            gpu_four=steps / statistics.median(full_service_durations["gpu"]),
            minimum=float(self.options.benchmark.four_gpu_full_service_min_speedup),
        )
        decision = {
            "passed": core_complete and bool(full_service["passed"]),
            "core_timing_complete": core_complete,
            "core_steps_per_second": core_throughput,
            "full_service": full_service,
        }
        self.manifest.record(
            "benchmark",
            status="passed" if decision["passed"] else "failed",
            decision=decision,
            core=core,
            full_service_durations=full_service_durations,
        )
        if not decision["passed"]:
            raise RuntimeError("benchmark speed gate failed")

    def report(self) -> None:
        report = render_release_report(self.manifest.data)
        (self.output_dir / "report.md").write_text(report, encoding="utf-8")
        (self.output_dir / "report.json").write_text(
            json.dumps(self.manifest.data, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def run(self, stage: str) -> None:
        stages = (
            ("contract", self.contract),
            (
                "quick",
                lambda: self.training_stage(
                    "quick", int(self.options.quick_timesteps), resume=False
                ),
            ),
            (
                "full",
                lambda: self.training_stage(
                    "full", int(self.options.full_timesteps), resume=True
                ),
            ),
            ("benchmark", self.benchmark),
        )
        try:
            for name, operation in stages:
                if stage not in {name, "all"}:
                    continue
                try:
                    operation()
                except BaseException as exc:
                    current = self.manifest.data["stages"].get(name, {})
                    if current.get("status") != "failed":
                        self.manifest.record(name, status="failed", error=repr(exc))
                    raise
        finally:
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
