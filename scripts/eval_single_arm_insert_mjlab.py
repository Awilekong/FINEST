from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import hydra
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends
from omegaconf import DictConfig

from dexjoco.training.mjlab.config import (
    EVAL_DEVICE,
    EVAL_NUM_ENVS,
    EVAL_SEED,
    INSERT_CONTRACT,
    TASK_EPISODE_STEPS,
    TaskContract,
    load_run_config,
    resolved_config,
    task_config,
)
from dexjoco.training.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    REWARD_COMPONENT_KEYS,
    make_single_arm_insert_env_cfg,
)
from dexjoco.training.mjlab.inference import MjlabInferencePolicy
from dexjoco.training.mjlab.layout import (
    checkpoints_dir,
    latest_checkpoint,
    run_dir_from_checkpoint,
)


def _load_training_params(
    run_dir: Path,
    *,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    return load_run_config(run_dir, task_contract=task_contract)


def _resolve_checkpoint(run_dir: Path, value: str | None) -> Path:
    if value is None:
        return latest_checkpoint(run_dir)
    path = Path(value).expanduser()
    if not path.is_absolute():
        direct = run_dir / path
        path = direct if direct.is_file() else checkpoints_dir(run_dir) / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def _checkpoint_step(checkpoint: Path, params: dict[str, Any]) -> int:
    run_dir = run_dir_from_checkpoint(checkpoint)
    if checkpoint.name == "best_model.pt":
        best_metadata = run_dir / "best_gpu_eval.json"
        if not best_metadata.is_file():
            raise FileNotFoundError(
                f"Best checkpoint is missing selection metadata: {best_metadata}"
            )
        selected = json.loads(best_metadata.read_text(encoding="utf-8"))
        for key in ("global_step", "checkpoint_timesteps"):
            if key in selected:
                return int(selected[key])
        raise ValueError(f"Best checkpoint metadata has no global step: {best_metadata}")
    try:
        iteration = int(checkpoint.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Cannot infer iteration from checkpoint {checkpoint}") from exc
    metadata_path = run_dir / "run_metadata.json"
    if not metadata_path.is_file():
        metadata_path = Path(params["run"]["log_root"]) / "run_metadata.json"
    if not metadata_path.is_file():
        metadata_path = checkpoint.resolve().parent / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError("MJLab run is missing run_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if "num_envs" in metadata:
        num_envs = int(metadata["num_envs"])
    else:
        num_envs = int(metadata["num_envs_per_gpu"]) * int(
            metadata["world_size"]
        )
    return (iteration + 1) * num_envs * int(metadata["num_steps_per_env"])


def _episode_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    returns = torch.tensor([row["return"] for row in rows], dtype=torch.float64)
    lengths = torch.tensor([row["length"] for row in rows], dtype=torch.float64)
    success = torch.tensor([row["success"] for row in rows], dtype=torch.float64)
    invalid = torch.tensor(
        [row["invalid_physics"] for row in rows], dtype=torch.float64
    )
    completed = torch.tensor([row["completed"] for row in rows], dtype=torch.float64)
    return {
        "episodes": len(rows),
        "successes": int(success.sum().item()),
        "success_rate": float(success.mean().item()),
        "invalid_physics_episodes": int(invalid.sum().item()),
        "invalid_physics_rate": float(invalid.mean().item()),
        "completed_rate": float(completed.mean().item()),
        "mean_episode_return": float(returns.mean().item()),
        "std_episode_return": float(returns.std(unbiased=False).item()),
        "mean_episode_length": float(lengths.mean().item()),
    }


def _reward_component_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    total_steps = max(1, sum(int(row["length"]) for row in rows))
    return {
        f"{key}_mean": (
            sum(float(row[key]) * int(row["length"]) for row in rows)
            / total_steps
        )
        for key in REWARD_COMPONENT_KEYS
    }


def _diagnostic_summary(
    rows: list[dict[str, Any]], diagnostic_keys: tuple[str, ...]
) -> dict[str, float]:
    total_steps = max(1, sum(int(row["length"]) for row in rows))
    return {
        f"{key}_mean": (
            sum(float(row[key]) * int(row["length"]) for row in rows)
            / total_steps
        )
        for key in diagnostic_keys
    }


def evaluate_checkpoint(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    episodes: int,
    num_envs: int,
    max_steps: int,
    seed: int,
    device: str,
    env_cfg_fn=make_single_arm_insert_env_cfg,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    """Evaluate an MJLab policy in-domain with vectorized GPU simulation."""
    params = _load_training_params(run_dir, task_contract=task_contract)
    checkpoint_step = _checkpoint_step(checkpoint, params)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        raise ValueError("MJLab numerical evaluation requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(torch_device)
    if torch_device.index is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(torch_device.index)
    configure_torch_backends()

    vector_width = min(int(episodes), int(num_envs))
    env_cfg = env_cfg_fn(
        task_config(params, task_contract=task_contract),
        num_envs=vector_width,
        seed=int(seed),
    )
    environment = ForceBenchManagerBasedRlEnv(cfg=env_cfg, device=str(torch_device))
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=params,
        device=str(torch_device),
        checkpoint_path=checkpoint,
    )
    rows: list[dict[str, Any]] = []
    diagnostic_fn = getattr(environment.forcebench_state, "evaluation_diagnostics", None)
    diagnostic_keys = (
        tuple(diagnostic_fn()) if callable(diagnostic_fn) else ()
    )
    start_time = time.perf_counter()
    try:
        episode_offset = 0
        batch_index = 0
        while episode_offset < episodes:
            batch_size = min(vector_width, episodes - episode_offset)
            target = torch.arange(vector_width, device=torch_device) < batch_size
            finished = ~target
            episode_return = torch.zeros(
                vector_width, device=torch_device, dtype=torch.float64
            )
            episode_length = torch.zeros(
                vector_width, device=torch_device, dtype=torch.long
            )
            episode_success = torch.zeros(
                vector_width, device=torch_device, dtype=torch.bool
            )
            invalid_physics = torch.zeros_like(episode_success)
            episode_components = {
                key: torch.zeros(
                    vector_width,
                    device=torch_device,
                    dtype=torch.float64,
                )
                for key in REWARD_COMPONENT_KEYS
            }
            episode_diagnostics = {
                key: torch.zeros(
                    vector_width,
                    device=torch_device,
                    dtype=torch.float64,
                )
                for key in diagnostic_keys
            }
            observations, _ = env.reset()
            episode_start = torch.ones_like(episode_success)

            for _ in range(max_steps):
                active = ~finished
                if not bool(active.any()):
                    break
                actions = policy.predict_tensor(
                    observations,
                    episode_start=episode_start,
                )
                observations, rewards, dones, extras = env.step(actions)
                dones = dones.to(torch.bool)
                episode_return[active] += rewards[active].to(torch.float64)
                episode_length[active] += 1
                for key in REWARD_COMPONENT_KEYS:
                    episode_components[key][active] += (
                        environment.forcebench_state.reward_components[key][active]
                        .to(torch.float64)
                    )
                if callable(diagnostic_fn):
                    step_diagnostics = diagnostic_fn()
                    for key in diagnostic_keys:
                        episode_diagnostics[key][active] += step_diagnostics[key][active].to(
                            torch.float64
                        )

                step_success = environment.forcebench_state.success().clone()
                step_invalid = environment.forcebench_state.invalid_physics().clone()
                terminal_ids = extras.get("terminal_env_ids")
                if terminal_ids is not None:
                    terminal_ids = terminal_ids.to(torch_device, dtype=torch.long)
                    step_success[terminal_ids] = extras["terminal_success"].to(
                        torch_device, dtype=torch.bool
                    )
                    step_invalid[terminal_ids] = extras[
                        "terminal_invalid_physics"
                    ].to(torch_device, dtype=torch.bool)
                episode_success |= active & step_success
                invalid_physics |= active & step_invalid
                finished |= active & dones
                episode_start = dones

            completed = finished & target
            host_return = episode_return[:batch_size].cpu().tolist()
            host_length = episode_length[:batch_size].cpu().tolist()
            host_success = episode_success[:batch_size].cpu().tolist()
            host_invalid = invalid_physics[:batch_size].cpu().tolist()
            host_completed = completed[:batch_size].cpu().tolist()
            host_components = {
                key: values[:batch_size].cpu().tolist()
                for key, values in episode_components.items()
            }
            host_diagnostics = {
                key: values[:batch_size].cpu().tolist()
                for key, values in episode_diagnostics.items()
            }
            for local_index in range(batch_size):
                length = int(host_length[local_index])
                rows.append(
                    {
                        "episode": episode_offset + local_index,
                        "return": float(host_return[local_index]),
                        "length": length,
                        "success": bool(host_success[local_index]),
                        "invalid_physics": bool(host_invalid[local_index]),
                        "completed": bool(host_completed[local_index]),
                        **{
                            key: float(values[local_index]) / max(1, length)
                            for key, values in host_components.items()
                        },
                        **{
                            key: float(values[local_index]) / max(1, length)
                            for key, values in host_diagnostics.items()
                        },
                    }
                )
            episode_offset += batch_size
            batch_index += 1
            print(
                "[gpu-eval] "
                f"checkpoint_step={checkpoint_step} "
                f"episodes={episode_offset}/{episodes} batches={batch_index}",
                flush=True,
            )
    finally:
        env.close()

    elapsed = time.perf_counter() - start_time
    summary = {
        "backend": "mjlab_gpu",
        "checkpoint": str(checkpoint),
        "checkpoint_timesteps": checkpoint_step,
        "device": str(torch_device),
        "num_envs": vector_width,
        "seed": int(seed),
        "max_steps": int(max_steps),
        "elapsed_seconds": elapsed,
        "simulated_steps_per_second": (
            sum(row["length"] for row in rows) / elapsed if elapsed > 0.0 else 0.0
        ),
        **_episode_summary(rows),
        **_reward_component_summary(rows),
        **_diagnostic_summary(rows, diagnostic_keys),
    }
    # Gear diagnostics are stored as zero outside the shaft-contact zone so
    # they remain well-defined for episodes that never reach it.  Also expose
    # the conditional aggregate here, which is the directly useful quantity
    # when diagnosing a near-shaft stall.  Other tasks have no such keys.
    shaft_zone_key = "gear_shaft_zone_fraction_mean"
    shaft_zone_fraction = float(summary.get(shaft_zone_key, 0.0))
    if shaft_zone_fraction > 0.0:
        for key in diagnostic_keys:
            if key == "gear_shaft_zone_fraction":
                continue
            mean_key = f"{key}_mean"
            summary[f"{key}_conditional_mean"] = (
                float(summary[mean_key]) / shaft_zone_fraction
            )
    with (output_dir / "episode_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def evaluate_from_config(
    config: dict[str, Any],
    *,
    env_cfg_fn=make_single_arm_insert_env_cfg,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    run = config["run"]
    options = config["evaluation"]
    if not run["dir"]:
        raise ValueError("run.dir must point to an MJLab training run")
    run_dir = Path(str(run["dir"])).expanduser().resolve()
    checkpoint = _resolve_checkpoint(
        run_dir,
        None if run["checkpoint"] is None else str(run["checkpoint"]),
    )
    params = _load_training_params(run_dir, task_contract=task_contract)
    checkpoint_step = _checkpoint_step(checkpoint, params)
    output_dir = (
        Path(str(run["output_dir"])).expanduser().resolve()
        if run["output_dir"]
        else run_dir / "gpu_eval" / f"step_{checkpoint_step:09d}"
    )
    return evaluate_checkpoint(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output_dir=output_dir,
        episodes=int(options["episodes"]),
        num_envs=EVAL_NUM_ENVS,
        max_steps=TASK_EPISODE_STEPS,
        seed=EVAL_SEED,
        device=EVAL_DEVICE,
        env_cfg_fn=env_cfg_fn,
        task_contract=task_contract,
    )


@hydra.main(
    version_base="1.3",
    config_path="../configs/single_arm_insert_mjlab",
    config_name="eval",
)
def main(source: DictConfig) -> None:
    evaluate_from_config(resolved_config(source, mode="eval"))


if __name__ == "__main__":
    main()
