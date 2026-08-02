"""Evaluate phase-conditioned causal interventions on actor observation blocks."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from envs.rl.analysis.observation_intervention import (
    FeatureInterventionSpec,
    observation_slice,
    parse_feature_intervention,
)
from envs.rl.analysis.recurrent_intervention import paired_bootstrap_interval
from envs.rl.mjlab.config import load_run_config, task_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from script.interpretability.eval_mjlab_lstm_memory_interventions import (
    _clone_state,
    _resolve_checkpoint,
    _rnn,
    _set_state,
    _sha256,
)

DEFAULT_CONDITIONS = (
    "baseline",
    "identity:first_contact",
    "position_bias_x2mm:approach",
    "velocity_delay4:pre_contact_align",
    "wrench_zero:first_contact",
    "wrench_delay4:first_contact",
    "wrench_freeze:engage",
    "previous_action_delay4:first_contact",
    "previous_action_freeze:engage",
    "quaternion_yaw5deg:first_contact",
)
OUTCOME_KEYS = (
    "success",
    "return",
    "max_wrist_force_n",
    "final_root_xy_m",
    "final_root_z_m",
)


def _phase_masks(
    state: Any,
    *,
    root_z_history: deque[torch.Tensor],
) -> dict[str, torch.Tensor]:
    _, root_z = state.root_to_socket_metrics()
    _, tip_z = state.tip_to_socket_metrics()
    force = torch.linalg.vector_norm(state.processed_wrist_wrench[:, :3], dim=-1)
    success = state.success()
    stalled = torch.zeros_like(success)
    if len(root_z_history) == root_z_history.maxlen:
        progress = root_z_history[0] - root_z
        stalled = (force > 1.0) & (progress.abs() < 0.0002) & ~success
    return {
        "approach": (tip_z > 0.005) & (force <= 1.0),
        "pre_contact_align": (tip_z <= 0.005) & (force <= 1.0),
        "first_contact": force > 1.0,
        "engage": (root_z < state.insertion_depth_m * 0.55) & ~success,
        "success_hold": success,
        "stalled_recovery": stalled,
    }


def _yaw_wxyz(values: torch.Tensor, radians: float) -> torch.Tensor:
    half = 0.5 * float(radians)
    yaw = torch.zeros_like(values)
    yaw[:, 0] = np.cos(half)
    yaw[:, 3] = np.sin(half)
    aw, ax, ay, az = yaw.unbind(-1)
    bw, bx, by, bz = values.unbind(-1)
    result = torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )
    return result / torch.linalg.vector_norm(result, dim=-1, keepdim=True).clamp_min(
        1.0e-12
    )


def _apply_intervention(
    *,
    actor_observation: torch.Tensor,
    spec: FeatureInterventionSpec,
    selected: torch.Tensor,
    history: Sequence[torch.Tensor],
    frozen: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    changed = actor_observation.clone()
    if spec.operation in {"baseline", "identity"} or not bool(selected.any()):
        return changed, frozen
    feature_slice = observation_slice(spec.feature)
    if spec.operation == "zero":
        changed[selected, feature_slice] = 0.0
    elif spec.operation == "bias_x":
        changed[selected, 0] += float(spec.value)
    elif spec.operation == "yaw":
        changed[selected, feature_slice] = _yaw_wxyz(
            changed[selected, feature_slice], spec.value
        )
    elif spec.operation == "delay":
        if len(history) < spec.delay_steps:
            raise RuntimeError("delay buffer is shorter than the intervention delay")
        changed[selected, feature_slice] = history[-spec.delay_steps][
            selected, feature_slice
        ]
    elif spec.operation == "freeze":
        empty = selected & torch.isnan(frozen[:, 0])
        frozen[empty] = actor_observation[empty]
        changed[selected, feature_slice] = frozen[selected, feature_slice]
    else:
        raise ValueError(f"unsupported feature operation {spec.operation}")
    return changed, frozen


def _run_condition(
    *,
    spec: FeatureInterventionSpec,
    params: Mapping[str, Any],
    checkpoint: Path,
    episodes: int,
    num_envs: int,
    max_steps: int,
    seed: int,
    device: str,
    window_steps: int,
    baseline_actions: Mapping[tuple[int, int], np.ndarray] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[tuple[int, int], np.ndarray]]:
    torch_device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    vector_width = min(episodes, num_envs)
    cfg = make_single_arm_insert_env_cfg(
        task_config(params),
        num_envs=vector_width,
        seed=seed,
    )
    environment = ForceBenchManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=params,
        device=device,
        checkpoint_path=checkpoint,
    )
    policy.runner.env.training = False
    rows: list[dict[str, Any]] = []
    reference: dict[tuple[int, int], np.ndarray] = {}
    pretrigger_max_abs = 0.0
    active_action_l2: list[float] = []
    trigger_count = 0
    delayed_unavailable = 0

    try:
        episode_offset = 0
        while episode_offset < episodes:
            batch_size = min(vector_width, episodes - episode_offset)
            target = torch.arange(vector_width, device=torch_device) < batch_size
            finished = ~target
            triggered = torch.zeros(vector_width, device=torch_device, dtype=torch.bool)
            remaining = torch.zeros(vector_width, device=torch_device, dtype=torch.long)
            returns = torch.zeros(vector_width, device=torch_device, dtype=torch.float64)
            lengths = torch.zeros(vector_width, device=torch_device, dtype=torch.long)
            successes = torch.zeros_like(triggered)
            max_force = torch.zeros(vector_width, device=torch_device)
            final_root_xy = torch.zeros_like(max_force)
            final_root_z = torch.zeros_like(max_force)
            observations, _ = env.reset()
            episode_start = torch.ones_like(triggered)
            observation_history: deque[torch.Tensor] = deque(
                maxlen=max(1, spec.delay_steps)
            )
            root_z_history: deque[torch.Tensor] = deque(maxlen=20)
            frozen = torch.full(
                (vector_width, observations["actor"].shape[1]),
                torch.nan,
                device=torch_device,
            )

            for step in range(max_steps):
                active = ~finished
                if not bool(active.any()):
                    break
                _, current_root_z = environment.forcebench_state.root_to_socket_metrics()
                phases = _phase_masks(
                    environment.forcebench_state,
                    root_z_history=root_z_history,
                )
                root_z_history.append(current_root_z.detach().clone())
                entered = active & phases.get(spec.phase, torch.zeros_like(active)) & ~triggered
                can_apply = entered.clone()
                if spec.operation == "delay" and len(observation_history) < spec.delay_steps:
                    delayed_unavailable += int(entered.sum().item())
                    can_apply[:] = False
                triggered |= can_apply
                remaining[can_apply] = window_steps
                selected = active & (remaining > 0)

                actor_observation, frozen = _apply_intervention(
                    actor_observation=observations["actor"],
                    spec=spec,
                    selected=selected,
                    history=list(observation_history),
                    frozen=frozen,
                )
                policy_observations = observations.clone()
                policy_observations["actor"] = actor_observation
                with torch.inference_mode():
                    policy.model.reset(episode_start)
                    normalized_control = policy.runner.env.normalize_observations(
                        observations
                    )
                recurrent = _rnn(policy)
                pre_state = _clone_state(recurrent)
                with torch.inference_mode():
                    control_actions = policy.model(normalized_control)
                control_post = _clone_state(recurrent)
                if control_post is None:
                    raise RuntimeError("control forward did not create an LSTM state")
                if bool(selected.any()) and spec.operation != "baseline":
                    if pre_state is None:
                        raise RuntimeError(
                            "feature intervention cannot branch before LSTM initialization"
                        )
                    _set_state(recurrent, pre_state)
                    normalized_intervention = policy.runner.env.normalize_observations(
                        policy_observations
                    )
                    with torch.inference_mode():
                        intervention_actions = policy.model(normalized_intervention)
                    intervention_post = _clone_state(recurrent)
                    if intervention_post is None:
                        raise RuntimeError("feature intervention forward lost LSTM state")
                    actions = control_actions.clone()
                    actions[selected] = intervention_actions[selected]
                    merged_hidden = control_post[0]
                    merged_cell = control_post[1]
                    merged_hidden[:, selected] = intervention_post[0][:, selected]
                    merged_cell[:, selected] = intervention_post[1][:, selected]
                    _set_state(recurrent, (merged_hidden, merged_cell))
                    internal_delta = torch.linalg.vector_norm(
                        intervention_actions[selected] - control_actions[selected], dim=-1
                    )
                    active_action_l2.extend(internal_delta.detach().cpu().tolist())
                else:
                    actions = control_actions
                host_actions = actions.detach().cpu().numpy()
                for local in torch.nonzero(active, as_tuple=False).squeeze(-1).cpu().tolist():
                    episode = episode_offset + int(local)
                    key = (episode, step)
                    reference[key] = host_actions[local].copy()
                    if baseline_actions is not None and key in baseline_actions:
                        difference = host_actions[local] - baseline_actions[key]
                        if not bool(triggered[local]):
                            pretrigger_max_abs = max(
                                pretrigger_max_abs, float(np.max(np.abs(difference)))
                            )
                observation_history.append(observations["actor"].detach().clone())
                observations, rewards, dones, extras = env.step(actions)
                dones = dones.to(torch.bool)
                returns[active] += rewards[active].to(torch.float64)
                lengths[active] += 1
                root_xy, root_z = environment.forcebench_state.root_to_socket_metrics()
                force = torch.linalg.vector_norm(
                    environment.forcebench_state.processed_wrist_wrench[:, :3], dim=-1
                )
                success = environment.forcebench_state.success().clone()
                terminal_ids = extras.get("terminal_env_ids")
                if terminal_ids is not None:
                    terminal_ids = terminal_ids.to(torch_device, dtype=torch.long)
                    success[terminal_ids] = extras["terminal_success"].to(
                        torch_device, dtype=torch.bool
                    )
                    root_xy[terminal_ids] = extras["terminal_root_to_socket_xy_m"].to(
                        torch_device
                    )
                    root_z[terminal_ids] = extras["terminal_root_to_socket_z_m"].to(
                        torch_device
                    )
                    force[terminal_ids] = extras["terminal_wrist_force_n"].to(
                        torch_device
                    )
                successes |= active & success
                max_force = torch.maximum(
                    max_force, torch.where(active, force, max_force)
                )
                final_root_xy[active] = root_xy[active]
                final_root_z[active] = root_z[active]
                finished |= active & dones
                episode_start = dones
                remaining = torch.where(
                    active & (remaining > 0), remaining - 1, remaining
                )

            trigger_count += int(triggered[:batch_size].sum().item())
            host = {
                "return": returns[:batch_size].cpu().tolist(),
                "length": lengths[:batch_size].cpu().tolist(),
                "success": successes[:batch_size].cpu().tolist(),
                "max_wrist_force_n": max_force[:batch_size].cpu().tolist(),
                "final_root_xy_m": final_root_xy[:batch_size].cpu().tolist(),
                "final_root_z_m": final_root_z[:batch_size].cpu().tolist(),
                "triggered": triggered[:batch_size].cpu().tolist(),
            }
            for local in range(batch_size):
                rows.append(
                    {
                        "condition": spec.name,
                        "episode": episode_offset + local,
                        **{key: values[local] for key, values in host.items()},
                    }
                )
            episode_offset += batch_size
            print(
                "[feature-intervention] "
                f"condition={spec.name} episodes={episode_offset}/{episodes}"
            )
    finally:
        env.close()

    diagnostics = {
        "condition": spec.name,
        "triggered_episodes": trigger_count,
        "trigger_coverage": trigger_count / max(1, episodes),
        "delayed_unavailable": delayed_unavailable,
        "pretrigger_max_abs_action_delta": pretrigger_max_abs,
        "mean_active_action_l2_delta": (
            float(np.mean(active_action_l2)) if active_action_l2 else None
        ),
    }
    return rows, diagnostics, reference


def _paired_summary(
    baseline: Sequence[Mapping[str, Any]],
    changed: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    base = {int(row["episode"]): row for row in baseline}
    other = {int(row["episode"]): row for row in changed}
    shared = sorted(set(base) & set(other))
    result: dict[str, Any] = {"paired_episodes": len(shared)}
    for metric in OUTCOME_KEYS:
        delta = np.asarray(
            [float(other[index][metric]) - float(base[index][metric]) for index in shared]
        )
        low, high = paired_bootstrap_interval(
            delta, samples=bootstrap_samples, seed=seed
        )
        result[metric] = {
            "mean_delta": float(delta.mean()),
            "ci_low": low,
            "ci_high": high,
        }
    return result


def evaluate_phase_feature_interventions(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    conditions: Sequence[str],
    episodes: int,
    num_envs: int,
    max_steps: int,
    seed: int,
    window_steps: int,
    bootstrap_samples: int,
    device: str,
) -> dict[str, Any]:
    specs = [parse_feature_intervention(value) for value in conditions]
    if not specs or specs[0].operation != "baseline":
        raise ValueError("conditions must start with baseline")
    if min(episodes, num_envs, max_steps, window_steps) <= 0:
        raise ValueError("episode, environment, step, and window counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("MJLab feature intervention evaluation requires CUDA")
    torch_device = torch.device(device)
    torch.cuda.set_device(torch_device)
    configure_torch_backends()
    params = load_run_config(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    baseline, baseline_diagnostics, actions = _run_condition(
        spec=specs[0], params=params, checkpoint=checkpoint, episodes=episodes,
        num_envs=num_envs, max_steps=max_steps, seed=seed, device=device,
        window_steps=window_steps, baseline_actions=None,
    )
    all_rows = list(baseline)
    diagnostics = [baseline_diagnostics]
    paired: dict[str, Any] = {}
    for index, spec in enumerate(specs[1:], start=1):
        rows, condition_diagnostics, _ = _run_condition(
            spec=spec, params=params, checkpoint=checkpoint, episodes=episodes,
            num_envs=num_envs, max_steps=max_steps, seed=seed, device=device,
            window_steps=window_steps, baseline_actions=actions,
        )
        all_rows.extend(rows)
        diagnostics.append(condition_diagnostics)
        paired[spec.name] = _paired_summary(
            baseline, rows, bootstrap_samples=bootstrap_samples, seed=seed + index
        )
    with (output_dir / "episode_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {
        "format": "insertjoco.phase_feature_intervention.v1",
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "conditions": [spec.name for spec in specs],
        "episodes": episodes,
        "num_envs": min(episodes, num_envs),
        "max_steps": max_steps,
        "window_steps": window_steps,
        "seed": seed,
        "action_effect_pairing": "same_observation_same_pre_lstm_state_counterfactual",
        "outcome_effect_interpretation": (
            "exploratory between-rollout effect; MuJoCo Warp is not bitwise "
            "deterministic, so causal claims rely on the within-state action effect"
        ),
        "paired_effects": paired,
        "diagnostics": diagnostics,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--window-steps", type=int, default=20)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main() -> None:
    args = _parser().parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    checkpoint = _resolve_checkpoint(run_dir, args.checkpoint)
    summary = evaluate_phase_feature_interventions(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output_dir=args.output_dir,
        conditions=[value.strip() for value in args.conditions.split(",") if value.strip()],
        episodes=args.episodes,
        num_envs=args.num_envs,
        max_steps=args.max_steps,
        seed=args.seed,
        window_steps=args.window_steps,
        bootstrap_samples=args.bootstrap_samples,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
