"""Run paired causal interventions on the actor LSTM memory in MJLab."""

from __future__ import annotations

import argparse
import csv
import hashlib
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

from envs.rl.analysis.recurrent_intervention import (
    PHASES,
    InterventionSpec,
    matched_donor_indices,
    paired_bootstrap_interval,
    parse_intervention,
)
from envs.rl.mjlab.config import load_run_config, task_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from envs.rl.mjlab.layout import checkpoints_dir, latest_checkpoint

DEFAULT_CONDITIONS = (
    "baseline",
    "reset:first_contact",
    "reset:half_engage",
    "reset:engage",
    "truncate1:first_contact",
    "truncate8:first_contact",
    "truncate32:first_contact",
    "truncate64:first_contact",
    "swap:first_contact",
    "selfswap:first_contact",
)
OUTCOME_KEYS = (
    "success",
    "return",
    "max_wrist_force_n",
    "final_root_xy_m",
    "final_root_z_m",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_checkpoint(run_dir: Path, value: str | None) -> Path:
    if value is None:
        return latest_checkpoint(run_dir)
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        direct = run_dir / candidate
        candidate = direct if direct.is_file() else checkpoints_dir(run_dir) / candidate
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate.resolve()


def _rnn(policy: MjlabInferencePolicy) -> Any:
    recurrent = getattr(policy.runner.alg.actor, "rnn", None)
    inner = getattr(recurrent, "rnn", None)
    if not isinstance(inner, torch.nn.LSTM) or not hasattr(recurrent, "hidden_state"):
        raise TypeError("memory intervention requires an actor torch.nn.LSTM")
    return recurrent


def _clone_state(recurrent: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    state = recurrent.hidden_state
    if state is None:
        return None
    hidden, cell = state
    return hidden.detach().clone(), cell.detach().clone()


def _set_state(
    recurrent: Any, state: tuple[torch.Tensor, torch.Tensor] | None
) -> None:
    recurrent.hidden_state = state


def _zero_selected(recurrent: Any, selected: torch.Tensor) -> None:
    state = _clone_state(recurrent)
    if state is None:
        raise RuntimeError("cannot reset an uninitialized recurrent state")
    hidden, cell = state
    hidden[:, selected] = 0.0
    cell[:, selected] = 0.0
    _set_state(recurrent, (hidden, cell))


def _patch_selected(
    recurrent: Any,
    selected: torch.Tensor,
    replacement: tuple[torch.Tensor, torch.Tensor],
) -> None:
    state = _clone_state(recurrent)
    if state is None:
        raise RuntimeError("cannot patch an uninitialized recurrent state")
    hidden, cell = state
    replacement_hidden, replacement_cell = replacement
    if replacement_hidden.shape != hidden[:, selected].shape:
        raise ValueError("replacement hidden state shape does not match selection")
    hidden[:, selected] = replacement_hidden
    cell[:, selected] = replacement_cell
    _set_state(recurrent, (hidden, cell))


def _phase_predicates(state: Any) -> dict[str, torch.Tensor]:
    force = torch.linalg.vector_norm(state.processed_wrist_wrench[:, :3], dim=-1)
    _, tip_z = state.tip_to_socket_metrics()
    return {
        "first_contact": (force > 1.0) & (tip_z >= 0.0),
        "half_engage": state.success(fraction=0.55, xy_threshold=0.0025),
        "engage": state.success(fraction=0.90, xy_threshold=0.0025),
    }


def _physical_features(state: Any) -> torch.Tensor:
    root = (
        state.data.xpos[:, state.peg_body_id]
        - state.data.xpos[:, state.socket_body_id]
    )
    tip = (
        state.data.site_xpos[:, state.peg_tip_site_id]
        - state.data.site_xpos[:, state.socket_site_id]
    )
    force = torch.linalg.vector_norm(
        state.processed_wrist_wrench[:, :3], dim=-1, keepdim=True
    )
    tilt = state.peg_tilt_deg().unsqueeze(-1) / 180.0
    return torch.cat((root, tip, force / 10.0, tilt), dim=-1)


def _normalized_observation(
    policy: MjlabInferencePolicy, observations: Any
) -> Any:
    return policy.runner.env.normalize_observations(observations)


def _replay_history_state(
    *,
    policy: MjlabInferencePolicy,
    normalized_observation: Any,
    history: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    recurrent = _rnn(policy)
    saved = _clone_state(recurrent)
    if saved is None:
        raise RuntimeError("cannot replay history before LSTM initialization")
    _set_state(recurrent, (torch.zeros_like(saved[0]), torch.zeros_like(saved[1])))
    try:
        with torch.inference_mode():
            for actor_observation in history:
                replay = normalized_observation.clone()
                replay["actor"] = actor_observation
                policy.model(replay)
        result = _clone_state(recurrent)
        if result is None:
            raise RuntimeError("history replay did not create an LSTM state")
        return result
    finally:
        _set_state(recurrent, saved)


def _episode_metrics(state: Any) -> dict[str, torch.Tensor]:
    root_xy, root_z = state.root_to_socket_metrics()
    force = torch.linalg.vector_norm(state.processed_wrist_wrench[:, :3], dim=-1)
    return {
        "success": state.success().to(torch.float32),
        "final_root_xy_m": root_xy,
        "final_root_z_m": root_z,
        "wrist_force_n": force,
    }


def _build_donor_maps(
    phase_bank: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
) -> dict[str, dict[int, int]]:
    result: dict[str, dict[int, int]] = {}
    for phase, entries in phase_bank.items():
        episode_ids = np.asarray(sorted(entries), dtype=np.int64)
        if len(episode_ids) < 2:
            result[phase] = {}
            continue
        features = np.stack([entries[int(index)]["feature"] for index in episode_ids])
        donors = matched_donor_indices(features, episode_ids)
        result[phase] = {
            int(episode): int(episode_ids[donor])
            for episode, donor in zip(episode_ids, donors)
        }
    return result


def _replacement_from_bank(
    *,
    phase_bank: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
    donor_maps: Mapping[str, Mapping[int, int]],
    phase: str,
    episode_ids: Sequence[int],
    self_swap: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    selected: list[Mapping[str, np.ndarray]] = []
    for episode in episode_ids:
        source = int(episode) if self_swap else donor_maps[phase].get(int(episode))
        if source is None or source not in phase_bank[phase]:
            return None
        selected.append(phase_bank[phase][source])
    hidden = torch.as_tensor(
        np.stack([row["hidden"] for row in selected], axis=1),
        device=device,
        dtype=torch.float32,
    )
    cell = torch.as_tensor(
        np.stack([row["cell"] for row in selected], axis=1),
        device=device,
        dtype=torch.float32,
    )
    return hidden, cell


def _run_condition(
    *,
    spec: InterventionSpec,
    params: Mapping[str, Any],
    checkpoint: Path,
    episodes: int,
    num_envs: int,
    max_steps: int,
    seed: int,
    device: str,
    baseline_actions: Mapping[tuple[int, int], np.ndarray] | None,
    phase_bank: dict[str, dict[int, dict[str, np.ndarray]]],
    donor_maps: Mapping[str, Mapping[int, int]],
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
    action_reference: dict[tuple[int, int], np.ndarray] = {}
    pretrigger_max_abs = 0.0
    pretrigger_comparisons = 0
    trigger_action_l2: list[float] = []
    triggered_total = 0
    insufficient_history = 0
    unavailable_donor = 0
    max_history = max(
        (item.history_steps or 0)
        for item in (spec,)
        if item.kind == "truncate"
    ) if spec.kind == "truncate" else 0

    try:
        episode_offset = 0
        while episode_offset < episodes:
            batch_size = min(vector_width, episodes - episode_offset)
            target = torch.arange(vector_width, device=torch_device) < batch_size
            finished = ~target
            triggered = torch.zeros(vector_width, device=torch_device, dtype=torch.bool)
            seen = {
                phase: torch.zeros_like(triggered)
                for phase in PHASES
            }
            returns = torch.zeros(vector_width, device=torch_device, dtype=torch.float64)
            lengths = torch.zeros(vector_width, device=torch_device, dtype=torch.long)
            successes = torch.zeros_like(triggered)
            max_force = torch.zeros(vector_width, device=torch_device)
            final_root_xy = torch.zeros_like(max_force)
            final_root_z = torch.zeros_like(max_force)
            observations, _ = env.reset()
            episode_start = torch.ones_like(triggered)
            history: deque[torch.Tensor] = deque(maxlen=max_history)

            for step in range(max_steps):
                active = ~finished
                if not bool(active.any()):
                    break
                with torch.inference_mode():
                    policy.model.reset(episode_start)
                    normalized = _normalized_observation(policy, observations)

                predicates = _phase_predicates(environment.forcebench_state)
                crossings = {
                    phase: active & predicate & ~seen[phase]
                    for phase, predicate in predicates.items()
                }
                for phase, predicate in predicates.items():
                    seen[phase] |= active & predicate

                if spec.kind == "baseline":
                    recurrent_state = _clone_state(_rnn(policy))
                    features = _physical_features(environment.forcebench_state)
                    if recurrent_state is not None:
                        hidden, cell = recurrent_state
                        for phase in PHASES:
                            ids = torch.nonzero(crossings[phase], as_tuple=False).squeeze(-1)
                            for local in ids.cpu().tolist():
                                episode = episode_offset + int(local)
                                phase_bank[phase][episode] = {
                                    "hidden": hidden[:, local].cpu().numpy(),
                                    "cell": cell[:, local].cpu().numpy(),
                                    "feature": features[local].cpu().numpy(),
                                }

                selected = crossings.get(spec.phase, torch.zeros_like(active)) & ~triggered
                applied = selected.clone()
                replacement: tuple[torch.Tensor, torch.Tensor] | None = None
                if bool(selected.any()) and spec.kind != "baseline":
                    if spec.kind == "truncate":
                        required = int(spec.history_steps or 0)
                        if len(history) < required:
                            insufficient_history += int(selected.sum().item())
                            applied[:] = False
                        else:
                            replayed = _replay_history_state(
                                policy=policy,
                                normalized_observation=normalized,
                                history=list(history)[-required:],
                            )
                            replacement = (
                                replayed[0][:, selected],
                                replayed[1][:, selected],
                            )
                    elif spec.kind == "matched_swap":
                        local_ids = torch.nonzero(selected, as_tuple=False).squeeze(-1)
                        episode_ids = [episode_offset + int(value) for value in local_ids.cpu()]
                        replacement = _replacement_from_bank(
                            phase_bank=phase_bank,
                            donor_maps=donor_maps,
                            phase=spec.phase,
                            episode_ids=episode_ids,
                            self_swap=False,
                            device=torch_device,
                        )
                        if replacement is None:
                            unavailable_donor += len(episode_ids)
                            applied[:] = False
                    elif spec.kind not in {"reset", "self_swap"}:
                        raise ValueError(f"unsupported intervention kind {spec.kind}")
                if bool(applied.any()) and spec.kind != "baseline":
                    recurrent = _rnn(policy)
                    pre_state = _clone_state(recurrent)
                    if pre_state is None:
                        raise RuntimeError("intervention requires an initialized LSTM state")
                    with torch.inference_mode():
                        control_actions = policy.model(normalized)
                    control_post = _clone_state(recurrent)
                    if control_post is None:
                        raise RuntimeError("control forward did not produce an LSTM state")
                    _set_state(recurrent, pre_state)
                    if spec.kind == "reset":
                        _zero_selected(recurrent, applied)
                    elif spec.kind == "self_swap":
                        _patch_selected(
                            recurrent,
                            applied,
                            (pre_state[0][:, applied], pre_state[1][:, applied]),
                        )
                    elif replacement is not None:
                        _patch_selected(recurrent, applied, replacement)
                    with torch.inference_mode():
                        intervention_actions = policy.model(normalized)
                    intervention_post = _clone_state(recurrent)
                    if intervention_post is None:
                        raise RuntimeError("intervention forward did not produce an LSTM state")
                    actions = control_actions.clone()
                    actions[applied] = intervention_actions[applied]
                    merged_hidden = control_post[0]
                    merged_cell = control_post[1]
                    merged_hidden[:, applied] = intervention_post[0][:, applied]
                    merged_cell[:, applied] = intervention_post[1][:, applied]
                    _set_state(recurrent, (merged_hidden, merged_cell))
                    internal_delta = torch.linalg.vector_norm(
                        intervention_actions[applied] - control_actions[applied], dim=-1
                    )
                    trigger_action_l2.extend(internal_delta.detach().cpu().tolist())
                    triggered |= applied
                    triggered_total += int(applied.sum().item())
                else:
                    with torch.inference_mode():
                        actions = policy.model(normalized)
                host_actions = actions.detach().cpu().numpy()
                for local in torch.nonzero(active, as_tuple=False).squeeze(-1).cpu().tolist():
                    episode = episode_offset + int(local)
                    key = (episode, step)
                    action_reference[key] = host_actions[local].copy()
                    if baseline_actions is not None and key in baseline_actions:
                        difference = host_actions[local] - baseline_actions[key]
                        if not bool(triggered[local]):
                            pretrigger_comparisons += 1
                            pretrigger_max_abs = max(
                                pretrigger_max_abs, float(np.max(np.abs(difference)))
                            )

                if max_history:
                    history.append(normalized["actor"].detach().clone())
                observations, rewards, dones, extras = env.step(actions)
                dones = dones.to(torch.bool)
                returns[active] += rewards[active].to(torch.float64)
                lengths[active] += 1
                metrics = _episode_metrics(environment.forcebench_state)
                terminal_ids = extras.get("terminal_env_ids")
                if terminal_ids is not None:
                    terminal_ids = terminal_ids.to(torch_device, dtype=torch.long)
                    metrics["success"][terminal_ids] = extras["terminal_success"].to(
                        torch_device, dtype=torch.float32
                    )
                    metrics["final_root_xy_m"][terminal_ids] = extras[
                        "terminal_root_to_socket_xy_m"
                    ].to(torch_device)
                    metrics["final_root_z_m"][terminal_ids] = extras[
                        "terminal_root_to_socket_z_m"
                    ].to(torch_device)
                    metrics["wrist_force_n"][terminal_ids] = extras[
                        "terminal_wrist_force_n"
                    ].to(torch_device)
                successes |= active & (metrics["success"] > 0.5)
                max_force = torch.maximum(
                    max_force, torch.where(active, metrics["wrist_force_n"], max_force)
                )
                final_root_xy[active] = metrics["final_root_xy_m"][active]
                final_root_z[active] = metrics["final_root_z_m"][active]
                finished |= active & dones
                episode_start = dones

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
                "[memory-intervention] "
                f"condition={spec.name} episodes={episode_offset}/{episodes}"
            )
    finally:
        env.close()

    diagnostics = {
        "condition": spec.name,
        "triggered_episodes": triggered_total,
        "trigger_coverage": triggered_total / max(1, episodes),
        "insufficient_history": insufficient_history,
        "unavailable_donor": unavailable_donor,
        "pretrigger_action_comparisons": pretrigger_comparisons,
        "pretrigger_max_abs_action_delta": pretrigger_max_abs,
        "mean_trigger_action_l2_delta": (
            float(np.mean(trigger_action_l2)) if trigger_action_l2 else None
        ),
    }
    return rows, diagnostics, action_reference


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
    output: dict[str, Any] = {"paired_episodes": len(shared)}
    for metric in OUTCOME_KEYS:
        differences = np.asarray(
            [float(other[index][metric]) - float(base[index][metric]) for index in shared]
        )
        low, high = paired_bootstrap_interval(
            differences, samples=bootstrap_samples, seed=seed
        )
        output[metric] = {
            "baseline_mean": float(np.mean([float(base[index][metric]) for index in shared])),
            "intervention_mean": float(
                np.mean([float(other[index][metric]) for index in shared])
            ),
            "mean_delta": float(differences.mean()),
            "ci_low": low,
            "ci_high": high,
        }
    return output


def evaluate_memory_interventions(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    conditions: Sequence[str],
    episodes: int,
    num_envs: int,
    max_steps: int,
    seed: int,
    bootstrap_samples: int,
    device: str,
) -> dict[str, Any]:
    if episodes <= 0 or num_envs <= 0 or max_steps <= 0:
        raise ValueError("episode, environment, and step counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("MJLab memory intervention evaluation requires CUDA")
    specs = [parse_intervention(value) for value in conditions]
    if not specs or specs[0].kind != "baseline":
        raise ValueError("conditions must start with baseline")
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("conditions must be unique")
    torch_device = torch.device(device)
    torch.cuda.set_device(torch_device)
    configure_torch_backends()
    params = load_run_config(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    phase_bank: dict[str, dict[int, dict[str, np.ndarray]]] = {
        phase: {} for phase in PHASES
    }
    all_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    started = time.perf_counter()

    baseline_rows, baseline_diagnostics, baseline_actions = _run_condition(
        spec=specs[0],
        params=params,
        checkpoint=checkpoint,
        episodes=episodes,
        num_envs=num_envs,
        max_steps=max_steps,
        seed=seed,
        device=device,
        baseline_actions=None,
        phase_bank=phase_bank,
        donor_maps={phase: {} for phase in PHASES},
    )
    all_rows.extend(baseline_rows)
    diagnostics.append(baseline_diagnostics)
    donor_maps = _build_donor_maps(phase_bank)
    paired: dict[str, Any] = {}
    for offset, spec in enumerate(specs[1:], start=1):
        rows, condition_diagnostics, _ = _run_condition(
            spec=spec,
            params=params,
            checkpoint=checkpoint,
            episodes=episodes,
            num_envs=num_envs,
            max_steps=max_steps,
            seed=seed,
            device=device,
            baseline_actions=baseline_actions,
            phase_bank=phase_bank,
            donor_maps=donor_maps,
        )
        all_rows.extend(rows)
        diagnostics.append(condition_diagnostics)
        paired[spec.name] = _paired_summary(
            baseline_rows,
            rows,
            bootstrap_samples=bootstrap_samples,
            seed=seed + offset,
        )

    with (output_dir / "episode_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {
        "format": "insertjoco.lstm_memory_intervention.v1",
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "conditions": [spec.name for spec in specs],
        "episodes": episodes,
        "num_envs": min(episodes, num_envs),
        "max_steps": max_steps,
        "seed": seed,
        "device": device,
        "action_effect_pairing": "same_observation_same_pre_lstm_state_counterfactual",
        "outcome_effect_interpretation": (
            "exploratory between-rollout effect; MuJoCo Warp is not bitwise "
            "deterministic, so causal claims rely on the within-state action effect"
        ),
        "phase_contract": {
            "first_contact": "wrist force > 1 N and peg tip not below socket site",
            "half_engage": "root z < 0.55 insertion depth and root xy < 2.5 mm",
            "engage": "root z < 0.90 insertion depth and root xy < 2.5 mm",
        },
        "paired_effects": paired,
        "diagnostics": diagnostics,
        "phase_bank_coverage": {
            phase: len(entries) / max(1, episodes)
            for phase, entries in phase_bank.items()
        },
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
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main() -> None:
    args = _parser().parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    checkpoint = _resolve_checkpoint(run_dir, args.checkpoint)
    summary = evaluate_memory_interventions(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output_dir=args.output_dir,
        conditions=[value.strip() for value in args.conditions.split(",") if value.strip()],
        episodes=args.episodes,
        num_envs=args.num_envs,
        max_steps=args.max_steps,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
