from __future__ import annotations

# ruff: noqa: E402

import copy
import json
import math
import os
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _PROJECT_ROOT)
_pythonpath = [
    item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item
]
os.environ["PYTHONPATH"] = os.pathsep.join(
    [_PROJECT_ROOT, *(item for item in _pythonpath if item != _PROJECT_ROOT)]
)

from hydra.core.hydra_config import HydraConfig
from mjlab.scripts.train import TrainConfig
from mjlab.utils.gpu import select_gpus
from omegaconf import DictConfig

from benchmark.console import console
from benchmark.logging import configure_logging
from envs.rl.common.manifest import write_run_manifest
from envs.tasks import BackendId
from envs.rl.mjlab.config import (
    derive_training_plan,
    initial_action_std,
    load_run_config,
    resume_compatibility_fingerprint,
    resolved_config,
    task_config,
    task_calibrated_agent_contract,
    training_recipe,
    warm_start_fingerprint,
)
from envs.rl.mjlab.layout import run_dir_from_checkpoint
from envs.rl.mjlab.task import register_task, run_registered_training


def _require_sim2real_epa_horizon(config: dict) -> None:
    """Reject tight-fit training with MuJoCo Warp's insufficient default EPA."""
    if config["environment"]["task_id"] != "sim2real_insert":
        return
    from mujoco_warp._src import types as warp_types

    horizon = int(warp_types.MJ_MAX_EPAHORIZON)
    if horizon != 128:
        raise RuntimeError(
            "sim2real_insert requires MJ_MAX_EPAHORIZON=128 for tight-fit "
            f"contacts, found {horizon}. Run `python -m "
            "script.setup.patch_mujoco_warp_epa_horizon` in the MJLab "
            "environment before training."
        )


def _configure_logging(config: dict) -> None:
    logging_config = config["logging"]
    os.environ["WANDB_MODE"] = str(logging_config["mode"])


def _configure_run_logging(log_dir: Path) -> None:
    """Keep WandB's offline run inside the corresponding training run."""
    os.environ["WANDB_DIR"] = str(log_dir.expanduser().resolve())


def _mark_resume_exploration_migration(
    config: dict, *, world_size: int
) -> None:
    """Tell the runner whether a compatible resume intentionally changes exploration."""
    run = config["run"]
    run["_resume_exploration_migration"] = False
    resume_checkpoint = run.get("resume_checkpoint")
    if not resume_checkpoint:
        return
    checkpoint = Path(str(resume_checkpoint)).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    metadata_path = run_dir_from_checkpoint(checkpoint) / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Resume checkpoint is missing source metadata: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    candidates = _resume_fingerprint_candidates(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    source_fingerprint = metadata.get("config_fingerprint")
    if source_fingerprint not in candidates:
        raise ValueError(
            "Resume checkpoint does not match the MJLab task contract, "
            "total environment allocation, or GPU world size"
        )
    mastery_migration = _mastery_curriculum_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    hold_progress_migration = _hold_progress_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    settling_migration = _settling_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    contact_teacher_migration = _contact_teacher_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    contact_search_migration = _contact_search_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    capture_hold_migration = _capture_hold_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    first_contact_migration = _first_contact_teacher_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    first_contact_memory_migration = _first_contact_memory_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    contact_memory_strength_migration = (
        _contact_memory_strength_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=int(metadata["target_timesteps"]),
        )
    )
    aligned_descent_migration = _aligned_contact_descent_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    orientation_guidance_migrations = (
        _orientation_guidance_resume_fingerprints(
            config,
            world_size=world_size,
            source_total_timesteps=int(metadata["target_timesteps"]),
        )
    )
    search_adapter_migration = _contact_search_adapter_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    contact_supervision_migration = _pre_contact_supervision_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    hole_noise_migration = _tacinsert_hole_noise_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    tacinsert_dynamics_migration = _direct_tacinsert_dynamics_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    circle_spiral_migration = _circle_observable_spiral_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    circle_nominal_anchor_migration = (
        _circle_nominal_anchor_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=int(metadata["target_timesteps"]),
        )
    )
    neutral_orientation_migration = (
        _neutral_orientation_teacher_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=int(metadata["target_timesteps"]),
        )
    )
    active_orientation_migration = (
        _active_orientation_teacher_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=int(metadata["target_timesteps"]),
        )
    )
    axial_recovery_migration = _axial_recovery_teacher_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    circle_frozen_adapter_migration = _circle_frozen_adapter_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=int(metadata["target_timesteps"]),
    )
    circle_teacher_recovery_migration = (
        _circle_teacher_recovery_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=int(metadata["target_timesteps"]),
        )
    )
    run["_resume_exploration_migration"] = (
        source_fingerprint != candidates[0]
        and source_fingerprint != mastery_migration
        and source_fingerprint != hold_progress_migration
        and source_fingerprint != settling_migration
        and source_fingerprint != contact_teacher_migration
        and source_fingerprint != contact_search_migration
        and source_fingerprint != capture_hold_migration
        and source_fingerprint != first_contact_migration
        and source_fingerprint != first_contact_memory_migration
        and source_fingerprint != contact_memory_strength_migration
        and source_fingerprint != aligned_descent_migration
        and source_fingerprint not in orientation_guidance_migrations
        and source_fingerprint != search_adapter_migration
        and source_fingerprint != contact_supervision_migration
        and source_fingerprint != hole_noise_migration
        and source_fingerprint != tacinsert_dynamics_migration
        and source_fingerprint != circle_spiral_migration
        and source_fingerprint != circle_nominal_anchor_migration
        and source_fingerprint != neutral_orientation_migration
        and source_fingerprint != active_orientation_migration
        and source_fingerprint != axial_recovery_migration
        and source_fingerprint != circle_frozen_adapter_migration
        and source_fingerprint != circle_teacher_recovery_migration
    )


def _tacinsert_hole_noise_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the former 1 mm pilot identity for a strict migration.

    The delivery profile uses the requested 4 mm episode-static hole error.
    Only this observation-error amplitude differs from the retained TacInsert
    1 mm pilot, so the policy and optimizer tensor layouts remain compatible.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    socket_noise = environment.get("observation_noise", {}).get(
        "socket_position", {}
    )
    if socket_noise.get("episode_bias_std") != [0.004, 0.004, 0.0]:
        return None
    legacy = copy.deepcopy(config)
    legacy["environment"]["observation_noise"]["socket_position"][
        "episode_bias_std"
    ] = [0.001, 0.001, 0.0]
    return resume_compatibility_fingerprint(
        legacy,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _mastery_curriculum_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the pre-mastery-curriculum identity for state-safe resumes.

    The slower pose-error schedule and per-step strict-hold credit change only
    future environment transitions and rewards. Policy, optimizer,
    normalization, and exploration state therefore remain valid and must not
    be reset when a 5--10M checkpoint migrates to this corrected curriculum.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    legacy = copy.deepcopy(config)
    curriculum = legacy["environment"]["sim2real"]["curriculum"]
    curriculum["hole_pose_ramp"] = [5_000_000, 10_000_000]
    curriculum["sensor_grip_ramp"] = [10_000_000, 15_000_000]
    curriculum["full_physics_ramp"] = [15_000_000, 25_000_000]
    legacy["environment"]["sim2real"]["reward"].pop(
        "success_hold_step_scale", None
    )
    return resume_compatibility_fingerprint(
        legacy,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _hold_progress_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before consecutive-hold progress credit existed."""
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    reward = environment["sim2real"].get("reward", {})
    if "success_hold_progress_scale" not in reward:
        return None
    previous = copy.deepcopy(config)
    previous["environment"]["sim2real"]["reward"].pop(
        "success_hold_progress_scale", None
    )
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _settling_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before strict-region action settling was added."""
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    reward = environment["sim2real"].get("reward", {})
    if "strict_hold_action_scale" not in reward:
        return None
    previous = copy.deepcopy(config)
    previous["environment"]["sim2real"]["reward"].pop(
        "strict_hold_action_scale", None
    )
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _contact_guidance_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before privileged contact guidance was added."""
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    reward = environment["sim2real"].get("reward", {})
    if "contact_guidance" not in reward:
        return None
    previous = copy.deepcopy(config)
    previous["environment"]["sim2real"]["reward"].pop(
        "contact_guidance", None
    )
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _contact_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before the training-only contact teacher existed."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    if "contact_teacher" not in config.get("training", {}):
        return None
    previous = copy.deepcopy(config)
    previous["training"].pop("contact_teacher", None)
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _contact_search_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before the contact-search teacher was added."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    if "search" not in teacher:
        return None
    previous = copy.deepcopy(config)
    previous["training"]["contact_teacher"].pop("search", None)
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _capture_hold_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before the observable capture hold was added."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    search = (
        config.get("training", {}).get("contact_teacher", {}).get("search", {})
    )
    if "capture_hold_tcp_relative_z_m" not in search:
        return None
    previous = copy.deepcopy(config)
    previous["training"]["contact_teacher"]["search"].pop(
        "capture_hold_tcp_relative_z_m", None
    )
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _first_contact_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify the spiral-teacher checkpoint used for contact fine-tuning.

    This migration changes only future auxiliary labels and disables the
    diagnostic action adapter. Policy, optimizer, recurrent state contract,
    normalization and curriculum progress remain valid and are resumed.
    """
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    first_contact = teacher.get("first_contact", {})
    if not bool(first_contact.get("enabled", False)):
        return None
    previous = copy.deepcopy(config)
    previous["environment"]["sim2real"].pop(
        "contact_search_adapter", None
    )
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher.pop("first_contact", None)
    previous_search = previous_teacher["search"]
    previous_search["enabled"] = True
    previous_search.pop("capture_hold_tcp_relative_z_m", None)
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _first_contact_memory_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before recurrent contact-memory supervision."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    first_contact = (
        config.get("training", {})
        .get("contact_teacher", {})
        .get("first_contact", {})
    )
    if int(first_contact.get("memory_steps", 1)) <= 1:
        return None
    previous = copy.deepcopy(config)
    previous["training"]["contact_teacher"]["first_contact"].pop(
        "memory_steps", None
    )
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _contact_memory_strength_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before hybrid circle contact supervision.

    This changes only future actor-mean labels: a deployable coarse-search
    target is used until the reliable torque cue selects direct correction.
    Policy, optimizer, normalization, recurrent tensors, and exploration state
    from the 31.52M diagnostic checkpoint remain state-compatible.
    """
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    if config.get("environment", {}).get("sim2real", {}).get("shape") != "circle":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    first_contact = teacher.get("first_contact", {})
    search = teacher.get("search", {})
    if (
        float(teacher.get("loss_coefficient", 0.0)) != 1.0
        or int(first_contact.get("memory_steps", 1)) != 100
        or float(first_contact.get("max_contact_force_n", 0.0)) != 30.0
        or not bool(search.get("enabled", False))
    ):
        return None
    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher["loss_coefficient"] = 2.0
    previous_teacher["first_contact"]["max_contact_force_n"] = 12.0
    previous_teacher["search"]["enabled"] = False
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _strong_search_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the exact identity before the diagnosed search-strength A/B.

    The change affects only future auxiliary actor-mean labels. It does not
    alter observations, actions, policy tensors, optimizer tensors, physics,
    rewards, or the curriculum clock, so the best pre-A/B checkpoint remains
    a strict state-compatible resume source.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    search = teacher.get("search", {})
    first_contact = teacher.get("first_contact", {})
    if (
        float(teacher.get("loss_coefficient", 0.0)) != 5.0
        or not bool(search.get("enabled", False))
        or int(first_contact.get("memory_steps", 1)) != 100
        or float(first_contact.get("max_contact_force_n", 0.0)) != 30.0
    ):
        return None

    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    shape = environment.get("sim2real", {}).get("shape")
    if shape == "circle":
        previous_teacher["loss_coefficient"] = 1.0
    elif shape == "square":
        previous_teacher["loss_coefficient"] = 0.5
        previous_teacher["search"]["enabled"] = False
        previous_teacher["first_contact"]["memory_steps"] = 25
        previous_teacher["first_contact"]["max_contact_force_n"] = 12.0
    else:
        return None
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _direct_contact_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before the all-contact direction-teacher A/B.

    Fixed-seed qualification showed that the coarse spiral label improved only
    the local set.  Switching future auxiliary labels to the privileged planar
    correction changes no persisted tensor, observation, action, optimizer,
    physics, reward, or curriculum state.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    search = teacher.get("search", {})
    first_contact = teacher.get("first_contact", {})
    if (
        float(teacher.get("loss_coefficient", 0.0)) != 5.0
        or bool(search.get("enabled", True))
        or bool(first_contact.get("enabled", True))
        or int(first_contact.get("memory_steps", 1)) != 100
        or float(first_contact.get("max_contact_force_n", 0.0)) != 30.0
    ):
        return None

    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher["search"]["enabled"] = True
    previous_teacher["first_contact"]["enabled"] = True
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _direct_contact_memory_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before direct labels persisted through probe gaps.

    The recurrent inputs, policy/critic tensors, optimizer, physics, rewards,
    and curriculum clock are unchanged. Only future auxiliary label weights
    extend beyond the individual frames that carry a contact force.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    search = teacher.get("search", {})
    first_contact = teacher.get("first_contact", {})
    if (
        int(teacher.get("memory_steps", 1)) != 100
        or float(teacher.get("loss_coefficient", 0.0)) != 5.0
        or bool(search.get("enabled", True))
        or bool(first_contact.get("enabled", True))
    ):
        return None

    previous = copy.deepcopy(config)
    previous["training"]["contact_teacher"].pop("memory_steps")
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_selective_contact_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the exact identity before circular contact-label selection.

    An all-contact lateral label is ambiguous on a circular rim and the 5--6M
    gate showed that it can destroy nominal insertion.  Selecting only
    torque-consistent first-rim contacts changes future auxiliary losses, but
    no persisted model, optimizer, normalization, observation, physics, or
    curriculum tensor.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
    ):
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    first_contact = teacher.get("first_contact", {})
    search = teacher.get("search", {})
    if (
        float(teacher.get("loss_coefficient", 0.0)) != 5.0
        or float(teacher.get("neutral_planar_weight", -1.0)) != 5.0
        or int(teacher.get("memory_steps", 0)) != 1
        or bool(search.get("enabled", True))
        or not bool(first_contact.get("enabled", False))
        or int(first_contact.get("memory_steps", 0)) != 25
        or float(first_contact.get("max_contact_force_n", 0.0)) != 30.0
    ):
        return None

    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    for field in _CONTACT_TEACHER_TARGET_FIELDS:
        previous_teacher.pop(field, None)
    previous_teacher.pop("neutral_planar_weight")
    previous_teacher["loss_coefficient"] = 5.0
    previous_teacher["memory_steps"] = 100
    previous_teacher["first_contact"]["enabled"] = False
    previous_teacher["first_contact"]["memory_steps"] = 100
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _neutral_contact_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify checkpoints saved before sparse-label mean anchoring existed."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    if "neutral_planar_weight" not in teacher:
        return None
    previous = copy.deepcopy(config)
    previous["training"]["contact_teacher"].pop("neutral_planar_weight")
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _neutral_orientation_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify checkpoints saved before orientation mean anchoring existed."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    if "neutral_orientation_weight" not in teacher:
        return None
    previous = copy.deepcopy(config)
    previous["training"]["contact_teacher"].pop("neutral_orientation_weight")
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_contact_orientation_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Accept circle checkpoints saved before tactile tilt correction.

    The 15.49M full-DR audit found that planar error improved while mean
    roll/pitch error grew to 21.4 degrees because the circle residual exposed
    only x/y actions.  This migration opens roll/pitch on the existing 6D
    residual head and supplies future training labels; yaw remains exactly
    masked.  Checkpoint loading reapplies the configured action-scale buffer,
    so persisted actor, critic, optimizer, and observation tensors are
    otherwise unchanged.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
    ):
        return None
    training = config.get("training", {})
    residual = training.get("contact_residual", {})
    teacher = training.get("contact_teacher", {})
    if (
        residual.get("action_scale")
        != [2.0, 2.0, 0.0, 1.0, 1.0, 0.0]
        or float(residual.get("learning_rate", -1.0)) != 2.0e-8
        or float(teacher.get("active_orientation_weight", -1.0)) != 1.0
        or float(teacher.get("neutral_orientation_weight", -1.0)) != 0.25
        or float(teacher.get("nominal_orientation_weight", -1.0)) != 1.0
    ):
        return None

    previous = copy.deepcopy(config)
    previous["training"]["contact_residual"]["action_scale"] = [
        2.0,
        2.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    previous["training"]["contact_residual"]["learning_rate"] = 2.0e-7
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher["active_orientation_weight"] = 0.0
    previous_teacher["neutral_orientation_weight"] = 0.0
    previous_teacher["nominal_orientation_weight"] = 0.0
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _active_orientation_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify checkpoints saved before active-contact pose supervision."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    if "active_orientation_weight" not in teacher:
        return None
    previous = copy.deepcopy(config)
    previous["training"]["contact_teacher"].pop("active_orientation_weight")
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


_AXIAL_RECOVERY_TEACHER_FIELDS = (
    "separate_optimizer_learning_rate",
    "separate_optimizer_max_grad_norm",
    "separate_optimizer_scope",
    "active_planar_weight",
    "active_axial_weight",
    "neutral_axial_weight",
    "nominal_axial_weight",
    "axial_alignment_center_m",
    "axial_alignment_orientation_rad",
    "axial_contact_lift_action",
    "axial_unloaded_hold_action",
    "axial_aligned_descent_action",
)


def _axial_recovery_teacher_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify checkpoints saved before axial contact-recovery labels."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    if not all(field in teacher for field in _AXIAL_RECOVERY_TEACHER_FIELDS):
        return None
    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    for field in _AXIAL_RECOVERY_TEACHER_FIELDS:
        previous_teacher.pop(field)
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_nominal_anchor_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the exact identity before the diagnosed nominal mean anchor.

    The 9.90M fixed-seed audit isolated planar forgetting on zero-error
    anchors. This changes only future auxiliary actor-mean labels; persisted
    policy, optimizer, normalization, observation, physics, reward and
    curriculum tensors remain state-compatible.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
    ):
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    if (
        float(teacher.get("active_orientation_weight", -1.0)) != 5.0
        or float(teacher.get("neutral_planar_weight", -1.0)) != 1.0
        or float(teacher.get("neutral_orientation_weight", -1.0)) != 1.0
        or float(teacher.get("nominal_planar_weight", -1.0)) != 20.0
        or float(teacher.get("nominal_orientation_weight", -1.0)) != 20.0
        or bool(teacher.get("neutral_include_nominal", True))
        or float(teacher.get("loss_coefficient", 0.0)) != 5.0
        or int(teacher.get("memory_steps", 0)) != 100
    ):
        return None
    exploration = environment.get("sim2real", {}).get("exploration", {})
    if (
        exploration.get("consolidation_action_std")
        != [0.30, 0.30, 0.02, 0.05, 0.05, 0.05]
        or float(exploration.get("additive_stage_learning_rate", -1.0))
        != 2.0e-8
        or float(exploration.get("consolidation_learning_rate", -1.0))
        != 2.0e-8
    ):
        return None
    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher.pop("active_orientation_weight")
    for field in _AXIAL_RECOVERY_TEACHER_FIELDS:
        previous_teacher.pop(field)
    previous_teacher["neutral_planar_weight"] = 0.0
    previous_teacher.pop("neutral_orientation_weight")
    previous_teacher.pop("nominal_planar_weight")
    previous_teacher.pop("nominal_orientation_weight")
    previous_teacher["neutral_include_nominal"] = False
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration.pop("additive_stage_action_std_ramp_steps")
    previous_exploration["consolidation_action_std"] = [
        0.10,
        0.10,
        0.015,
        0.03,
        0.03,
        0.05,
    ]
    previous_exploration["consolidation_learning_rate"] = 1.0e-6
    previous_exploration["additive_stage_learning_rate"] = 1.0e-7
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_nominal_retention_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify the retained 6.95M circle checkpoint before mean stabilization.

    Fixed-set audits measured 92.2% nominal success at 6.95M, 2.7% at 7.93M,
    and 0% at 8.91M while contact recovery continued to improve. The migration
    changes only future auxiliary mean labels and the fixed optimizer rate; all
    persisted model, optimizer, normalization, rollout, and physics tensors are
    compatible. Legacy values stay exact so unrelated checkpoints are rejected.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
    ):
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    exploration = environment.get("sim2real", {}).get("exploration", {})
    if (
        float(teacher.get("active_orientation_weight", -1.0)) != 5.0
        or float(teacher.get("neutral_planar_weight", -1.0)) != 1.0
        or float(teacher.get("neutral_orientation_weight", -1.0)) != 1.0
        or float(teacher.get("nominal_planar_weight", -1.0)) != 20.0
        or float(teacher.get("nominal_orientation_weight", -1.0)) != 20.0
        or float(exploration.get("additive_stage_learning_rate", -1.0))
        != 2.0e-8
        or float(exploration.get("consolidation_learning_rate", -1.0))
        != 2.0e-8
        or exploration.get("adaptive_learning_rate_enabled") is not False
    ):
        return None

    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher.pop("active_orientation_weight")
    for field in _AXIAL_RECOVERY_TEACHER_FIELDS:
        previous_teacher.pop(field)
    previous_teacher["neutral_planar_weight"] = 0.1
    previous_teacher["neutral_orientation_weight"] = 0.1
    previous_teacher["nominal_planar_weight"] = 5.0
    previous_teacher["nominal_orientation_weight"] = 5.0
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration["additive_stage_learning_rate"] = 1.0e-7
    previous_exploration["consolidation_learning_rate"] = 1.0e-7
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


_CONTACT_TEACHER_TARGET_FIELDS = (
    "neutral_include_nominal",
    "target_mode",
    "correction_scale_m",
    "torque_guidance_threshold_nm",
    "torque_guidance_width_nm",
    "torque_guidance_action_magnitude",
)


def _contact_teacher_target_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify checkpoints written before observable target shaping fields."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    teacher = config.get("training", {}).get("contact_teacher", {})
    if not all(field in teacher for field in _CONTACT_TEACHER_TARGET_FIELDS):
        return None
    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    for field in _CONTACT_TEACHER_TARGET_FIELDS:
        previous_teacher.pop(field)
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_observable_contact_guidance_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify the original 5M circle checkpoint before label A/B changes."""
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
    ):
        return None
    reward = environment.get("sim2real", {}).get("reward", {})
    guidance = reward.get("contact_guidance", {})
    teacher = config.get("training", {}).get("contact_teacher", {})
    first_contact = teacher.get("first_contact", {})
    if (
        float(guidance.get("planar_action_scale", -1.0)) != 0.0
        or float(teacher.get("loss_coefficient", 0.0)) != 5.0
        or float(teacher.get("neutral_planar_weight", -1.0)) != 0.0
        or int(teacher.get("memory_steps", 0)) != 100
        or int(first_contact.get("memory_steps", 0)) != 100
    ):
        return None

    previous = copy.deepcopy(config)
    previous_guidance = previous["environment"]["sim2real"]["reward"][
        "contact_guidance"
    ]
    previous_guidance["planar_action_scale"] = 25.0
    previous_teacher = previous["training"]["contact_teacher"]
    for field in _CONTACT_TEACHER_TARGET_FIELDS:
        previous_teacher.pop(field, None)
    previous_teacher.pop("neutral_planar_weight")
    previous_teacher["loss_coefficient"] = 5.0
    previous_teacher["memory_steps"] = 100
    previous_teacher["first_contact"]["enabled"] = False
    previous_teacher["first_contact"]["memory_steps"] = 100
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_legacy_20m_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify the tensor-compatible circle run trained before task refinements.

    The 19.7M seed-zero checkpoint predates contact supervision, explicit
    controller nominal gains, the stricter orientation recipe, and the
    corrected stage-zero bootstrap. None of those fields changes the 25D/81D
    networks, optimizer tensors, or normalization state. Keep this migration
    exact so unrelated legacy checkpoints remain rejected.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
        or int(source_total_timesteps) != 30_000_000
    ):
        return None

    legacy = copy.deepcopy(config)
    legacy["training"].pop("contact_teacher", None)
    sim2real = legacy["environment"]["sim2real"]
    sim2real.pop("contact_search_adapter", None)
    sim2real["controller"].pop("nominal_position_gains", None)
    sim2real["controller"].pop("nominal_orientation_gains", None)
    curriculum = sim2real["curriculum"]
    curriculum.pop("stage_zero_corrective_action_scale", None)
    curriculum.pop("stage_zero_orientation_alignment_max_rad", None)
    curriculum.pop("success_center_error_start_m", None)
    curriculum.pop("success_center_error_end_steps", None)
    curriculum["stage_zero_tip_alignment_passes"] = 2
    exploration = sim2real["exploration"]
    exploration["initial_action_mean"] = [0.0, 0.0, -0.25, 0.0, 0.0, 0.0]
    exploration.pop("initial_adaptive_learning_rate_enabled", None)
    exploration["initial_learning_rate"] = 1.0e-6
    reward = sim2real["reward"]
    reward.pop("contact_guidance", None)
    reward["roll_pitch_error_scale"] = 20.0
    reward["square_yaw_error_scale"] = 10.0
    reward.pop("strict_hold_action_scale", None)
    return resume_compatibility_fingerprint(
        legacy,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_safe_exploration_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify the retained low-exploration circle pilot.

    The 4 mm delivery profile restores millimetre-scale planar exploration.
    This migration changes only future exploration and optimizer scheduling;
    policy, critic, optimizer tensors, observations, reward, and physics stay
    structurally identical.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
        or config.get("training", {})
        .get("contact_teacher", {})
        .get("enabled")
        is not False
    ):
        return None
    exploration = environment["sim2real"].get("exploration", {})
    if (
        exploration.get("additive_stage_action_std")
        != [0.30, 0.30, 0.02, 0.05, 0.05, 0.05]
        or exploration.get("consolidation_action_std")
        != [0.30, 0.30, 0.02, 0.05, 0.05, 0.05]
        or float(exploration.get("additive_stage_learning_rate", 0.0))
        != 2.0e-8
        or float(exploration.get("consolidation_learning_rate", 0.0))
        != 2.0e-8
        or exploration.get("adaptive_learning_rate_enabled") is not False
    ):
        return None

    previous = copy.deepcopy(config)
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration["additive_stage_action_std"] = [0.05] * 6
    previous_exploration["consolidation_action_std"] = [0.05] * 6
    previous_exploration["additive_stage_learning_rate"] = 1.0e-7
    previous_exploration["consolidation_learning_rate"] = 1.0e-7
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_frozen_adapter_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Accept the diagnosed 2.03M checkpoint before tactile learning resumed.

    The old run froze the zero-initialized residual and used a 2e-9 PPO rate
    while actor normalization was still being debugged. The checkpoint's main
    optimizer already excludes auxiliary parameters, so enabling their own
    fresh optimizers changes no persisted tensor layout. The caller explicitly
    retunes the restored main optimizer through ``resume_learning_rate_override``.
    """
    environment = config.get("environment", {})
    residual = config.get("training", {}).get("contact_residual", {})
    exploration = environment.get("sim2real", {}).get("exploration", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
        or residual.get("optimizer_mode") != "joint"
        or float(residual.get("learning_rate", 0.0)) != 2.0e-8
        or float(residual.get("axial_branch_learning_rate", 0.0)) != 2.0e-9
        or float(exploration.get("additive_stage_learning_rate", 0.0))
        != 2.0e-8
        or float(exploration.get("consolidation_learning_rate", 0.0))
        != 2.0e-8
    ):
        return None

    previous = copy.deepcopy(config)
    previous_residual = previous["training"]["contact_residual"]
    previous_residual["learning_rate"] = 2.0e-9
    previous_residual["optimizer_mode"] = "frozen"
    previous_residual["axial_branch_learning_rate"] = 2.0e-10
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration["additive_stage_learning_rate"] = 2.0e-9
    previous_exploration["consolidation_learning_rate"] = 2.0e-9
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_teacher_recovery_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Accept the diagnosed 3.01M circle checkpoint before teacher recovery.

    The fixed-seed full-DR video showed a PPO-only residual opposing the
    observable moment direction and requesting no axial unload on 426 contact
    steps.  Enabling the already-configured optimization-only teacher and
    retuning the two existing auxiliary optimizers changes neither actor tensor
    layout nor rollout dynamics at load time.  Keep every value exact so this
    migration cannot mask an unrelated checkpoint mismatch.
    """
    environment = config.get("environment", {})
    training = config.get("training", {})
    residual = training.get("contact_residual", {})
    teacher = training.get("contact_teacher", {})
    exploration = environment.get("sim2real", {}).get("exploration", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
        or teacher.get("enabled") is not True
        or residual.get("optimizer_mode") != "joint"
        or float(residual.get("learning_rate", 0.0)) != 2.0e-7
        or float(residual.get("axial_branch_learning_rate", 0.0)) != 2.0e-8
        or float(residual.get("analytic_tip_guidance_action_magnitude", 0.0))
        != 1.0
        or float(exploration.get("additive_stage_learning_rate", 0.0))
        != 2.0e-8
        or float(exploration.get("consolidation_learning_rate", 0.0))
        != 2.0e-8
    ):
        return None

    previous = copy.deepcopy(config)
    previous_residual = previous["training"]["contact_residual"]
    previous_residual["learning_rate"] = 2.0e-8
    previous_residual["axial_branch_learning_rate"] = 2.0e-9
    previous["training"]["contact_teacher"]["enabled"] = False
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_nominal_ladder_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify the circle checkpoint before nominal ladder retention.

    A fixed-seed audit of the 8M circle checkpoint measured 100% nominal and
    6.25% recovery with 1 mm-scale hole-pose error.  Raising only the PPO rate
    learned contact behavior but drove nominal success to zero within 1M
    steps.  This migration changes future episode difficulty proportions only;
    every persisted model, optimizer, normalization, reward, and physics
    tensor remains compatible.  Exact values keep unrelated runs rejected.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
    ):
        return None
    curriculum = environment["sim2real"].get("curriculum", {})
    if (
        float(curriculum.get("easy_anchor_fraction_start", -1.0)) != 0.45
        or float(curriculum.get("easy_anchor_fraction_end", -1.0)) != 0.25
        or float(curriculum.get("frontier_fraction", -1.0)) != 0.40
    ):
        return None

    previous = copy.deepcopy(config)
    previous_curriculum = previous["environment"]["sim2real"]["curriculum"]
    previous_curriculum["easy_anchor_fraction_start"] = 0.25
    previous_curriculum["easy_anchor_fraction_end"] = 0.05
    previous_curriculum["frontier_fraction"] = 0.50
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _square_safe_consolidation_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify the square checkpoint before its unsafe 10M contraction.

    The retained 9.90M checkpoint predates the one-off consolidation event.
    Replacing that future event preserves every saved tensor and statistic;
    only the action distribution and optimizer schedule applied after 10M
    change. Keep the legacy values exact so unrelated checkpoints remain
    rejected by the general resume contract.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "square"
    ):
        return None
    exploration = environment["sim2real"].get("exploration", {})
    safe_std = [0.30, 0.30, 0.02, 0.05, 0.05, 0.24]
    if (
        exploration.get("additive_stage_action_std") != safe_std
        or exploration.get("consolidation_action_std") != safe_std
        or float(exploration.get("additive_stage_learning_rate", 0.0))
        != 2.0e-8
        or float(exploration.get("consolidation_learning_rate", 0.0))
        != 2.0e-8
        or exploration.get("adaptive_learning_rate_enabled") is not False
    ):
        return None

    previous = copy.deepcopy(config)
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration["consolidation_action_std"] = [
        0.10,
        0.10,
        0.015,
        0.03,
        0.03,
        0.08,
    ]
    previous_exploration["consolidation_learning_rate"] = 3.0e-6
    previous_exploration["adaptive_learning_rate_enabled"] = True
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _square_additive_std_ramp_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Identify the square 5M checkpoint before gradual search exploration.

    The first square run changed the action distribution from the nominal
    0.05 standard deviation to the full planar/yaw search distribution in one
    step at 5M.  Adding the ramp changes only the future exploration schedule;
    every persisted model, optimizer, normalization, and environment tensor is
    compatible.  Keep all values exact so unrelated checkpoints are rejected.
    """
    environment = config.get("environment", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "square"
    ):
        return None
    exploration = environment["sim2real"].get("exploration", {})
    safe_std = [0.30, 0.30, 0.02, 0.05, 0.05, 0.24]
    if (
        exploration.get("additive_stage_action_std") != safe_std
        or exploration.get("consolidation_action_std") != safe_std
        or int(exploration.get("additive_stage_action_std_ramp_steps", 0))
        != 5_000_000
        or float(exploration.get("additive_stage_learning_rate", 0.0))
        != 2.0e-8
        or float(exploration.get("consolidation_learning_rate", 0.0))
        != 2.0e-8
        or exploration.get("adaptive_learning_rate_enabled") is not False
    ):
        return None

    previous = copy.deepcopy(config)
    previous["environment"]["sim2real"]["exploration"].pop(
        "additive_stage_action_std_ramp_steps"
    )
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _circle_observable_spiral_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the no-teacher identity before the fine observable spiral A/B."""
    environment = config.get("environment", {})
    teacher = config.get("training", {}).get("contact_teacher", {})
    search = teacher.get("search", {})
    if (
        environment.get("task_id") != "sim2real_insert"
        or environment.get("sim2real", {}).get("shape") != "circle"
        or teacher.get("enabled") is not True
        or search.get("enabled") is not True
        or float(search.get("local_capture_radius_m", 0.0)) != 0.00005
        or float(search.get("pitch_m", 0.0)) != 0.00008
        or float(search.get("action_magnitude", 0.0)) != 0.5
        or float(search.get("max_radius_m", 0.0)) != 0.004
    ):
        return None
    previous = copy.deepcopy(config)
    previous_teacher = previous["training"]["contact_teacher"]
    # The retained pre-A/B checkpoint used the profile's nominal coefficient.
    # This also permits a strictly identified low-weight follow-up experiment
    # without pretending that its changed auxiliary scale was already saved.
    previous_teacher["loss_coefficient"] = 5.0
    previous_teacher["enabled"] = False
    previous_search = previous_teacher["search"]
    previous_search["enabled"] = False
    previous_search["local_capture_radius_m"] = 0.00075
    previous_search["pitch_m"] = 0.0015
    previous_search["action_magnitude"] = 1.0
    previous_search["max_radius_m"] = 0.012
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _aligned_contact_descent_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before capture-gated downward supervision.

    The actor/critic tensors and optimizer are unchanged. Only future reward
    samples gain a non-positive action target after aligned physical contact,
    so an in-progress Sim2Real run can continue from its latest checkpoint.
    """
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    reward = (
        config.get("environment", {})
        .get("sim2real", {})
        .get("reward", {})
    )
    if float(reward.get("axial_action_scale", 0.0)) <= 0.0:
        return None
    previous = copy.deepcopy(config)
    previous["environment"]["sim2real"]["reward"]["axial_action_scale"] = 0.0
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _orientation_guidance_resume_fingerprints(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> tuple[str, ...]:
    """Return identities before the contact-orientation correction.

    The fixed diagnostic set showed that square failures accumulated roughly
    20--24 degrees of roll/pitch error while force stayed modest. Strengthening
    the privileged orientation costs changes only future reward samples; actor,
    critic, optimizer, observations, and exploration tensors are unchanged.
    The second identity supports square checkpoints saved before aligned-contact
    descent was introduced.
    """
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return ()
    reward = (
        config.get("environment", {})
        .get("sim2real", {})
        .get("reward", {})
    )
    guidance = reward.get("contact_guidance", {})
    current = (
        float(reward.get("roll_pitch_error_scale", 0.0)),
        float(reward.get("square_yaw_error_scale", 0.0)),
        float(guidance.get("roll_pitch_action_scale", 0.0)),
        float(guidance.get("square_yaw_action_scale", 0.0)),
    )
    corrected = (100.0, 50.0, 50.0, 50.0)
    if current != corrected:
        return ()

    previous = copy.deepcopy(config)
    previous_reward = previous["environment"]["sim2real"]["reward"]
    previous_reward["roll_pitch_error_scale"] = 20.0
    previous_reward["square_yaw_error_scale"] = 10.0
    previous_guidance = previous_reward["contact_guidance"]
    previous_guidance["roll_pitch_action_scale"] = 5.0
    previous_guidance["square_yaw_action_scale"] = 5.0
    variants = [previous]
    if float(previous_reward.get("axial_action_scale", 0.0)) > 0.0:
        before_descent = copy.deepcopy(previous)
        before_descent["environment"]["sim2real"]["reward"][
            "axial_action_scale"
        ] = 0.0
        variants.append(before_descent)
    return tuple(
        resume_compatibility_fingerprint(
            variant,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
        for variant in variants
    )


def _contact_search_adapter_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before the deployable residual-search adapter."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    sim2real = config.get("environment", {}).get("sim2real", {})
    if "contact_search_adapter" not in sim2real:
        return None
    previous = copy.deepcopy(config)
    previous["environment"]["sim2real"].pop("contact_search_adapter", None)
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _pre_contact_supervision_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Return the identity before reward guidance and auxiliary teaching."""
    if config.get("environment", {}).get("task_id") != "sim2real_insert":
        return None
    previous = copy.deepcopy(config)
    teacher = previous.get("training", {}).pop("contact_teacher", None)
    guidance = previous["environment"]["sim2real"]["reward"].pop(
        "contact_guidance", None
    )
    if teacher is None or guidance is None:
        return None
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _pre_consolidation_resume_fingerprints(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> tuple[str, ...]:
    """Identify checkpoints created before deterministic-mean consolidation.

    The new stage changes only future global exploration state. Post-search
    policy/critic weights, optimizer moments and normalization statistics are
    still the exact state to resume; the runner performs the one-off std/LR
    transition after accepting this explicit migration.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return ()
    exploration = environment["sim2real"].get("exploration", {})
    consolidation_keys = (
        "consolidation_transition",
        "consolidation_action_std",
        "consolidation_learning_rate",
    )
    if not all(key in exploration for key in consolidation_keys):
        return ()
    pre_consolidation = copy.deepcopy(config)
    previous_exploration = pre_consolidation["environment"]["sim2real"][
        "exploration"
    ]
    for key in consolidation_keys:
        previous_exploration.pop(key, None)
    variants = [pre_consolidation]
    pre_consolidation_without_hold_progress = copy.deepcopy(pre_consolidation)
    pre_consolidation_without_hold_progress["environment"]["sim2real"][
        "reward"
    ].pop("success_hold_progress_scale", None)
    variants.append(pre_consolidation_without_hold_progress)

    # The first saved search checkpoint also used the original faster DR
    # ramps. Keep this combined migration explicit rather than weakening the
    # general resume fingerprint.
    original_curriculum = copy.deepcopy(pre_consolidation)
    curriculum = original_curriculum["environment"]["sim2real"]["curriculum"]
    curriculum["hole_pose_ramp"] = [5_000_000, 10_000_000]
    curriculum["sensor_grip_ramp"] = [10_000_000, 15_000_000]
    curriculum["full_physics_ramp"] = [15_000_000, 25_000_000]
    original_curriculum["environment"]["sim2real"]["reward"].pop(
        "success_hold_step_scale", None
    )
    original_curriculum["environment"]["sim2real"]["reward"].pop(
        "success_hold_progress_scale", None
    )
    variants.append(original_curriculum)
    return tuple(
        resume_compatibility_fingerprint(
            variant,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
        for variant in variants
    )


def _direct_fine_xy_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Accept the direct-PPO checkpoint before tight-clearance XY shaping.

    The coarse and fine terms have the same combined maximum reward.  This
    migration changes only future scalar rewards near the 0.05 mm success
    boundary; policy, critic, optimizer, observations, physics, allocation and
    curriculum state remain checkpoint-compatible.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    sim2real = environment.get("sim2real", {})
    sim2real_reward = sim2real.get("reward", {})
    tacinsert_reward = environment.get("reward", {}).get("tacinsert", {})
    if (
        not bool(sim2real_reward.get("direct_tacinsert_mode", False))
        or float(tacinsert_reward.get("xy_dist_scale", 0.0)) != 1.0
        or tacinsert_reward.get("xy_fine_dist_coef") != [20000.0, 2.0]
        or float(tacinsert_reward.get("xy_fine_dist_scale", 0.0)) != 1.0
        or float(tacinsert_reward.get("xy_fine_activation_depths", 0.0))
        != 1.15
        or float(
            tacinsert_reward.get("xy_fine_activation_width_depths", 0.0)
        )
        != 0.05
    ):
        return None

    previous = copy.deepcopy(config)
    previous_reward = previous["environment"]["reward"]["tacinsert"]
    previous_reward["xy_dist_scale"] = 2.0
    for key in (
        "xy_fine_dist_coef",
        "xy_fine_dist_scale",
        "xy_fine_activation_depths",
        "xy_fine_activation_width_depths",
    ):
        previous_reward.pop(key, None)
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _direct_tacinsert_dynamics_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Accept the one-time contraction to TacInsert's dynamics DR.

    The source checkpoint is taken before the 15M dynamics stage, so every
    removed latent is still nominal. Actor/critic tensor dimensions, PPO
    optimizer state, normalization, allocation, and curriculum time remain
    continuous; only future episode samples use the source-faithful ranges.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    sim2real = environment.get("sim2real", {})
    if not bool(sim2real.get("reward", {}).get("direct_tacinsert_mode", False)):
        return None
    friction = sim2real.get("friction", {})
    dynamics = sim2real.get("dynamics", {})
    controller = sim2real.get("controller", {})
    if (
        environment.get("observation_noise", {})
        .get("socket_position", {})
        .get("episode_bias_std")
        != [0.002, 0.002, 0.0]
        or friction != {"peg_hole_sliding": [0.3, 0.6]}
        or dynamics != {"contact_parameter_randomization_enabled": False}
        or controller.get("translation_stiffness_scale") != [0.5, 1.5]
        or controller.get("rotation_stiffness_scale") != [0.75, 1.25]
        or int(source_total_timesteps) != 30_000_000
    ):
        return None

    previous = copy.deepcopy(config)
    previous_sim2real = previous["environment"]["sim2real"]
    previous_sim2real["friction"] = {
        "peg_hole_sliding": [0.3, 0.8],
        "gripper_peg_sliding": [0.5, 1.2],
        "torsional_rolling_scale": [0.5, 1.5],
    }
    previous_sim2real["dynamics"] = {
        "payload_mass_inertia_scale": [0.8, 1.2],
        "contact_parameter_randomization_enabled": False,
    }
    previous_controller = previous_sim2real["controller"]
    previous_controller.pop("translation_stiffness_scale")
    previous_controller.pop("rotation_stiffness_scale")
    previous_controller.update(
        {
            "stiffness_scale": [0.5, 1.5],
            "damping_ratio_scale": [0.7, 1.3],
            "action_gain_scale": [0.8, 1.2],
            "command_delay_max_steps": 2,
        }
    )
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _direct_fixed_impedance_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Accept the broad Franka-impedance checkpoint for fixed-response tuning.

    The actor, critic, optimizer, observations, and privileged-state layout do
    not change. Only future environment samples stop independently scaling the
    simulator-specific stiffness and damping response.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    sim2real = environment.get("sim2real", {})
    if not bool(sim2real.get("reward", {}).get("direct_tacinsert_mode", False)):
        return None
    controller = sim2real.get("controller", {})
    if (
        controller.get("stiffness_scale") != [1.0, 1.0]
        or controller.get("damping_ratio_scale") != [1.0, 1.0]
    ):
        return None
    previous = copy.deepcopy(config)
    previous_controller = previous["environment"]["sim2real"]["controller"]
    previous_controller["stiffness_scale"] = [0.5, 1.5]
    previous_controller["damping_ratio_scale"] = [0.7, 1.3]
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _direct_milestone_success_resume_fingerprint(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str | None:
    """Accept direct-PPO checkpoints before the TacInsert success fix.

    This changes only which already-computed insertion state receives the
    scalar training bonus.  For the square profile it also restores
    TacInsert's 0.05-rad training-only yaw milestone instead of using the
    asset's stricter deployment tolerance.  The strict deployment success
    gate, rollout dynamics, actor/critic tensors, optimizer, observations and
    allocation remain unchanged.
    """
    environment = config.get("environment", {})
    if environment.get("task_id") != "sim2real_insert":
        return None
    sim2real = environment.get("sim2real", {})
    sim2real_reward = sim2real.get("reward", {})
    tacinsert_reward = environment.get("reward", {}).get("tacinsert", {})
    if (
        not bool(sim2real_reward.get("direct_tacinsert_mode", False))
        or bool(tacinsert_reward.get("strict_success_reward_enabled", True))
    ):
        return None
    previous = copy.deepcopy(config)
    previous["environment"]["reward"]["tacinsert"][
        "strict_success_reward_enabled"
    ] = True
    if sim2real.get("shape") == "square":
        phase_gating = tacinsert_reward.get("phase_gating", {})
        if (
            phase_gating.get("milestone_gate_mode") != "threshold"
            or not math.isclose(
                float(phase_gating.get("milestone_threshold_deg", 0.0)),
                math.degrees(0.05),
                rel_tol=0.0,
                abs_tol=1.0e-9,
            )
        ):
            return None
        previous_phase = previous["environment"]["reward"]["tacinsert"][
            "phase_gating"
        ]
        previous_phase["milestone_gate_mode"] = "asset_tolerance"
        previous_phase["milestone_threshold_deg"] = 3.0
    return resume_compatibility_fingerprint(
        previous,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )


def _resume_fingerprint_candidates(
    config: dict,
    *,
    world_size: int,
    source_total_timesteps: int,
    _expand_teacher_variant: bool = True,
    _expand_hole_noise_variant: bool = True,
) -> tuple[str, ...]:
    """Return strict resume identities plus documented Sim2Real migrations.

    The first 30M launch used a -0.15 axial-bias reset at the 5M boundary.
    Pre-boundary checkpoints have not applied that event, so changing the
    event to preserve their learned axial mean is checkpoint-state compatible.
    A checkpoint saved before the 5M exploration boundary may also migrate the
    boundary learning rate and scheduler switch: neither has affected its
    persisted optimizer or policy state yet. No other environment, optimizer,
    allocation or policy field is relaxed.
    """
    # Runnable Sim2Real profiles may be configured as a warm-start launch.
    # Resume compatibility describes an already-created checkpoint instead,
    # so remove the mutually-exclusive launch source before validating the
    # strict identity and its documented migrations.  These run-only fields
    # are not part of the policy/environment compatibility contract.
    config = copy.deepcopy(config)
    run = config.get("run", {})
    run["warm_start_checkpoint"] = None
    run["warm_start_transition_timesteps"] = None
    run["warm_start_reset_contact_residual_output"] = False
    candidates = [
        resume_compatibility_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    ]
    if bool(
        config.get("environment", {})
        .get("sim2real", {})
        .get("reward", {})
        .get("direct_tacinsert_mode", False)
    ):
        # The direct PPO task has no staged adapter/teacher optimizer state to
        # migrate. Resume only the exact policy, optimizer, allocation and DR
        # contract instead of admitting the historical experimental variants.
        fine_xy_migration = _direct_fine_xy_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
        if fine_xy_migration is not None:
            candidates.append(fine_xy_migration)
        fixed_impedance_migration = _direct_fixed_impedance_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
        if fixed_impedance_migration is not None:
            candidates.append(fixed_impedance_migration)
        milestone_success_migration = (
            _direct_milestone_success_resume_fingerprint(
                config,
                world_size=world_size,
                source_total_timesteps=source_total_timesteps,
            )
        )
        if milestone_success_migration is not None:
            candidates.append(milestone_success_migration)
        tacinsert_dynamics_migration = (
            _direct_tacinsert_dynamics_resume_fingerprint(
                config,
                world_size=world_size,
                source_total_timesteps=source_total_timesteps,
            )
        )
        if tacinsert_dynamics_migration is not None:
            candidates.append(tacinsert_dynamics_migration)
        return tuple(candidates)
    teacher = config.get("training", {}).get("contact_teacher", {})
    if _expand_teacher_variant and isinstance(teacher.get("enabled"), bool):
        # Toggling an auxiliary training-only loss does not change the
        # actor/critic tensors, optimizer layout, observations, or rollout
        # dynamics. Reuse every otherwise-strict schema migration in either
        # direction so a checkpoint can enter or leave a controlled teacher
        # A/B without weakening any environment compatibility check.
        alternate_config = copy.deepcopy(config)
        alternate_config["training"]["contact_teacher"]["enabled"] = not bool(
            teacher["enabled"]
        )
        candidates.extend(
            _resume_fingerprint_candidates(
                alternate_config,
                world_size=world_size,
                source_total_timesteps=source_total_timesteps,
                _expand_teacher_variant=False,
                _expand_hole_noise_variant=_expand_hole_noise_variant,
            )
        )
    socket_noise = config.get("environment", {}).get(
        "observation_noise", {}
    ).get("socket_position", {})
    if (
        _expand_hole_noise_variant
        and socket_noise.get("episode_bias_std") == [0.004, 0.004, 0.0]
    ):
        legacy_noise_config = copy.deepcopy(config)
        legacy_noise_config["environment"]["observation_noise"][
            "socket_position"
        ]["episode_bias_std"] = [0.001, 0.001, 0.0]
        candidates.extend(
            _resume_fingerprint_candidates(
                legacy_noise_config,
                world_size=world_size,
                source_total_timesteps=source_total_timesteps,
                _expand_teacher_variant=_expand_teacher_variant,
                _expand_hole_noise_variant=False,
            )
        )
    mastery_migration = _mastery_curriculum_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if mastery_migration is not None:
        candidates.append(mastery_migration)
    hold_progress_migration = _hold_progress_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if hold_progress_migration is not None:
        candidates.append(hold_progress_migration)
    settling_migration = _settling_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if settling_migration is not None:
        candidates.append(settling_migration)
    contact_guidance_migration = _contact_guidance_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if contact_guidance_migration is not None:
        candidates.append(contact_guidance_migration)
    contact_teacher_migration = _contact_teacher_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if contact_teacher_migration is not None:
        candidates.append(contact_teacher_migration)
    contact_search_migration = _contact_search_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if contact_search_migration is not None:
        candidates.append(contact_search_migration)
    capture_hold_migration = _capture_hold_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if capture_hold_migration is not None:
        candidates.append(capture_hold_migration)
    first_contact_migration = _first_contact_teacher_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if first_contact_migration is not None:
        candidates.append(first_contact_migration)
    first_contact_memory_migration = _first_contact_memory_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if first_contact_memory_migration is not None:
        candidates.append(first_contact_memory_migration)
    contact_memory_strength_migration = (
        _contact_memory_strength_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if contact_memory_strength_migration is not None:
        candidates.append(contact_memory_strength_migration)
    strong_search_teacher_migration = (
        _strong_search_teacher_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if strong_search_teacher_migration is not None:
        candidates.append(strong_search_teacher_migration)
    direct_contact_teacher_migration = (
        _direct_contact_teacher_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if direct_contact_teacher_migration is not None:
        candidates.append(direct_contact_teacher_migration)
    direct_contact_memory_migration = (
        _direct_contact_memory_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if direct_contact_memory_migration is not None:
        candidates.append(direct_contact_memory_migration)
    circle_selective_teacher_migration = (
        _circle_selective_contact_teacher_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_selective_teacher_migration is not None:
        candidates.append(circle_selective_teacher_migration)
    neutral_teacher_migration = _neutral_contact_teacher_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if neutral_teacher_migration is not None:
        candidates.append(neutral_teacher_migration)
    neutral_orientation_migration = (
        _neutral_orientation_teacher_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if neutral_orientation_migration is not None:
        candidates.append(neutral_orientation_migration)
    circle_contact_orientation_migration = (
        _circle_contact_orientation_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_contact_orientation_migration is not None:
        candidates.append(circle_contact_orientation_migration)
    active_orientation_migration = (
        _active_orientation_teacher_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if active_orientation_migration is not None:
        candidates.append(active_orientation_migration)
    axial_recovery_migration = _axial_recovery_teacher_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if axial_recovery_migration is not None:
        candidates.append(axial_recovery_migration)
    circle_nominal_anchor_migration = (
        _circle_nominal_anchor_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_nominal_anchor_migration is not None:
        candidates.append(circle_nominal_anchor_migration)
    circle_nominal_retention_migration = (
        _circle_nominal_retention_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_nominal_retention_migration is not None:
        candidates.append(circle_nominal_retention_migration)
    teacher_target_migration = _contact_teacher_target_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if teacher_target_migration is not None:
        candidates.append(teacher_target_migration)
    circle_observable_guidance_migration = (
        _circle_observable_contact_guidance_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_observable_guidance_migration is not None:
        candidates.append(circle_observable_guidance_migration)
    circle_safe_exploration_migration = (
        _circle_safe_exploration_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_safe_exploration_migration is not None:
        candidates.append(circle_safe_exploration_migration)
    circle_frozen_adapter_migration = _circle_frozen_adapter_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if circle_frozen_adapter_migration is not None:
        candidates.append(circle_frozen_adapter_migration)
    circle_teacher_recovery_migration = (
        _circle_teacher_recovery_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_teacher_recovery_migration is not None:
        candidates.append(circle_teacher_recovery_migration)
    circle_nominal_ladder_migration = (
        _circle_nominal_ladder_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_nominal_ladder_migration is not None:
        candidates.append(circle_nominal_ladder_migration)
    square_safe_consolidation_migration = (
        _square_safe_consolidation_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if square_safe_consolidation_migration is not None:
        candidates.append(square_safe_consolidation_migration)
    square_additive_std_ramp_migration = (
        _square_additive_std_ramp_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if square_additive_std_ramp_migration is not None:
        candidates.append(square_additive_std_ramp_migration)
    circle_observable_spiral_migration = (
        _circle_observable_spiral_resume_fingerprint(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    if circle_observable_spiral_migration is not None:
        candidates.append(circle_observable_spiral_migration)
    circle_legacy_20m_migration = _circle_legacy_20m_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if circle_legacy_20m_migration is not None:
        candidates.append(circle_legacy_20m_migration)
    aligned_descent_migration = _aligned_contact_descent_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if aligned_descent_migration is not None:
        candidates.append(aligned_descent_migration)
    candidates.extend(
        _orientation_guidance_resume_fingerprints(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    search_adapter_migration = _contact_search_adapter_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if search_adapter_migration is not None:
        candidates.append(search_adapter_migration)
    contact_supervision_migration = _pre_contact_supervision_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if contact_supervision_migration is not None:
        candidates.append(contact_supervision_migration)
    hole_noise_migration = _tacinsert_hole_noise_resume_fingerprint(
        config,
        world_size=world_size,
        source_total_timesteps=source_total_timesteps,
    )
    if hole_noise_migration is not None:
        candidates.append(hole_noise_migration)
    candidates.extend(
        _pre_consolidation_resume_fingerprints(
            config,
            world_size=world_size,
            source_total_timesteps=source_total_timesteps,
        )
    )
    environment = config.get("environment", {})
    sim2real = environment.get("sim2real", {})
    exploration = sim2real.get("exploration", {})
    runtime = task_config(config, runtime_context=True)["environment"].get(
        "sim2real", {}
    ).get("_runtime", {})
    resume_transition = int(runtime.get("resume_transition", 0))
    boundary = int(sim2real.get("curriculum", {}).get(
        "transition_boundaries", [0]
    )[0])
    if (
        environment.get("task_id") == "sim2real_insert"
        and exploration.get("additive_stage_action_mean_z") is None
        and resume_transition <= boundary
    ):
        legacy = copy.deepcopy(config)
        legacy["environment"]["sim2real"]["exploration"][
            "additive_stage_action_mean_z"
        ] = -0.15
        legacy_exploration = legacy["environment"]["sim2real"]["exploration"]
        legacy_exploration["additive_stage_action_std"] = 0.012
        legacy_exploration.pop("additive_stage_learning_rate", None)
        legacy_curriculum = legacy["environment"]["sim2real"]["curriculum"]
        legacy_curriculum.pop("easy_anchor_fraction_start", None)
        legacy_curriculum.pop("easy_anchor_fraction_end", None)
        legacy_curriculum.pop("frontier_fraction", None)
        legacy_curriculum.pop("ladder_power_start", None)
        legacy_curriculum.pop("ladder_power_end", None)
        candidates.append(
            resume_compatibility_fingerprint(
                legacy,
                world_size=world_size,
                source_total_timesteps=source_total_timesteps,
            )
        )
    if (
        environment.get("task_id") == "sim2real_insert"
        and resume_transition <= boundary
    ):
        pre_boundary_optimizer = copy.deepcopy(config)
        pre_boundary_exploration = pre_boundary_optimizer["environment"][
            "sim2real"
        ]["exploration"]
        pre_boundary_exploration["additive_stage_learning_rate"] = 5.0e-6
        pre_boundary_exploration["adaptive_learning_rate_enabled"] = False
        candidates.append(
            resume_compatibility_fingerprint(
                pre_boundary_optimizer,
                world_size=world_size,
                source_total_timesteps=source_total_timesteps,
            )
        )
    additive_std = exploration.get("additive_stage_action_std")
    if (
        environment.get("task_id") == "sim2real_insert"
        and isinstance(additive_std, list)
        and len(additive_std) == 6
        and resume_transition >= boundary
    ):
        # The first additive-DR attempt used scalar 0.02 exploration. It
        # preserved nominal behavior but only solved the nominal-anchor share
        # once pose bias exceeded the clearance. Allow its post-boundary
        # checkpoint to migrate to the task-local planar/yaw search vector;
        # every observation, reward, physics and allocation field stays strict.
        scalar_exploration = copy.deepcopy(config)
        scalar_exploration["environment"]["sim2real"]["exploration"][
            "additive_stage_action_std"
        ] = 0.02
        candidates.append(
            resume_compatibility_fingerprint(
                scalar_exploration,
                world_size=world_size,
                source_total_timesteps=source_total_timesteps,
            )
        )
    return tuple(candidates)


def _sim2real_policy_transfer_contract(
    config: dict,
    *,
    world_size: int,
) -> dict:
    """Return the structural contract for a task-local Sim2Real warm start."""
    plan = derive_training_plan(config, world_size=world_size)
    task = task_config(config)
    environment = task["environment"]
    if environment.get("task_id") != "sim2real_insert":
        raise ValueError("Sim2Real transfer contract requires sim2real_insert")
    agent = task_calibrated_agent_contract(
        plan,
        recipe=training_recipe(config),
        init_std=initial_action_std(config),
    )
    actor_contract = copy.deepcopy(agent["actor"])
    # Warm starts explicitly reset the state-independent distribution, so its
    # scalar initializer is training state rather than network structure.
    actor_contract["distribution"].pop("init_std")
    sim2real = environment["sim2real"]
    return {
        "task_id": environment["task_id"],
        "asset_id": environment["asset_id"],
        "contract_version": task["contract_version"],
        "contract_id": sim2real["contract_id"],
        "shape": sim2real["shape"],
        "position_action_threshold_m": environment[
            "position_action_threshold_m"
        ],
        "actor": actor_contract,
        "critic": agent["critic"],
        "normalization": agent["normalization"],
    }


def _sim2real_policy_transfer_compatible(
    source: dict,
    target: dict,
    *,
    world_size: int,
) -> bool:
    """Allow only a structurally identical Sim2Real policy transfer."""
    source_environment = source.get("environment", {})
    target_environment = target.get("environment", {})
    if (
        source_environment.get("task_id") != "sim2real_insert"
        or target_environment.get("task_id") != "sim2real_insert"
    ):
        return False
    return _sim2real_policy_transfer_contract(
        source, world_size=world_size
    ) == _sim2real_policy_transfer_contract(target, world_size=world_size)


def _training_log_dir(log_root: Path) -> Path:
    """Return the run root for Hydra-backed or unified-CLI launches."""
    log_root = log_root.expanduser().resolve()
    try:
        hydra_config = HydraConfig.get()
    except ValueError:
        log_root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for suffix in ("", *(f"_{index:02d}" for index in range(1, 100))):
            output_dir = log_root / f"{timestamp}{suffix}"
            try:
                output_dir.mkdir(exist_ok=False)
            except FileExistsError:
                continue
            return output_dir
        raise RuntimeError(f"Could not allocate a unique run directory in {log_root}")

    output_dir = Path(hydra_config.runtime.output_dir).expanduser().resolve()
    if output_dir.parent != log_root:
        raise ValueError(
            "Hydra output directory must be a direct child of the configured "
            f"experiment log root: output={output_dir}, root={log_root}"
        )
    hydra_metadata = output_dir / ".hydra"
    if not hydra_metadata.is_dir():
        raise FileNotFoundError(
            f"Hydra metadata directory is missing from the run: {hydra_metadata}"
        )
    return output_dir


def _launch_training(
    *,
    config: dict,
    task_id: str,
    args: TrainConfig,
    max_iterations: int,
    selected_gpus: list[int] | None,
    num_gpus: int,
) -> None:
    """Use MJLab's stock worker with process-local custom task registration."""
    log_root = (Path(args.log_root) / args.agent.experiment_name).resolve()
    log_dir = _training_log_dir(log_root)
    _configure_run_logging(log_dir)
    resume_checkpoint = config["run"].get("resume_checkpoint")
    warm_start_checkpoint = config["run"].get("warm_start_checkpoint")
    if resume_checkpoint:
        checkpoint = Path(str(resume_checkpoint)).expanduser().resolve()
        source_run_dir = run_dir_from_checkpoint(checkpoint)
        write_run_manifest(
            source_run_dir,
            config,
            backend=BackendId.MJLAB,
            resume=True,
        )
        metadata_path = source_run_dir / "run_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint is missing source metadata: {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        source_total_timesteps = int(metadata["target_timesteps"])
        requested_total_timesteps = int(config["training"]["total_timesteps"])
        if requested_total_timesteps < source_total_timesteps:
            raise ValueError(
                "Resume training.total_timesteps cannot be lower than the "
                "source run target"
            )
        expected = _resume_fingerprint_candidates(
            config,
            world_size=num_gpus,
            source_total_timesteps=source_total_timesteps,
        )
        if metadata.get("config_fingerprint") not in expected:
            raise ValueError(
                "Resume checkpoint does not match the MJLab task contract, "
                "total environment allocation, or GPU world size"
            )
    elif warm_start_checkpoint:
        checkpoint = Path(str(warm_start_checkpoint)).expanduser().resolve()
        source_run_dir = run_dir_from_checkpoint(checkpoint)
        observation_migration = config["run"].get(
            "warm_start_observation_migration"
        )
        source_config = load_run_config(
            source_run_dir,
            allow_sim2real_wrench_frame_migration=(
                observation_migration == "base_to_tcp_local_wrench_v1"
            ),
        )
        source_fingerprint = warm_start_fingerprint(
            source_config, world_size=num_gpus
        )
        expected = warm_start_fingerprint(config, world_size=num_gpus)
        if source_fingerprint != expected and not _sim2real_policy_transfer_compatible(
            source_config,
            config,
            world_size=num_gpus,
        ):
            raise ValueError(
                "Warm-start checkpoint does not match the MJLab task, "
                "observation/action contract, or policy architecture"
            )
    write_run_manifest(
        log_dir,
        config,
        backend=BackendId.MJLAB,
        resume=False,
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        "" if selected_gpus is None else ",".join(map(str, selected_gpus))
    )
    if num_gpus <= 1:
        run_registered_training(
            config,
            task_id,
            args,
            log_dir,
            max_iterations,
            num_gpus,
        )
        return

    import torchrunx

    os.environ.setdefault("TORCHRUNX_LOG_DIR", str(log_dir / "torchrunx"))
    console.print(f"Launching training with {num_gpus} GPUs", style="info")
    torchrunx.Launcher(
        hostnames=["localhost"],
        workers_per_host=num_gpus,
        backend=None,
        copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY
        + (
            "MUJOCO*",
            "WANDB*",
            "XDG_CACHE_HOME",
            "TMPDIR",
            "TEMP",
            "TMP",
        ),
    ).run(
        run_registered_training,
        config,
        task_id,
        args,
        log_dir,
        max_iterations,
        num_gpus,
    )


def train_from_config(source: DictConfig) -> None:
    configure_logging()
    config = resolved_config(source, mode="train")
    _require_sim2real_epa_horizon(config)
    _configure_logging(config)
    selected_gpus, num_gpus = select_gpus(config["runtime"]["gpu_ids"])
    plan = derive_training_plan(config, world_size=num_gpus)
    max_iterations = int(
        os.environ.get("FORCEBENCH_MAX_ITERATIONS", str(plan.max_iterations))
    )
    if max_iterations <= 0 or max_iterations > plan.max_iterations:
        raise ValueError(
            "FORCEBENCH_MAX_ITERATIONS must be in "
            f"[1, {plan.max_iterations}] for the selected GPU world"
        )
    _mark_resume_exploration_migration(config, world_size=num_gpus)
    console.print(
        "[ForceBench/MJLab] training plan "
        f"gpu_ids={list(config['runtime']['gpu_ids'])} "
        f"world_size={plan.world_size} "
        f"num_envs={plan.num_envs} "
        f"envs_per_gpu={plan.num_envs_per_gpu} "
        f"rollout={plan.num_steps_per_env} "
        f"global_batch={plan.global_batch_size} "
        f"effective_minibatch={plan.effective_minibatch_size} "
        f"mini_batches={plan.num_mini_batches} "
        f"epochs={plan.num_learning_epochs} "
        f"iterations={max_iterations} "
        f"scheduled_steps={max_iterations * plan.global_batch_size}"
    )
    task_id = register_task(
        config,
        world_size=num_gpus,
        max_iterations=max_iterations,
    )
    args = TrainConfig.from_task(task_id)
    agent = args.agent
    resume_checkpoint = config["run"].get("resume_checkpoint")
    warm_start_checkpoint = config["run"].get("warm_start_checkpoint")
    selected_checkpoint = resume_checkpoint or warm_start_checkpoint
    if selected_checkpoint:
        checkpoint = Path(str(selected_checkpoint)).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        agent.resume = False
    args = replace(
        args,
        log_root=str(config["run"]["log_root"]),
        gpu_ids=config["runtime"]["gpu_ids"],
        video=False,
    )
    _launch_training(
        config=config,
        task_id=task_id,
        args=args,
        max_iterations=max_iterations,
        selected_gpus=selected_gpus,
        num_gpus=num_gpus,
    )
