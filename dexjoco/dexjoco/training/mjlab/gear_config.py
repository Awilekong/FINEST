from __future__ import annotations

import copy

from dexjoco.training.mjlab.config import (
    _FROZEN_ENVIRONMENT_CONTRACT,
    TaskContract,
)

GEAR_TASK_ID = "Mjlab-Manipulation-GearAssembly-Panda"
GEAR_CONTRACT_VERSION = "gear_assembly_single_mjlab_v2"
GEAR_WANDB_PROJECT = "insertjoco-gear-assembly"
GEAR_WANDB_TAGS = (
    "gear_assembly_single",
    "mjlab",
    "rsl_rl",
    "gpu_native_ppo",
)


def _gear_frozen_environment() -> dict:
    """Gear frozen contract = insert's, with the held-object mass unset.

    The pre-grasped gear pipeline reuses insert's reward, controller,
    observation-noise, and reset-randomization schema unchanged (the gear
    scene mirrors insert's measurement geometry on purpose). The only physical
    difference is the held object: the medium gear is far lighter than the
    insert peg, so ``held_peg_mass`` is set to None here, which tells
    SingleArmInsertState to use the gear body's own XML mass/inertia instead
    of overriding it with the insert peg's 0.064125 kg.
    """
    contract = copy.deepcopy(_FROZEN_ENVIRONMENT_CONTRACT)
    contract["held_peg_mass"] = None
    # The gear is gripped by friction on its raised hub cylinder (OD ~30 mm),
    # not by a weld. The gripper drives toward this commanded width every step;
    # since the (now stiff) collar stops the fingers at ~30 mm, the commanded
    # width only sets the clamp force: force = stiffness * (actual - commanded)
    # per finger, capped at gripper_force_limit. 0.016 leaves ~7 mm of position
    # error -> the 40 N force limit saturates, giving the strongest allowed
    # clamp (the earlier 0.020 + soft collar contact equilibrated at only
    # ~16 N, and the gear crept down / slid up / flipped in the grip).
    contract["gripper_hold_width"] = 0.016
    # Keep the shared wrist-force safety penalty enabled. Reset-time wrench
    # tare removes the steady grasp baseline, so this limits contact-force
    # excursions during manipulation without penalizing a stable clamp.
    # Keep the insert reward's coarse z gate modest for approach.  GearAssemblyState
    # replaces its final descent gate with a gear-only sub-millimetre condition:
    # a 10 mm bore over a 9 mm shaft has only 0.5 mm radial clearance, so the
    # insert task's generic 2.5 mm milestone lets the policy farm engagement
    # reward while physically unable to enter the shaft.
    contract["reward"]["tacinsert"]["z_gate_sharpness"] = 20.0
    # This threshold is used by engage and success milestones.  It is task-local
    # and intentionally looser than the 0.5 mm ideal clearance for numerical
    # tolerance, but strict enough that "engaged" means insertion is feasible.
    contract["reward"]["tacinsert"]["milestone_xy_threshold_m"] = 0.00075
    return contract


GEAR_CONTRACT = TaskContract(
    task_id=GEAR_TASK_ID,
    contract_version=GEAR_CONTRACT_VERSION,
    wandb_project=GEAR_WANDB_PROJECT,
    wandb_tags=GEAR_WANDB_TAGS,
    frozen_environment=_gear_frozen_environment(),
    eval_script="scripts/eval_gear_assembly_mjlab.py",
    render_script="scripts/render_gear_assembly_mjlab.py",
)
