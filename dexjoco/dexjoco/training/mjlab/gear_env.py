from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping

import mujoco

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

from dexjoco.training.mjlab.env import (
    REWARD_COMPONENT_KEYS,
    SingleArmInsertActionCfg,
    actor_observation,
    critic_observation,
    invalid_metric,
    invalid_physics,
    peer_invalid_time_out,
    reset_single_arm_insert,
    reward_component_metric,
    success_metric,
    synchronized_time_out,
    task_reward,
    wrist_force_metric,
)
from dexjoco.training.mjlab.gear_state import GearAssemblyState

# Everything below reuses the insert task's manager wiring unchanged
# (actor_observation/critic_observation/task_reward/invalid_physics/...,
# ForceBenchManagerBasedRlEnv, REWARD_COMPONENT_KEYS/INVALID_REASON_METRIC_KEYS):
# GearAssemblyState inherits observation and invalid-physics logic from
# SingleArmInsertState.  Its reward reshapes the gear-only XY/descent terms and
# adds mesh-depth and aerial-yaw terms, registered below without changing the
# shared insert task's metric set.

_XML_PATH = (
    Path(__file__).resolve().parents[2]
    / "sim"
    / "envs"
    / "xmls"
    / "arena_insertjoco_single_gear.xml"
)


_MOUNTED_GEARS = ("small_gear", "large_gear")
_BASE_BODY = "industreal_tray_insert_round_peg_8mm"
_ALIGNMENT_MARKERS = (
    ("gear_alignment_held_marker", "gear_alignment_held_marker_geom", "0.0 1.0 1.0 1"),
    ("gear_alignment_shaft_marker", "gear_alignment_shaft_marker_geom", "1.0 0.05 0.45 1"),
)


def _reparent_gears_under_base(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Nest small_gear / large_gear under the base body in the kinematic tree.

    In the arena XML the two mounted gears are worldbody children at absolute
    positions, independent of the base. The gear task makes the base a mocap
    body and randomizes its pose every reset (xy, table height, yaw); if the
    gears stay world-anchored the base plate slides / lifts / spins out from
    under them. Making them children of the base means the base's per-env mocap
    pose carries them rigidly, while their hinge joints still let them spin and
    mesh (verified: a mocap body may have hinge-jointed children). This is done
    here, on the MJLab spec only, so the shared arena XML (and the CPU env,
    which never randomizes the base) is untouched.

    MJLab/MuJoCo 3.10 has no in-place reparent API, so flatten the spec to XML,
    move the two gear subtrees under the base element (rewriting their pos to be
    base-relative), and rebuild. The flattened XML uses asset paths relative to
    the arena dir, so pin the compiler asset dirs to it before reloading.
    """
    root = ET.fromstring(spec.to_xml())
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    for attr in ("meshdir", "texturedir", "assetdir"):
        compiler.set(attr, str(_XML_PATH.parent))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("gear arena XML has no <worldbody>")

    def _find_body(parent: ET.Element, name: str) -> ET.Element | None:
        return next(
            (b for b in parent.findall("body") if b.get("name") == name), None
        )

    base = _find_body(worldbody, _BASE_BODY)
    if base is None:
        raise RuntimeError(f"gear arena XML has no base body {_BASE_BODY!r}")
    base_pos = [float(v) for v in (base.get("pos") or "0 0 0").split()]

    for gear_name in _MOUNTED_GEARS:
        gear = _find_body(worldbody, gear_name)
        if gear is None:  # already nested (idempotent) or renamed
            continue
        gear_pos = [float(v) for v in (gear.get("pos") or "0 0 0").split()]
        rel = [g - b for g, b in zip(gear_pos, base_pos)]
        gear.set("pos", " ".join(f"{v:.6g}" for v in rel))
        worldbody.remove(gear)
        base.append(gear)

    # Render-only XY alignment aid.  GearAssemblyState moves these two mocap
    # markers onto one horizontal display plane every step: cyan is the held
    # gear centre and magenta is the shaft centre.  The markers contain only
    # non-colliding visual geoms, so they cannot affect contact or physics.
    for body_name, geom_name, rgba in _ALIGNMENT_MARKERS:
        if _find_body(worldbody, body_name) is not None:
            continue
        marker = ET.SubElement(
            worldbody,
            "body",
            {"name": body_name, "mocap": "true", "pos": "0 0 1"},
        )
        ET.SubElement(
            marker,
            "geom",
            {
                "name": geom_name,
                "type": "sphere",
                "size": "0.0035",
                "contype": "0",
                "conaffinity": "0",
                "rgba": rgba,
            },
        )

    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def _gear_task_spec() -> mujoco.MjSpec:
    spec = _reparent_gears_under_base(mujoco.MjSpec.from_file(str(_XML_PATH)))
    # Same MuJoCo Warp caveats as the insert task (see env.py::_task_spec):
    # fixed-base kinematic props must be mocap bodies so per-world randomized
    # poses reach GPU collision geometry, and the CPU XML's noslip pass isn't
    # implemented on Warp.
    for body_name in ("industreal_tray_insert_round_peg_8mm", "table"):
        spec.body(body_name).mocap = True
    spec.option.noslip_iterations = 0
    spec.option.noslip_tolerance = 1.0e-6
    # Grasp: the medium gear is gripped by friction on its raised hub cylinder
    # (see GearAssemblyState), like the insert task grips its peg -- no weld and
    # no finger<->gear collision exclude. The rigid weld was removed because it
    # locked the gear's orientation to the hand, so a tilted approach jammed the
    # gear and the solver forced it through the geometry. With a friction grip
    # the gear can pivot a little and self-align on the shaft. This relies on the
    # collision teeth being confined to the lower band (gen_gear_collision.py) so
    # the fingers can reach the hub without hitting phantom full-height teeth.
    # MJLab's Entity sources its initial joint state from a keyframe when the
    # env cfg passes joint_pos=None (as the insert task does). The insert arena
    # ships a "home" keyframe inline; the gear arena XML does not, so add one
    # from the model's default pose. This is only the transient state at
    # construction -- GearAssemblyState.reset() overrides the arm home, gripper
    # width, and gear pose on every episode -- so the exact values here don't
    # affect training, they just satisfy MJLab's keyframe requirement.
    if not spec.keys:
        qpos0 = spec.compile().qpos0.copy()
        key = spec.add_key()
        key.name = "home"
        key.qpos = qpos0.tolist()
    return spec


def make_gear_assembly_env_cfg(
    config: Mapping[str, Any],
    *,
    num_envs: int,
    seed: int,
) -> ManagerBasedRlEnvCfg:
    """Build the MJLab gear-assembly environment, reusing the insert task's
    reward/observation/termination wiring against the gear scene and state.
    """
    actor_group = ObservationGroupCfg(
        {"policy": ObservationTermCfg(func=actor_observation)},
        enable_corruption=False,
    )
    critic_group = ObservationGroupCfg(
        {"state": ObservationTermCfg(func=critic_observation)},
        enable_corruption=False,
    )
    return ManagerBasedRlEnvCfg(
        decimation=10,
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=2.0,
            entities={
                "task": EntityCfg(
                    spec_fn=_gear_task_spec,
                    # Same Panda base transform as the insert arena (both
                    # arenas include the identical panda-hand XML).
                    init_state=EntityCfg.InitialStateCfg(
                        pos=(-0.8, 0.0, 0.924),
                        joint_pos=None,
                    ),
                )
            },
        ),
        observations={"actor": actor_group, "critic": critic_group},
        actions={
            "cartesian_delta": SingleArmInsertActionCfg(
                entity_name="task",
                task_config=config,
                state_cls=GearAssemblyState,
            )
        },
        events={
            "reset_task": EventTermCfg(func=reset_single_arm_insert, mode="reset")
        },
        rewards={"task": RewardTermCfg(func=task_reward, weight=1.0)},
        terminations={
            "invalid_physics": TerminationTermCfg(
                func=invalid_physics,
                time_out=False,
            ),
            "peer_invalid_time_out": TerminationTermCfg(
                func=peer_invalid_time_out,
                time_out=True,
            ),
            "time_out": TerminationTermCfg(
                func=synchronized_time_out,
                time_out=True,
            ),
        },
        metrics={
            "success": MetricsTermCfg(func=success_metric),
            "wrist_force": MetricsTermCfg(func=wrist_force_metric),
            "invalid_physics": MetricsTermCfg(func=invalid_metric),
            **{
                key: MetricsTermCfg(
                    func=reward_component_metric,
                    params={"key": key},
                )
                for key in REWARD_COMPONENT_KEYS
            },
            # Gear-only reward terms; logging them separately verifies strict
            # descent and that yaw is reserved for the mesh band.
            **{
                key: MetricsTermCfg(
                    func=reward_component_metric,
                    params={"key": key},
                )
                for key in (
                    "reward_mesh_progress",
                    "reward_strict_descent",
                    "reward_aerial_yaw",
                )
            },
        },
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            distance=1.5,
            elevation=-20.0,
            azimuth=135.0,
        ),
        sim=SimulationCfg(
            # The gear "peg" alone carries ~64 mesh collision geoms (tooth +
            # hub decomposition) versus the insert peg's single collision
            # proxy, plus two additional decorative gear bodies with their
            # own mesh collision. These limits are a first guess, not yet
            # validated on hardware -- expect to raise them (or reduce
            # num_envs) once a real GPU smoke test is run.
            nconmax=2048,
            njmax=8192,
            mujoco=MujocoCfg(
                timestep=0.002,
                integrator="euler",
                # Elliptic friction cone + high impratio (vs the insert task's
                # pyramidal/1.0): the friction grip on the gear's hub collar is
                # a *sustained* frictional hold, and the pyramidal cone's
                # linearized friction lets the held gear creep down ~0.5 mm/s
                # and slide up through the fingers under insertion load no
                # matter how high the friction coefficient is (noslip, the CPU
                # env's fix, is not implemented on Warp). The elliptic cone
                # enforces the friction limit accurately; impratio=10 stiffens
                # the frictional constraints so the grip transmits the descent
                # push instead of creeping.
                impratio=10.0,
                cone="elliptic",
                jacobian="auto",
                solver="newton",
                iterations=100,
                tolerance=1.0e-8,
                ls_iterations=50,
                ls_tolerance=0.01,
                ccd_iterations=50,
            ),
        ),
        episode_length_s=10.0,
        is_finite_horizon=False,
        auto_reset=True,
        scale_rewards_by_dt=False,
        seed=seed,
    )
