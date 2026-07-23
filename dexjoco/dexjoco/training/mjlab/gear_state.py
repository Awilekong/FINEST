from __future__ import annotations

import math
from typing import Any, Mapping

import mujoco
import torch

from dexjoco.training.mjlab.state import SingleArmInsertState

# Grasp point on the medium gear, in its own body frame: on the raised hub
# collar (z -2.5..+12.5 mm), where the parallel gripper closes for a friction
# grip. +8 mm (not the CPU env's +12 mm collar-top value) so the 17 mm-tall
# fingertip pad overlaps the collar over ~12.5 mm instead of 9 mm -- more
# contact patch against pivoting/slipping -- while the finger collision
# geometry (which extends 9.2 mm below the pinch site) still clears the tooth
# band that starts at -2.5 mm.
_GEAR_GRASP_LOCAL = (0.0, 0.0, 0.008)

# Gear-specific final-alignment parameters.  The 10 mm bore around the 9 mm
# shaft has 0.5 mm radial clearance.  A 0.75 mm gate retains numerical
# tolerance but prevents the 2.5--5 mm insert-task milestones from rewarding
# an infeasible descent beside the shaft.
_SHAFT_XY_GATE = 0.00075
_FINE_XY_COEF = (1200.0, 2.0)
# A wider, task-local gate keeps the descent signal alive through first shaft
# contact.  The mesh and success gates below remain at _SHAFT_XY_GATE, so this
# does not credit an infeasible final insertion.
_DESCENT_GATE_SIGMA = 0.0025

# Once the bore is centered over the shaft and in the engagement band, reward
# depth so the policy works through the gear mesh.  The tight XY gate ensures
# this cannot be farmed by pressing beside the shaft.
_MESH_XY_GATE = _SHAFT_XY_GATE
_MESH_Z_GATE = 0.012    # only within 12 mm of the seat (the mesh/engage band)
_MESH_SCALE = 80.0      # depth (<= _MESH_Z_GATE) * scale -> up to ~1.0
# The gear insert tip is 12 mm below the body origin and the shaft top is 7 mm
# above the socket reference.  z=19 mm is therefore first shaft contact;
# start tightening XY only from there instead of 6 mm in free space.
_DESCENT_APPROACH_Z_GATE = 0.019
_AERIAL_YAW_Z_GATE = _MESH_Z_GATE
_AERIAL_YAW_SCALE = 0.10
_SHAFT_CONTACT_Z = _DESCENT_APPROACH_Z_GATE
_ALIGNMENT_MARKER_HEIGHT_M = 0.025
_HELD_ALIGNMENT_MARKER = "gear_alignment_held_marker"
_SHAFT_ALIGNMENT_MARKER = "gear_alignment_shaft_marker"


_EVALUATION_DIAGNOSTIC_KEYS = (
    "gear_shaft_zone_fraction",
    "gear_shaft_zone_root_xy_m",
    "gear_shaft_zone_tip_z_m",
    "gear_shaft_zone_wrist_force_n",
    "gear_shaft_zone_neighbor_contact_fraction",
    "gear_shaft_zone_neighbor_penetration_m",
    "gear_shaft_zone_peg_tilt_deg",
    "gear_shaft_zone_yaw_action_abs",
)


class GearAssemblyState(SingleArmInsertState):
    """Batched gear-assembly task state.

    The gear scene (arena_insertjoco_single_gear.xml) reuses the insert task's
    peg/socket body and site names, so index resolution, reward, observation,
    and invalid-physics checks carry over from SingleArmInsertState unchanged.

    Task-specific differences:

    * Grasp -- the medium gear is gripped by **friction on its raised hub
      cylinder** (grasp point above), not with a rigid weld. The gripper closes
      on the ~30 mm hub (gripper_hold_width in the gear contract); the collision
      teeth are confined to the lower band (gen_gear_collision.py) so they no
      longer block the fingers. A friction grip lets the gear pivot slightly and
      self-align onto the shaft instead of jamming/penetrating when the approach
      is tilted. The base class's grasp+settle closes the gripper on the peg, so
      no override is needed for the grasp itself.

    * Reward reference -- the base-plate origin is ~20 mm from the center shaft,
      so the xy/z/keypoint/success metrics are scored against the socket site
      (see _socket_ref_pos).

    * Neighbour-phase curriculum -- each reset randomizes the small/large gears'
      starting tooth angle, so the medium gear sometimes finds them pre-aligned
      and sometimes must wiggle to mesh (see reset).

    * Gated mesh-progress reward -- see reward and the _MESH_* constants above.

    small_gear / large_gear ride with the base automatically: gear_env reparents
    them under the (mocap) base body, so the base's per-env randomized pose
    carries them while their hinge joints still spin and mesh.
    """

    def __init__(self, env: Any, config: Mapping[str, Any]):
        super().__init__(env, config)
        self.peg_grasp_local = torch.tensor(
            _GEAR_GRASP_LOCAL, device=self.device, dtype=torch.float32
        )
        # qpos addresses of the free-spinning neighbour gears, for the phase
        # curriculum in reset().
        self._neighbor_hinge_qadr = [
            int(self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, name)])
            for name in ("small_gear_hinge", "large_gear_hinge")
        ]
        neighbor_body_ids = {
            self._id(mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("small_gear", "large_gear")
        }
        self._neighbor_geom_mask = self._geom_mask_for_bodies(neighbor_body_ids)
        self._alignment_marker_mocap_ids = tuple(
            int(
                self.model.body_mocapid[
                    self._id(mujoco.mjtObj.mjOBJ_BODY, marker_name)
                ]
            )
            for marker_name in (_HELD_ALIGNMENT_MARKER, _SHAFT_ALIGNMENT_MARKER)
        )
        if min(self._alignment_marker_mocap_ids) < 0:
            raise RuntimeError("gear alignment markers must be mocap bodies")

    def _peg_profile_geom_ids(self) -> tuple[int, ...]:
        return ()

    def _socket_ref_pos(self) -> torch.Tensor:
        # The base-plate body origin sits ~20 mm from the center shaft where the
        # medium gear actually seats, so score the peg against the socket site
        # (on the base, so it tracks base randomization) instead. This puts the
        # xy/z metrics, keypoints, and success/engage milestones on the true
        # insertion target -- otherwise "success" (xy < 2.5 mm) is unreachable
        # and the gradient pulls the gear toward the large gear.
        return self.data.site_xpos[:, self.socket_site_id]

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        # Curriculum: randomize the neighbour gears' tooth phase. Meshing repeats
        # every tooth pitch, so [-pi, pi] covers all phases; the hinges are free,
        # so this only sets the starting angle. Sometimes the medium gear will
        # find them already aligned (easy mesh), sometimes it must wiggle.
        n = len(env_ids)
        for qadr in self._neighbor_hinge_qadr:
            self.data.qpos[env_ids, qadr] = (
                torch.rand(n, device=self.device) * 2.0 - 1.0
            ) * math.pi
        self.env.sim.forward()
        self._update_alignment_markers()
        self.env.sim.forward()

    def _update_alignment_markers(self) -> None:
        """Place held-centre and shaft-centre dots on one display plane.

        The common height is deliberately above the held gear.  Comparing the
        two visible dots therefore shows their XY projection directly, without
        one dot being hidden inside the shaft/gear collision geometry.
        """
        held_pos = self.data.xpos[:, self.peg_body_id]
        shaft_pos = self._socket_ref_pos()
        display_z = held_pos[:, 2] + _ALIGNMENT_MARKER_HEIGHT_M
        marker_positions = (
            torch.stack((held_pos[:, 0], held_pos[:, 1], display_z), dim=-1),
            torch.stack((shaft_pos[:, 0], shaft_pos[:, 1], display_z), dim=-1),
        )
        for mocap_id, position in zip(
            self._alignment_marker_mocap_ids, marker_positions, strict=True
        ):
            self.data.mocap_pos[:, mocap_id] = position

    def prepare_post_step(self) -> None:
        super().prepare_post_step()
        # Warp forwards the visual-only mocap bodies with the next sim step;
        # this avoids an extra per-step forward pass in training.
        self._update_alignment_markers()

    def _has_contact(
        self, first_geom_mask: torch.Tensor, second_geom_mask: torch.Tensor
    ) -> torch.Tensor:
        """Return one contact-present flag per world for a geom-mask pair."""
        contact = self.data.contact
        geom = contact.geom
        world = contact.worldid
        valid = (
            (contact.type > 0)
            & (world >= 0)
            & (world < self.num_envs)
            & (geom[:, 0] >= 0)
            & (geom[:, 1] >= 0)
        )
        safe_g0 = geom[:, 0].clamp(0, self.model.ngeom - 1)
        safe_g1 = geom[:, 1].clamp(0, self.model.ngeom - 1)
        pair = (
            first_geom_mask[safe_g0] & second_geom_mask[safe_g1]
        ) | (first_geom_mask[safe_g1] & second_geom_mask[safe_g0])
        values = (valid & pair).float()
        output = torch.zeros(self.num_envs, device=self.device)
        output.scatter_reduce_(
            0, world.clamp(0, self.num_envs - 1).long(), values, reduce="amax"
        )
        return output

    def evaluation_diagnostics(self) -> dict[str, torch.Tensor]:
        """Task-local, reward-free signals for diagnosing shaft-entry stalls.

        Every value except ``gear_shaft_zone_fraction`` is gated by the moment
        the gear insert tip first reaches the shaft top (root z < 19 mm).  The
        evaluator records the gated sums and the fraction separately, so their
        quotient is the conditional mean inside the contact zone.  None of
        these tensors feed observations, reward, termination, or reset.
        """
        self.prepare_post_step()
        root_xy, root_z = self.root_to_socket_metrics()
        _, tip_z = self.tip_to_socket_metrics()
        shaft_zone = (root_z < _SHAFT_CONTACT_Z).float()
        wrist_force = torch.linalg.vector_norm(
            self.processed_wrist_wrench[:, :3], dim=-1
        )
        neighbor_contact = self._has_contact(
            self._peg_geom_mask, self._neighbor_geom_mask
        )
        neighbor_penetration = self.max_penetration(
            self._peg_geom_mask, self._neighbor_geom_mask
        )
        values = {
            "gear_shaft_zone_fraction": shaft_zone,
            "gear_shaft_zone_root_xy_m": root_xy * shaft_zone,
            "gear_shaft_zone_tip_z_m": tip_z * shaft_zone,
            "gear_shaft_zone_wrist_force_n": wrist_force * shaft_zone,
            "gear_shaft_zone_neighbor_contact_fraction": neighbor_contact * shaft_zone,
            "gear_shaft_zone_neighbor_penetration_m": neighbor_penetration * shaft_zone,
            "gear_shaft_zone_peg_tilt_deg": self.peg_tilt_deg() * shaft_zone,
            "gear_shaft_zone_yaw_action_abs": self.actions[:, 5].abs() * shaft_zone,
        }
        if tuple(values) != _EVALUATION_DIAGNOSTIC_KEYS:
            raise RuntimeError("gear evaluation diagnostic key order changed")
        return values

    def reward(self) -> torch.Tensor:
        total = super().reward()
        xy, z = self.root_to_socket_metrics()
        reward_cfg = self.cfg["reward"]["tacinsert"]

        # Keep exactly one XY objective.  The inherited insert curve provides
        # useful centimetre-scale approach guidance but is almost flat between
        # 0.75 and 2.5 mm.  Split its fixed scale evenly between the inherited
        # coarse curve and a steeper curve, while retaining the single
        # ``reward_xy`` component and its original peak magnitude.
        base_xy = self.reward_components["reward_xy"]
        xy_scale = float(reward_cfg["xy_dist_scale"])
        coarse_xy = 0.5 * xy_scale * self._squash(
            xy, *reward_cfg["xy_dist_coef"], clip=False
        )
        fine_xy = 0.5 * xy_scale * self._squash(
            xy, *_FINE_XY_COEF, clip=False
        )
        gear_xy = coarse_xy + fine_xy
        total = total - base_xy + gear_xy
        self.reward_components["reward_xy"] = gear_xy

        # The inherited insert z reward is intentionally broad because its peg
        # has much more clearance.  For the gear, enforce sub-millimetre XY
        # only in the final 12 mm.  Applying it from high altitude made early
        # exploration hover: before first shaft contact, descent is
        # unrestricted; between 19 and 12 mm the gate tightens smoothly.
        base_z = self.reward_components["reward_z"]
        strict_descent_gate = torch.exp(
            -torch.square(xy / _DESCENT_GATE_SIGMA)
        )
        approach_fraction = (
            (z - _MESH_Z_GATE) / (_DESCENT_APPROACH_Z_GATE - _MESH_Z_GATE)
        ).clamp(0.0, 1.0)
        descent_gate = approach_fraction + (1.0 - approach_fraction) * strict_descent_gate
        strict_z = (
            float(reward_cfg["z_dist_scale"])
            * self._squash(z.abs(), *reward_cfg["z_dist_coef"], clip=False)
            * descent_gate
        )
        total = total - base_z + strict_z
        self.reward_components["reward_z"] = strict_z
        self.reward_components["reward_strict_descent"] = strict_z

        # Yaw is useful only after the gear reaches the mesh.  Before that,
        # discourage the visually observed airborne spinning without changing
        # the arm controller or preventing contact-phase wiggles.
        aerial = z > _AERIAL_YAW_Z_GATE
        aerial_yaw = -_AERIAL_YAW_SCALE * self.actions[:, 5].square() * aerial.float()
        total = total + aerial_yaw
        self.reward_components["reward_aerial_yaw"] = aerial_yaw

        engaged = (xy < _MESH_XY_GATE) & (z < _MESH_Z_GATE) & (z > -0.003)
        mesh = _MESH_SCALE * (_MESH_Z_GATE - z).clamp(min=0.0) * engaged.float()
        self.reward_components["reward_mesh_progress"] = mesh
        return total + mesh
