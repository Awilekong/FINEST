from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch


def gear_assembly_success(
    *,
    xy_dist: torch.Tensor,
    axial_error: torch.Tensor,
    peg_tilt_deg: torch.Tensor,
    parameters: Mapping[str, Any],
    insertion_depth_m: float,
    fraction: float,
    xy_threshold: float,
    success_fraction: float,
) -> torch.Tensor:
    final_success = math.isclose(float(fraction), float(success_fraction))
    upper_axial_error = (
        float(parameters["success_bottom_error_m"])
        if final_success
        else float(insertion_depth_m) * float(fraction)
    )
    success = (
        (xy_dist < float(xy_threshold))
        & (axial_error >= -float(parameters["bottom_overtravel_m"]))
        & (axial_error < upper_axial_error)
    )
    if final_success:
        success &= peg_tilt_deg <= float(parameters["success_tilt_deg"])
    return success


@dataclass(frozen=True)
class GearTaskGeometry:
    data: Any
    peg_body_id: int
    socket_body_id: int
    front_site_id: int
    entry_site_id: int
    bottom_site_id: int
    parameters: Mapping[str, Any]
    insertion_depth_m: float

    def front_to_entry_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = (
            self.data.site_xpos[:, self.front_site_id]
            - self.data.site_xpos[:, self.entry_site_id]
        )
        return torch.linalg.vector_norm(delta[:, :2], dim=-1), delta[:, 2]

    def front_to_bottom_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = (
            self.data.site_xpos[:, self.front_site_id]
            - self.data.site_xpos[:, self.bottom_site_id]
        )
        return torch.linalg.vector_norm(delta[:, :2], dim=-1), delta[:, 2]

    def root_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.front_to_bottom_metrics()

    def tip_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.front_to_bottom_metrics()

    def success(
        self,
        *,
        fraction: float,
        xy_threshold: float,
        success_fraction: float,
        peg_tilt_deg: torch.Tensor,
    ) -> torch.Tensor:
        del peg_tilt_deg
        xy_dist, axial_error = self.front_to_bottom_metrics()
        upper_axial_error = (
            float(self.parameters["success_bottom_error_m"])
            if math.isclose(float(fraction), float(success_fraction))
            else self.insertion_depth_m * float(fraction)
        )
        return (
            (xy_dist < float(xy_threshold))
            & (
                axial_error
                >= -float(self.parameters["bottom_overtravel_m"])
            )
            & (axial_error < upper_axial_error)
        )

    def keypoint_distance(self) -> torch.Tensor:
        front = self.data.site_xpos[:, self.front_site_id]
        bottom = self.data.site_xpos[:, self.bottom_site_id]
        scale = float(self.parameters["keypoint_scale_m"])
        offsets = torch.linspace(
            0.0,
            scale,
            4,
            device=front.device,
            dtype=front.dtype,
        )
        local = torch.zeros(4, 3, device=front.device, dtype=front.dtype)
        local[:, 2] = offsets
        gear_rot = self.data.xmat[:, self.peg_body_id]
        recess_rot = self.data.xmat[:, self.socket_body_id]
        held = front[:, None, :] + torch.matmul(
            gear_rot[:, None, :, :],
            local[None, :, :, None],
        ).squeeze(-1)
        target = bottom[:, None, :] + torch.matmul(
            recess_rot[:, None, :, :],
            local[None, :, :, None],
        ).squeeze(-1)
        return torch.linalg.vector_norm(held - target, dim=-1).mean(dim=-1)

    def diagnostics(self) -> dict[str, torch.Tensor]:
        entry_xy, entry_z = self.front_to_entry_metrics()
        bottom_xy, bottom_z = self.front_to_bottom_metrics()
        return {
            "front_to_entry_xy_m": entry_xy,
            "front_to_entry_z_m": entry_z,
            "front_to_bottom_xy_m": bottom_xy,
            "front_to_bottom_z_m": bottom_z,
        }


@dataclass(frozen=True)
class ChargerTaskGeometry:
    data: Any
    left_tip_site_id: int
    right_tip_site_id: int
    face_site_id: int
    left_entry_site_id: int
    right_entry_site_id: int
    left_target_site_id: int
    right_target_site_id: int
    face_target_site_id: int
    socket_entry_site_id: int
    parameters: Mapping[str, Any]

    def matching(self) -> dict[str, torch.Tensor]:
        left = self.data.site_xpos[:, self.left_tip_site_id]
        right = self.data.site_xpos[:, self.right_tip_site_id]
        left_entry = self.data.site_xpos[:, self.left_entry_site_id]
        right_entry = self.data.site_xpos[:, self.right_entry_site_id]
        left_target = self.data.site_xpos[:, self.left_target_site_id]
        right_target = self.data.site_xpos[:, self.right_target_site_id]
        normal = torch.linalg.vector_norm(left - left_target, dim=-1) + (
            torch.linalg.vector_norm(right - right_target, dim=-1)
        )
        swapped_distance = torch.linalg.vector_norm(left - right_target, dim=-1) + (
            torch.linalg.vector_norm(right - left_target, dim=-1)
        )
        swapped = swapped_distance < normal
        entry_for_left = torch.where(swapped[:, None], right_entry, left_entry)
        entry_for_right = torch.where(swapped[:, None], left_entry, right_entry)
        target_for_left = torch.where(swapped[:, None], right_target, left_target)
        target_for_right = torch.where(swapped[:, None], left_target, right_target)
        left_xy = torch.linalg.vector_norm(
            left[:, :2] - entry_for_left[:, :2], dim=-1
        )
        right_xy = torch.linalg.vector_norm(
            right[:, :2] - entry_for_right[:, :2], dim=-1
        )
        return {
            "left": left,
            "right": right,
            "left_entry": entry_for_left,
            "right_entry": entry_for_right,
            "left_target": target_for_left,
            "right_target": target_for_right,
            "left_xy": left_xy,
            "right_xy": right_xy,
            "left_depth": entry_for_left[:, 2] - left[:, 2],
            "right_depth": entry_for_right[:, 2] - right[:, 2],
            "swapped": swapped,
        }

    def _depth_and_xy(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        match = self.matching()
        min_depth = torch.minimum(match["left_depth"], match["right_depth"])
        max_xy = torch.maximum(match["left_xy"], match["right_xy"])
        mean_xy = 0.5 * (match["left_xy"] + match["right_xy"])
        depth_difference = torch.abs(match["left_depth"] - match["right_depth"])
        return min_depth, max_xy, mean_xy, depth_difference

    def root_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        min_depth, _, mean_xy, _ = self._depth_and_xy()
        target_depth = float(self.parameters["success_depth_m"])
        return mean_xy, target_depth - min_depth

    def tip_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        min_depth, max_xy, _, _ = self._depth_and_xy()
        target_depth = float(self.parameters["success_depth_m"])
        return max_xy, target_depth - min_depth

    def success(
        self,
        *,
        fraction: float,
        xy_threshold: float,
        success_fraction: float,
        peg_tilt_deg: torch.Tensor,
    ) -> torch.Tensor:
        min_depth, max_xy, _, depth_difference = self._depth_and_xy()
        if math.isclose(float(fraction), float(success_fraction)):
            return (
                (min_depth >= float(self.parameters["success_depth_m"]))
                & (
                    depth_difference
                    <= float(self.parameters["success_depth_difference_m"])
                )
                & (max_xy <= float(self.parameters["success_xy_m"]))
                & (peg_tilt_deg <= float(self.parameters["success_tilt_deg"]))
            )
        denominator = max(1.0 - float(success_fraction), 1.0e-8)
        required_depth = (
            float(self.parameters["success_depth_m"])
            * max(0.0, 1.0 - float(fraction))
            / denominator
        )
        return (min_depth >= required_depth) & (max_xy < float(xy_threshold))

    def keypoint_distance(self) -> torch.Tensor:
        match = self.matching()
        face = self.data.site_xpos[:, self.face_site_id]
        face_target = self.data.site_xpos[:, self.face_target_site_id]
        distances = torch.stack(
            (
                torch.linalg.vector_norm(
                    match["left"] - match["left_target"], dim=-1
                ),
                torch.linalg.vector_norm(
                    match["right"] - match["right_target"], dim=-1
                ),
                torch.linalg.vector_norm(face - face_target, dim=-1),
            ),
            dim=-1,
        )
        return distances.mean(dim=-1)

    def diagnostics(self) -> dict[str, torch.Tensor]:
        match = self.matching()
        return {
            "left_depth_m": match["left_depth"],
            "right_depth_m": match["right_depth"],
            "depth_difference_m": torch.abs(
                match["left_depth"] - match["right_depth"]
            ),
            "left_tip_xy_error_m": match["left_xy"],
            "right_tip_xy_error_m": match["right_xy"],
            "max_tip_xy_error_m": torch.maximum(
                match["left_xy"], match["right_xy"]
            ),
            "swapped_pin_matching": match["swapped"],
            "face_gap_m": (
                self.data.site_xpos[:, self.face_site_id, 2]
                - self.data.site_xpos[:, self.socket_entry_site_id, 2]
            ),
        }


__all__ = [
    "ChargerTaskGeometry",
    "GearTaskGeometry",
    "gear_assembly_success",
]
