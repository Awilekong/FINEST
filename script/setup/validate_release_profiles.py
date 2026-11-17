"""Resolve supported release profiles without launching simulation or training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from envs.rl.common.profile import CONFIG_ROOT, compose_profile, list_profiles


# Connector task variants have distinct assets and recipes; do not invent a
# single default that silently chooses USB-A or Type-C for users.
RELEASE_PROFILES = tuple(
    f"{task}/{backend}/default"
    for task in ("regular_insert", "charger_insert", "gear_insert", "gear_assembly")
    for backend in ("sb3", "mjlab")
) + tuple(
    f"connector_insert/{backend}/{variant}_{recipe}"
    for backend, recipe in (
        ("sb3", "phase_episode_noise_5deg_5m"),
        ("mjlab", "v3_low_noise_fixed_peg_socket_v1_tip28_yaw30"),
    )
    for variant in ("usb_a", "type_c")
)

FLEXIV_RELEASE_PROFILES = tuple(
    f"{task}/{backend}/flexiv_rizon4s_grav"
    for task in ("regular_insert", "charger_insert", "gear_insert", "gear_assembly")
    for backend in ("sb3", "mjlab")
) + tuple(
    f"connector_insert/{backend}/{variant}_flexiv_rizon4s_grav"
    for backend in ("sb3", "mjlab")
    for variant in ("usb_a", "type_c")
)


def validate_profiles(*, all_profiles: bool = False) -> list[dict[str, str]]:
    """Validate schema, task/asset routing and storage interpolation for profiles."""
    directories = (
        [profile.directory for profile in list_profiles()]
        if all_profiles
        else [CONFIG_ROOT / name for name in (*RELEASE_PROFILES, *FLEXIV_RELEASE_PROFILES)]
    )
    records = []
    for directory in directories:
        for mode in ("environment", "train", "eval"):
            config_path = directory / f"{mode}.yaml"
            try:
                profile, config = compose_profile(config_path)
                if mode == "environment":
                    OmegaConf.to_container(config, resolve=True)
                elif profile.backend_name == "sb3":
                    from envs.rl.sb3.config import structure_single_arm_config

                    structure_single_arm_config(mode, config)
                else:
                    from envs.rl.mjlab.config import resolved_config

                    resolved_config(config, mode=mode)
            except Exception as error:
                raise ValueError(f"Invalid profile {config_path}: {error}") from error
            records.append({
                "profile": str(Path(directory).relative_to(CONFIG_ROOT)),
                "mode": mode,
                "status": "passed",
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include experimental recipes.")
    args = parser.parse_args()
    records = validate_profiles(all_profiles=args.all)
    print(json.dumps({"checks": len(records), "profiles": records}, indent=2))


if __name__ == "__main__":
    main()
