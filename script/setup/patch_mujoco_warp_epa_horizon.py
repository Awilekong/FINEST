from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import re
from pathlib import Path

PACKAGE_NAME = "mujoco-warp"
EXPECTED_VERSION = "3.10.0.2"
DEFAULT_HORIZON = 24
LEGACY_TARGET_HORIZON = 64
TARGET_HORIZON = 128
ASSIGNMENT = re.compile(r"^MJ_MAX_EPAHORIZON = (?P<value>\d+)$", re.MULTILINE)


def _source_path() -> Path:
    spec = importlib.util.find_spec("mujoco_warp")
    if spec is None or spec.origin is None:
        raise RuntimeError("mujoco_warp is not installed in this Python environment")
    return Path(spec.origin).resolve().parent / "_src" / "types.py"


def _current_horizon(source: str) -> int:
    matches = list(ASSIGNMENT.finditer(source))
    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one MJ_MAX_EPAHORIZON assignment in types.py, "
            f"found {len(matches)}"
        )
    return int(matches[0].group("value"))


def apply_patch() -> Path:
    version = importlib.metadata.version(PACKAGE_NAME)
    if version != EXPECTED_VERSION:
        raise RuntimeError(
            f"Expected {PACKAGE_NAME}=={EXPECTED_VERSION}, found {version}"
        )
    path = _source_path()
    source = path.read_text(encoding="utf-8")
    current = _current_horizon(source)
    if current == TARGET_HORIZON:
        return path
    if current not in {DEFAULT_HORIZON, LEGACY_TARGET_HORIZON}:
        raise RuntimeError(
            "Refusing to patch an unexpected MJ_MAX_EPAHORIZON value: "
            f"expected one of {DEFAULT_HORIZON}/{LEGACY_TARGET_HORIZON}, "
            f"found {current}"
        )
    updated = ASSIGNMENT.sub(
        f"MJ_MAX_EPAHORIZON = {TARGET_HORIZON}", source, count=1
    )
    path.write_text(updated, encoding="utf-8")
    if _current_horizon(path.read_text(encoding="utf-8")) != TARGET_HORIZON:
        raise RuntimeError(f"Failed to patch {path}")
    return path


def check_patch() -> Path:
    path = _source_path()
    current = _current_horizon(path.read_text(encoding="utf-8"))
    if current != TARGET_HORIZON:
        raise RuntimeError(
            f"MJ_MAX_EPAHORIZON must be {TARGET_HORIZON}, found {current} in {path}"
        )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the InsertJoco MuJoCo Warp EPA horizon patch."
    )
    parser.add_argument(
        "--check", action="store_true", help="Only verify that the patch is active."
    )
    args = parser.parse_args()
    path = check_patch() if args.check else apply_patch()
    print(f"MJ_MAX_EPAHORIZON={TARGET_HORIZON} ({path})")


if __name__ == "__main__":
    main()
