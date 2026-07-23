from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_repository_uses_the_robotwin_style_platform_layout() -> None:
    removed_package = "dex" + "joco"
    required = {
        "assets",
        "benchmark",
        "data",
        "envs",
        "policy",
        "script",
        "task_config",
        "test",
    }
    assert required.issubset({path.name for path in REPO_ROOT.iterdir() if path.is_dir()})
    for removed in ("src", "configs", "scripts", removed_package):
        assert not (REPO_ROOT / removed).exists()
    assert not (REPO_ROOT / "pyproject.toml").exists()


def test_active_python_uses_platform_modules_without_legacy_packages() -> None:
    removed_package = "dex" + "joco"
    import_pattern = re.compile(
        rf"^\s*(?:from|import)\s+(insertjoco|{removed_package})(?:\.|\s|$)"
    )
    offenders: list[str] = []
    for active_root in ("benchmark", "envs", "policy", "script", "test"):
        for source in (REPO_ROOT / active_root).rglob("*.py"):
            if "policy/ACT/third_party/" in source.relative_to(REPO_ROOT).as_posix():
                continue
            if any(import_pattern.search(line) for line in source.read_text().splitlines()):
                offenders.append(source.relative_to(REPO_ROOT).as_posix())
    assert offenders == []


def test_component_environment_files_are_owned_locally() -> None:
    assert (REPO_ROOT / "envs/environment.yml").is_file()
    assert (REPO_ROOT / "envs/rl/mjlab/environment.yml").is_file()
    assert (REPO_ROOT / "policy/ACT/environment.yml").is_file()
