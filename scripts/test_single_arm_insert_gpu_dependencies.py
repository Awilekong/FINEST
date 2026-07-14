import sys
import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


EXPECTED_GPU_PINS = {
    "jax[cuda12]==0.6.2",
    "mujoco==3.6.0",
    "mujoco-mjx==3.6.0",
    "mujoco-warp==3.6.0",
    "playground[cuda,learning]==0.2.0",
    "rsl-rl-lib==3.2.0",
    "tensordict==0.10.0",
    "warp-lang==1.12.1",
}


def test_gpu_extra_pins_the_a100_validated_stack_without_polluting_base():
    pyproject = tomllib.loads((ROOT / "dexjoco" / "pyproject.toml").read_text())

    assert set(pyproject["project"]["optional-dependencies"]["gpu"]) >= EXPECTED_GPU_PINS
    base = "\n".join(pyproject["project"]["dependencies"]).lower()
    for gpu_only in ("jax", "mujoco-mjx", "mujoco-warp", "playground", "rsl-rl", "warp-lang"):
        assert gpu_only not in base


def test_gpu_conda_manifest_uses_python_311_and_exact_gpu_pins():
    manifest = yaml.safe_load((ROOT / "environment-dexjoco-gpu.yaml").read_text())
    dependencies = manifest["dependencies"]
    pip_entries = next(item["pip"] for item in dependencies if isinstance(item, dict))

    assert "python=3.11" in dependencies
    assert set(pip_entries) >= EXPECTED_GPU_PINS
    assert "-e ./dexjoco" in pip_entries


def test_gpu_dependency_probe_names_match_install_manifest():
    sys.path.insert(0, str(ROOT / "dexjoco"))
    from dexjoco.training.simulation_backend import GPU_DEPENDENCY_MODULES

    assert set(GPU_DEPENDENCY_MODULES) == {
        "jax",
        "mujoco.mjx",
        "mujoco_playground",
        "mujoco_warp",
        "rsl_rl",
        "torch",
        "warp",
    }
