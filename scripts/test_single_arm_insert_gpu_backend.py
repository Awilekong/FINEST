import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.simulation_backend import (  # noqa: E402
    BackendLaunchSpec,
    build_training_launch_spec,
)
from dexjoco.training.single_arm_insert_config import compose_single_arm_config  # noqa: E402


def test_cpu_launch_spec_preserves_the_sb3_entrypoint():
    cfg = compose_single_arm_config("train")

    spec = build_training_launch_spec(cfg, root=ROOT, python="python")

    assert spec == BackendLaunchSpec(
        backend="mujoco_cpu",
        command=("python", str(ROOT / "scripts/train_single_arm_insert_sb3.py")),
        environment={},
    )


def test_single_gpu_launch_spec_runs_rsl_rl_directly():
    cfg = compose_single_arm_config(
        "train",
        overrides=[
            "simulation.backend=mjx_warp",
            "simulation.gpu.num_devices=1",
        ],
    )

    spec = build_training_launch_spec(cfg, root=ROOT, python="python")

    assert spec.command == (
        "python",
        str(ROOT / "scripts/train_single_arm_insert_rsl_rl.py"),
    )
    assert spec.environment == {
        "DEXJOCO_SIM_BACKEND": "mjx_warp",
        "DEXJOCO_RUN_DIR": str(cfg.run.dir),
        "WARP_CACHE_PATH": "/tmp/dexjoco_mjx_warp_cache",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }


def test_four_gpu_launch_spec_uses_one_torchrun_worker_per_device():
    cfg = compose_single_arm_config(
        "train",
        overrides=["simulation.backend=mjx_warp"],
    )

    spec = build_training_launch_spec(cfg, root=ROOT, python="python")

    assert spec.command == (
        "python",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        str(ROOT / "scripts/train_single_arm_insert_rsl_rl.py"),
    )


def test_hydra_overrides_are_forwarded_without_rewriting():
    cfg = compose_single_arm_config("train")
    overrides = ("training.seed=7", "run.dir=/tmp/a path", "wandb.mode=disabled")

    spec = build_training_launch_spec(
        cfg,
        root=ROOT,
        python="python",
        overrides=overrides,
    )

    assert spec.command[-3:] == overrides
