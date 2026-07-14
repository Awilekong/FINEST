import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_single_arm_insert_gpu.sh"


def _run_wrapper(tmp_path: Path, *arguments: str, **environment: str):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    conda = bin_dir / "conda"
    conda.write_text(
        "#!/usr/bin/env bash\n"
        "for argument in \"$@\"; do printf 'ARG=%s\\n' \"${argument}\"; done\n",
        encoding="utf-8",
    )
    conda.chmod(0o755)
    process_environment = os.environ.copy()
    process_environment.update(environment)
    process_environment["PATH"] = f"{bin_dir}:{process_environment['PATH']}"
    return subprocess.run(
        ["bash", str(SCRIPT), *arguments],
        cwd=ROOT,
        env=process_environment,
        text=True,
        capture_output=True,
        check=False,
    )


def _forwarded_arguments(output: str) -> list[str]:
    return [line.removeprefix("ARG=") for line in output.splitlines() if line.startswith("ARG=")]


def test_gpu_wrapper_derives_devices_and_keeps_gpu_overrides_authoritative(tmp_path):
    completed = _run_wrapper(
        tmp_path,
        "simulation.backend=mujoco_cpu",
        "simulation.gpu.num_devices=99",
        CUDA_VISIBLE_DEVICES="0,, 1 ",
        CONDA_ENV="test-gpu",
    )

    assert completed.returncode == 0, completed.stderr
    assert "NUM_DEVICES=2" in completed.stdout
    arguments = _forwarded_arguments(completed.stdout)
    assert arguments[-3:] == [
        "simulation.backend=mjx_warp",
        "simulation.gpu.num_devices=2",
        "simulation.gpu.num_envs_per_device=4096",
    ]


def test_gpu_wrapper_keeps_validated_resume_directory_authoritative(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    completed = _run_wrapper(
        tmp_path,
        "run.dir=/tmp/wrong-run",
        "run.resume=false",
        CUDA_VISIBLE_DEVICES="0",
        RESUME_FROM=str(run_dir),
    )

    assert completed.returncode == 0, completed.stderr
    arguments = _forwarded_arguments(completed.stdout)
    assert arguments[:4] == ["run", "--no-capture-output", "-n", "insertjoco-gpu"]
    assert arguments[-2:] == [f"run.dir={run_dir}", "run.resume=true"]


def test_gpu_wrapper_rejects_more_workers_than_visible_devices(tmp_path):
    completed = _run_wrapper(
        tmp_path,
        CUDA_VISIBLE_DEVICES="0,1",
        NUM_DEVICES="3",
    )

    assert completed.returncode == 1
    assert "NUM_DEVICES=3 exceeds 2 visible GPU(s)" in completed.stderr
