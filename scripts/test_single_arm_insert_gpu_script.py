import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_single_arm_insert_gpu.sh"
sys.path.insert(0, str(ROOT / "scripts"))

import train_single_arm_insert as launcher  # noqa: E402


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


def _interrupt_wrapper(
    tmp_path: Path,
    process_signal: signal.Signals,
    *,
    grandchild_ignores_term: bool = False,
    repeat_signal: bool = False,
    signal_before_group: bool = False,
    stubborn_grandchild: bool = False,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    process_path = tmp_path / "processes.txt"
    signal_path = tmp_path / "signal.txt"
    grandchild = tmp_path / "grandchild.py"
    launcher_process = tmp_path / "launcher.py"
    conda = bin_dir / "conda"
    group_start_path = tmp_path / "group-start.txt"
    if signal_before_group:
        setsid = bin_dir / "setsid"
        setsid.write_text(
            "#!/usr/bin/env bash\n"
            "printf ready > \"${TEST_GROUP_START_PATH}\"\n"
            "sleep 0.2\n"
            "exec /bin/setsid \"$@\"\n",
            encoding="utf-8",
        )
        setsid.chmod(0o755)
    grandchild.write_text(
        "import os, signal, sys, time\n"
        "from pathlib import Path\n"
        "records, signals = map(Path, sys.argv[1:])\n"
        "with records.open('a') as stream: stream.write(f'grandchild:{os.getpid()}\\n')\n"
        "def stop(signum, _frame):\n"
        "    with signals.open('a') as stream: stream.write(f'grandchild:{signum}\\n')\n"
        "    raise SystemExit(128 + signum)\n"
        "if os.environ.get('TEST_STUBBORN_GRANDCHILD') == '1':\n"
        "    signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "else:\n"
        "    signal.signal(signal.SIGINT, stop)\n"
        "    term = signal.SIG_IGN if os.environ.get('TEST_IGNORE_TERM') == '1' else stop\n"
        "    signal.signal(signal.SIGTERM, term)\n"
        "while True: time.sleep(0.05)\n",
        encoding="utf-8",
    )
    launcher_process.write_text(
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "grandchild, records, signals = sys.argv[1:]\n"
        "records, signals = Path(records), Path(signals)\n"
        "with records.open('a') as stream: stream.write(f'launcher:{os.getpid()}\\n')\n"
        "received = 0\n"
        "def note(signum, _frame):\n"
        "    global received\n"
        "    received = received or signum\n"
        "    with signals.open('a') as stream: stream.write(f'launcher:{signum}\\n')\n"
        "signal.signal(signal.SIGINT, note)\n"
        "signal.signal(signal.SIGTERM, note)\n"
        "child = subprocess.Popen([sys.executable, grandchild, str(records), str(signals)])\n"
        "while child.poll() is None: time.sleep(0.05)\n"
        "raise SystemExit(128 + received if received else child.returncode)\n",
        encoding="utf-8",
    )
    conda.write_text(
        f"#!{sys.executable}\n"
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "launcher = os.environ['TEST_LAUNCHER_PATH']\n"
        "records = Path(os.environ['TEST_PROCESS_PATH'])\n"
        "signals = Path(os.environ['TEST_SIGNAL_PATH'])\n"
        "with records.open('a') as stream: stream.write(f'conda:{os.getpid()}\\n')\n"
        "received = 0\n"
        "def note(signum, _frame):\n"
        "    global received\n"
        "    received = received or signum\n"
        "    with signals.open('a') as stream: stream.write(f'conda:{signum}\\n')\n"
        "signal.signal(signal.SIGINT, note)\n"
        "signal.signal(signal.SIGTERM, note)\n"
        "child = subprocess.Popen([sys.executable, launcher, os.environ['TEST_GRANDCHILD_PATH'], str(records), str(signals)])\n"
        "while child.poll() is None: time.sleep(0.05)\n"
        "raise SystemExit(128 + received if received else child.returncode)\n",
        encoding="utf-8",
    )
    conda.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        {
            "CONDA_ENV": "test-gpu",
            "CUDA_VISIBLE_DEVICES": "0",
            "PATH": f"{bin_dir}:{environment['PATH']}",
            "TEST_GRANDCHILD_PATH": str(grandchild),
            "TEST_GROUP_START_PATH": str(group_start_path),
            "TEST_IGNORE_TERM": "1" if grandchild_ignores_term else "0",
            "TEST_LAUNCHER_PATH": str(launcher_process),
            "TEST_PROCESS_PATH": str(process_path),
            "TEST_SIGNAL_PATH": str(signal_path),
            "TEST_STUBBORN_GRANDCHILD": "1" if stubborn_grandchild else "0",
        }
    )
    process = subprocess.Popen(
        ["bash", str(SCRIPT)],
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    process_records = {}
    training_group_pid = _wait_for_child_pid(process.pid)
    try:
        if signal_before_group:
            _wait_for_path(group_start_path)
        else:
            process_records = _wait_for_process_records(process_path, 3)
        os.kill(process.pid, process_signal)
        if repeat_signal:
            time.sleep(0.02)
            os.kill(process.pid, process_signal)
        stdout, stderr = process.communicate(timeout=8.0)
        if process_path.is_file():
            process_records = _read_process_records(process_path)
        return subprocess.CompletedProcess(
            process.args,
            process.returncode,
            stdout,
            stderr,
        ), process_records, signal_path
    finally:
        try:
            os.killpg(training_group_pid, signal.SIGKILL)
        except ProcessLookupError:
            try:
                os.kill(training_group_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process_path.is_file():
            process_records.update(_read_process_records(process_path))
        for pid in process_records.values():
            if _live_pid(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process.poll() is None:
            process.wait(timeout=2.0)


def _forwarded_arguments(output: str) -> list[str]:
    return [line.removeprefix("ARG=") for line in output.splitlines() if line.startswith("ARG=")]


def _live_pid(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        fields = stat_path.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return fields[0] != "Z"


def _wait_for_pid_records(path: Path, count: int) -> list[int]:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if path.is_file():
            pids = [int(value) for value in path.read_text().splitlines() if value]
            if len(pids) == count:
                return pids
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {count} process records")


def _wait_for_process_records(path: Path, count: int) -> dict[str, int]:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if path.is_file():
            records = _read_process_records(path)
            if len(records) == count:
                return records
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {count} process records")


def _read_process_records(path: Path) -> dict[str, int]:
    return {
        name: int(pid)
        for name, pid in (
            line.split(":", 1)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        )
    }


def _wait_for_path(path: Path) -> None:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if path.is_file():
            return
        time.sleep(0.01)
    raise AssertionError(f"Timed out waiting for {path}")


def _wait_for_child_pid(parent_pid: int) -> int:
    path = Path(f"/proc/{parent_pid}/task/{parent_pid}/children")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            children = path.read_text(encoding="utf-8").split()
        except FileNotFoundError:
            children = []
        if children:
            return int(children[0])
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for the training session leader")


def test_launcher_terminates_real_descendant_tree(tmp_path):
    script = tmp_path / "process_tree.py"
    records = tmp_path / "pids.txt"
    script.write_text(
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "level = int(sys.argv[1])\n"
        "records = Path(sys.argv[2])\n"
        "with records.open('a', encoding='utf-8') as stream:\n"
        "    stream.write(f'{os.getpid()}\\n')\n"
        "if level < 2:\n"
        "    subprocess.Popen([sys.executable, __file__, str(level + 1), str(records)])\n"
        "while True:\n"
        "    time.sleep(1.0)\n",
        encoding="utf-8",
    )
    process = subprocess.Popen(
        [sys.executable, str(script), "0", str(records)],
        start_new_session=True,
    )
    pids = []
    try:
        pids = _wait_for_pid_records(records, 3)

        launcher.terminate_process_tree(process.pid, grace_seconds=0.5)
        process.wait(timeout=2.0)

        assert not [pid for pid in pids if _live_pid(pid)]
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process.poll() is None:
            process.wait(timeout=2.0)


def test_launcher_signals_deepest_first_and_kills_survivors(monkeypatch):
    children = {10: (20, 30), 20: (40,), 30: (), 40: ()}
    signals = []
    monkeypatch.setattr(launcher, "_child_pids", lambda pid: children[pid])
    monkeypatch.setattr(launcher, "_pid_is_running", lambda pid: True)
    monkeypatch.setattr(
        launcher.os,
        "kill",
        lambda pid, process_signal: signals.append((pid, process_signal)),
    )

    launcher.terminate_process_tree(10, grace_seconds=0.0)

    expected_order = [40, 20, 30, 10]
    assert signals == [
        *((pid, signal.SIGTERM) for pid in expected_order),
        *((pid, signal.SIGKILL) for pid in expected_order),
    ]


def test_launcher_parses_proc_stat_with_closing_parenthesis_in_comm():
    fields = ["S", "7", *("0" for _ in range(17)), "987"]

    process_stat = launcher._parse_process_stat(
        123,
        f"123 (worker) name) {' '.join(fields)}",
    )

    assert process_stat.identity == launcher._ProcessIdentity(123, 987)
    assert process_stat.parent_pid == 7
    assert process_stat.state == "S"


def test_launcher_does_not_signal_reused_pid(monkeypatch):
    original = launcher._ProcessIdentity(123, 100)
    changed = launcher._ProcessStat(
        identity=launcher._ProcessIdentity(123, 200),
        parent_pid=1,
        state="S",
    )
    signals = []
    monkeypatch.setattr(launcher, "_read_process_stat", lambda pid: changed)
    monkeypatch.setattr(
        launcher.os,
        "kill",
        lambda pid, process_signal: signals.append((pid, process_signal)),
    )

    launcher._signal_running_processes((original,), signal.SIGKILL)

    assert signals == []


def test_launcher_reports_procfs_permission_error(monkeypatch):
    def deny_read(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(launcher.Path, "read_text", deny_read)

    with pytest.raises(RuntimeError, match="Permission denied reading /proc/123/stat"):
        launcher._read_process_stat(123)


def test_launcher_reraises_keyboard_interrupt_after_tree_cleanup(monkeypatch):
    events = []

    class _Process:
        pid = 123

        def wait(self):
            events.append("wait")
            if events.count("wait") == 1:
                raise KeyboardInterrupt
            return -signal.SIGTERM

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: _Process())
    monkeypatch.setattr(
        launcher,
        "terminate_process_tree",
        lambda pid, grace_seconds: events.append((pid, grace_seconds)),
        raising=False,
    )

    with pytest.raises(KeyboardInterrupt):
        launcher._run_child_process(("python", "worker.py"), environment={})

    assert events == ["wait", (123, 5.0), "wait"]


def test_launcher_preserves_nonzero_child_status(monkeypatch):
    class _Process:
        pid = 123

        def wait(self):
            return 17

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: _Process())

    with pytest.raises(subprocess.CalledProcessError) as raised:
        launcher._run_child_process(("python", "worker.py"), environment={})

    assert raised.value.returncode == 17
    assert raised.value.cmd == ("python", "worker.py")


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


@pytest.mark.parametrize(
    ("process_signal", "expected_status", "ignore_term"),
    [
        (signal.SIGINT, 128 + signal.SIGINT, False),
        (signal.SIGTERM, 128 + signal.SIGTERM, True),
    ],
)
def test_gpu_wrapper_forwards_signal_and_returns_compatible_status(
    tmp_path,
    process_signal,
    expected_status,
    ignore_term,
):
    completed, processes, signal_path = _interrupt_wrapper(
        tmp_path,
        process_signal,
        grandchild_ignores_term=ignore_term,
    )

    assert completed.returncode == expected_status, completed.stderr
    observed_signals = {
        line.split(":", 1)[0]: int(line.split(":", 1)[1])
        for line in signal_path.read_text(encoding="utf-8").splitlines()
    }
    assert observed_signals == {
        "conda": signal.SIGINT,
        "launcher": signal.SIGINT,
        "grandchild": signal.SIGINT,
    }
    assert not [pid for pid in processes.values() if _live_pid(pid)]


def test_gpu_wrapper_replays_signal_after_process_group_startup_race(tmp_path):
    completed, processes, _ = _interrupt_wrapper(
        tmp_path,
        signal.SIGINT,
        signal_before_group=True,
    )

    assert completed.returncode == 128 + signal.SIGINT, completed.stderr
    assert not [pid for pid in processes.values() if _live_pid(pid)]


def test_gpu_wrapper_ignores_repeated_int_and_kills_stubborn_group(tmp_path):
    completed, processes, signal_path = _interrupt_wrapper(
        tmp_path,
        signal.SIGINT,
        repeat_signal=True,
        stubborn_grandchild=True,
    )

    assert completed.returncode == 128 + signal.SIGINT, completed.stderr
    observed_roles = {
        line.split(":", 1)[0]
        for line in signal_path.read_text(encoding="utf-8").splitlines()
    }
    assert observed_roles == {"conda", "launcher"}
    assert not [pid for pid in processes.values() if _live_pid(pid)]
