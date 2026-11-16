from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest

from envs.rl.common.process import cleanup_training_children


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="Linux process ownership check")
@pytest.mark.parametrize("termination", ["interrupt", "sigterm"])
def test_interrupted_training_stops_new_children_and_preserves_existing_jobs(
    termination: str,
) -> None:
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    unrelated = subprocess.Popen(command)
    child = None
    previous_handler = signal.getsignal(signal.SIGTERM)
    expected = KeyboardInterrupt if termination == "interrupt" else SystemExit
    try:
        with pytest.raises(expected):
            with cleanup_training_children():
                child = subprocess.Popen(command)
                if termination == "sigterm":
                    signal.raise_signal(signal.SIGTERM)
                raise KeyboardInterrupt
        assert child is not None
        child.wait(timeout=2)
        assert unrelated.poll() is None
        assert signal.getsignal(signal.SIGTERM) == previous_handler
    finally:
        for process in (child, unrelated):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=2)
