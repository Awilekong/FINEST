from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.pi05.openpi_runtime import VENDORED_OPENPI_ROOT  # noqa: E402
from policy.pi05.openpi_runtime import vendored_openpi_revision  # noqa: E402
from policy.pi05.openpi_runtime import vendored_openpi_root  # noqa: E402
from policy.pi05.openpi_runtime import verify_openpi_import  # noqa: E402


def test_vendored_openpi_runtime_is_complete_and_pinned() -> None:
    expected = ROOT / "policy/pi05/third_party/openpi"
    assert VENDORED_OPENPI_ROOT == expected.resolve()
    assert vendored_openpi_root() == expected.resolve()
    assert vendored_openpi_revision() == (
        "15a9616a00943ada6c20a0f158e3adb39df2ccac"
    )


def test_openpi_import_resolves_inside_insertjoco_vendor_tree() -> None:
    if importlib.util.find_spec("openpi") is None:
        pytest.skip("OpenPI is only installed in the π0.5 uv environment")
    module_path = verify_openpi_import()
    assert module_path.is_relative_to(VENDORED_OPENPI_ROOT / "src")
