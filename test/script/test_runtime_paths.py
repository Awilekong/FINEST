"""Runtime roots must stay independent of the checkout and working directory."""

from pathlib import Path

import pytest

import finest_runtime


@pytest.fixture(autouse=True)
def isolated_storage(monkeypatch):
    for name in (
        "DATA_ROOT",
        "MODEL_ROOT",
        "OUTPUT_ROOT",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "FINEST_DATA_ROOT",
        "FINEST_MODEL_ROOT",
        "FINEST_OUTPUT_ROOT",
        "FINEST_CACHE_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)


def test_shared_root_is_namespaced_and_override_is_exact(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "shared"))
    assert finest_runtime.data_root() == tmp_path / "shared" / "finest"
    monkeypatch.setenv("FINEST_DATA_ROOT", str(tmp_path / "explicit"))
    assert finest_runtime.data_root() == tmp_path / "explicit"
    assert not (tmp_path / "explicit").exists()


def test_roots_do_not_follow_working_directory(monkeypatch, tmp_path):
    before = finest_runtime.output_root()
    monkeypatch.chdir(tmp_path)
    assert finest_runtime.output_root() == before
    assert before.is_absolute()
    assert not str(before).startswith(str(tmp_path))


def test_relative_roots_are_rejected(monkeypatch):
    monkeypatch.setenv("FINEST_MODEL_ROOT", "checkpoints")
    with pytest.raises(ValueError, match="absolute"):
        finest_runtime.model_root()


def test_cache_follows_xdg_and_explicit_override(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert finest_runtime.cache_root() == tmp_path / "finest"
    monkeypatch.setenv("FINEST_CACHE_ROOT", str(tmp_path / "compiled"))
    assert finest_runtime.cache_root() == tmp_path / "compiled"


def test_interpolation_kind_is_checked():
    assert Path(finest_runtime.runtime_path("models")).is_absolute()
    with pytest.raises(ValueError, match="Unknown"):
        finest_runtime.runtime_path("model")


@pytest.mark.parametrize(
    ("kind", "xdg_name", "resolver"),
    [
        ("DATA", "XDG_DATA_HOME", finest_runtime.data_root),
        ("MODEL", "XDG_DATA_HOME", finest_runtime.model_root),
        ("OUTPUT", "XDG_STATE_HOME", finest_runtime.output_root),
    ],
)
def test_unused_lower_priority_roots_are_not_validated(monkeypatch, tmp_path, kind, xdg_name, resolver):
    monkeypatch.setenv(xdg_name, "relative-unused-fallback")
    monkeypatch.setenv(f"{kind}_ROOT", str(tmp_path / "shared"))
    assert resolver() == tmp_path / "shared" / "finest"

    monkeypatch.setenv(f"{kind}_ROOT", "relative-unused-shared")
    monkeypatch.setenv(f"FINEST_{kind}_ROOT", str(tmp_path / "explicit"))
    assert resolver() == tmp_path / "explicit"

    monkeypatch.delenv(f"FINEST_{kind}_ROOT")
    with pytest.raises(ValueError, match="absolute"):
        resolver()
    monkeypatch.delenv(f"{kind}_ROOT")
    with pytest.raises(ValueError, match="absolute"):
        resolver()
