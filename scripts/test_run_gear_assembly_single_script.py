import importlib.util
from pathlib import Path


def _load_script_module():
    script_path = Path(__file__).with_name("run_gear_assembly_single.py")
    spec = importlib.util.spec_from_file_location("run_gear_assembly_single", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_args_defaults_to_headless_smoke_run():
    module = _load_script_module()
    args = module.parse_args([])
    assert args.steps == 1
    assert args.seed == 0
    assert args.camera == "front"
    assert args.human is False
    assert args.render is False


if __name__ == "__main__":
    test_parse_args_defaults_to_headless_smoke_run()
